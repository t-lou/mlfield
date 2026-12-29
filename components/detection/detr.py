"""Reusable transformer architecture components for DETR experiments."""

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from components.augmentation.detr import DETRTrainingAugmentation
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.detection.deformable_transformer import DeformableDecoder, DeformableDetrHead, DeformableEncoder
from components.distillation.teacher_models import TeacherModel, create_teacher_model
from components.utils.checkpoint_io import load_checkpoint
from components.utils.device import resolve_num_workers
from components.utils.logger import logger
from components.utils.sampler import EPOCH_SEED_STEP, EpochSampler
from components.vit.deformable_attention import MSDeformAttn, check_impl
from components.vit.vit_encoder import VitEncoder


def collate_coco_detection(batch):
    images, targets, image_ids = zip(*batch)
    return torch.stack(images, dim=0), list(targets), list(image_ids)


def _abs_xywh_to_norm_cxcywh(boxes: torch.Tensor, image_size: int) -> torch.Tensor:
    """Convert absolute pixel boxes to normalized center-based boxes."""
    boxes = boxes.reshape(-1, 4)
    x, y, w, h = boxes.unbind(-1)
    cx = (x + w / 2) / image_size
    cy = (y + h / 2) / image_size
    w_n = w / image_size
    h_n = h / image_size
    return torch.stack([cx, cy, w_n, h_n], dim=-1)


def _criterion_targets(target: dict, image_size: int, device) -> dict:
    """One image's dataset target as ``SetCriterion`` input: normalized boxes and labels, without crowd regions."""
    boxes, labels = target["boxes"], target["labels"]
    if "iscrowd" in target:
        keep = target["iscrowd"] == 0
        boxes, labels = boxes[keep], labels[keep]
    return {"boxes": _abs_xywh_to_norm_cxcywh(boxes.to(device), image_size), "labels": labels.to(device)}


@torch.no_grad()
def _evaluate_validation_proxy(
    model,
    val_loader,
    criterion,
    device,
    distill_weight,
    image_size,
    amp_enabled,
    amp_dtype,
    eval_with_teacher=True,
    return_diagnostics=False,
):
    model.eval()
    totals = torch.zeros(12 if return_diagnostics else 4, device=device)
    running_total_preds = 0

    for images, targets, _ in val_loader:
        images = images.to(device, non_blocking=True)
        targets = [_criterion_targets(t, image_size, device) for t in targets]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            predictions, distill_loss = model(images, with_teacher=eval_with_teacher)
        predictions = {k: v.float() for k, v in predictions.items()}
        distill_loss = distill_loss.float()
        losses = (
            criterion(predictions, targets, return_diagnostics=True)
            if return_diagnostics
            else criterion(predictions, targets)
        )
        detection_loss = losses["loss"]
        loss = detection_loss + distill_weight * distill_loss

        totals[:3] += torch.stack((loss.detach(), detection_loss.detach(), distill_loss.detach()))
        pred_labels = predictions["pred_logits"].argmax(-1)
        num_classes = predictions["pred_logits"].shape[-1] - 1
        totals[3] += (pred_labels != num_classes).sum()
        running_total_preds += pred_labels.numel()
        if return_diagnostics:
            totals[4:] += torch.stack(
                [
                    losses[key].detach()
                    for key in (
                        "loss_ce",
                        "loss_bbox",
                        "loss_giou",
                        "foreground_ce_sum",
                        "background_ce_sum",
                        "foreground_correct",
                        "foreground_count",
                        "background_count",
                    )
                ]
            )

    if len(val_loader) == 0:
        raise RuntimeError("Validation loader produced no batches")
    values = totals.tolist()
    running_loss, running_detection_loss, running_distill_loss, running_matched = values[:4]
    n_batches = len(val_loader)
    val_loss = running_loss / n_batches
    val_detection_loss = running_detection_loss / n_batches
    val_distill_loss = running_distill_loss / n_batches
    val_match_rate = running_matched / max(running_total_preds, 1)

    model.train()
    if return_diagnostics:
        ce, bbox, giou, fg_ce, bg_ce, fg_correct, fg_count, bg_count = values[4:]
        diagnostics = {
            "ce": ce / n_batches,
            "bbox": bbox / n_batches,
            "giou": giou / n_batches,
            "foreground_ce": fg_ce / max(fg_count, 1),
            "background_ce": bg_ce / max(bg_count, 1),
            "matched_accuracy": fg_correct / max(fg_count, 1),
            "matched_count": int(fg_count),
            "background_count": int(bg_count),
        }
        return val_loss, val_match_rate, val_detection_loss, val_distill_loss, diagnostics
    return val_loss, val_match_rate, val_detection_loss, val_distill_loss


def _load_teacher_model(teacher_model_name, teacher_checkpoint_path, teacher_variant, device, **teacher_kwargs):
    if teacher_model_name.lower() == "none":
        return None

    logger.info(f"Creating {teacher_model_name} teacher model...")
    if teacher_kwargs.get("input_norm") is None:
        teacher_kwargs["input_norm"] = "denormalize" if teacher_model_name.lower() == "dino" else "none"
    teacher_factory = teacher_kwargs.pop("_teacher_factory", create_teacher_model)
    teacher_model = teacher_factory(
        teacher_name=teacher_model_name,
        checkpoint_path=teacher_checkpoint_path,
        variant=teacher_variant,
        **teacher_kwargs,
    )
    if teacher_model is None:
        raise RuntimeError(f"Could not create the {teacher_model_name} teacher")

    teacher_model = teacher_model.to(device)
    logger.info(f"✓ {teacher_model.model_name} teacher loaded")
    return teacher_model


def _create_detection_loaders(data_root, batch_size, num_workers, seed, image_size, augment=False, start_epoch=0):
    resolved_num_workers = resolve_num_workers(num_workers)
    train_dataset = COCOLikeDetectionDataset(
        data_root,
        split="train",
        image_size=image_size,
        mode=Mode.DETR,
        detr_transform=DETRTrainingAugmentation(image_size) if augment else None,
    )
    val_dataset = COCOLikeDetectionDataset(data_root, split="val", image_size=image_size, mode=Mode.DETR)
    train_loader_kwargs = {
        "batch_size": batch_size,
        "sampler": EpochSampler(len(train_dataset), seed),
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": collate_coco_detection,
        # seeds the workers (augmentation): a resumed run gets new randomness instead of the first epoch's
        "generator": torch.Generator().manual_seed(seed + EPOCH_SEED_STEP * start_epoch),
    }
    val_loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": collate_coco_detection,
    }

    if resolved_num_workers > 0:
        worker_options = {
            "num_workers": resolved_num_workers,
            "prefetch_factor": 2,
            "persistent_workers": True,
        }
        train_loader_kwargs.update(worker_options)
        val_loader_kwargs.update(worker_options)
    else:
        train_loader_kwargs["num_workers"] = 0
        val_loader_kwargs["num_workers"] = 0

    return DataLoader(train_dataset, **train_loader_kwargs), DataLoader(val_dataset, **val_loader_kwargs)


def _restore_training_state(model, optimizer, scaler, save_dir, start_epoch, device, scheduler=None):
    if start_epoch <= 0:
        return

    checkpoint_path = Path(save_dir) / f"epoch_{start_epoch:03d}.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint for start_epoch={start_epoch} not found: {checkpoint_path}")
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    else:
        logger.warning("Checkpoint has no optimizer_state_dict - resuming with fresh optimizer state")
    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if scheduler is not None:
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if start_epoch >= scheduler.T_max:
                raise ValueError(
                    f"Saved cosine schedule ended at epoch {scheduler.T_max}; "
                    "resuming beyond its horizon requires a new training schedule"
                )
        else:
            logger.warning("Checkpoint has no scheduler state; continuing cosine decay from the restored learning rate")
            scheduler.last_epoch = start_epoch
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
    logger.info(f"Resuming training from epoch {start_epoch} using checkpoint: {checkpoint_path}")


def _resolve_training_recipe(recipe: str | None, save_dir: str | Path, start_epoch: int) -> str:
    if recipe not in (None, "legacy", "improved"):
        raise ValueError("recipe must be 'legacy' or 'improved'")
    if start_epoch:
        path = Path(save_dir) / f"epoch_{start_epoch:03d}.pth"
        checkpoint = load_checkpoint(path, mmap=True)
        saved_recipe = checkpoint.get("training_recipe", "legacy")
        if saved_recipe not in ("legacy", "improved"):
            raise ValueError(f"Unsupported saved DETR training recipe: {saved_recipe!r}")
        if recipe is not None and recipe != saved_recipe:
            raise ValueError("Resume requires the same DETR training recipe; start a new run to change it")
        return saved_recipe
    if any(Path(save_dir).glob("epoch_*.pth")):
        raise FileExistsError(f"Checkpoints already exist in {save_dir}; use a new save_dir or start_epoch to resume")
    return recipe or "improved"


def _outputs_to_float(outputs):
    """fp32 copy of a DETR output dict, including optional per-layer ``aux_outputs``."""
    result = {k: v.float() for k, v in outputs.items() if k != "aux_outputs"}
    if "aux_outputs" in outputs:
        result["aux_outputs"] = [{k: v.float() for k, v in aux.items()} for aux in outputs["aux_outputs"]]
    return result


def infer_arch_options(state: dict, num_heads: int) -> dict:
    """``DetrArchConfig`` keyword arguments that reproduce the attention type stored in a ``DeTr`` state dict."""
    if "decoder.reference_points.weight" not in state:
        return {}
    levels = state["encoder.level_embed"].shape[0]
    offsets = state["decoder.layers.0.cross_attn.sampling_offsets.weight"].shape[0]
    return {
        "attention": "deformable",
        "deformable_levels": levels,
        "deformable_points": offsets // (num_heads * levels * 2),
        "box_refine": "head.bbox_heads.1.0.weight" in state,
    }


def optimizer_parameters(model, learning_rate: float):
    """Deformable attention trains its sampling offsets and reference points at 0.1x the learning rate.

    Returns the parameters, or two groups carrying ``lr_scale`` (1.0 / 0.1) so that schedulers which set
    ``group["lr"]`` themselves can keep the ratio: ``group["lr"] = base_lr * group.get("lr_scale", 1.0)``."""
    slow = [
        p
        for n, p in model.named_parameters()
        if "sampling_offsets" in n or n.endswith("reference_points.weight") or n.endswith("reference_points.bias")
    ]
    if not slow:
        return model.parameters()
    slow_ids = {id(p) for p in slow}
    fast = [p for p in model.parameters() if id(p) not in slow_ids]
    return [
        {"params": fast, "lr": learning_rate, "lr_scale": 1.0},
        {"params": slow, "lr": learning_rate * 0.1, "lr_scale": 0.1},
    ]


def _create_detr_optimization(model, num_classes: int, recipe: str, learning_rate: float | None = None):
    if recipe not in ("legacy", "improved"):
        raise ValueError("recipe must be 'legacy' or 'improved'")
    if learning_rate is None:
        learning_rate = 2e-4 if recipe == "improved" else 1e-3
    if not 0 < learning_rate < float("inf"):
        raise ValueError("learning_rate must be finite and positive")
    criterion = SetCriterion(
        num_classes,
        HungarianMatcher(),
        background_weight=0.1 if recipe == "improved" else 1.0,
        bbox_coordinate_sum=recipe == "improved",
    )
    parameters = optimizer_parameters(model, learning_rate)
    optimizer = (
        torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)
        if recipe == "improved"
        else torch.optim.SGD(parameters, lr=learning_rate, momentum=0.937, weight_decay=1e-4)
    )
    return criterion, optimizer


class DetrVariant(Enum):
    """DETR scale variants with encoder/decoder dimensions."""

    S = (192, 3, 50, 6)
    M = (384, 6, 100, 6)
    L = (512, 9, 150, 8)
    XL = (768, 12, 300, 12)

    def __init__(self, embed_dim, num_layers, num_queries, num_heads):
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_queries = num_queries
        self.num_heads = num_heads


@dataclass(frozen=True)
class DetrArchConfig:
    """Architecture configuration for flexible DETR models."""

    variant: DetrVariant = DetrVariant.S
    vit_patch_size: int = 16
    vit_base_res: int = 224
    # "standard": dense DETR attention. "deformable": Deformable DETR (multi-scale deformable attention,
    # converges in far fewer epochs). The options below only apply to "deformable".
    attention: str = "standard"
    deformable_levels: int = (
        2  # pyramid levels from the stride-16 ViT map (1-4): 2 = strides 16/32; 3 adds stride 8 (4x tokens)
    )
    deformable_points: int = 4  # sampled points per head and level
    box_refine: bool = True  # iterative box refinement across decoder layers
    aux_loss: bool = True  # train with a loss on every decoder layer
    low_memory: bool = (
        False  # recompute the encoder's deformable sampling in backward (less memory, slower; torch impl)
    )
    # "kernels": prebuilt CUDA kernel from the Hugging Face hub (default, needs the `kernels` package + CUDA, never
    # falls back silently). "torch": pure PyTorch, explicit choice for CPU / ONNX export / no hub access.
    deformable_impl: str = "kernels"

    def __post_init__(self):
        if self.attention not in ("standard", "deformable"):
            raise ValueError("attention must be 'standard' or 'deformable'")
        if self.deformable_levels not in (1, 2, 3, 4) or self.deformable_points < 1:
            raise ValueError("deformable_levels must be 1-4 and deformable_points positive")
        check_impl(self.deformable_impl)

    @property
    def deformable(self):
        return self.attention == "deformable"

    def to_dict(self):
        return {
            "attention": self.attention,
            "deformable_levels": self.deformable_levels,
            "deformable_points": self.deformable_points,
            "box_refine": self.box_refine,
            "aux_loss": self.aux_loss,
            "low_memory": self.low_memory,
            "deformable_impl": self.deformable_impl,
        }

    @property
    def embed_dim(self):
        return self.variant.embed_dim

    @property
    def num_layers(self):
        return self.variant.num_layers

    @property
    def num_queries(self):
        return self.variant.num_queries

    @property
    def num_heads(self):
        return self.variant.num_heads


@dataclass(frozen=True)
class DetrTrainConfig:
    """Configuration for DETR training."""

    arch: DetrArchConfig = DetrArchConfig(variant=DetrVariant.S)
    image_size: int = 640
    batch_size: int = 32
    num_classes: int = 80
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    warmup_epochs: int = 5


class DetrEncoder(nn.Module):
    def __init__(self, embed_dim=384, num_layers=6, num_heads=6):
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.1,
                    activation="relu",
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            x = (
                checkpoint(layer, x, use_reentrant=False)
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
                else layer(x)
            )
        return x


class DetrDecoder(nn.Module):
    def __init__(self, embed_dim=384, num_queries=100, num_layers=6, num_heads=6):
        super().__init__()
        self.gradient_checkpointing = False
        self.query_embed = nn.Embedding(num_queries, embed_dim)

        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.1,
                    activation="relu",
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, memory):
        batch_size = memory.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)

        x = queries
        for layer in self.layers:
            x = (
                checkpoint(layer, x, memory, use_reentrant=False)
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
                else layer(x, memory)
            )
        return x


class DetrHead(nn.Module):
    def __init__(self, num_classes, embed_dim=384):
        super().__init__()
        self.class_head = nn.Linear(embed_dim, num_classes + 1)
        self.bbox_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 4),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return {
            "pred_logits": self.class_head(x),
            "pred_boxes": self.bbox_head(x),
        }


def box_cxcywh_to_xyxy(boxes):
    """
    Convert normalized center-based boxes (cx, cy, w, h)
    into corner format (x_min, y_min, x_max, y_max), for IoU/GIoU.
    """
    cx, cy, w, h = boxes.unbind(-1)
    x_min = cx - 0.5 * w
    y_min = cy - 0.5 * h
    x_max = cx + 0.5 * w
    y_max = cy + 0.5 * h
    return torch.stack([x_min, y_min, x_max, y_max], dim=-1)


def box_area(boxes):
    return (boxes[..., 2] - boxes[..., 0]).clamp(min=0) * (boxes[..., 3] - boxes[..., 1]).clamp(min=0)


def generalized_box_iou(boxes1, boxes2):
    """
    Compute Generalized IoU between two sets of boxes.
    boxes1: (..., N, 4)
    boxes2: (..., M, 4)
    returns: (..., N, M)
    """
    a = boxes1.unsqueeze(-2)
    b = boxes2.unsqueeze(-3)

    # Intersection
    inter = (torch.min(a[..., 2:], b[..., 2:]) - torch.max(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)

    # Union
    union = box_area(boxes1).unsqueeze(-1) + box_area(boxes2).unsqueeze(-2) - inter

    iou = inter / union.clamp(min=1e-6)

    # Smallest enclosing box
    area_c = (torch.max(a[..., 2:], b[..., 2:]) - torch.min(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)

    giou = iou - (area_c - union) / area_c.clamp(min=1e-6)
    return giou


def _paired_giou_loss(pred_boxes, tgt_boxes):
    """1 - GIoU for each pair of (N, 4) cxcywh boxes."""
    pred, target = box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(tgt_boxes)
    intersection = (
        (torch.minimum(pred[:, 2:], target[:, 2:]) - torch.maximum(pred[:, :2], target[:, :2])).clamp(min=0).prod(-1)
    )
    union = box_area(pred) + box_area(target) - intersection
    enclosing = (
        (torch.maximum(pred[:, 2:], target[:, 2:]) - torch.minimum(pred[:, :2], target[:, :2])).clamp(min=0).prod(-1)
    )
    giou = intersection / union.clamp(min=1e-6) - (enclosing - union) / enclosing.clamp(min=1e-6)
    return 1.0 - giou


def generalized_box_iou_loss(pred_boxes, tgt_boxes):
    """
    GIoU loss = 1 - GIoU
    """
    return _paired_giou_loss(pred_boxes, tgt_boxes).mean()


class HungarianMatcher(nn.Module):
    def __init__(self, class_cost=1, bbox_cost=5, giou_cost=2):
        super().__init__()
        self.class_cost = class_cost
        self.bbox_cost = bbox_cost
        self.giou_cost = giou_cost

    @torch.no_grad()
    def matching_cost(self, pred_logits, pred_boxes, targets):
        counts = [target["labels"].numel() for target in targets]
        if not counts:
            return []
        boxes = pred_boxes.float()
        if max(counts) == 0:
            return [boxes.new_zeros(boxes.shape[1], 0) for _ in targets]
        probs = pred_logits.float().softmax(-1)
        labels = pad_sequence([target["labels"] for target in targets], batch_first=True)
        target_boxes = pad_sequence([target["boxes"].float() for target in targets], batch_first=True)
        cost = (
            -self.class_cost * probs.gather(2, labels[:, None, :].expand(-1, probs.shape[1], -1))
            + self.bbox_cost * torch.cdist(boxes, target_boxes, p=1)
            - self.giou_cost * generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target_boxes))
        )
        return [cost[b, :, :count] for b, count in enumerate(counts)]

    @staticmethod
    @torch.no_grad()
    def solve(costs, device):
        if not costs:
            return []
        queries = costs[0].shape[0]
        flat = torch.cat([cost.reshape(-1) for cost in costs]).float().cpu()
        rows, cols, sizes, offset = [], [], [], 0
        for cost in costs:
            count = cost.shape[1]
            if count:
                i, j = linear_sum_assignment(flat[offset : offset + queries * count].view(queries, count).numpy())
                offset += queries * count
                rows.append(torch.from_numpy(i))
                cols.append(torch.from_numpy(j))
            sizes.append(min(queries, count))
        if not rows:
            rows = cols = [torch.empty(0, dtype=torch.long)]
        query_idx = torch.cat(rows).long().to(device, non_blocking=True)
        target_idx = torch.cat(cols).long().to(device, non_blocking=True)
        return list(zip(query_idx.split(sizes), target_idx.split(sizes)))

    @torch.no_grad()
    def forward(self, pred_logits, pred_boxes, targets):
        return self.solve(self.matching_cost(pred_logits, pred_boxes, targets), torch.device("cpu"))


class SetCriterion(nn.Module):
    """Set loss, averaged per image and then over the batch; computed for all matches at once."""

    def __init__(
        self,
        num_classes,
        matcher,
        ce_weight=1.0,
        bbox_weight=5.0,
        giou_weight=2.0,
        background_weight=1.0,
        bbox_coordinate_sum=False,
    ):
        super().__init__()
        if not math.isfinite(background_weight) or background_weight <= 0:
            raise ValueError("background_weight must be finite and positive")
        self.num_classes = num_classes
        self.matcher = matcher
        self.ce_weight = ce_weight
        self.bbox_weight = bbox_weight
        self.giou_weight = giou_weight
        self.background_weight = background_weight
        self.bbox_coordinate_sum = bbox_coordinate_sum

    def forward(self, outputs, targets, return_diagnostics=False):
        aux_outputs = outputs.get("aux_outputs") or []
        layer_indices = self._match_all_layers([outputs, *aux_outputs], targets)
        result = self._layer_loss(outputs, targets, return_diagnostics, layer_indices[0])
        if aux_outputs:
            # deep supervision: every intermediate decoder layer is matched and penalized separately
            loss_aux = sum(
                self._layer_loss(aux, targets, indices=indices)["loss"]
                for aux, indices in zip(aux_outputs, layer_indices[1:])
            )
            result["loss_aux"] = loss_aux
            result["loss"] = result["loss"] + loss_aux
        return result

    def _match_all_layers(self, layers, targets):
        """Hungarian indices for every layer. Costs are built on the device and moved to the host in one
        transfer, instead of one blocking GPU->CPU sync per decoder layer."""
        if len(layers) == 1 or not (hasattr(self.matcher, "matching_cost") and hasattr(self.matcher, "solve")):
            return [
                None if len(layers) == 1 else self.matcher(layer["pred_logits"], layer["pred_boxes"], targets)
                for layer in layers
            ]
        costs = [
            cost
            for layer in layers
            for cost in self.matcher.matching_cost(layer["pred_logits"], layer["pred_boxes"], targets)
        ]
        solved = self.matcher.solve(costs, torch.device("cpu"))
        return [solved[i * len(targets) : (i + 1) * len(targets)] for i in range(len(layers))]

    def _layer_loss(self, outputs, targets, return_diagnostics=False, indices=None):
        pred_logits = outputs["pred_logits"]
        pred_boxes = outputs["pred_boxes"]

        if indices is None:
            indices = self.matcher(pred_logits, pred_boxes, targets)

        bs, num_queries = pred_logits.shape[:2]
        device = pred_logits.device
        # all sizes come from shapes, so none of this waits for the GPU
        matches = torch.tensor([idx_pred.numel() for idx_pred, _ in indices])
        num_targets = torch.tensor([t["labels"].numel() for t in targets])
        batch_idx = torch.arange(bs).repeat_interleave(matches).to(device, non_blocking=True)
        offsets = (num_targets.cumsum(0) - num_targets).repeat_interleave(matches).to(device, non_blocking=True)
        weights = (1.0 / matches.clamp_min(1)).repeat_interleave(matches).to(device, non_blocking=True)

        target_classes = torch.full((bs, num_queries), self.num_classes, dtype=torch.long, device=device)
        loss_bbox = pred_logits.new_zeros(())
        loss_giou = pred_logits.new_zeros(())
        if batch_idx.numel():
            idx_pred = torch.cat([i for i, _ in indices]).to(device)
            idx_tgt = torch.cat([j for _, j in indices]).to(device) + offsets
            labels = torch.cat([t["labels"] for t in targets]).to(device)
            boxes = torch.cat([t["boxes"] for t in targets]).to(device)[idx_tgt]
            target_classes[batch_idx, idx_pred] = labels[idx_tgt]
            matched = pred_boxes[batch_idx, idx_pred]
            box_error = (matched - boxes).abs()
            box_error = box_error.sum(-1) if self.bbox_coordinate_sum else box_error.mean(-1)
            loss_bbox = (box_error * weights).sum() / bs
            loss_giou = (_paired_giou_loss(matched, boxes) * weights).sum() / bs
        class_weights = None
        if self.background_weight != 1.0:
            class_weights = pred_logits.new_ones(self.num_classes + 1)
            class_weights[-1] = self.background_weight
        loss_ce = F.cross_entropy(pred_logits.flatten(0, 1), target_classes.flatten(), weight=class_weights)
        loss = self.ce_weight * loss_ce + self.bbox_weight * loss_bbox + self.giou_weight * loss_giou

        result = {
            "loss_ce": loss_ce,
            "loss_bbox": loss_bbox,
            "loss_giou": loss_giou,
            "loss": loss,
        }
        if return_diagnostics:
            with torch.no_grad():
                errors = F.cross_entropy(pred_logits.flatten(0, 1), target_classes.flatten(), reduction="none")
                foreground = target_classes.flatten() != self.num_classes
                result.update(
                    {
                        "foreground_ce_sum": errors[foreground].sum(),
                        "background_ce_sum": errors[~foreground].sum(),
                        "foreground_correct": (
                            (pred_logits.flatten(0, 1).argmax(-1) == target_classes.flatten()) & foreground
                        ).sum(),
                        "foreground_count": foreground.sum(),
                        "background_count": (~foreground).sum(),
                    }
                )
        return result


class DeTr(nn.Module):
    """Flexible DETR model that scales to different variants (s/m/l/xl).

    DETR (Detection Transformer) combines:
    - Vision Transformer backbone for image encoding
    - Transformer encoder for processing image features
    - Transformer decoder with learnable object queries
    - Prediction head for classification and bounding box regression

    Variants scale the transformer dimensions and number of queries.
    """

    def __init__(
        self,
        num_classes: int = 80,
        arch: DetrArchConfig = None,
        teacher_model: TeacherModel | None = None,
        gradient_checkpointing: bool = False,
    ):
        """Initialize flexible DETR model.

        Args:
            num_classes: Number of object classes
            arch: Architecture config for scaling (default: Small variant)
            teacher_model: Optional teacher model for knowledge distillation
        """
        super().__init__()
        if arch is None:
            arch = DetrArchConfig(variant=DetrVariant.S)
        self.arch = arch
        self.num_classes = num_classes
        self.gradient_checkpointing = gradient_checkpointing

        # Vision Transformer backbone (without CLS token for DETR)
        self.backbone = VitEncoder(
            base_res=arch.vit_base_res,
            patch_size=arch.vit_patch_size,
            embed_dim=arch.embed_dim,
            depth=arch.num_layers,
            num_heads=arch.num_heads,
            add_cls_token=False,
        )

        # arch may be any object with the DetrArchConfig fields (tests pass SimpleNamespace); default: standard
        self.deformable = getattr(arch, "attention", "standard") == "deformable"
        self.aux_loss = self.deformable and getattr(arch, "aux_loss", True)
        if self.deformable:
            # Pyramid + multi-scale deformable encoder, deformable decoder with reference points
            self.encoder = DeformableEncoder(
                embed_dim=arch.embed_dim,
                num_layers=arch.num_layers,
                num_heads=arch.num_heads,
                num_levels=arch.deformable_levels,
                num_points=arch.deformable_points,
            )
            self.decoder = DeformableDecoder(
                embed_dim=arch.embed_dim,
                num_queries=arch.num_queries,
                num_layers=arch.num_layers,
                num_heads=arch.num_heads,
                num_levels=arch.deformable_levels,
                num_points=arch.deformable_points,
                box_refine=arch.box_refine,
            )
            self.head = DeformableDetrHead(
                num_classes=num_classes,
                embed_dim=arch.embed_dim,
                num_layers=arch.num_layers,
                box_refine=arch.box_refine,
            )
        else:
            # Transformer encoder: processes image feature sequence
            self.encoder = DetrEncoder(
                embed_dim=arch.embed_dim,
                num_layers=arch.num_layers,
                num_heads=arch.num_heads,
            )

            # Transformer decoder: generates object predictions
            self.decoder = DetrDecoder(
                embed_dim=arch.embed_dim,
                num_queries=arch.num_queries,
                num_layers=arch.num_layers,
                num_heads=arch.num_heads,
            )

            # Prediction head: classifies and regresses bounding boxes
            self.head = DetrHead(
                num_classes=num_classes,
                embed_dim=arch.embed_dim,
            )
        self.encoder.gradient_checkpointing = gradient_checkpointing
        self.decoder.gradient_checkpointing = gradient_checkpointing
        for module in self.modules():
            if isinstance(module, MSDeformAttn):
                module.low_memory = getattr(arch, "low_memory", False)
                module.impl = check_impl(getattr(arch, "deformable_impl", "kernels"))

        # Keep the frozen teacher out of detector checkpoints and optimizer parameters.
        object.__setattr__(self, "teacher_model", teacher_model)
        if teacher_model is not None:
            teacher_model.eval()
            for p in teacher_model.parameters():
                p.requires_grad = False
            self.teacher_adapter = nn.Conv2d(arch.embed_dim, teacher_model.feature_dim, kernel_size=1)

    @classmethod
    def from_variant(cls, variant: DetrVariant, num_classes: int = 80, teacher_model: TeacherModel | None = None):
        """Create DETR model from a predefined variant.

        Args:
            variant: DetrVariant enum (S, M, L, XL)
            num_classes: Number of classes
            teacher_model: Optional teacher for distillation

        Returns:
            DeTr instance
        """
        arch = DetrArchConfig(variant=variant)
        return cls(num_classes=num_classes, arch=arch, teacher_model=teacher_model)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.teacher_model is not None:
            self.teacher_model.eval()
        return self

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self.teacher_model is not None:
            self.teacher_model.to(next(self.backbone.parameters()).device)
        return self

    def decode(self, feats, with_aux: bool = False):
        """Run encoder, decoder and head on a backbone feature map ``(B, C, H, W)``.

        Returns ``(outputs, query_embeds)``; ``outputs`` holds ``pred_logits`` / ``pred_boxes`` of the last
        layer and, for deformable attention with ``with_aux``, ``aux_outputs`` for the earlier layers.
        """
        if not self.deformable:
            hs = self.decoder(self.encoder(feats.flatten(2).transpose(1, 2)))
            return self.head(hs), hs
        memory, spatial_shapes = self.encoder(feats)
        hidden, boxes = self.decoder(memory, spatial_shapes, self.head.bbox_heads)
        logits = self.head.classify(hidden)
        out = {"pred_logits": logits[-1], "pred_boxes": boxes[-1]}
        if with_aux and len(hidden) > 1:
            out["aux_outputs"] = [
                {"pred_logits": layer_logits, "pred_boxes": layer_boxes}
                for layer_logits, layer_boxes in zip(logits[:-1], boxes[:-1])
            ]
        return out, hidden[-1]

    def forward(self, imgs, with_teacher: bool = True):
        """Forward pass with optional teacher distillation.

        Args:
            imgs: Input images (B, 3, H, W)
            with_teacher: False skips distillation, e.g. for teacher-free inference.

        Returns:
            outputs: Detection predictions (class logits and bounding boxes)
            distill_loss: Distillation loss (0 if teacher not available)
        """
        feats = (
            checkpoint(self.backbone.forward_detr, imgs, use_reentrant=False)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else self.backbone.forward_detr(imgs)
        )  # (B, C, H, W)
        B, C, H, W = feats.shape

        out, _ = self.decode(feats, with_aux=self.training and self.aux_loss)

        distill_loss = feats.new_zeros(())
        if self.teacher_model is not None and with_teacher:
            with torch.no_grad():
                teacher_feats, _, _ = self.teacher_model.extract_features(imgs)
                if teacher_feats.ndim != 4 or teacher_feats.shape[:2] != (B, self.teacher_model.feature_dim):
                    raise ValueError("Teacher must return spatial features shaped (batch, feature_dim, height, width)")
                teacher_feats = teacher_feats.float()
                if teacher_feats.shape[-2:] != (H, W):
                    teacher_feats = F.interpolate(teacher_feats, size=(H, W), mode="bilinear", align_corners=False)
                teacher_target = F.layer_norm(teacher_feats.permute(0, 2, 3, 1), (teacher_feats.shape[1],)).permute(
                    0, 3, 1, 2
                )
            student_features = self.teacher_adapter(feats).float()
            distill_loss = F.mse_loss(student_features, teacher_target)

        return out, distill_loss
