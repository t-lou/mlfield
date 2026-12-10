import argparse
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import configure_logger, logger
from components.vit.teacher_models import TeacherModel, create_teacher_model
from components.vit.vit_encoder import VitEncoder
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader


class DetrVariant(Enum):
    """DETR scale variants with encoder/decoder dimensions.

    Controls:
    - embed_dim: Embedding dimension for transformer layers
    - num_layers: Number of encoder/decoder layers
    - num_queries: Number of object queries in decoder
    - num_heads: Number of attention heads
    """

    S = (192, 3, 50, 6)  # Small: 192-dim, 3 layers, 50 queries
    M = (384, 6, 100, 6)  # Medium: 384-dim, 6 layers, 100 queries
    L = (512, 9, 150, 8)  # Large: 512-dim, 9 layers, 150 queries
    XL = (768, 12, 300, 12)  # Extra Large: 768-dim, 12 layers, 300 queries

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
        B = memory.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)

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
        self.class_head = nn.Linear(embed_dim, num_classes + 1)  # +1 for "no object"
        self.bbox_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 4),
            nn.Sigmoid(),  # DeTr outputs normalized boxes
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
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)


def generalized_box_iou(boxes1, boxes2):
    """
    Compute Generalized IoU between two sets of boxes.
    boxes1: (N, 4)
    boxes2: (M, 4)
    """
    # Intersection
    x1 = torch.max(boxes1[:, None, 0], boxes2[:, 0])
    y1 = torch.max(boxes1[:, None, 1], boxes2[:, 1])
    x2 = torch.min(boxes1[:, None, 2], boxes2[:, 2])
    y2 = torch.min(boxes1[:, None, 3], boxes2[:, 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    # Union
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    union = area1[:, None] + area2 - inter

    iou = inter / union.clamp(min=1e-6)

    # Smallest enclosing box
    x1_c = torch.min(boxes1[:, None, 0], boxes2[:, 0])
    y1_c = torch.min(boxes1[:, None, 1], boxes2[:, 1])
    x2_c = torch.max(boxes1[:, None, 2], boxes2[:, 2])
    y2_c = torch.max(boxes1[:, None, 3], boxes2[:, 3])

    area_c = (x2_c - x1_c).clamp(min=0) * (y2_c - y1_c).clamp(min=0)

    giou = iou - (area_c - union) / area_c.clamp(min=1e-6)
    return giou


def generalized_box_iou_loss(pred_boxes, tgt_boxes):
    """
    GIoU loss = 1 - GIoU
    """
    pred, target = box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(tgt_boxes)
    intersection = (
        (torch.minimum(pred[:, 2:], target[:, 2:]) - torch.maximum(pred[:, :2], target[:, :2])).clamp(min=0).prod(-1)
    )
    union = box_area(pred) + box_area(target) - intersection
    enclosing = (
        (torch.maximum(pred[:, 2:], target[:, 2:]) - torch.minimum(pred[:, :2], target[:, :2])).clamp(min=0).prod(-1)
    )
    giou = intersection / union.clamp(min=1e-6) - (enclosing - union) / enclosing.clamp(min=1e-6)
    return 1.0 - giou.mean()


class HungarianMatcher(nn.Module):
    def __init__(self, class_cost=1, bbox_cost=5, giou_cost=2):
        super().__init__()
        self.class_cost = class_cost
        self.bbox_cost = bbox_cost
        self.giou_cost = giou_cost

    @torch.no_grad()
    def forward(self, pred_logits, pred_boxes, targets):
        # Convert to CPU numpy for scipy
        bs, num_queries = pred_logits.shape[:2]
        indices = []

        for b in range(bs):
            tgt_boxes = targets[b]["boxes"]
            tgt_labels = targets[b]["labels"]

            if tgt_boxes.numel() == 0:
                indices.append((torch.as_tensor([], dtype=torch.int64), torch.as_tensor([], dtype=torch.int64)))
                continue

            out_prob = pred_logits[b].softmax(-1)
            out_bbox = pred_boxes[b]

            # classification cost
            class_cost = -out_prob[:, tgt_labels]

            # bbox L1 cost
            bbox_cost = torch.cdist(out_bbox, tgt_boxes, p=1)

            # giou cost
            giou_cost = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_bbox),
                box_cxcywh_to_xyxy(tgt_boxes),
            )

            cost = self.class_cost * class_cost + self.bbox_cost * bbox_cost + self.giou_cost * giou_cost

            i, j = linear_sum_assignment(cost.detach().float().cpu())
            indices.append((torch.as_tensor(i), torch.as_tensor(j)))

        return indices


class SetCriterion(nn.Module):
    def __init__(self, num_classes, matcher, ce_weight=1.0, bbox_weight=5.0, giou_weight=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.ce_loss = nn.CrossEntropyLoss()
        self.l1_loss = nn.L1Loss()
        self.giou_loss = generalized_box_iou_loss
        self.ce_weight = ce_weight
        self.bbox_weight = bbox_weight
        self.giou_weight = giou_weight

    def forward(self, outputs, targets):
        pred_logits = outputs["pred_logits"]
        pred_boxes = outputs["pred_boxes"]

        indices = self.matcher(pred_logits, pred_boxes, targets)

        bs, num_queries = pred_logits.shape[:2]
        loss_ce = pred_logits.new_zeros(())
        loss_bbox = pred_logits.new_zeros(())
        loss_giou = pred_logits.new_zeros(())

        for b, (idx_pred, idx_tgt) in enumerate(indices):
            tgt = targets[b]

            target_classes = pred_logits.new_full((num_queries,), self.num_classes, dtype=torch.long)
            if idx_pred.numel() > 0:
                target_classes[idx_pred] = tgt["labels"][idx_tgt].to(pred_logits.device)
            loss_ce += self.ce_loss(pred_logits[b], target_classes)

            if idx_pred.numel() > 0:
                loss_bbox += self.l1_loss(pred_boxes[b][idx_pred], tgt["boxes"][idx_tgt])
                loss_giou += self.giou_loss(pred_boxes[b][idx_pred], tgt["boxes"][idx_tgt])

        loss_ce = loss_ce / bs
        loss_bbox = loss_bbox / bs
        loss_giou = loss_giou / bs
        loss = self.ce_weight * loss_ce + self.bbox_weight * loss_bbox + self.giou_weight * loss_giou

        return {
            "loss_ce": loss_ce,
            "loss_bbox": loss_bbox,
            "loss_giou": loss_giou,
            "loss": loss,
        }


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
        self.encoder.gradient_checkpointing = gradient_checkpointing
        self.decoder.gradient_checkpointing = gradient_checkpointing

        # Prediction head: classifies and regresses bounding boxes
        self.head = DetrHead(
            num_classes=num_classes,
            embed_dim=arch.embed_dim,
        )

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
        feats_seq = feats.flatten(2).transpose(1, 2)  # (B, HW, C)

        memory = self.encoder(feats_seq)
        hs = self.decoder(memory)
        out = self.head(hs)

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


def _collate_coco_detection(batch):
    images, targets, image_ids = zip(*batch)
    return torch.stack(images, dim=0), list(targets), list(image_ids)


def _abs_xywh_to_norm_cxcywh(boxes: torch.Tensor, image_size: int) -> torch.Tensor:
    """Convert absolute pixel (x, y, w, h) boxes (top-left) to normalized (cx, cy, w, h) in [0, 1].

    COCOLikeDetectionDataset's DETR mode returns absolute pixel-space boxes scaled to
    image_size (when image_size is set); DetrHead predicts normalized center-based boxes,
    so targets need this conversion before matching/loss. reshape(-1, 4) also normalizes
    the shape of an empty (0,) boxes tensor (no annotations) to (0, 4).
    """
    boxes = boxes.reshape(-1, 4)
    x, y, w, h = boxes.unbind(-1)
    cx = (x + w / 2) / image_size
    cy = (y + h / 2) / image_size
    w_n = w / image_size
    h_n = h / image_size
    return torch.stack([cx, cy, w_n, h_n], dim=-1)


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
):
    model.eval()
    totals = torch.zeros(4, device=device)
    running_total_preds = 0

    for images, targets, _ in val_loader:
        images = images.to(device, non_blocking=True)
        targets = [
            {
                "boxes": _abs_xywh_to_norm_cxcywh(t["boxes"].to(device), image_size),
                "labels": t["labels"].to(device),
            }
            for t in targets
        ]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            predictions, distill_loss = model(images, with_teacher=eval_with_teacher)
        predictions = {k: v.float() for k, v in predictions.items()}
        distill_loss = distill_loss.float()
        detection_loss = criterion(predictions, targets)["loss"]
        loss = detection_loss + distill_weight * distill_loss

        totals[:3] += torch.stack((loss.detach(), detection_loss.detach(), distill_loss.detach()))

        pred_labels = predictions["pred_logits"].argmax(-1)
        num_classes = predictions["pred_logits"].shape[-1] - 1
        totals[3] += (pred_labels != num_classes).sum()
        running_total_preds += pred_labels.numel()

    if len(val_loader) == 0:
        raise RuntimeError("Validation loader produced no batches")
    running_loss, running_detection_loss, running_distill_loss, running_matched = totals.tolist()
    n_batches = len(val_loader)
    val_loss = running_loss / n_batches
    val_detection_loss = running_detection_loss / n_batches
    val_distill_loss = running_distill_loss / n_batches
    val_match_rate = running_matched / max(running_total_preds, 1)

    model.train()
    return val_loss, val_match_rate, val_detection_loss, val_distill_loss


def _load_teacher_model(teacher_model_name, teacher_checkpoint_path, teacher_variant, device, **teacher_kwargs):
    if teacher_model_name.lower() == "none":
        return None

    logger.info(f"Creating {teacher_model_name} teacher model...")
    if teacher_kwargs.get("input_norm") is None:
        teacher_kwargs["input_norm"] = "denormalize" if teacher_model_name.lower() == "dino" else "none"
    teacher_model = create_teacher_model(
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


def _create_detection_loaders(data_root, batch_size, num_workers, seed, image_size):
    resolved_num_workers = resolve_num_workers(num_workers)
    train_dataset = COCOLikeDetectionDataset(data_root, split="train", image_size=image_size, mode=Mode.DETR)
    val_dataset = COCOLikeDetectionDataset(data_root, split="val", image_size=image_size, mode=Mode.DETR)
    train_loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": _collate_coco_detection,
        "generator": torch.Generator().manual_seed(seed),
    }
    val_loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": _collate_coco_detection,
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


def train(  # noqa: C901
    data_root: str = "./data/kaggle/coco/coco2017/",
    variant: str = "s",
    teacher_model_name: str = "none",
    teacher_checkpoint_path: str | None = None,
    teacher_variant: str = "auto",
    epochs: int = 100,
    start_epoch: int = 0,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    save_dir: str = "detr_checkpoints",
    distill_weight: float = 0.1,
    num_workers: int | None = None,
    seed: int = 42,
    use_amp: bool = True,
    image_size: int = 640,
    gradient_checkpointing: bool = False,
    teacher_input_size: int | None = None,
    teacher_input_norm: str | None = None,
    teacher_random_init: bool = False,
    eval_with_teacher: bool = True,
):
    """Train flexible DETR with optional knowledge distillation.

    This implements a functional training loop that:
    - loads COCO train/val splits
    - optimizes detection loss plus optional distillation loss
    - runs validation and saves checkpoints

    Args:
        data_root: Root directory for COCO dataset
        variant: DETR variant to train ('s', 'm', 'l', 'xl')
        teacher_model_name: 'none', 'mae', 'dino' (in-house), 'dino-v1'/'dino-v2' (official), or 'ijepa'
        teacher_checkpoint_path: Path to teacher checkpoint (if None, uses default)
        teacher_variant: In-house 'auto' infers architecture; official 'auto' selects small.
        epochs: Number of training epochs
        start_epoch: Starting epoch for training (useful for resuming)
        batch_size: Batch size (32-64 for 30GB GPU, 4-8 for 4GB testing)
        learning_rate: Initial learning rate for SGD optimizer
        save_dir: Directory to save model checkpoints
        distill_weight: Weight for the distillation loss term
        num_workers: Number of DataLoader workers
        seed: Random seed for model init and data shuffling
        use_amp: Enable automatic mixed precision. Only takes effect on CUDA; on
            CPU/MPS training runs in full precision regardless.
        image_size: Square input resolution, divisible by the backbone patch size (16).
        gradient_checkpointing: Recompute transformer activations in backward to reduce memory.
        teacher_input_size: Override teacher resolution (default: its training resolution).
        teacher_input_norm: 'none' passes dataset-normalized inputs unchanged, 'denormalize'
            restores [0, 1], 'imagenet' normalizes [0, 1]. Default restores [0, 1] for in-house DINO,
            and passes ImageNet-normalized inputs unchanged for other teachers.
        teacher_random_init: Explicit random-teacher control experiment.
        eval_with_teacher: Compute distillation loss during validation (False skips the teacher).
    """

    torch.manual_seed(seed)
    if epochs < 1 or start_epoch < 0 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive; start_epoch must be non-negative")
    if not 0 <= distill_weight < float("inf"):
        raise ValueError("distill_weight must be finite and non-negative")
    if teacher_input_size is not None and teacher_input_size < 1:
        raise ValueError("teacher_input_size must be positive")

    # Map variant string to DetrVariant enum
    variant_map = {
        "s": DetrVariant.S,
        "m": DetrVariant.M,
        "l": DetrVariant.L,
        "xl": DetrVariant.XL,
    }
    if variant.lower() not in variant_map:
        raise ValueError(f"Invalid variant '{variant}'. Choices: {list(variant_map.keys())}")
    detr_variant = variant_map[variant.lower()]

    if image_size < 16 or image_size % 16:
        raise ValueError("image_size must be a positive multiple of 16")
    num_classes = 80
    weight_decay = 1e-4
    device = get_device()

    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    # bf16 has fp32's exponent range so it doesn't need loss scaling; fp16 does.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    if use_amp and not amp_enabled:
        logger.info(f"AMP requested but device is {device.type}; training in full precision")
    elif amp_enabled:
        logger.info(f"AMP enabled ({amp_dtype})")

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    teacher_model = _load_teacher_model(
        teacher_model_name,
        teacher_checkpoint_path,
        teacher_variant,
        device,
        input_size=teacher_input_size,
        input_norm=teacher_input_norm,
        random_init=teacher_random_init,
        use_amp=use_amp,
    )
    train_loader, val_loader = _create_detection_loaders(data_root, batch_size, num_workers, seed, image_size)

    # Create model with flexible architecture
    arch = DetrArchConfig(variant=detr_variant)
    model = DeTr(
        num_classes=num_classes,
        arch=arch,
        teacher_model=teacher_model,
        gradient_checkpointing=gradient_checkpointing,
    ).to(device)

    matcher = HungarianMatcher()
    criterion = SetCriterion(num_classes=num_classes, matcher=matcher).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.937, weight_decay=weight_decay)

    if teacher_model is None:
        logger.info(f"Training DETR-{variant} (no teacher) - baseline")
    else:
        logger.info(f"Training DETR-{variant} with {teacher_model.model_name} teacher")
        logger.info("  Distillation enabled; compare against the no-teacher baseline to measure its benefit")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=start_epoch + epochs)
    _restore_training_state(model, optimizer, scaler, save_dir, start_epoch, device, scheduler)
    if start_epoch + epochs > scheduler.T_max:
        raise ValueError(
            f"Requested end epoch {start_epoch + epochs} exceeds the saved cosine horizon {scheduler.T_max}; "
            "use the remaining epoch count rather than restarting the schedule"
        )

    for epoch_rel in range(epochs):
        epoch = start_epoch + epoch_rel

        model.train()
        totals = torch.zeros(3, device=device)

        for images, targets, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = [
                {
                    "boxes": _abs_xywh_to_norm_cxcywh(t["boxes"].to(device), image_size),
                    "labels": t["labels"].to(device),
                }
                for t in targets
            ]

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                predictions, distill_loss = model(images)

            # Matching (Hungarian assignment) and GIoU are precision-sensitive, so run
            # the loss computation in fp32 even though the model forward ran under AMP.
            predictions_fp32 = {k: v.float() for k, v in predictions.items()}
            detection_loss = criterion(predictions_fp32, targets)["loss"]
            loss = detection_loss + distill_weight * distill_loss.float()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals += torch.stack((loss.detach(), detection_loss.detach(), distill_loss.detach()))

        if len(train_loader) == 0:
            raise RuntimeError("Training loader produced no batches")
        scheduler.step()
        train_loss, train_detection_loss, train_distill_loss = (totals / len(train_loader)).tolist()
        val_loss, val_match_rate, val_detection_loss, val_distill_loss = _evaluate_validation_proxy(
            model,
            val_loader,
            criterion,
            device,
            distill_weight,
            image_size,
            amp_enabled,
            amp_dtype,
            eval_with_teacher=eval_with_teacher,
        )

        logger.info(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_loss={train_loss:.4f} (det={train_detection_loss:.4f}, dist={train_distill_loss:.4f}) | "
            f"val_loss={val_loss:.4f} (det={val_detection_loss:.4f}, dist={val_distill_loss:.4f}) | "
            f"val_match_rate_proxy={val_match_rate:.4f}"
        )

        checkpoint_path = Path(save_dir) / f"epoch_{epoch + 1:03d}.pth"
        temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "teacher_name": teacher_model_name,
                "teacher_variant": teacher_variant,
                "teacher_checkpoint": teacher_checkpoint_path,
                "teacher_input_size": teacher_model.input_size if teacher_model is not None else None,
                "teacher_input_norm": teacher_input_norm
                or ("denormalize" if teacher_model_name.lower() == "dino" else "none"),
                "teacher_random_init": teacher_random_init,
                "distill_weight": distill_weight,
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint_path)


def main():
    parser = argparse.ArgumentParser(description="Flexible DETR with Optional Knowledge Distillation")
    parser.add_argument(
        "--data-root", type=str, default="./data/kaggle/coco/coco2017", help="Root directory for COCO dataset"
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="s",
        choices=["s", "m", "l", "xl"],
        help="DETR variant to train: s (small), m (medium), l (large), xl (extra large)",
    )
    parser.add_argument(
        "--teacher",
        type=str,
        default="none",
        choices=["none", "mae", "dino", "dino-v1", "dino-v2", "ijepa"],
        help="Teacher: dino = in-house checkpoint; dino-v1/dino-v2 = official pretrained backbone",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=str,
        default=None,
        help="In-house checkpoint (auto-detected if omitted), or official raw weights (download if omitted)",
    )
    parser.add_argument(
        "--teacher-variant",
        type=str,
        default="auto",
        help="In-house: auto infers architecture. Official: small (default), base; v2 also large, giant",
    )
    parser.add_argument("--teacher-input-size", type=int, help="Override teacher training resolution")
    parser.add_argument(
        "--teacher-input-norm",
        choices=("none", "imagenet", "denormalize"),
        help="Default: undo dataset normalization for in-house DINO; leave it unchanged for other teachers",
    )
    parser.add_argument("--teacher-random-init", action="store_true", help="Use random teacher weights as a control")
    parser.add_argument("--no-eval-teacher", action="store_true", help="Skip teacher computation during validation")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--start-epoch", type=int, default=0, help="Starting epoch for training (useful for resuming)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (adjust for GPU memory)")
    parser.add_argument("--image-size", type=int, default=640, help="Square input resolution, divisible by 16")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Reduce activation memory by recomputing backbone/transformer layers during backward",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument(
        "--save-dir", type=str, default="detr_checkpoints", help="Directory to save checkpoints and logs"
    )
    parser.add_argument("--distill-weight", type=float, default=0.1, help="Weight for knowledge distillation loss")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of DataLoader workers. Defaults to automatic CPU-count based selection.",
    )

    args = parser.parse_args()

    train(
        data_root=args.data_root,
        variant=args.variant,
        teacher_model_name=args.teacher,
        teacher_checkpoint_path=args.teacher_checkpoint,
        teacher_variant=args.teacher_variant,
        epochs=args.epochs,
        start_epoch=args.start_epoch,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        save_dir=args.save_dir,
        distill_weight=args.distill_weight,
        num_workers=args.num_workers,
        image_size=args.image_size,
        gradient_checkpointing=args.gradient_checkpointing,
        teacher_input_size=args.teacher_input_size,
        teacher_input_norm=args.teacher_input_norm,
        teacher_random_init=args.teacher_random_init,
        eval_with_teacher=not args.no_eval_teacher,
    )


if __name__ == "__main__":
    configure_logger("detr")
    main()
