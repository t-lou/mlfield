"""Reusable transformer architecture components for DETR experiments."""

from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint

from components.vit.teacher_models import TeacherModel
from components.vit.vit_encoder import VitEncoder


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
