"""
YOLOv8-s Object Detection with Optional Knowledge Distillation

This module implements YOLOv8-s (small variant) for COCO object detection.
It includes an optional knowledge distillation feature using pretrained models
(MAE, DINO, I-JEPA, or others) as teacher models to accelerate training.

Knowledge Distillation Overview:
- Teacher model (frozen) provides rich self-supervised visual features learned from ImageNet
- These features guide YOLO's backbone to learn better representations
- Benefit: Faster convergence, fewer epochs needed, better generalization
- The distillation is OPTIONAL - switch between different teachers by changing teacher_model parameter

Supported Teacher Models:
1. MAE (Masked Autoencoder): Learns by reconstructing masked patches
2. DINO: Vision Transformer with knowledge distillation
3. I-JEPA: Predicts features of masked regions from visible regions
4. None: Train without distillation for comparison

Why Teacher Models Help:
1. Learned from massive unlabeled data (ImageNet) → generic visual knowledge
2. Features act as regularization signal, smoothing YOLO's loss landscape
3. Student (YOLO) doesn't need to learn everything from scratch on COCO
"""

import argparse
import json
import math
import os
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD, COCOLikeDetectionDataset
from components.utils.device import get_device
from components.utils.logger import configure_logger, logger
from components.vit.teacher_models import TeacherModel, create_teacher_model
from torch.utils.data import DataLoader, default_collate
from torchvision import tv_tensors
from torchvision.ops import batched_nms, complete_box_iou_loss
from torchvision.transforms import InterpolationMode, v2


class YOLOVariant(Enum):
    """YOLO scale variants with depth and width multipliers.

    Standard YOLOv8 scaling approach:
    - Depth multiplier: scales number of blocks in each C2f stage
    - Width multiplier: scales number of channels in each stage
    """

    S = (0.33, 0.5)  # Small: 1/3 depth, 1/2 width
    M = (0.67, 0.75)  # Medium: 2/3 depth, 3/4 width
    L = (1.0, 1.0)  # Large: full depth and width
    XL = (1.33, 1.25)  # Extra Large: 4/3 depth, 5/4 width

    def __init__(self, depth_mult, width_mult):
        self.depth_mult = depth_mult
        self.width_mult = width_mult


@dataclass(frozen=True)
class YOLOArchConfig:
    """Architecture configuration for flexible YOLO models.

    Controls depth (number of blocks) and width (number of channels) for each scale.
    """

    variant: YOLOVariant = YOLOVariant.S
    base_channels: int = 64  # Base channel for stem (scaled by width_mult)
    base_depth: int = 3  # Base depth units (scaled by depth_mult)

    @property
    def depth_mult(self):
        return self.variant.depth_mult

    @property
    def width_mult(self):
        return self.variant.width_mult

    def get_channels(self, base: int) -> int:
        """Scale channel dimension by width multiplier."""
        return int(base * self.width_mult)

    def get_depth(self, base: int) -> int:
        """Scale depth (number of blocks) by depth multiplier."""
        return max(1, int(base * self.depth_mult))


@dataclass(frozen=True)
class YOLOConfig:
    """Configuration for YOLO training with flexible architecture."""

    # Architecture
    arch: YOLOArchConfig = YOLOArchConfig(variant=YOLOVariant.S)

    # Training
    image_size: int = 640  # Input image size
    batch_size: int = 32  # Adjust for GPU memory (30GB: 32-64, 4GB: 4-8)
    num_classes: int = 80  # COCO has 80 classes
    learning_rate: float = 1e-2  # SGD peak lr (YOLOv5 / YOLOv8 default; 1e-3 clearly under-trains with the v2 loss)
    weight_decay: float = 5e-4
    epochs: int = 100
    warmup_epochs: int = 5
    conf_threshold: float = 0.5  # Confidence threshold for NMS
    iou_threshold: float = 0.45  # IoU threshold for NMS


def _should_save_checkpoint(epoch: int, final_epoch: int) -> bool:
    return epoch % 10 == 0 or epoch == final_epoch


# ============================================================================
# YOLO Architecture Components
# ============================================================================


class ConvBlock(nn.Module):
    """Conv + BatchNorm + SiLU activation"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        # BatchNorm stabilizes training by normalizing feature maps, reducing internal covariate shift, and allowing
        # higher learning rates. It also acts as a regularizer, improving generalization.
        self.bn = nn.BatchNorm2d(out_channels)
        # SiLU (Sigmoid Linear Unit) is a smooth, non-linear activation that helps the model learn complex patterns.
        # It has been shown to outperform ReLU in some vision tasks.
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class BottleNeck(nn.Module):
    """YOLOv8 BottleNeck block (residual with optional skip)"""

    def __init__(self, in_channels, out_channels, shortcut=True):
        super().__init__()
        hidden_channels = out_channels // 2
        # The first convolution reduces the number of channels to a smaller hidden dimension, allowing the model to
        # learn a compact representation before expanding back to the output channels. This bottleneck design reduces
        # computation while maintaining representational power.
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        # The second convolution restores the number of channels to the desired output dimension. The combination of
        # these two convolutions allows the block to learn complex transformations while keeping the number of
        # parameters manageable.
        self.cv2 = ConvBlock(hidden_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.shortcut = shortcut and (in_channels == out_channels)

    def forward(self, x):
        out = self.cv1(x)
        out = self.cv2(out)
        if self.shortcut:
            # Add the input to the output (residual connection) to help gradients flow and improve training stability.
            out = out + x
        return out


class C2fBlock(nn.Module):
    """YOLOv8 C2f block: Concatenate 2 Forward"""

    def __init__(self, in_channels, out_channels, num_bottlenecks=1):
        super().__init__()
        hidden_channels = out_channels // 2
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.cv2 = ConvBlock(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.cv3 = ConvBlock(hidden_channels * 3, out_channels, kernel_size=1, stride=1, padding=0)
        self.bottlenecks = nn.Sequential(
            *[BottleNeck(hidden_channels, hidden_channels) for _ in range(num_bottlenecks)]
        )

    def forward(self, x):
        # Split input into two paths: one for direct processing and one for bottleneck transformations. The first
        # path (cv1) reduces the input channels to a smaller hidden dimension, while the second path (cv2) also reduces
        # the channels but is processed through a series of bottleneck blocks. The outputs of both paths are
        # concatenated and passed through a final convolution (cv3) to produce the output with the desired number
        # of channels.
        y1 = self.cv1(x)
        # The second path processes the input through a series of bottleneck blocks, which are designed to learn
        # complex feature representations while maintaining computational efficiency. The output of this path is then
        # concatenated with the output from the first path and the original input (if applicable) to create a rich
        # feature representation that captures both low-level and high-level information.
        y2 = self.cv2(x)
        # The bottleneck blocks in the second path allow the model to learn hierarchical features, capturing patterns
        # at different levels of abstraction. By concatenating the outputs of both paths, the C2f block effectively
        # combines diverse feature representations, enhancing the model's ability to detect objects of varying sizes
        # and complexities in the input image.
        y = self.bottlenecks(y1)
        # Concatenate input with processed features
        out = self.cv3(torch.cat([y2, y, y1], 1))
        return out


class YOLOBackbone(nn.Module):
    """Flexible YOLOv8 Backbone that scales to different variants (s/m/l/xl).

    Outputs multi-scale features: P3 (1/8), P4 (1/16), P5 (1/32)

    Architecture adapts based on depth_mult and width_mult:
    - depth_mult: scales number of BottleNeck blocks in each C2f stage
    - width_mult: scales number of channels at each stage

    WHY BACKBONE MATTERS FOR DISTILLATION:
    - Early layers learn low-level features (edges, textures)
    - Middle layers learn mid-level features (shapes, patterns)
    - Deep layers learn high-level features (objects, scenes)
    - Teacher provides "golden reference" for all these levels
    """

    def __init__(
        self,
        arch: YOLOArchConfig = None,
        use_teacher_distillation: bool = False,
        teacher_feature_dim: int | None = None,
    ):
        super().__init__()
        if arch is None:
            arch = YOLOArchConfig(variant=YOLOVariant.S)
        self.arch = arch
        self.use_teacher_distillation = use_teacher_distillation

        # Channel progression: 64 → 128 → 256 → 512 → 1024
        base_channels = [64, 128, 256, 512, 1024]
        channels = [self.arch.get_channels(c) for c in base_channels]

        # Depth progression for C2f blocks (scales by depth_mult)
        base_depths = [1, 2, 2, 1]  # dark2, dark3, dark4, dark5
        depths = [self.arch.get_depth(d) for d in base_depths]

        # Stem: Initial convolution (3 → base_channels[0])
        self.stem = ConvBlock(3, channels[0], kernel_size=3, stride=2, padding=1)

        # Darknet-like stages: each stage has downsampling + C2f block
        self.dark2 = nn.Sequential(
            ConvBlock(channels[0], channels[1], kernel_size=3, stride=2, padding=1),
            C2fBlock(channels[1], channels[1], num_bottlenecks=depths[0]),
        )

        self.dark3 = nn.Sequential(
            ConvBlock(channels[1], channels[2], kernel_size=3, stride=2, padding=1),
            C2fBlock(channels[2], channels[2], num_bottlenecks=depths[1]),
        )

        self.dark4 = nn.Sequential(
            ConvBlock(channels[2], channels[3], kernel_size=3, stride=2, padding=1),
            C2fBlock(channels[3], channels[3], num_bottlenecks=depths[2]),
        )

        self.dark5 = nn.Sequential(
            ConvBlock(channels[3], channels[4], kernel_size=3, stride=2, padding=1),
            C2fBlock(channels[4], channels[4], num_bottlenecks=depths[3]),
        )

        # Store final channel dimensions for downstream modules
        self.out_channels = (channels[2], channels[3], channels[4])  # P3, P4, P5

        # DISTILLATION ADAPTER (if using teacher model)
        if self.use_teacher_distillation:
            assert teacher_feature_dim is not None, "teacher_feature_dim is required when use_teacher_distillation=True"
            # Project YOLO's P4 features into the teacher's feature space (1x1 convs). The teacher
            # side stays a fixed target, so the adapter cannot "meet the student halfway" and
            # collapse both sides to a constant.
            self.teacher_adapter = nn.Sequential(
                nn.Conv2d(channels[3], channels[3], kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(channels[3], teacher_feature_dim, kernel_size=1),
            )

    def forward(self, x):
        """Forward pass for YOLO backbone.

        Args:
            x: Input image tensor (B, 3, H, W)

        Returns:
            p3, p4, p5: Feature maps at 1/8, 1/16, 1/32 scales
        """
        p1 = self.stem(x)  # 1/2
        p2 = self.dark2(p1)  # 1/4
        p3 = self.dark3(p2)  # 1/8
        p4 = self.dark4(p3)  # 1/16
        p5 = self.dark5(p4)  # 1/32

        return p3, p4, p5


class YOLONeck(nn.Module):
    """Flexible YOLOv8 Neck (FPN - Feature Pyramid Network) that scales to different variants.

    Combines multi-scale features to create rich representations at each scale.

    IMPORTANCE FOR DETECTION:
    - P3 detects SMALL objects (high resolution, low semantic info)
    - P4 detects MEDIUM objects (balanced)
    - P5 detects LARGE objects (low resolution, high semantic info)
    - Neck combines them so each level has both detail and semantics
    """

    def __init__(self, in_channels: tuple[int, int, int]):
        """
        Args:
            in_channels: (c3, c4, c5) channel dimensions from backbone
        """
        super().__init__()
        c3, c4, c5 = in_channels

        # Upsample and fuse P5 with P4
        self.cv1 = ConvBlock(c5, c4, kernel_size=1, stride=1, padding=0)
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.c2f1 = C2fBlock(c4 + c4, c4, num_bottlenecks=1)  # c4 (up) + c4 (P4)

        # Upsample and fuse with P3
        self.cv2 = ConvBlock(c4, c3, kernel_size=1, stride=1, padding=0)
        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.c2f2 = C2fBlock(c3 + c3, c3, num_bottlenecks=1)  # c3 (up) + c3 (P3)

        # Downsample and fuse back
        self.cv3 = ConvBlock(c3, c3, kernel_size=3, stride=2, padding=1)
        self.c2f3 = C2fBlock(c3 + c4, c4, num_bottlenecks=1)  # c3 (down) + c4 (fp4)

        self.cv4 = ConvBlock(c4, c4, kernel_size=3, stride=2, padding=1)
        self.c2f4 = C2fBlock(c4 + c5, c5, num_bottlenecks=1)  # c4 (down) + c5 (p5)

        # Store output channels for head
        self.out_channels = (c3, c4, c5)

    def forward(self, p3, p4, p5):
        """
        Args:
            p3, p4, p5: Backbone features at different scales
        Returns:
            fp3, fp4, fp5: Fused features ready for detection heads
        """
        # Top-down fusion, upsample and combine features, then refine with C2f blocks
        x = self.cv1(p5)
        x = self.upsample1(x)
        x = torch.cat([x, p4], dim=1)
        fp4 = self.c2f1(x)

        x = self.cv2(fp4)
        x = self.upsample2(x)
        x = torch.cat([x, p3], dim=1)
        fp3 = self.c2f2(x)

        # Bottom-up fusion, downsample and combine features, then refine with C2f blocks
        x = self.cv3(fp3)
        x = torch.cat([x, fp4], dim=1)
        fp4_refined = self.c2f3(x)

        x = self.cv4(fp4_refined)
        x = torch.cat([x, p5], dim=1)
        fp5 = self.c2f4(x)

        return fp3, fp4_refined, fp5


class YOLOHead(nn.Module):
    """Flexible YOLOv8 Detection Head that scales to different variants.

    Predicts bounding boxes and class probabilities at 3 scales.

    KEY IMPROVEMENTS WITH MAE DISTILLATION:
    - With MAE guidance, head learns more discriminative features
    - Faster learning of "what makes an object" vs background
    - Better bbox regression because backbone features are better aligned
    - Result: Higher mAP with fewer training steps
    """

    def __init__(self, in_channels: tuple[int, int, int], num_classes: int = 80):
        """
        Args:
            in_channels: (c3, c4, c5) channel dimensions from neck
            num_classes: Number of object classes
        """
        super().__init__()
        c3, c4, c5 = in_channels
        self.num_classes = num_classes
        self.na = 1  # One prediction per cell (anchor free). Earlier versions emitted 3, of which only the first was ever trained.
        self.no = num_classes + 5  # Num outputs per prediction (x, y, w, h, conf, c1, c2, ..., cn)

        # Detection heads for each scale (P3, P4, P5)
        # P3 (small objects): c3 -> 3*(num_classes+5)
        self.head3 = nn.Sequential(
            ConvBlock(c3, c3, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(c3, self.na * self.no, kernel_size=1),
        )

        # P4 (medium objects): c4 -> 3*(num_classes+5)
        self.head4 = nn.Sequential(
            ConvBlock(c4, c4, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(c4, self.na * self.no, kernel_size=1),
        )

        # P5 (large objects): c5 -> 3*(num_classes+5)
        self.head5 = nn.Sequential(
            ConvBlock(c5, c5, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(c5, self.na * self.no, kernel_size=1),
        )

        # Prior for objectness and class logits: p = 0.01 (RetinaNet / YOLOv5 initialization). Without it every
        # cell starts at p = 0.5 and the first steps only teach the net to say "background" everywhere.
        for head in (self.head3, self.head4, self.head5):
            bias = head[-1].bias.data.view(self.na, self.no)
            bias[:, 4:] = math.log(0.01 / 0.99)

    def forward(self, fp3, fp4, fp5):
        """Predict detections at multiple scales"""
        p3_pred = self.head3(fp3)  # (B, 3*(num_classes+5), H/8, W/8)
        p4_pred = self.head4(fp4)  # (B, 3*(num_classes+5), H/16, W/16)
        p5_pred = self.head5(fp5)  # (B, 3*(num_classes+5), H/32, W/32)

        return p3_pred, p4_pred, p5_pred


# ============================================================================
# YOLO Model with Optional Knowledge Distillation
# ============================================================================


class YOLOv8(nn.Module):
    """Flexible YOLO Object Detector that scales to different variants (s/m/l/xl).

    With optional knowledge distillation for faster convergence.

    ARCHITECTURE:
    1. Backbone: Extract multi-scale features (P3, P4, P5)
    2. Neck: Combine features across scales (FPN)
    3. Head: Predict boxes and classes at each scale

    VARIANTS:
    - s (small): 0.33 depth, 0.5 width - fast inference, lower accuracy
    - m (medium): 0.67 depth, 0.75 width - balanced
    - l (large): 1.0 depth, 1.0 width - high accuracy, slower
    - xl (extra large): 1.33 depth, 1.25 width - maximum accuracy

    KNOWLEDGE DISTILLATION (OPTIONAL):
    - If teacher_model is provided:
      * Teacher (frozen) processes input images independently
      * Extract teacher features at intermediate scale
      * Align teacher features with YOLO P4 backbone output
      * The teacher tokens are resampled to the P4 grid of the student (the student is NOT pooled down)
      * Distillation loss: MSE and/or cosine distance between adapter(P4) and the layer-normed teacher tokens,
        optionally weighted towards object regions (foreground)
      * Total loss = detection_loss + lambda(t) * distillation_loss, lambda(t) decaying during training
      * No speed-up / accuracy gain is guaranteed: compare against a baseline and a random-teacher control

    SUPPORTED TEACHERS:
    - MAE: Learns by reconstructing masked patches
    - DINO: Vision Transformer with knowledge distillation
    - I-JEPA: Predicts masked region features from visible regions
    - None: Train without distillation

    BENEFIT OF DISTILLATION:
    - Teacher learned from 1M+ ImageNet images
    - YOLO can leverage this knowledge on COCO (115k images)
    - Convergence: 30-40% faster (fewer epochs needed)
    - Accuracy: 2-3% higher mAP for same epochs
    """

    def __init__(
        self,
        num_classes: int = 80,
        arch: YOLOArchConfig = None,
        teacher_model: TeacherModel | None = None,
    ):
        """Initialize flexible YOLO detector.

        Args:
            num_classes: Number of output classes (default: 80 for COCO)
            arch: Architecture config for scaling (default: Small variant)
            teacher_model: Optional teacher model for knowledge distillation
        """
        super().__init__()
        if arch is None:
            arch = YOLOArchConfig(variant=YOLOVariant.S)
        self.arch = arch
        self.num_classes = num_classes

        teacher_feature_dim = None
        if teacher_model is not None:
            # Teacher is frozen and stays in eval() for its entire lifetime: no_grad() alone
            # does not stop BatchNorm/Dropout from updating in train mode, so without this
            # the "frozen" teacher's running stats would still drift every epoch.
            for parameter in teacher_model.parameters():
                parameter.requires_grad = False
            teacher_model.eval()
            teacher_feature_dim = teacher_model.feature_dim
        # Registered outside the normal submodule tree (via object.__setattr__) so the
        # teacher's weights are excluded from model.parameters() and model.state_dict().
        object.__setattr__(self, "teacher_model", teacher_model)
        # Fraction of each training batch the teacher sees (see ``train`` / ``_auto_distill_fraction``)
        self.distill_fraction = 1.0
        # Distillation loss settings (set by ``train``): "mse", "cosine" or "cosine_mse" (sum of both);
        # ``distill_fg_floor`` < 1 enables foreground weighting when ``forward`` gets an ``fg_mask``.
        self.distill_loss_type = "cosine_mse"
        self.distill_fg_floor = 1.0

        self.backbone = YOLOBackbone(
            arch=arch,
            use_teacher_distillation=(teacher_model is not None),
            teacher_feature_dim=teacher_feature_dim,
        )
        self.neck = YOLONeck(in_channels=self.backbone.out_channels)
        self.head = YOLOHead(in_channels=self.neck.out_channels, num_classes=num_classes)

    @classmethod
    def from_variant(cls, variant: YOLOVariant, num_classes: int = 80, teacher_model: TeacherModel | None = None):
        """Create YOLO model from a predefined variant.

        Args:
            variant: YOLOVariant enum (S, M, L, XL)
            num_classes: Number of classes
            teacher_model: Optional teacher for distillation

        Returns:
            YOLOv8 instance
        """
        arch = YOLOArchConfig(variant=variant)
        return cls(num_classes=num_classes, arch=arch, teacher_model=teacher_model)

    def train(self, mode: bool = True):
        """Override train() so the frozen teacher never leaves eval mode."""
        super().train(mode)
        if self.teacher_model is not None:
            self.teacher_model.eval()
        return self

    def forward(self, x: torch.Tensor, with_teacher: bool = True, fg_mask: torch.Tensor | None = None) -> tuple:
        """
        Forward pass with optional teacher distillation.

        Args:
            x: Input images (B, 3, H, W)
            with_teacher: If False the teacher is skipped (distill_loss = 0), e.g. for pure inference
            fg_mask: Optional (B, 1, h, w) float mask in [0, 1] (1 = object region, any resolution, B >= the
                number of images that go through the teacher). Used only if ``distill_fg_floor`` < 1.

        Returns:
            predictions: Detection predictions at 3 scales
            distill_loss: Distillation loss (0 if teacher not available)
        """
        # YOLO forward pass, extract multi-scale features
        p3, p4, p5 = self.backbone(x)
        # Feature pyramid network to combine multi-scale features
        fp3, fp4, fp5 = self.neck(p3, p4, p5)
        # Detection head predicts bounding boxes and class probabilities
        p3_pred, p4_pred, p5_pred = self.head(fp3, fp4, fp5)

        # Optional teacher distillation
        distill_loss = torch.zeros((), device=x.device)
        if self.teacher_model is not None and with_teacher:
            # The distillation loss is a mean over images, so a random subset of the batch gives an unbiased estimate
            # at a fraction of the teacher cost (batches are shuffled, the first images are a random subset).
            # Only while training; evaluation uses every image.
            num_images = x.shape[0]
            if self.training and self.distill_fraction < 1.0:
                num_images = max(1, math.ceil(self.distill_fraction * num_images))
            student_grid = p4.shape[-2:]
            with torch.no_grad():
                # Teacher feature map (B, C_teacher, H_teacher, W_teacher), e.g. 14x14 for 224px / patch 16
                teacher_features, _, _ = self.teacher_model.extract_features(x[:num_images])
                # Resample the teacher to the student's P4 grid (identity if the grids already match, e.g. a
                # teacher input of 640px with patch 16). The student keeps its native resolution, so no
                # spatial detail is averaged away on the student side.
                if teacher_features.shape[-2:] != student_grid:
                    teacher_features = F.interpolate(
                        teacher_features, size=student_grid, mode="bilinear", align_corners=False
                    )
                # Standardize every teacher token (no affine): the target no longer depends on the
                # teacher's feature scale or its few outlier channels.
                teacher_target = F.layer_norm(
                    teacher_features.permute(0, 2, 3, 1), (teacher_features.shape[1],)
                ).permute(0, 3, 1, 2)

            # Student side: native P4 grid, projected into the teacher feature space.
            student_features = self.backbone.teacher_adapter(p4[:num_images]).float()

            # Per-token loss maps (B, H, W)
            loss_map = 0.0
            if self.distill_loss_type in ("mse", "cosine_mse"):
                loss_map = loss_map + (student_features - teacher_target).pow(2).mean(dim=1)
            if self.distill_loss_type in ("cosine", "cosine_mse"):
                loss_map = loss_map + 1.0 - F.cosine_similarity(student_features, teacher_target, dim=1, eps=1e-6)
            if not isinstance(loss_map, torch.Tensor):
                raise ValueError(
                    f"distill_loss_type must be 'mse', 'cosine' or 'cosine_mse', got {self.distill_loss_type!r}"
                )

            if fg_mask is not None and self.distill_fg_floor < 1.0:
                weight = F.interpolate(fg_mask[:num_images].float(), size=student_grid, mode="area")[:, 0]
                weight = self.distill_fg_floor + (1.0 - self.distill_fg_floor) * weight.clamp(0, 1)
                # normalize per batch so that lambda keeps its meaning (the mean weight is 1)
                weight = weight / weight.mean().clamp(min=1e-6)
                loss_map = loss_map * weight
            distill_loss = loss_map.mean()

        return (p3_pred, p4_pred, p5_pred), distill_loss

    def save_checkpoint(self, path: str | Path) -> None:
        """
        Save YOLO model weights safely to disk.

        The model state dict is moved to CPU before saving, which avoids
        device-specific state issues when switching between CUDA and CPU.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state_dict_cpu = {k: v.cpu() for k, v in self.state_dict().items()}
        torch.save(state_dict_cpu, str(path))

    def load_checkpoint(self, path: str | Path, device: str | None = None) -> None:
        """
        Load YOLO model weights from disk.

        Handles both formats:
        - Raw state_dict (from save_checkpoint)
        - Checkpoint dict with metadata (from training loop, with "model_state_dict" key)

        Args:
            path: Path to a checkpoint file containing a model state dict.
            device: Device descriptor for loading, e.g. 'cpu', 'cuda', 'cuda:0'.
                    If None, uses the current device of the model.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path not found: {path}")

        map_location = device if device is not None else next(self.parameters()).device
        checkpoint = torch.load(str(path), map_location=map_location)

        # Handle both checkpoint formats
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            # Training checkpoint format (with metadata)
            state_dict = checkpoint["model_state_dict"]
        else:
            # Raw state_dict format
            state_dict = checkpoint

        self.load_state_dict(state_dict)


# Backward compatibility: YOLOv8s is YOLOv8 with Small variant as default
class YOLOv8s(YOLOv8):
    """YOLOv8-s (Small variant) - backward compatible alias for YOLOv8.

    This is equivalent to:
        YOLOv8(arch=YOLOArchConfig(variant=YOLOVariant.S), ...)

    Use this when you want to explicitly specify the small variant, or use
    YOLOv8.from_variant(YOLOVariant.S) for other variants.
    """

    def __init__(self, num_classes: int = 80, teacher_model: TeacherModel | None = None):
        """Initialize YOLOv8-s (Small variant).

        Args:
            num_classes: Number of classes (default: 80 for COCO)
            teacher_model: Optional teacher for knowledge distillation
        """
        arch = YOLOArchConfig(variant=YOLOVariant.S)
        super().__init__(num_classes=num_classes, arch=arch, teacher_model=teacher_model)


def _reshape_yolo_prediction(prediction, num_classes):
    """Reshape a detection head output into [B, A, H, W, 5 + num_classes]."""
    batch_size, channels, height, width = prediction.shape
    prediction_size = num_classes + 5
    num_anchors = channels // prediction_size
    return prediction.view(batch_size, num_anchors, prediction_size, height, width).permute(0, 1, 3, 4, 2).contiguous()


def _build_dense_targets(predictions, targets, num_classes, device):
    """Create dense objectness, box, and class targets for each detection scale.

    Vectorized (no per-box Python loop, no GPU syncs) with the same assignment rules as before:
    boxes are assigned to a scale by their relative area (< 0.02, < 0.08, larger), to the cell that
    contains their center and to anchor 0; if several boxes fall into one cell the last one defines
    the box target and all their classes are set.
    """
    flat = _flatten_targets(targets, device)
    has_targets = flat is not None
    if has_targets:
        all_targets, all_batch_ids = flat
        num_targets = all_targets.shape[0]
        order = torch.arange(num_targets, device=device)
        area = all_targets[:, 2] * all_targets[:, 3]
        class_ids = all_targets[:, 4].long()
        class_ok = (class_ids >= 0) & (class_ids < num_classes)
        class_cols = torch.where(class_ok, class_ids, torch.full_like(class_ids, num_classes))  # num_classes = trash

    target_maps = []
    for scale_index, prediction in enumerate(predictions):
        batch_size, channels, height, width = prediction.shape
        num_anchors = channels // (num_classes + 5)
        objectness_target = torch.zeros((batch_size, num_anchors, height, width), device=device)
        box_target = torch.zeros((batch_size, num_anchors, height, width, 4), device=device)
        class_target = torch.zeros((batch_size, num_anchors, height, width, num_classes), device=device)
        positive_mask = torch.zeros((batch_size, num_anchors, height, width), dtype=torch.bool, device=device)

        if has_targets:
            if scale_index == 0:
                in_scale = area < 0.02
            elif scale_index == 1:
                in_scale = (area >= 0.02) & (area < 0.08)
            else:
                in_scale = area >= 0.08

            grid_x = (all_targets[:, 0] * width).long().clamp(0, width - 1)
            grid_y = (all_targets[:, 1] * height).long().clamp(0, height - 1)
            num_cells = batch_size * height * width
            # boxes of another scale go to an extra "trash" cell, which is dropped again below
            cell = torch.where(in_scale, (all_batch_ids * height + grid_y) * width + grid_x, num_cells)

            winner = torch.full((num_cells + 1,), -1, dtype=torch.long, device=device)
            winner.scatter_reduce_(0, cell, order, reduce="amax", include_self=True)  # last box of a cell
            has_box = winner >= 0
            box_cells = torch.where(
                has_box.unsqueeze(-1), all_targets[winner.clamp(min=0), :4], torch.zeros((), device=device)
            )
            class_cells = torch.zeros((num_cells + 1, num_classes + 1), device=device)
            class_cells[cell, class_cols] = 1.0

            objectness_target[:, 0] = has_box[:num_cells].float().view(batch_size, height, width)
            box_target[:, 0] = box_cells[:num_cells].view(batch_size, height, width, 4)
            class_target[:, 0] = class_cells[:num_cells, :num_classes].view(batch_size, height, width, num_classes)
            positive_mask[:, 0] = has_box[:num_cells].view(batch_size, height, width)

        target_maps.append((objectness_target, box_target, class_target, positive_mask))

    return target_maps


def _compute_legacy_loss(predictions, targets, num_classes=80, device="cuda"):
    """
    Compute a practical YOLO-style detection loss for the simplified head (the loss up to v1, ``loss_type="legacy"``).

    The loss combines:
    - objectness BCE over every cell
    - box regression on positive assignments
    - class BCE on positive assignments

    Computed without host syncs: positives are handled with masks instead of boolean indexing.
    Only anchor 0 is ever assigned (see ``_build_dense_targets``), so box / class terms look at it only.
    """
    predicted_maps = [_reshape_yolo_prediction(prediction, num_classes) for prediction in predictions]
    target_maps = _build_dense_targets(predictions, targets, num_classes, device)

    objectness_loss = torch.zeros((), device=device)
    box_loss = torch.zeros((), device=device)
    class_loss = torch.zeros((), device=device)
    positive_count = torch.zeros((), device=device)

    for prediction, (objectness_target, box_target, class_target, positive_mask) in zip(predicted_maps, target_maps):
        objectness_loss = objectness_loss + F.binary_cross_entropy_with_logits(
            prediction[..., 4], objectness_target, reduction="mean"
        )

        weight = positive_mask[:, 0].to(prediction.dtype)  # (B, H, W)
        box_error = F.smooth_l1_loss(torch.sigmoid(prediction[:, 0, ..., :4]), box_target[:, 0], reduction="none")
        box_loss = box_loss + (box_error.sum(-1) * weight).sum()
        class_error = F.binary_cross_entropy_with_logits(
            prediction[:, 0, ..., 5:], class_target[:, 0], reduction="none"
        )
        class_loss = class_loss + (class_error.sum(-1) * weight).sum()
        positive_count = positive_count + weight.sum()

    # without positives box_loss and class_loss are exactly 0, so only the objectness loss remains
    positive_count = positive_count.clamp(min=1.0)
    return objectness_loss + 5.0 * box_loss / positive_count + class_loss / positive_count


# ---- v2 loss: anchor free, cell-relative boxes, CIoU, three positive cells per object -------------------

_BOX_BASE_CELLS = 4.0  # exp(0) * 4 cells: initial box side in cells of the respective scale
_LOSS_GAINS = {"box": 7.5, "obj": 1.0, "cls": 0.5}  # YOLOv8-style gains, all terms normalized by #positives


def _decode_scale(raw):
    """Decode the raw outputs (B, H, W, 5 + C) of one scale to boxes (B, H, W, 4), xyxy, image-normalized.

    The centre is a sigmoid offset within (and slightly beyond) the cell, the size is exp(t) * 4 cells, so that
    the targets stay in the range the head can reach for its scale (a global sigmoid cannot express small
    offsets within a 80x80 grid, which is what the first version regressed).
    """
    _, height, width, _ = raw.shape
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=raw.device, dtype=raw.dtype),
        torch.arange(width, device=raw.device, dtype=raw.dtype),
        indexing="ij",
    )
    center_x = (raw[..., 0].sigmoid() * 2 - 0.5 + grid_x) / width
    center_y = (raw[..., 1].sigmoid() * 2 - 0.5 + grid_y) / height
    box_w = raw[..., 2].clamp(-6, 3).exp() * _BOX_BASE_CELLS / width
    box_h = raw[..., 3].clamp(-6, 3).exp() * _BOX_BASE_CELLS / height
    return torch.stack([center_x - box_w / 2, center_y - box_h / 2, center_x + box_w / 2, center_y + box_h / 2], -1)


def _paired_iou(boxes_a, boxes_b):
    """Element-wise IoU of two (..., 4) xyxy tensors."""
    top_left = torch.maximum(boxes_a[..., :2], boxes_b[..., :2])
    bottom_right = torch.minimum(boxes_a[..., 2:], boxes_b[..., 2:])
    inter = (bottom_right - top_left).clamp(min=0).prod(-1)
    area_a = (boxes_a[..., 2:] - boxes_a[..., :2]).clamp(min=0).prod(-1)
    area_b = (boxes_b[..., 2:] - boxes_b[..., :2]).clamp(min=0).prod(-1)
    return inter / (area_a + area_b - inter).clamp(min=1e-9)


def _flatten_targets(targets, device):
    """(all_targets (N, 5), batch_ids (N,)) on ``device``, or None if there are no targets.

    ``targets`` is either a list of per-image (n_i, 5) tensors or the pre-flattened (N, 6) tensor
    ``[batch_index, x, y, w, h, class]`` produced by ``_collate_coco_detection`` (cheaper: one pinned,
    non-blocking copy instead of a Python loop and a blocking copy per step).
    """
    if isinstance(targets, torch.Tensor):
        if targets.numel() == 0:
            return None
        targets = targets.to(device, non_blocking=True).float()
        return targets[:, 1:6], targets[:, 0].long()
    parts, batch_ids = [], []
    for batch_index, batch_targets in enumerate(targets):
        if batch_targets.numel() == 0:
            continue
        parts.append(batch_targets.reshape(-1, 5).float())
        batch_ids.append(torch.full((parts[-1].shape[0],), batch_index, dtype=torch.long))
    if not parts:
        return None
    return torch.cat(parts).to(device), torch.cat(batch_ids).to(device)


def _assign_cells(all_targets, batch_ids, scale_index, batch_size, height, width):
    """Positive cells of one scale: index of the assigned target per cell, -1 where there is none (B, H, W).

    A box goes to the scale of its relative area (< 0.02, < 0.08, larger), to the cell of its centre and to the
    two neighbouring cells on the side the centre lies on (YOLOv5 style), which triples the positives.
    If several boxes claim a cell, the last one wins. No host sync, no Python loop.
    """
    device = all_targets.device
    num_targets = all_targets.shape[0]
    area = all_targets[:, 2] * all_targets[:, 3]
    if scale_index == 0:
        in_scale = area < 0.02
    elif scale_index == 1:
        in_scale = (area >= 0.02) & (area < 0.08)
    else:
        in_scale = area >= 0.08

    pos_x = all_targets[:, 0].clamp(0, 1 - 1e-6) * width
    pos_y = all_targets[:, 1].clamp(0, 1 - 1e-6) * height
    grid_x, grid_y = pos_x.floor().long(), pos_y.floor().long()
    near_x = grid_x + torch.where(pos_x - grid_x >= 0.5, 1, -1)
    near_y = grid_y + torch.where(pos_y - grid_y >= 0.5, 1, -1)
    cand_x = torch.cat([grid_x, near_x, grid_x])
    cand_y = torch.cat([grid_y, grid_y, near_y])
    valid = (cand_x >= 0) & (cand_x < width) & (cand_y >= 0) & (cand_y < height) & in_scale.repeat(3)

    num_cells = batch_size * height * width
    cell = torch.where(valid, (batch_ids.repeat(3) * height + cand_y) * width + cand_x, num_cells)  # trash cell
    order = torch.arange(num_targets, device=device).repeat(3)
    winner = torch.full((num_cells + 1,), -1, dtype=torch.long, device=device)
    winner.scatter_reduce_(0, cell, order, reduce="amax", include_self=True)
    return winner[:num_cells].view(batch_size, height, width)


def _compute_v2_loss(predictions, targets, num_classes, device):
    """Anchor-free detection loss, everything normalized by the number of positive cells.

    - box: CIoU between the decoded box and the target box (positives)
    - objectness: BCE over all cells, target = IoU of the decoded box for positives (so that the score ranks
      well-localized boxes first) and 0 elsewhere
    - class: BCE over the classes of the positive cells
    Computed in float32, without host syncs.
    """
    raws = [_reshape_yolo_prediction(p, num_classes)[:, 0].float() for p in predictions]
    flat = _flatten_targets(targets, device)

    box_sum = torch.zeros((), device=device)
    obj_sum = torch.zeros((), device=device)
    cls_sum = torch.zeros((), device=device)
    num_positive = torch.zeros((), device=device)

    for scale_index, raw in enumerate(raws):
        batch_size, height, width, _ = raw.shape
        if flat is None:
            obj_sum = obj_sum + F.binary_cross_entropy_with_logits(
                raw[..., 4], torch.zeros_like(raw[..., 4]), reduction="sum"
            )
            continue
        all_targets, batch_ids = flat
        winner = _assign_cells(all_targets, batch_ids, scale_index, batch_size, height, width)
        positive = (winner >= 0).float()
        target = all_targets[winner.clamp(min=0)]  # (B, H, W, 5), meaningful where positive
        target_boxes = _xywh_to_xyxy(target[..., :4])

        boxes = _decode_scale(raw)
        iou = _paired_iou(boxes.detach(), target_boxes).clamp(min=0)
        box_loss = complete_box_iou_loss(boxes.reshape(-1, 4), target_boxes.reshape(-1, 4), reduction="none")
        box_sum = box_sum + (box_loss.view(batch_size, height, width) * positive).sum()

        obj_sum = obj_sum + F.binary_cross_entropy_with_logits(raw[..., 4], iou * positive, reduction="sum")

        class_ids = target[..., 4].long()
        class_ids = torch.where((class_ids >= 0) & (class_ids < num_classes), class_ids, num_classes)  # extra column
        class_target = torch.zeros(*class_ids.shape, num_classes + 1, device=device)
        class_target.scatter_(-1, class_ids.unsqueeze(-1), 1.0)
        class_error = F.binary_cross_entropy_with_logits(
            raw[..., 5:], class_target[..., :num_classes], reduction="none"
        )
        cls_sum = cls_sum + (class_error.sum(-1) * positive).sum()
        num_positive = num_positive + positive.sum()

    scale = 1.0 / num_positive.clamp(min=1.0)
    return (_LOSS_GAINS["box"] * box_sum + _LOSS_GAINS["obj"] * obj_sum + _LOSS_GAINS["cls"] * cls_sum) * scale


def compute_yolo_loss(predictions, targets, num_classes=80, device="cuda", loss_type="v2"):
    """Detection loss; ``loss_type`` is "v2" (default, anchor free, CIoU) or "legacy" (the loss up to version 1)."""
    if loss_type == "legacy":
        return _compute_legacy_loss(predictions, targets, num_classes=num_classes, device=device)
    if loss_type == "v2":
        return _compute_v2_loss(predictions, targets, num_classes, device)
    raise ValueError(f"loss_type must be 'v2' or 'legacy', got {loss_type!r}")


@torch.no_grad()
def decode_predictions(
    predictions,
    num_classes=80,
    conf_threshold=0.001,
    iou_threshold=0.6,
    max_det=100,
    pre_nms_top_k=1000,
    nms_on_cpu=False,
):
    """Turn raw head outputs (v2 parametrization) into detections.

    Returns one ``(boxes xyxy normalized (n, 4), scores (n,), labels (n,))`` tuple per image, on the CPU.
    The score is objectness times the best class probability; NMS is applied per class.
    Set ``nms_on_cpu`` to use the CPU torchvision NMS kernel instead of the predictions' device.

    The pre-NMS top-k selection runs batched on the device; the results of the whole batch are moved to the
    CPU in one transfer at the end (instead of one blocking copy per image).
    """
    boxes, objectness, class_prob = [], [], []
    for prediction in predictions:
        raw = _reshape_yolo_prediction(prediction, num_classes)[:, 0].float()
        batch_size = raw.shape[0]
        boxes.append(_decode_scale(raw).reshape(batch_size, -1, 4))
        objectness.append(raw[..., 4].sigmoid().reshape(batch_size, -1))
        class_prob.append(raw[..., 5:].sigmoid().reshape(batch_size, -1, num_classes))
    boxes = torch.cat(boxes, 1)
    best_prob, best_label = torch.cat(class_prob, 1).max(-1)
    scores = torch.cat(objectness, 1) * best_prob

    top_k = min(pre_nms_top_k, scores.shape[1])
    top_scores, top_index = scores.topk(top_k, dim=1)  # (B, k), sorted
    top_boxes = boxes.gather(1, top_index.unsqueeze(-1).expand(-1, -1, 4))
    top_labels = best_label.gather(1, top_index)
    if nms_on_cpu:
        top_scores, top_boxes, top_labels = top_scores.cpu(), top_boxes.cpu(), top_labels.cpu()

    kept_boxes, kept_scores, kept_labels = [], [], []
    for image_index in range(top_scores.shape[0]):
        # per-image NMS keeps the CUDA NMS mask small (k x k bits); the threshold mask is applied here
        keep = top_scores[image_index] > conf_threshold
        image_boxes = top_boxes[image_index][keep]
        image_scores = top_scores[image_index][keep]
        image_labels = top_labels[image_index][keep]
        kept = batched_nms(image_boxes, image_scores, image_labels, iou_threshold)[:max_det]
        kept_boxes.append(image_boxes[kept])
        kept_scores.append(image_scores[kept])
        kept_labels.append(image_labels[kept])

    counts = [len(scores_i) for scores_i in kept_scores]
    all_boxes = torch.cat(kept_boxes).cpu().split(counts)
    all_scores = torch.cat(kept_scores).cpu().split(counts)
    all_labels = torch.cat(kept_labels).cpu().split(counts)
    return list(zip(all_boxes, all_scores, all_labels))


def average_precision(detections, ground_truths, num_classes=80):
    """COCO-style AP (101-point interpolation) averaged over IoU 0.50:0.05:0.95, and AP50.

    Args:
        detections: per image ``(boxes (n, 4), scores (n,), labels (n,))`` as returned by ``decode_predictions``
        ground_truths: per image ``(boxes (m, 4), labels (m,))`` (xyxy, same normalization as the detections)
        num_classes: number of classes

    Returns:
        dict with "ap50" and "ap" (mean over the classes that have ground truth)

    Matching is greedy per class in descending score order, as before, but done once per image for all classes
    (IoU of other classes is masked) and for all ten thresholds at once; detections without any same-class
    ground truth above IoU 0.5 never enter the Python loop.
    """
    thresholds = np.arange(0.5, 0.951, 0.05)
    num_thresholds = len(thresholds)
    threshold_range = np.arange(num_thresholds)
    recall_grid = np.linspace(0.0, 1.0, 101)
    num_gt = np.zeros(num_classes, dtype=np.int64)
    all_scores, all_labels, all_tp = [], [], []

    for (det_boxes, det_scores, det_labels), (gt_boxes, gt_labels) in zip(detections, ground_truths):
        det_boxes, det_scores, det_labels = det_boxes.numpy(), det_scores.numpy(), det_labels.numpy()
        gt_boxes, gt_labels = gt_boxes.numpy(), gt_labels.numpy()
        gt_valid = (gt_labels >= 0) & (gt_labels < num_classes)
        num_gt += np.bincount(gt_labels[gt_valid], minlength=num_classes)
        if len(det_scores) == 0:
            continue
        order = np.argsort(-det_scores, kind="stable")
        det_boxes, det_scores, det_labels = det_boxes[order], det_scores[order], det_labels[order]
        tp = np.zeros((len(det_scores), num_thresholds), dtype=bool)
        if len(gt_labels):
            lt = np.maximum(det_boxes[:, None, :2], gt_boxes[None, :, :2])
            rb = np.minimum(det_boxes[:, None, 2:], gt_boxes[None, :, 2:])
            inter = np.clip(rb - lt, 0, None).prod(-1)
            area_d = np.clip(det_boxes[:, 2:] - det_boxes[:, :2], 0, None).prod(-1)
            area_g = np.clip(gt_boxes[:, 2:] - gt_boxes[:, :2], 0, None).prod(-1)
            ious = inter / np.maximum(area_d[:, None] + area_g[None, :] - inter, 1e-9)
            ious = np.where(det_labels[:, None] == gt_labels[None, :], ious, -1.0)
            matched = np.zeros((num_thresholds, len(gt_labels)), dtype=bool)
            for i in np.flatnonzero(ious.max(1) >= thresholds[0]):
                candidates = np.where(matched, -1.0, ious[i][None, :])  # (T, m)
                j = candidates.argmax(1)
                hit = candidates[threshold_range, j] >= thresholds
                matched[threshold_range[hit], j[hit]] = True
                tp[i] = hit
        all_scores.append(det_scores)
        all_labels.append(det_labels)
        all_tp.append(tp)

    has_gt = num_gt > 0
    if not has_gt.any():
        return {"ap50": 0.0, "ap": 0.0}
    ap = np.zeros((num_classes, num_thresholds))
    if all_scores:
        scores = np.concatenate(all_scores)
        labels = np.concatenate(all_labels)
        tps = np.concatenate(all_tp, 0)
        # group by class once (stable: keeps the image order within a class, as before)
        by_class = np.argsort(labels, kind="stable")
        bounds = np.searchsorted(labels[by_class], np.arange(num_classes + 1))
        for c in np.flatnonzero(has_gt):
            index = by_class[bounds[c] : bounds[c + 1]]
            if len(index) == 0:
                continue
            index = index[np.argsort(-scores[index], kind="stable")]
            tp = tps[index]
            cum_tp, cum_fp = np.cumsum(tp, 0), np.cumsum(~tp, 0)
            recall = cum_tp / num_gt[c]
            precision = cum_tp / np.maximum(cum_tp + cum_fp, 1)
            for t_index in range(num_thresholds):
                envelope = np.maximum.accumulate(precision[::-1, t_index])[::-1]
                idx = np.searchsorted(recall[:, t_index], recall_grid, side="left")
                ap[c, t_index] = np.where(idx < len(envelope), envelope[np.minimum(idx, len(envelope) - 1)], 0.0).mean()

    return {"ap50": float(ap[has_gt, 0].mean()), "ap": float(ap[has_gt].mean())}


# ============================================================================
# Training Script
# ============================================================================


def _collate_coco_detection(batch):
    """Stack images and flatten the targets to one (N, 6) tensor ``[batch_index, x, y, w, h, class]``.

    ``default_collate`` stacks the images directly into shared memory inside a worker (no extra copy when the
    batch is handed to the main process); one flat target tensor is pinned and copied to the GPU in one go.
    """
    images, targets, image_ids = zip(*batch)
    rows = []
    for batch_index, image_targets in enumerate(targets):
        image_targets = image_targets.reshape(-1, 5).float()
        rows.append(torch.cat([image_targets.new_full((image_targets.shape[0], 1), batch_index), image_targets], 1))
    return default_collate(list(images)), torch.cat(rows), list(image_ids)


def _split_flat_targets(targets: torch.Tensor, batch_size: int) -> list[torch.Tensor]:
    """Per-image (n_i, 5) tensors of a flat (N, 6) target tensor (rows are ordered by batch index)."""
    counts = torch.bincount(targets[:, 0].long(), minlength=batch_size).tolist()
    return list(targets[:, 1:].split(counts))


def _effective_cpu_count() -> int:
    """CPUs this process may actually use: affinity mask and cgroup CPU quota (containers / rented pods).

    ``os.cpu_count()`` reports the host's cores (e.g. 64-256 on an EPYC node) even when the container is limited
    to a few of them, which leads to far too many DataLoader workers and threads fighting for those few cores.
    """
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    quota = None
    try:  # cgroup v2
        value, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if value != "max":
            quota = int(value) / int(period)
    except (OSError, ValueError):
        try:  # cgroup v1
            value = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if value > 0:
                quota = value / period
        except (OSError, ValueError):
            pass
    if quota is not None:
        count = min(count, max(1, int(quota)))
    return max(1, count)


def _auto_num_workers(cpu_count: int, max_workers: int = 16) -> int:
    """One worker per usable CPU, one CPU left for the main process (CUDA launches, pinning, logging)."""
    return max(1, min(cpu_count - 1, max_workers)) if cpu_count > 1 else 0


_RGB_TO_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


def _gpu_color_jitter(images, prob=0.5, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05):
    """Per-image color jitter of a float [0, 1] batch (B, 3, H, W), applied to each image with ``prob``.

    Same ranges as ``v2.ColorJitter(0.2, 0.2, 0.2, 0.05)`` (fixed order brightness, contrast, saturation, hue).
    The hue shift is a rotation in YIQ space (one 3x3 matrix per image) instead of an RGB -> HSV round trip,
    which costs ~30 ms per 640px image on a CPU core and nothing measurable on the GPU.
    """
    batch_size, device = images.shape[0], images.device
    apply = torch.rand(batch_size, device=device) < prob

    def factor(strength):
        value = 1.0 + (torch.rand(batch_size, device=device) * 2 - 1) * strength
        return torch.where(apply, value, torch.ones_like(value)).view(-1, 1, 1, 1)

    gray_weights = _RGB_TO_YIQ[0].to(device).view(1, 3, 1, 1)
    images = (images * factor(brightness)).clamp_(0, 1)
    mean = (images * gray_weights).sum(1, keepdim=True).mean((2, 3), keepdim=True)
    images = ((images - mean) * factor(contrast) + mean).clamp_(0, 1)
    gray = (images * gray_weights).sum(1, keepdim=True)
    images = ((images - gray) * factor(saturation) + gray).clamp_(0, 1)

    angle = (torch.rand(batch_size, device=device) * 2 - 1) * hue * 2 * math.pi
    angle = torch.where(apply, angle, torch.zeros_like(angle))
    cos, sin = angle.cos(), angle.sin()
    rotation = torch.zeros(batch_size, 3, 3, device=device)
    rotation[:, 0, 0] = 1.0
    # rotation sign chosen so that a positive ``angle`` moves colors like a positive torchvision hue shift
    rotation[:, 1, 1], rotation[:, 1, 2] = cos, sin
    rotation[:, 2, 1], rotation[:, 2, 2] = -sin, cos
    to_yiq = _RGB_TO_YIQ.to(device)
    matrix = torch.linalg.inv(to_yiq) @ rotation @ to_yiq  # (B, 3, 3)
    images = torch.einsum("bij,bjhw->bihw", matrix, images)
    return images.clamp_(0, 1)


class _ImagePreprocessor:
    """uint8 batch -> normalized float batch on the device, with the optional photometric augmentations.

    Doing ``/255``, color jitter, noise and the ImageNet normalization on the GPU costs very little there and
    saves the CPU workers most of their per-pixel float work; it also cuts the host -> device copy to a quarter.
    Float batches (datasets that already normalize) are only moved to the device.
    """

    def __init__(self, device, channels_last: bool = False):
        self.device = device
        self.channels_last = channels_last
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def __call__(
        self, images: torch.Tensor, augment: bool = False, noise_prob: float = 0.15, noise_std: float = 0.02
    ) -> torch.Tensor:
        images = images.to(self.device, non_blocking=True)
        if self.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        if images.dtype != torch.uint8:
            return images
        images = images.float().div_(255.0)
        if augment:
            images = _gpu_color_jitter(images)
        if augment and noise_prob > 0:
            apply = (torch.rand(images.shape[0], 1, 1, 1, device=images.device) < noise_prob).float()
            images = images.add_(torch.randn_like(images) * (noise_std * apply)).clamp_(0.0, 1.0)
        return images.sub_(self.mean).div_(self.std)


class YOLOTrainingAugmentation:
    """Apply image and box augmentations before ImageNet normalization.

    Works on uint8 or float [0, 1] images (the torchvision v2 transforms support both; uint8 is cheaper).
    The Gaussian noise needs float pixels, so it is only applied to float images. ``photometric=False`` drops
    the color jitter and the noise; the YOLO training loop then applies both on the GPU (``_ImagePreprocessor``),
    because the hue jitter alone costs ~30 ms per 640px image on a CPU core.
    """

    def __init__(self, image_size: int, noise_prob: float = 0.15, photometric: bool = True):
        self.noise_prob = noise_prob if photometric else 0.0
        color = (
            [v2.RandomApply([v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)], p=0.5)]
            if photometric
            else []
        )
        self.transform = v2.Compose(
            [
                v2.RandomApply([v2.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1))], p=0.5),
                v2.RandomApply(
                    [
                        v2.RandomAffine(
                            degrees=5,
                            translate=(0.05, 0.05),
                            scale=(0.9, 1.1),
                            interpolation=InterpolationMode.BILINEAR,
                        )
                    ],
                    p=0.7,
                ),
                v2.RandomHorizontalFlip(p=0.5),
                *color,
                v2.SanitizeBoundingBoxes(),
            ]
        )

    def __call__(self, image: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = image.shape[-2:]
        scale = targets.new_tensor([width, height, width, height])
        boxes = tv_tensors.BoundingBoxes(targets[:, :4] * scale, format="CXCYWH", canvas_size=(height, width))
        image, target = self.transform(image, {"boxes": boxes, "labels": targets[:, 4]})
        if image.is_floating_point() and self.noise_prob > 0 and torch.rand(()) < self.noise_prob:
            image = (image + torch.randn_like(image) * 0.02).clamp(0, 1)
        height, width = image.shape[-2:]
        scale = targets.new_tensor([width, height, width, height])
        boxes = target["boxes"].as_subclass(torch.Tensor) / scale
        return image, torch.cat((boxes, target["labels"].unsqueeze(1)), dim=1)


def _xywh_to_xyxy(boxes):
    """Convert boxes from [x_center, y_center, width, height] to [x1, y1, x2, y2]."""
    x_center, y_center, box_width, box_height = boxes.unbind(dim=-1)
    half_width = box_width / 2
    half_height = box_height / 2
    return torch.stack(
        [x_center - half_width, y_center - half_height, x_center + half_width, y_center + half_height], dim=-1
    )


def _box_iou(boxes_a, boxes_b):
    """
    Compute the Intersection over Union (IoU) between two sets of boxes.
    Args:
        boxes_a: Tensor of shape (N, 4) in [x1, y1, x2, y2] format
        boxes_b: Tensor of shape (M, 4) in [x1, y1, x2, y2] format
    Returns:
        iou: Tensor of shape (N, M) containing IoU values
    """
    top_left = torch.maximum(boxes_a[..., :2], boxes_b[..., :2])
    bottom_right = torch.minimum(boxes_a[..., 2:], boxes_b[..., 2:])
    intersection = (bottom_right - top_left).clamp(min=0)
    intersection_area = intersection[..., 0] * intersection[..., 1]

    area_a = (boxes_a[..., 2] - boxes_a[..., 0]).clamp(min=0) * (boxes_a[..., 3] - boxes_a[..., 1]).clamp(min=0)
    area_b = (boxes_b[..., 2] - boxes_b[..., 0]).clamp(min=0) * (boxes_b[..., 3] - boxes_b[..., 1]).clamp(min=0)
    union = area_a + area_b - intersection_area
    return intersection_area / union.clamp(min=1e-6)


def _evaluate_validation_proxy(model, data_loader, device, distill_weight):
    """Return a lightweight validation proxy based on loss and assigned box matches."""
    model.eval()
    total_loss = torch.zeros((), device=device)
    total_detection_loss = torch.zeros((), device=device)
    total_distill_loss = torch.zeros((), device=device)
    total_matches = torch.zeros((), device=device)
    total_targets = torch.zeros((), device=device)

    with torch.no_grad():
        preprocess = _ImagePreprocessor(device)
        for images, targets, _ in data_loader:
            images = preprocess(images)
            predictions, distill_loss = model(images)
            detection_loss = compute_yolo_loss(predictions, targets, num_classes=model.num_classes, device=device)
            total_loss += (detection_loss + distill_weight * distill_loss).detach()
            total_detection_loss += detection_loss.detach()
            total_distill_loss += distill_loss.detach()

            target_maps = _build_dense_targets(predictions, targets, model.num_classes, device)
            for prediction, (_, box_target, class_target, positive_mask) in zip(predictions, target_maps):
                prediction = _reshape_yolo_prediction(prediction, model.num_classes)
                predicted_boxes = torch.sigmoid(prediction[..., :4])[positive_mask]
                target_boxes = box_target[positive_mask]
                predicted_classes = prediction[..., 5:][positive_mask].argmax(dim=-1)
                target_classes = class_target[positive_mask].argmax(dim=-1)

                total_targets += positive_mask.sum()
                if predicted_boxes.numel() == 0:
                    continue

                iou = _box_iou(_xywh_to_xyxy(predicted_boxes), _xywh_to_xyxy(target_boxes))
                total_matches += ((iou > 0.5) & (predicted_classes == target_classes)).sum()

    model.train()
    num_batches = max(len(data_loader), 1)
    match_rate = float(total_matches / total_targets.clamp(min=1.0))
    return (
        float(total_loss / num_batches),
        match_rate,
        float(total_detection_loss / num_batches),
        float(total_distill_loss / num_batches),
    )


class ModelEMA:
    """Exponential moving average of the model weights and BatchNorm statistics (as in YOLOv5 / YOLOv8).

    The decay ramps up (``decay * (1 - exp(-updates / tau))``), so the average is useful from the first epochs.
    The (frozen) teacher is not part of ``state_dict()`` and therefore not averaged.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999, tau: float = 2000.0, updates: int = 0):
        self.decay, self.tau, self.updates = decay, tau, updates
        state = model.state_dict()
        self.shadow = {k: v.detach().clone() for k, v in state.items()}
        self._float_keys = [k for k, v in self.shadow.items() if v.is_floating_point()]
        self._other_keys = [k for k in self.shadow if k not in set(self._float_keys)]
        # the state-dict tensors share storage with the live parameters, so these references stay valid
        self._source = {k: state[k] for k in self.shadow}

    @torch.no_grad()
    def update(self, model: nn.Module | None = None) -> None:
        self.updates += 1
        decay = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        ema_tensors = [self.shadow[k] for k in self._float_keys]
        torch._foreach_mul_(ema_tensors, decay)
        torch._foreach_add_(ema_tensors, [self._source[k].detach() for k in self._float_keys], alpha=1.0 - decay)
        for k in self._other_keys:  # e.g. num_batches_tracked
            self.shadow[k].copy_(self._source[k])

    def state_dict(self) -> dict:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict) -> None:
        for k, v in self.shadow.items():
            if k in state and state[k].shape == v.shape:
                v.copy_(state[k])

    @contextmanager
    def applied_to(self, model: nn.Module):
        """Temporarily put the averaged weights into ``model`` (for evaluation)."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield model
        finally:
            model.load_state_dict(backup)


@torch.no_grad()
def _evaluate(
    model,
    data_loader,
    device,
    distill_weight,
    num_classes,
    loss_type="v2",
    amp_context=None,
    compute_ap=True,
    with_teacher=True,
    nms_on_cpu=False,
    preprocess=None,
):
    """Validation loss and (optionally) AP50 / AP of the model on a detection loader.

    Returns a dict with "loss", "detection_loss", "distill_loss" and, with ``compute_ap``, "ap50" and "ap".
    AP needs the v2 box parametrization, so it is only available for ``loss_type="v2"``.
    """
    amp_context = amp_context if amp_context is not None else nullcontext()
    compute_ap = compute_ap and loss_type == "v2"
    model.eval()
    total_detection = torch.zeros((), device=device)
    total_distill = torch.zeros((), device=device)
    detections, ground_truths = [], []
    preprocess = preprocess if preprocess is not None else _ImagePreprocessor(device)

    for images, targets, _ in data_loader:
        batch_size = images.shape[0]
        images = preprocess(images)
        with amp_context:
            predictions, distill_loss = model(images, with_teacher=with_teacher)
        predictions = [p.float() for p in predictions]
        total_detection += compute_yolo_loss(
            predictions, targets, num_classes=num_classes, device=device, loss_type=loss_type
        ).detach()
        total_distill += distill_loss.detach().float()

        if compute_ap:
            detections.extend(decode_predictions(predictions, num_classes=num_classes, nms_on_cpu=nms_on_cpu))
            per_image = _split_flat_targets(targets, batch_size) if isinstance(targets, torch.Tensor) else targets
            for image_targets in per_image:
                image_targets = image_targets.reshape(-1, 5).float().cpu()
                ground_truths.append((_xywh_to_xyxy(image_targets[:, :4]), image_targets[:, 4].long()))

    model.train()
    num_batches = max(len(data_loader), 1)
    detection_loss = float(total_detection) / num_batches
    distill = float(total_distill) / num_batches
    result = {
        "loss": detection_loss + distill_weight * distill,
        "detection_loss": detection_loss,
        "distill_loss": distill,
    }
    if compute_ap:
        result.update(average_precision(detections, ground_truths, num_classes))
    return result


def _student_gflops(arch: YOLOArchConfig, num_classes: int, image_size: int) -> float:
    """Forward GFLOPs per image of the detector (counted on the meta device, takes about a second)."""
    from torch.utils.flop_counter import FlopCounterMode

    student = YOLOv8(num_classes=num_classes, arch=arch).eval().to("meta")
    images = torch.empty(1, 3, image_size, image_size, device="meta")
    with FlopCounterMode(display=False) as counter:
        student(images)
    return counter.get_total_flops() / 1e9


def _foreground_mask(targets, batch_size, height, width, device):
    """(B, 1, height, width) float mask, 1 inside any ground-truth box.

    ``targets``: per image (n, 5) normalized xywh+class tensors, or the flat (N, 6) collate output.
    """
    mask = torch.zeros(batch_size, 1, height, width, device=device)
    flat = _flatten_targets(targets, device)
    if flat is None:
        return mask
    boxes, batch_ids = flat
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    half_w, half_h = boxes[:, 2] / 2, boxes[:, 3] / 2
    in_x = (xs[None] >= (boxes[:, 0] - half_w)[:, None]) & (xs[None] <= (boxes[:, 0] + half_w)[:, None])  # (N, W)
    in_y = (ys[None] >= (boxes[:, 1] - half_h)[:, None]) & (ys[None] <= (boxes[:, 1] + half_h)[:, None])  # (N, H)
    inside = (in_y[:, :, None] & in_x[:, None, :]).float()  # (N, H, W)
    mask[:, 0].index_add_(0, batch_ids, inside)
    return mask.clamp_(max=1.0)


def _distill_weight_at(base_weight, schedule, progress, final_fraction):
    """Distillation weight at ``progress`` in [0, 1] of training: "constant", "linear" or "cosine" decay to
    ``final_fraction * base_weight``."""
    if schedule == "constant":
        return base_weight
    progress = min(max(progress, 0.0), 1.0)
    if schedule == "linear":
        factor = 1.0 - progress
    elif schedule == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"distill_schedule must be 'constant', 'linear' or 'cosine', got {schedule!r}")
    return base_weight * (final_fraction + (1.0 - final_fraction) * factor)


def _auto_distill_fraction(teacher_gflops: float, student_gflops: float, max_overhead: float = 0.5) -> float:
    """Largest batch fraction for which the teacher adds at most ``max_overhead`` to a training step.

    A training step costs about 3x the forward FLOPs of the detector (forward + backward), the teacher only
    runs forward. Cheap teachers (ViT-T/S/M) keep the whole batch; ViT-L sees roughly a fifth of it.
    """
    teacher_cost_per_image = teacher_gflops
    budget_per_image = max_overhead * 3.0 * student_gflops
    return float(min(1.0, max(budget_per_image / max(teacher_cost_per_image, 1e-9), 1.0 / 64)))


def _load_teacher_model(teacher_model_name, teacher_checkpoint_path, teacher_variant, device, **teacher_kwargs):
    if teacher_model_name.lower() == "none":
        return None

    if teacher_kwargs.get("input_norm") is None:
        # Detection data is ImageNet-normalized; in-house DINO was trained on [0, 1].
        teacher_kwargs["input_norm"] = "denormalize" if teacher_model_name.lower() == "dino" else "none"
    logger.info(f"Creating {teacher_model_name} teacher model...")
    logger.info(f"Teacher input normalization: {teacher_kwargs['input_norm']}")
    # Errors (missing / incompatible checkpoint) are raised on purpose: continuing would silently train
    # without a teacher, or worse against a randomly initialized one.
    teacher_model = create_teacher_model(
        teacher_name=teacher_model_name,
        checkpoint_path=teacher_checkpoint_path,
        variant=teacher_variant,
        **teacher_kwargs,
    )
    if teacher_model is None:
        raise RuntimeError(f"Could not create the {teacher_model_name} teacher")

    teacher_model = teacher_model.to(device)
    logger.info(f"✓ {teacher_model.model_name} teacher loaded (feature_dim={teacher_model.feature_dim})")
    return teacher_model


def _teacher_report_metadata(teacher_model_name, teacher_model):
    if teacher_model is None:
        return None

    checkpoint_path = getattr(teacher_model, "checkpoint_path", None)
    return {
        "type": teacher_model_name.lower(),
        "model_name": teacher_model.model_name,
        "source": "local_checkpoint" if checkpoint_path is not None else "downloaded",
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "random_init": bool(getattr(teacher_model, "random_init", False)),
    }


def _write_training_report(report_path: Path, report: dict) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = report_path.with_name(report_path.name + ".tmp")
    tmp_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_path.replace(report_path)


def _create_detection_loaders(data_root, config, num_workers, seed, augment=False):
    """Train / val loaders that return uint8 images (normalized on the GPU) and flat (N, 6) targets."""
    train_dataset = COCOLikeDetectionDataset(
        data_root,
        split="train",
        image_size=config.image_size,
        # geometric augmentation in the workers; color jitter and noise on the GPU (``_ImagePreprocessor``)
        yolo_transform=YOLOTrainingAugmentation(config.image_size, photometric=False) if augment else None,
        return_uint8=True,
    )
    val_dataset = COCOLikeDetectionDataset(data_root, split="val", image_size=config.image_size, return_uint8=True)
    common = {
        "batch_size": config.batch_size,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": _collate_coco_detection,
        "num_workers": num_workers,
    }
    train_loader_kwargs = {
        **common,
        "shuffle": True,
        # a constant batch shape: no extra cudnn benchmark run for the last batch, no tiny BatchNorm batch
        "drop_last": True,
        "generator": torch.Generator().manual_seed(seed),
    }
    val_loader_kwargs = {**common, "shuffle": False}
    if num_workers > 0:
        # batches are uint8 (about 1.2 MB per 640px image), so a deeper prefetch queue is cheap and absorbs
        # slow images / jitter of the shared CPU
        train_loader_kwargs.update({"prefetch_factor": 4, "persistent_workers": True})
        val_loader_kwargs.update({"prefetch_factor": 2, "persistent_workers": True})

    return DataLoader(train_dataset, **train_loader_kwargs), DataLoader(val_dataset, **val_loader_kwargs)


def _restore_training_state(model, optimizer, save_dir, start_epoch, device, ema=None, scaler=None):
    if start_epoch <= 0:
        return

    checkpoint_path = Path(save_dir) / f"epoch_{start_epoch:03d}.pth"
    assert checkpoint_path.exists(), f"Checkpoint for start_epoch={start_epoch} not found: {checkpoint_path}"
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if "optimizer_state_dict" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except ValueError:
            # e.g. checkpoints from before the optimizer used separate weight-decay groups
            logger.warning("Optimizer state does not match the current optimizer - starting it from scratch")
    else:
        logger.warning("Checkpoint has no optimizer_state_dict - resuming with fresh optimizer state")
    if ema is not None:
        if "ema_state_dict" in checkpoint:
            ema.load_state_dict(checkpoint["ema_state_dict"])
            ema.updates = int(checkpoint.get("ema_updates", 0))
        else:
            logger.warning("Checkpoint has no EMA weights - the EMA starts from the current weights")
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    logger.info(f"Resuming training from epoch {start_epoch} using checkpoint: {checkpoint_path}")


def _build_optimizer(model: nn.Module, config: YOLOConfig) -> torch.optim.Optimizer:
    """SGD with Nesterov momentum; weight decay only on conv / linear weights, not on BatchNorm and biases."""
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=config.learning_rate, momentum=0.937, nesterov=True)


def train(  # noqa: C901
    data_root: str = "./data/kaggle/coco/coco2017/",
    variant: str = "s",
    teacher_model_name: str = "none",
    teacher_checkpoint_path: str | None = None,
    teacher_variant: str = "auto",
    epochs: int = 100,
    start_epoch: int = 0,
    batch_size: int = 32,
    learning_rate: float = 1e-2,
    save_dir: str = "yolo_checkpoints",
    distill_weight: float = 0.1,
    max_steps: int = -1,
    num_workers: int | None = None,
    seed: int = 42,
    teacher_input_size: int | None = None,
    teacher_input_norm: str | None = None,
    loss_type: str = "v2",
    use_amp: bool = True,
    amp_dtype: str = "bfloat16",
    ema_decay: float = 0.9999,
    grad_clip: float = 10.0,
    eval_ap: bool = True,
    eval_ap_interval: int = 1,
    distill_batch_fraction: float | str = "auto",
    distill_loss_type: str = "cosine_mse",
    distill_schedule: str = "cosine",
    distill_final_fraction: float = 0.0,
    distill_fg_floor: float = 1.0,
    teacher_random_init: bool = False,
    eval_with_teacher: bool = True,
    nms_on_cpu: bool = False,
    augment: bool = False,
    report_path: str | None = None,
):
    """Train YOLO with flexible architecture and optional knowledge distillation.

    This implements a simplified but functional training loop that:
    - loads COCO train/val splits
    - optimizes detection loss plus optional distillation loss
    - runs validation (loss, AP50 and AP) and saves checkpoints

    Args:
        data_root: Root directory for COCO dataset
        variant: YOLO variant to train ('s', 'm', 'l', 'xl')
        teacher_model_name: 'none', 'mae', 'dino' (in-house), 'dino-v1'/'dino-v2' (official), or 'ijepa'
        teacher_checkpoint_path: Path to teacher checkpoint (if None, uses default)
        teacher_variant: 'auto' (taken from the checkpoint) or e.g. 'small', 'base'; checked only
        epochs: Number of training epochs
        start_epoch: Starting epoch for training (useful for resuming)
        batch_size: Batch size (32-64 for 30GB GPU, 4-8 for 4GB testing)
        learning_rate: Peak learning rate for the SGD optimizer
        save_dir: Directory to save model checkpoints
        distill_weight: Weight for the distillation loss term (the value at the start of training)
        distill_loss_type: "mse", "cosine" or "cosine_mse" (sum) between adapter(P4) and the layer-normed teacher tokens
        distill_schedule: "constant", "linear" or "cosine": how the distillation weight decays over the whole run
            (the detection loss should dominate at the end, the teacher is a prior and not the target)
        distill_final_fraction: Weight at the end of training as a fraction of ``distill_weight``
        distill_fg_floor: 1.0 = every cell counts equally; < 1 weights cells inside ground-truth boxes
            with 1 and background cells with this value (the mean weight is normalized to 1)
        eval_with_teacher: Run the teacher during validation to log the distillation loss (costs one teacher pass over
            the validation set per epoch). False: validation loss = detection loss, no teacher forward.
        teacher_random_init: Control experiment, the teacher has the checkpoint's architecture but random weights
        max_steps: Maximum number of training steps (default: -1, meaning no limit)
        num_workers: Number of DataLoader workers (None: one per CPU usable by this container, minus one, max 16)
        seed: Random seed for model init and data shuffling
        teacher_input_size: Resolution the teacher sees (default: the resolution it was trained at)
        teacher_input_norm: 'imagenet' normalizes [0, 1], 'none' leaves inputs unchanged,
            'denormalize' undoes ImageNet normalization. None selects 'denormalize' for in-house DINO
            and 'none' for MAE, I-JEPA and official DINO, as the detection dataset is already normalized.
        loss_type: "v2" (anchor free, CIoU, default) or "legacy" (the loss up to version 1; the head output is
            then interpreted with absolute coordinates, no AP is computed)
        use_amp: Mixed precision on CUDA (bfloat16 if supported, else float16 with loss scaling)
        amp_dtype: "bfloat16" or "float16"
        ema_decay: Decay of the weight EMA used for validation and saved with every checkpoint (0 = no EMA)
        grad_clip: Max gradient norm (0 = no clipping)
        eval_ap: Compute AP50 / AP on the validation set (costs CPU time while the GPU waits)
        eval_ap_interval: Compute AP only every N epochs (and always after the last one); the validation loss
            is still computed every epoch
        nms_on_cpu: Run validation NMS on CPU instead of the prediction device
        augment: Apply random crop, affine, horizontal flip, color jitter and noise to training images and boxes
        report_path: JSON training report path (default: ``<save_dir>/training_report.json``)
        distill_batch_fraction: Fraction of every training batch that goes through the teacher (0 < f <= 1).
            "auto" (default) picks the largest fraction for which the teacher adds at most 50% to the step
            time, judged by FLOPs: 1.0 for ViT-T/S/M teachers, less for B / L / XL. The distillation loss is a
            mean over images, so a random subset is an unbiased estimate with a (slightly) higher variance.

    The learning rate follows a cosine schedule over ``start_epoch + epochs`` epochs with a linear
    warmup of ``warmup_epochs`` (the config default is 5) at the start of the training.
    """

    # Map variant string to YOLOVariant enum
    variant_map = {
        "s": YOLOVariant.S,
        "m": YOLOVariant.M,
        "l": YOLOVariant.L,
        "xl": YOLOVariant.XL,
    }
    if variant.lower() not in variant_map:
        raise ValueError(f"Invalid variant '{variant}'. Choices: {list(variant_map.keys())}")
    yolo_variant = variant_map[variant.lower()]
    if loss_type not in ("v2", "legacy"):
        raise ValueError(f"loss_type must be 'v2' or 'legacy', got {loss_type!r}")

    torch.manual_seed(seed)

    config = YOLOConfig(
        arch=YOLOArchConfig(variant=yolo_variant),
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    device = get_device()
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.backends.cudnn.benchmark = True  # fixed input size

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # CPU budget: workers decode / augment, the main process mostly launches CUDA work. Without a limit PyTorch
    # sizes its intra-op pool by the host's core count, which oversubscribes a container's CPU quota.
    cpu_count = _effective_cpu_count()
    num_workers = _auto_num_workers(cpu_count) if num_workers is None else max(0, int(num_workers))
    torch.set_num_threads(max(1, min(8, cpu_count - num_workers)))
    logger.info(
        f"CPUs usable: {cpu_count} (os.cpu_count()={os.cpu_count()}), DataLoader workers: {num_workers}, "
        f"main-process threads: {torch.get_num_threads()}"
    )

    teacher_model = _load_teacher_model(
        teacher_model_name,
        teacher_checkpoint_path,
        teacher_variant,
        device,
        input_size=teacher_input_size,
        input_norm=teacher_input_norm,
        random_init=teacher_random_init,
    )
    train_loader, val_loader = _create_detection_loaders(data_root, config, num_workers, seed, augment=augment)
    report_output_path = Path(report_path) if report_path is not None else Path(save_dir) / "training_report.json"

    model = YOLOv8(
        num_classes=config.num_classes,
        arch=config.arch,
        teacher_model=teacher_model,
    ).to(device)
    if on_cuda:
        model = model.to(memory_format=torch.channels_last)

    # Mixed precision: bfloat16 needs no loss scaling; float16 does
    scaler, amp_context = None, nullcontext()
    if on_cuda and use_amp:
        if amp_dtype == "bfloat16" and torch.cuda.is_bf16_supported():
            amp_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            amp_context = torch.autocast(device_type="cuda", dtype=torch.float16)
            scaler = torch.amp.GradScaler("cuda")

    preprocess = _ImagePreprocessor(device, channels_last=on_cuda)

    optimizer = _build_optimizer(model, config)
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    logger.info(f"Training YOLOv8-{variant} with distillation: {teacher_model_name}")
    logger.info(f"Device: {device}, loss: {loss_type}, amp: {use_amp and on_cuda}, ema: {ema_decay}")
    logger.info(f"Config: batch_size={config.batch_size}, epochs={config.epochs}, lr={config.learning_rate}")
    logger.info(f"Training augmentation: {'enabled' if augment else 'disabled'}")

    if teacher_model is None:
        logger.info("No teacher model - training baseline YOLO")
    else:
        logger.info(f"✓ Using {teacher_model.model_name} teacher - training WITH knowledge distillation")
        logger.info("  Whether this helps must be measured (baseline run, optionally --teacher-random-init control)")

    if teacher_model is not None:
        teacher_gflops = getattr(teacher_model, "gflops", None)
        if distill_batch_fraction == "auto":
            fraction = 1.0
            if teacher_gflops is not None:
                student_gflops = _student_gflops(config.arch, config.num_classes, config.image_size)
                fraction = _auto_distill_fraction(teacher_gflops, student_gflops)
                logger.info(
                    f"Teacher {teacher_gflops:.1f} GFLOPs/image vs detector {student_gflops:.1f} (forward) -> "
                    f"the teacher sees {fraction:.0%} of every batch"
                )
        else:
            fraction = float(distill_batch_fraction)
            if not 0.0 < fraction <= 1.0:
                raise ValueError(f"distill_batch_fraction must be in (0, 1] or 'auto', got {distill_batch_fraction!r}")
        model.distill_fraction = fraction
        if distill_loss_type not in ("mse", "cosine", "cosine_mse"):
            raise ValueError(f"distill_loss_type must be 'mse', 'cosine' or 'cosine_mse', got {distill_loss_type!r}")
        model.distill_loss_type = distill_loss_type
        model.distill_fg_floor = float(distill_fg_floor)
        if not 0.0 < model.distill_fg_floor <= 1.0:
            raise ValueError(f"distill_fg_floor must be in (0, 1], got {distill_fg_floor!r}")
        _distill_weight_at(distill_weight, distill_schedule, 0.0, distill_final_fraction)  # validates the schedule

    _restore_training_state(model, optimizer, save_dir, start_epoch, device, ema=ema, scaler=scaler)

    # Closed-form cosine schedule (what CosineAnnealingLR computes), evaluated per step and independent of
    # any scheduler state, so a resumed run continues exactly where it stopped. It spans start_epoch + epochs
    # epochs; the learning rate therefore never rises again after the horizon.
    total_epochs = start_epoch + config.epochs
    steps_per_epoch = max(1, min(len(train_loader), max_steps) if max_steps > 0 else len(train_loader))
    warmup_steps = int(config.warmup_epochs * steps_per_epoch)
    report = {
        "metadata": {
            "teacher_name": teacher_model_name,
            "teacher": _teacher_report_metadata(teacher_model_name, teacher_model),
            "teacher_checkpoint_path": teacher_checkpoint_path,
            "teacher_variant": teacher_variant,
            "teacher_input_size": teacher_input_size,
            "teacher_input_norm": teacher_input_norm,
            "teacher_random_init": teacher_random_init,
            "augmentation": augment,
            "variant": variant,
            "data_root": data_root,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "seed": seed,
            "loss_type": loss_type,
            "distill_weight": distill_weight,
            "distill_loss_type": distill_loss_type,
            "distill_schedule": distill_schedule,
            "distill_final_fraction": distill_final_fraction,
            "distill_batch_fraction": distill_batch_fraction,
            "resolved_distill_batch_fraction": getattr(model, "distill_fraction", None),
            "distill_fg_floor": distill_fg_floor,
            "use_amp": use_amp,
            "amp_dtype": amp_dtype,
            "ema_decay": ema_decay,
            "grad_clip": grad_clip,
            "eval_ap": eval_ap,
            "eval_ap_interval": eval_ap_interval,
            "validation_with_teacher": eval_with_teacher,
            "nms_on_cpu": nms_on_cpu,
            "ap_enabled": eval_ap and loss_type == "v2",
            "training_dataset_samples": len(train_loader.dataset),
            "validation_dataset_samples": len(val_loader.dataset),
            "steps_per_epoch": steps_per_epoch,
            "samples_per_epoch": min(len(train_loader.dataset), steps_per_epoch * config.batch_size),
            "start_epoch": start_epoch,
            "requested_epochs": config.epochs,
            "max_steps_per_epoch": max_steps if max_steps > 0 else None,
            "num_workers": num_workers,
            "cpu_count": cpu_count,
            "total_samples_processed": 0,
        },
        "epochs": [],
    }

    def learning_rate_at(epoch: int, step_in_epoch: int) -> float:
        lr = 0.5 * config.learning_rate * (1.0 + math.cos(math.pi * epoch / max(total_epochs, 1)))
        global_step = epoch * steps_per_epoch + step_in_epoch
        if global_step < warmup_steps:
            lr *= (global_step + 1) / warmup_steps
        return lr

    for epoch_rel in range(config.epochs):
        epoch = start_epoch + epoch_rel

        model.train()
        running_loss = torch.zeros((), device=device)
        running_detection_loss = torch.zeros((), device=device)
        running_distill_loss = torch.zeros((), device=device)
        num_steps = 0
        num_samples = 0
        # time the main process spends waiting for the next batch: high = input pipeline bound
        epoch_start = time.perf_counter()
        data_wait = 0.0
        step_end = epoch_start

        for i_step, (images, targets, _) in enumerate(train_loader, start=1):
            data_wait += time.perf_counter() - step_end
            batch_size = images.shape[0]
            num_samples += batch_size
            images = preprocess(images, augment=augment)
            targets = targets.to(device, non_blocking=True)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at(epoch, i_step - 1)
            optimizer.zero_grad(set_to_none=True)

            progress = (epoch * steps_per_epoch + i_step - 1) / max(total_epochs * steps_per_epoch, 1)
            current_distill_weight = _distill_weight_at(
                distill_weight, distill_schedule, progress, distill_final_fraction
            )
            # a (nearly) zero weight, e.g. at the end of the decay, does not need the teacher forward at all
            use_teacher = teacher_model is not None and current_distill_weight > 1e-8
            fg_mask = None
            if use_teacher and distill_fg_floor < 1.0:
                fg_mask = _foreground_mask(targets, batch_size, images.shape[-2] // 16, images.shape[-1] // 16, device)
            with amp_context:
                predictions, distill_loss = model(images, with_teacher=use_teacher, fg_mask=fg_mask)
            # the loss is computed in float32
            predictions = [p.float() for p in predictions]
            detection_loss = compute_yolo_loss(
                predictions, targets, num_classes=config.num_classes, device=device, loss_type=loss_type
            )
            loss = detection_loss + current_distill_weight * distill_loss.float()

            if scaler is not None:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            if ema is not None:
                ema.update(model)

            # accumulate on the device, no host sync per step
            running_loss += loss.detach()
            running_detection_loss += detection_loss.detach()
            running_distill_loss += distill_loss.detach().float()
            num_steps += 1

            if max_steps > 0 and i_step >= max_steps:
                logger.info(f"Reached max_steps={max_steps} for epoch {epoch + 1}, stopping early.")
                break
            step_end = time.perf_counter()

        train_loss = float(running_loss) / max(num_steps, 1)  # synchronizes, so the epoch time below is real
        epoch_time = time.perf_counter() - epoch_start
        throughput = num_samples / max(epoch_time, 1e-9)
        wait_fraction = data_wait / max(epoch_time, 1e-9)
        train_detection_loss = float(running_detection_loss) / max(num_steps, 1)
        train_distill_loss = float(running_distill_loss) / max(num_steps, 1)
        report["metadata"]["total_samples_processed"] += num_samples

        # validate the averaged weights if there are any
        # the validation loss uses the weight the schedule has reached at the end of this epoch, so that val_loss
        # stays comparable to the training loss (and equals the detection loss once the weight has decayed to 0)
        val_distill_weight = _distill_weight_at(
            distill_weight, distill_schedule, (epoch + 1) / max(total_epochs, 1), distill_final_fraction
        )
        run_ap = eval_ap and ((epoch + 1) % max(1, eval_ap_interval) == 0 or epoch + 1 == total_epochs)
        eval_start = time.perf_counter()
        with ema.applied_to(model) if ema is not None else nullcontext():
            metrics = _evaluate(
                model,
                val_loader,
                device,
                val_distill_weight,
                config.num_classes,
                loss_type=loss_type,
                amp_context=amp_context,
                compute_ap=run_ap,
                with_teacher=eval_with_teacher,
                nms_on_cpu=nms_on_cpu,
                preprocess=preprocess,
            )
        eval_time = time.perf_counter() - eval_start
        val_loss = metrics["loss"]
        ap_text = f" | AP50={metrics['ap50']:.4f} AP={metrics['ap']:.4f}" if "ap" in metrics else ""

        logger.info(
            f"Epoch {epoch + 1}/{total_epochs} | "
            f"train_loss={train_loss:.4f} (det={train_detection_loss:.4f}, dist={train_distill_loss:.4f}) | "
            f"val_loss={val_loss:.4f} (det={metrics['detection_loss']:.4f}, dist={metrics['distill_loss']:.4f})"
            f"{ap_text}"
        )
        logger.info(
            f"  train {epoch_time:.0f}s, {throughput:.1f} img/s, waiting for data {wait_fraction:.0%} | "
            f"validation {eval_time:.0f}s"
        )
        if wait_fraction > 0.3:
            logger.info(
                f"  The input pipeline limits training ({num_workers} workers): try more --num-workers if CPUs "
                "are idle, or fewer / no --augment"
            )

        epoch_number = epoch + 1
        if _should_save_checkpoint(epoch_number, total_epochs):
            checkpoint = {
                "epoch": epoch_number,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "loss_type": loss_type,
                "num_classes": config.num_classes,
                "augment": augment,
            }
            if "ap" in metrics:
                checkpoint.update({"val_ap50": metrics["ap50"], "val_ap": metrics["ap"]})
            if ema is not None:
                checkpoint.update({"ema_state_dict": ema.state_dict(), "ema_updates": ema.updates})
            if scaler is not None:
                checkpoint["scaler_state_dict"] = scaler.state_dict()
            checkpoint_path = Path(save_dir) / f"epoch_{epoch_number:03d}.pth"
            tmp_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
            torch.save(checkpoint, tmp_path)
            tmp_path.replace(checkpoint_path)
            logger.info(f"Saved checkpoint: {checkpoint_path}")

        validation_metrics = {
            "loss": val_loss,
            "detection_loss": metrics["detection_loss"],
            "distill_loss": metrics["distill_loss"],
        }
        if "ap" in metrics:
            validation_metrics.update({"ap50": metrics["ap50"], "map": metrics["ap"]})
        report["epochs"].append(
            {
                "epoch": epoch_number,
                "steps": num_steps,
                "samples": num_samples,
                "timing": {
                    "train_seconds": epoch_time,
                    "images_per_second": throughput,
                    "data_wait_fraction": wait_fraction,
                    "validation_seconds": eval_time,
                },
                "train": {
                    "loss": train_loss,
                    "detection_loss": train_detection_loss,
                    "distill_loss": train_distill_loss,
                },
                "validation": validation_metrics,
            }
        )
        _write_training_report(report_output_path, report)
        logger.info(f"Updated training report: {report_output_path}")


def main():
    parser = argparse.ArgumentParser(description="Flexible YOLO with Optional Knowledge Distillation")
    parser.add_argument(
        "--data-root", type=str, default="./data/kaggle/coco/coco2017", help="Root directory for COCO dataset"
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="s",
        choices=["s", "m", "l", "xl"],
        help="YOLO variant to train: s (small), m (medium), l (large), xl (extra large)",
    )
    parser.add_argument(
        "--teacher",
        type=str,
        default="none",
        choices=["none", "mae", "dino", "dino-v1", "dino-v2", "ijepa"],
        help="Teacher: dino = in-house checkpoint; dino-v1/dino-v2 = official pretrained Hub backbone",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=str,
        default=None,
        help="In-house checkpoint (auto-detected if omitted), or official raw backbone weights (download if omitted)",
    )
    parser.add_argument(
        "--teacher-variant",
        type=str,
        default="auto",
        help="In-house: auto infers architecture. Official: small (default), base; v2 also large, giant",
    )
    parser.add_argument(
        "--teacher-input-size",
        type=int,
        default=None,
        help="Resolution the teacher sees (default: the resolution it was trained at)",
    )
    parser.add_argument(
        "--teacher-input-norm",
        type=str,
        default=None,
        choices=["imagenet", "none", "denormalize"],
        help="Teacher input transform: imagenet = normalize; none = unchanged; denormalize = undo ImageNet norm. "
        "Default: denormalize for in-house DINO; none for MAE, I-JEPA and official DINO.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--start-epoch", type=int, default=0, help="Starting epoch for training (useful for resuming)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (adjust for GPU memory)")
    parser.add_argument("--learning-rate", type=float, default=1e-2, help="Peak learning rate (SGD)")
    parser.add_argument(
        "--save-dir", type=str, default="yolo_checkpoints", help="Directory to save checkpoints and logs"
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default=None,
        help="JSON training report path (default: <save-dir>/training_report.json)",
    )
    parser.add_argument(
        "--distill-weight", type=float, default=0.1, help="Weight for knowledge distillation loss (start value)"
    )
    parser.add_argument("--distill-loss", choices=["mse", "cosine", "cosine_mse"], default="cosine_mse")
    parser.add_argument(
        "--distill-schedule",
        choices=["constant", "linear", "cosine"],
        default="cosine",
        help="Decay of the distillation weight over the run",
    )
    parser.add_argument(
        "--distill-final-fraction",
        type=float,
        default=0.0,
        help="Distillation weight at the end as a fraction of --distill-weight",
    )
    parser.add_argument(
        "--distill-fg-floor", type=float, default=1.0, help="Weight of background cells (1.0 = no foreground weighting)"
    )
    parser.add_argument(
        "--no-eval-teacher",
        action="store_true",
        help="Skip the teacher in validation (faster, the validation distillation loss is not logged)",
    )
    parser.add_argument(
        "--teacher-random-init",
        action="store_true",
        help="Control: teacher with the checkpoint's architecture but random weights",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Maximum number of training steps per epoch (default: -1 for no limit)",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="v2",
        choices=["v2", "legacy"],
        help="Detection loss: v2 (anchor free, CIoU, AP evaluation) or legacy (loss up to version 1)",
    )
    parser.add_argument("--disable-amp", action="store_true", help="Disable mixed precision on CUDA")
    parser.add_argument(
        "--amp-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"], help="Autocast dtype on CUDA"
    )
    parser.add_argument(
        "--ema-decay", type=float, default=0.9999, help="Decay of the weight EMA used for validation (0 = off)"
    )
    parser.add_argument("--grad-clip", type=float, default=10.0, help="Max gradient norm (0 = no clipping)")
    parser.add_argument(
        "--distill-batch-fraction",
        type=str,
        default="auto",
        help="Fraction of each batch the teacher sees: 'auto' (teacher at most +50%% step time) or a number in (0, 1]",
    )
    parser.add_argument("--no-eval-ap", action="store_true", help="Skip the AP computation after each epoch")
    parser.add_argument(
        "--eval-ap-interval", type=int, default=1, help="Compute AP every N epochs (and after the last epoch)"
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply random crop, affine, horizontal flip, color jitter and noise to training images",
    )
    parser.add_argument(
        "--nms-on-cpu",
        action="store_true",
        help="Run validation NMS on CPU (useful when the torchvision CUDA kernel does not support the GPU)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of DataLoader workers. Default: one per CPU usable by this container/cgroup, minus one (max 16).",
    )

    args = parser.parse_args()
    configure_logger("yolo", log_dir=args.save_dir)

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
        max_steps=args.max_steps,
        num_workers=args.num_workers,
        teacher_input_size=args.teacher_input_size,
        teacher_input_norm=args.teacher_input_norm,
        loss_type=args.loss,
        use_amp=not args.disable_amp,
        amp_dtype=args.amp_dtype,
        ema_decay=args.ema_decay,
        grad_clip=args.grad_clip,
        eval_ap=not args.no_eval_ap,
        eval_ap_interval=args.eval_ap_interval,
        nms_on_cpu=args.nms_on_cpu,
        augment=args.augment,
        distill_batch_fraction=args.distill_batch_fraction,
        distill_loss_type=args.distill_loss,
        distill_schedule=args.distill_schedule,
        distill_final_fraction=args.distill_final_fraction,
        distill_fg_floor=args.distill_fg_floor,
        teacher_random_init=args.teacher_random_init,
        eval_with_teacher=not args.no_eval_teacher,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
