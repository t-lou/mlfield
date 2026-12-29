"""Reusable YOLO CNN detector and inference decoding components."""

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision.ops import batched_nms

from components.distillation.teacher_models import TeacherModel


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
            if self.distill_loss_type == "mse":
                loss_map = (student_features - teacher_target).pow(2).mean(dim=1)
            elif self.distill_loss_type == "cosine":
                loss_map = 1.0 - F.cosine_similarity(student_features, teacher_target, dim=1, eps=1e-6)
            elif self.distill_loss_type == "cosine_mse":
                mse_loss = (student_features - teacher_target).pow(2).mean(dim=1)
                cosine_loss = 1.0 - F.cosine_similarity(student_features, teacher_target, dim=1, eps=1e-6)
                loss_map = mse_loss + cosine_loss
            else:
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


def fuse_for_inference(model: nn.Module) -> nn.Module:
    """Fold every BatchNorm into its convolution (same outputs, fewer operations), in place and for inference only.

    A fused model cannot be trained and its state dict no longer matches the checkpoints.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, ConvBlock) and isinstance(module.bn, nn.BatchNorm2d):
            module.conv, module.bn = fuse_conv_bn_eval(module.conv, module.bn), nn.Identity()
    return model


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


_BOX_BASE_CELLS = 4.0  # exp(0) * 4 cells: initial box side in cells of the respective scale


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


@torch.no_grad()
def decode_predictions(
    predictions,
    num_classes=80,
    conf_threshold=0.001,
    iou_threshold=0.6,
    max_det=100,
    pre_nms_top_k=1000,
    nms_on_cpu=False,
    return_indices=False,
):
    """Turn raw head outputs (v2 parametrization) into detections.

    Returns one ``(boxes xyxy normalized (n, 4), scores (n,), labels (n,))`` tuple per image, on the CPU.
    The score is objectness times the best class probability; NMS is applied per class.
    Set ``nms_on_cpu`` to use the CPU torchvision NMS kernel instead of the predictions' device.

    The pre-NMS top-k selection runs batched on the device; the results of the whole batch are moved to the
    CPU in one transfer at the end (instead of one blocking copy per image).

    With ``return_indices`` each tuple has a fourth entry: the index of every detection in the flattened
    concatenation of the scales, to gather further per-cell outputs (mask coefficients, keypoints).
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

    kept_boxes, kept_scores, kept_labels, kept_indices = [], [], [], []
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
        if return_indices:
            image_indices = top_index[image_index].to(keep.device)[keep]
            kept_indices.append(image_indices[kept])

    counts = [len(scores_i) for scores_i in kept_scores]
    all_boxes = torch.cat(kept_boxes).cpu().split(counts)
    all_scores = torch.cat(kept_scores).cpu().split(counts)
    all_labels = torch.cat(kept_labels).cpu().split(counts)
    if return_indices:
        return list(zip(all_boxes, all_scores, all_labels, torch.cat(kept_indices).cpu().split(counts)))
    return list(zip(all_boxes, all_scores, all_labels))
