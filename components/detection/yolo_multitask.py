"""YOLOv8 with optional instance-segmentation and person-pose heads on the shared backbone and neck.

``backbone``, ``neck`` and ``head`` are the modules of ``components.detection.yolo.YOLOv8``, built in the same order and
under the same names. So for one seed the detector starts from identical weights whatever the task set is, and
detection checkpoints of either class can be loaded into the other (ignoring the extra heads).

Segmentation follows YOLACT / YOLOv8-seg: prototype masks at stride 4 plus one coefficient vector per cell.
Pose follows YOLO-pose: (x, y, visibility) of 17 keypoints per cell. Both heads are instance heads on top of
detection, which is therefore always enabled.
"""

import torch
import torch.nn as nn

from components.detection.yolo import (
    _BOX_BASE_CELLS,
    ConvBlock,
    YOLOArchConfig,
    YOLOBackbone,
    YOLOHead,
    YOLONeck,
    YOLOVariant,
)

TASKS = ("det", "seg", "pose")
NUM_KEYPOINTS = 17
MASK_STRIDE = 4


def normalize_tasks(tasks) -> tuple[str, ...]:
    """Validated task tuple in canonical order; "det" is required."""
    unknown = sorted(set(tasks) - set(TASKS))
    if unknown:
        raise ValueError(f"Unknown tasks {unknown}, choose from {TASKS}")
    if "det" not in tasks:
        raise ValueError('The "det" task is required: segmentation and pose are predicted per detection')
    return tuple(task for task in TASKS if task in tasks)


def _per_scale_heads(in_channels, hidden: int, out_channels: int) -> nn.ModuleList:
    return nn.ModuleList(
        nn.Sequential(ConvBlock(c, hidden), nn.Conv2d(hidden, out_channels, kernel_size=1)) for c in in_channels
    )


class MultiTaskYOLO(nn.Module):
    def __init__(
        self,
        num_classes: int = 80,
        arch: YOLOArchConfig | None = None,
        tasks=("det",),
        num_prototypes: int = 32,
    ):
        super().__init__()
        arch = arch if arch is not None else YOLOArchConfig(variant=YOLOVariant.S)
        self.arch = arch
        self.num_classes = num_classes
        self.tasks = normalize_tasks(tasks)
        self.num_prototypes = num_prototypes

        # detector first: its random initialization must not depend on the task set
        self.backbone = YOLOBackbone(arch=arch)
        self.neck = YOLONeck(in_channels=self.backbone.out_channels)
        self.head = YOLOHead(in_channels=self.neck.out_channels, num_classes=num_classes)

        channels = self.neck.out_channels
        c3 = channels[0]
        if "seg" in self.tasks:
            self.proto = nn.Sequential(
                ConvBlock(c3, c3),
                nn.Upsample(scale_factor=2, mode="nearest"),  # stride 8 -> 4
                ConvBlock(c3, c3),
                nn.Conv2d(c3, num_prototypes, kernel_size=1),
                nn.SiLU(),
            )
            self.mask_head = _per_scale_heads(channels, max(c3 // 2, num_prototypes), num_prototypes)
        if "pose" in self.tasks:
            self.pose_head = _per_scale_heads(channels, max(c3 // 2, NUM_KEYPOINTS * 3), NUM_KEYPOINTS * 3)

    def task_parameters(self) -> list[list[nn.Parameter]]:
        """Parameter groups: [backbone + neck + detection head], then one list per extra task head."""
        groups = [[*self.backbone.parameters(), *self.neck.parameters(), *self.head.parameters()]]
        if "seg" in self.tasks:
            groups.append([*self.proto.parameters(), *self.mask_head.parameters()])
        if "pose" in self.tasks:
            groups.append(list(self.pose_head.parameters()))
        return groups

    def forward(self, x: torch.Tensor) -> dict:
        """``{"det": 3 maps}``, plus "proto" (B, P, H/4, W/4) and "coef" (3 maps) for seg, "kpt" (3 maps) for pose."""
        features = self.neck(*self.backbone(x))
        outputs = {"det": self.head(*features)}
        if "seg" in self.tasks:
            outputs["proto"] = self.proto(features[0])
            outputs["coef"] = [head(f) for head, f in zip(self.mask_head, features)]
        if "pose" in self.tasks:
            outputs["kpt"] = [head(f) for head, f in zip(self.pose_head, features)]
        return outputs


def decode_keypoint_scale(raw: torch.Tensor) -> torch.Tensor:
    """Raw pose output (B, 51, H, W) of one scale -> (B, H, W, 17, 3): image-normalized x, y and visibility logit.

    x, y are unbounded offsets from the cell centre in units of 4 cells (the box size unit of the detector), so
    that a keypoint can be anywhere relative to the cell that predicts it.
    """
    batch_size, _, height, width = raw.shape
    raw = raw.permute(0, 2, 3, 1).reshape(batch_size, height, width, NUM_KEYPOINTS, 3)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=raw.device, dtype=raw.dtype),
        torch.arange(width, device=raw.device, dtype=raw.dtype),
        indexing="ij",
    )
    x = (grid_x[..., None] + 0.5 + raw[..., 0] * _BOX_BASE_CELLS) / width
    y = (grid_y[..., None] + 0.5 + raw[..., 1] * _BOX_BASE_CELLS) / height
    return torch.stack([x, y, raw[..., 2]], dim=-1)
