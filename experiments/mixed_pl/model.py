"""Detection mean teacher and fixed-resolution Mixed Pseudo Labels.

MixPL caches one previous strong-view batch on the training device. After a cache warm-up step,
each current image is mixed equally with a cached image and ceil(batch_size / 4)
four-image mosaics are added. Mosaics sample from the unmixed current/cached pool,
with replacement only when fewer than four images are available. Pseudo labels
whose box is mostly covered by random erasing are dropped before mixing.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from components.semi_detr.box_ops import cxcywh_to_xyxy, xyxy_to_cxcywh
from components.semi_detr.data_types import UnlabeledBatch
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_defs import DETRAdapter, SemiDETRConfig, Stage, Target
from torch import Tensor


class MeanTeacher(SemiDETR):
    """Detection mean teacher with empty pseudo-labeled images filtered out."""

    @torch.no_grad()
    def _pseudo_targets(self, unl: UnlabeledBatch) -> tuple[list[Target], dict[str, float | Tensor]]:
        output = self.teacher(unl.weak.images, unl.weak.masks)
        pseudo = self.pl_gen(output)
        targets = pseudo.to_targets(unl.weak.metas, unl.strong.metas)
        dropped = 0
        if unl.strong.erased is not None and any(len(target["labels"]) for target in targets):
            targets, dropped = drop_erased_targets(targets, unl.strong.erased)
        stats = {
            "erase_dropped": float(dropped),
            "pseudo_per_img": pseudo.mean_per_image,
            "pseudo_count": sum(len(scores) for scores in pseudo.scores),
            "pseudo_confidence_sum": torch.cat(pseudo.scores).sum(),
        }
        return targets, stats

    def _pseudo_losses(self, images: Tensor, masks: Tensor, targets: list[Target]) -> dict[str, Tensor]:
        valid = [i for i, target in enumerate(targets) if len(target["boxes"]) > 0]
        if not valid:
            return {"unsup_empty": images.new_zeros((), requires_grad=True)}

        if len(valid) < len(targets):
            images, masks = images[valid], masks[valid]
        output = self.student(images, masks)
        losses = self.student.criterion(output, [targets[i] for i in valid])
        return {f"unsup_{k}": self.cfg.unsup_weight * v for k, v in losses.items()}

    def unsupervised_losses(
        self, unl: UnlabeledBatch, stage: Stage
    ) -> tuple[dict[str, Tensor], dict[str, float | Tensor]]:
        targets, stats = self._pseudo_targets(unl)
        return self._pseudo_losses(unl.strong.images, unl.strong.masks, targets), stats


def _move_targets(targets: list[Target], device) -> list[Target]:
    """Copy all targets to ``device`` with one transfer per key."""
    counts = [len(target["labels"]) for target in targets]
    parts = {
        key: torch.cat([target[key].detach() for target in targets]).to(device, copy=True).split(counts)
        for key in ("boxes", "labels")
    }
    return [{"boxes": b, "labels": c} for b, c in zip(parts["boxes"], parts["labels"])]


def drop_erased_targets(targets: list[Target], erased: Tensor, max_fraction: float = 0.7) -> tuple[list[Target], int]:
    """Remove boxes with more than ``max_fraction`` of their pixels erased (MixPL, appendix).

    ``erased`` is [B,H,W]; box areas are read from its integral image, with one device->host transfer.
    """
    device = erased.device
    height, width = erased.shape[-2:]
    counts = [len(target["labels"]) for target in targets]
    batch = torch.arange(len(targets)).repeat_interleave(torch.tensor(counts)).to(device, non_blocking=True)
    boxes = torch.cat([target["boxes"] for target in targets])
    scale = torch.tensor([width, height, width, height], dtype=boxes.dtype).to(device, non_blocking=True)
    x0, y0, x1, y1 = (cxcywh_to_xyxy(boxes).clamp(0, 1) * scale).round().long().unbind(-1)
    integral = F.pad(erased.to(torch.int32).cumsum(1, dtype=torch.int32).cumsum(2, dtype=torch.int32), (1, 0, 1, 0))
    covered = integral[batch, y1, x1] - integral[batch, y0, x1] - integral[batch, y1, x0] + integral[batch, y0, x0]
    keep = (covered <= max_fraction * (x1 - x0) * (y1 - y0)).cpu()
    host = _move_targets(targets, "cpu")
    kept = [{key: value[k] for key, value in target.items()} for target, k in zip(host, keep.split(counts))]
    return _move_targets(kept, device), int((~keep).sum())


def _tiles(height: int, width: int) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) of the 2x2 mosaic grid."""
    if min(height, width) < 2:
        raise ValueError("Pseudo Mosaic requires image dimensions of at least two pixels")
    xs, ys = (0, width // 2, width), (0, height // 2, height)
    return [(xs[c], ys[r], xs[c + 1], ys[r + 1]) for r in range(2) for c in range(2)]


def _mosaic_targets(targets: list[Target], height: int, width: int) -> Target:
    boxes, labels = [], []
    for target, (x0, y0, x1, y1) in zip(targets, _tiles(height, width)):
        corners = cxcywh_to_xyxy(target["boxes"]).clamp(0, 1)
        valid = (corners[:, 2:] > corners[:, :2]).all(-1)
        scale = corners.new_tensor([(x1 - x0) / width, (y1 - y0) / height] * 2)
        offset = corners.new_tensor([x0 / width, y0 / height] * 2)
        boxes.append(xyxy_to_cxcywh(corners[valid] * scale + offset))
        labels.append(target["labels"][valid])
    return {"boxes": torch.cat(boxes), "labels": torch.cat(labels)}


def _mosaic_images(sources: tuple[Tensor, ...], selection: Tensor) -> Tensor:
    """Build all mosaics at once: [M,4] indices into the concatenation of ``sources`` -> [M,C,H,W].

    Each source batch is downscaled once per tile size (once in total for even image sizes).
    """
    channels, height, width = sources[0].shape[1:]
    selection = selection.to(sources[0].device, non_blocking=True)
    result = sources[0].new_empty(len(selection), channels, height, width)
    resized: dict[tuple[int, int], Tensor] = {}
    for tile, (x0, y0, x1, y1) in enumerate(_tiles(height, width)):
        size = (y1 - y0, x1 - x0)
        if size not in resized:
            resized[size] = torch.cat(
                [F.interpolate(s, size=size, mode="bilinear", align_corners=False) for s in sources]
            )
        result[:, :, y0:y1, x0:x1] = resized[size][selection[:, tile]]
    return result


def pseudo_mosaic(images: list[Tensor], targets: list[Target]) -> tuple[Tensor, Target]:
    """Pack four whole images into a 2x2 grid, transforming normalized cxcywh boxes."""
    if len(images) != 4 or len(targets) != 4:
        raise ValueError("Pseudo Mosaic requires exactly four images and targets")
    image = _mosaic_images((torch.stack(images),), torch.arange(4)[None])[0]
    return image, _mosaic_targets(targets, *images[0].shape[-2:])


class MixedPseudoLabels(MeanTeacher):
    """Mix current strong views with previous-iteration pseudo-labeled views."""

    def __init__(self, student: DETRAdapter, cfg: SemiDETRConfig):
        super().__init__(student, cfg)
        self._cache: tuple[Tensor, list[Target]] | None = None

    def get_extra_state(self) -> tuple[Tensor, list[Target]] | None:
        # checkpoints stay CPU-side; during training the images stay on the device
        return None if self._cache is None else (self._cache[0].cpu(), self._cache[1])

    def set_extra_state(self, state: tuple[Tensor, list[Target]] | None) -> None:
        self._cache = None if state is None else (state[0], _move_targets(state[1], "cpu"))

    @torch.no_grad()
    def _mix(self, images: Tensor, targets: list[Target]) -> tuple[Tensor, list[Target], int]:
        previous = self._cache
        if min(images.shape[-2:]) < 2:
            raise ValueError("MixPL requires image dimensions of at least two pixels")
        if previous is not None and previous[0].shape[1:] != images.shape[1:]:
            raise ValueError("MixPL requires the same fixed image size in cached and current strong views")
        device = images.device
        # box mixing runs on the CPU: a single device->host transfer instead of one sync per mosaic tile
        targets = _move_targets(targets, "cpu")
        # half precision: 2x less GPU memory and checkpoint size, error far below one uint8 step
        self._cache = (images.detach().to(torch.float16, copy=True), targets)
        if previous is None:
            return images, _move_targets(targets, device), 0
        cached_images, cached_targets = previous
        cached_images = cached_images.to(images)
        count = len(images)
        indices = torch.randperm(len(cached_images)).tolist()
        if len(indices) < count:
            indices += torch.randint(len(cached_images), (count - len(indices),)).tolist()
        picked = torch.tensor(indices[:count]).to(device, non_blocking=True)
        mixed = (images + cached_images[picked]) * 0.5
        mixed_targets = [
            {key: torch.cat([target[key], cached_targets[j][key]]) for key in ("boxes", "labels")}
            for target, j in zip(targets, indices)
        ]
        pool_targets = targets + cached_targets
        mosaic_count = (count + 3) // 4
        pool_size = len(pool_targets)
        selection = torch.stack(
            [
                torch.randperm(pool_size)[:4] if pool_size >= 4 else torch.randint(pool_size, (4,))
                for _ in range(mosaic_count)
            ]
        )
        mosaics = _mosaic_images((images, cached_images), selection)
        mixed_targets += [
            _mosaic_targets([pool_targets[j] for j in chosen], *images.shape[-2:]) for chosen in selection.tolist()
        ]
        return torch.cat([mixed, mosaics]), _move_targets(mixed_targets, device), mosaic_count

    def unsupervised_losses(
        self, unl: UnlabeledBatch, stage: Stage
    ) -> tuple[dict[str, Tensor], dict[str, float | Tensor]]:
        if unl.strong.masks.any():
            raise ValueError("MixPL requires fixed-size strong views without padding")
        targets, stats = self._pseudo_targets(unl)
        images, targets, mosaics = self._mix(unl.strong.images, targets)
        masks = torch.zeros((len(images), *images.shape[-2:]), dtype=torch.bool, device=images.device)
        stats.update(mixed_images=float(len(images)), mosaic_images=float(mosaics))
        return self._pseudo_losses(images, masks, targets), stats
