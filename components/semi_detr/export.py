"""ONNX export of a loaded detector: uint8 images in, raw and scored predictions out."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor, nn

from components.semi_detr.checkpoint import LoadedDetector
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.semi_detr_transform import IMAGENET_MEAN, IMAGENET_STD
from components.utils.onnx_export import OnnxModel, export_onnx
from components.vit.deformable_attention import set_deformable_impl

OUTPUT_NAMES = ("pred_logits", "pred_boxes", "scores", "labels")


class DeploymentDetector(nn.Module):
    """Detector with the preprocessing of the teacher's weak view (no flip) built in.

    Input: [B,3,S,S] uint8 RGB, already resized to S = the training image size.
    Outputs: pred_logits [B,Q,C+1]; pred_boxes [B,Q,4] normalized cxcywh; scores and labels [B,Q] =
    best foreground class per query. A pseudo label is a query with ``score > score_thr``.
    """

    def __init__(self, net: DeTrAdapter):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = (images.float() / 255 - self.mean) / self.std
        output = self.net(x)
        scores, labels = self.net.class_probs(output).max(-1)
        return output.pred_logits, output.pred_boxes, scores, labels


def export_detector_onnx(
    detector: LoadedDetector,
    path: str | Path,
    image_size: int,
    category_ids: list[int] | None = None,
    score_thr: float | None = None,
) -> Path:
    """Export with a dynamic batch axis and a fixed image size.

    The ONNX graph is traced from the pure PyTorch sampling (the hub CUDA kernel cannot be exported), so this
    explicitly sets ``deformable_impl="torch"`` on the detector.
    """
    set_deformable_impl(detector.net, "torch")
    metadata = {
        "image_size": str(image_size),
        "variant": detector.variant,
        "attention": "deformable" if detector.net.detr.deformable else "standard",
        "role": detector.role,
        "iteration": str(detector.iteration),
        "num_classes": str(detector.net.num_classes),
    }
    if category_ids is not None:
        metadata["category_ids"] = json.dumps(category_ids)
    if score_thr is not None:
        metadata["score_thr"] = str(score_thr)
    model = DeploymentDetector(detector.net).cpu()
    sample = torch.zeros(2, 3, image_size, image_size, dtype=torch.uint8)
    return export_onnx(model, (sample,), path, ["images"], list(OUTPUT_NAMES), metadata=metadata)


@torch.inference_mode()
def check_onnx_parity(detector: LoadedDetector, path: str | Path, images: Tensor) -> dict[str, float]:
    """Largest absolute difference between PyTorch and ONNX Runtime (CPU) on uint8 ``images``.

    Runs the detector on CPU, so it explicitly uses ``deformable_impl="torch"``.
    """
    set_deformable_impl(detector.net, "torch")
    model = DeploymentDetector(detector.net).cpu().eval()
    expected = dict(zip(OUTPUT_NAMES, model(images)))
    actual = OnnxModel(path)(images)
    return {
        name: float((actual[name] - expected[name]).abs().max())
        for name in OUTPUT_NAMES
        if expected[name].is_floating_point()
    }
