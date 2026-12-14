"""Validation loop."""

import torch
from components.colorization.color import AB_SCALE, normalize_l, split_batch
from components.dataset.crop_dataset import collate_skip_broken
from components.utils.color_space import lab_to_rgb
from components.utils.train_utils import autocast, to_float
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from .metrics import compute_metrics


def build_val_loader(dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_skip_broken,
    )


@torch.inference_mode()
def evaluate(model, loader, device, gray_mode: str, amp: str, preview_path=None, preview_images: int = 8) -> dict:
    was_training = model.training
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    for i, batch in enumerate(loader):
        if batch is None:
            continue
        rgb = to_float(batch, device)
        input_l, _ = split_batch(rgb, gray_mode)
        with autocast(device, amp):
            pred = model(normalize_l(input_l))
        pred_ab = pred.float() * AB_SCALE
        for name, values in compute_metrics(input_l, pred_ab, rgb).items():
            totals[name] = totals.get(name, 0.0) + values.sum().item()
        count += rgb.shape[0]

        if i == 0 and preview_path is not None and preview_images > 0:
            n = min(preview_images, rgb.shape[0])
            gray = lab_to_rgb(torch.cat((input_l[:n], torch.zeros_like(pred_ab[:n])), dim=1))
            colored = lab_to_rgb(torch.cat((input_l[:n], pred_ab[:n]), dim=1))
            # rows: input, prediction, ground truth
            save_image(torch.cat((gray, colored, rgb[:n])), preview_path, nrow=n)
    model.train(was_training)
    if count == 0:
        raise RuntimeError("Validation dataset contains no readable images")
    return {name: total / count for name, total in totals.items()}
