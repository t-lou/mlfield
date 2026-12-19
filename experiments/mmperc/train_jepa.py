from __future__ import annotations

import argparse
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from components.dataset.a2d2_dataset_unlabeled import A2D2DatasetUnlabeled
from components.definitions.mmperc_params import MmpercParams
from components.mmperc.encoder.can_encoder import CANEncoder
from components.mmperc.encoder.jepa_encoder import JEPAEncoder, LeJEPA
from components.mmperc.encoder.multi_camera_encoder import MultiCameraEncoder
from components.mmperc.encoder.point_transformer_v3 import PointTransformerV3Config
from components.mmperc.encoder.vit_camera_encoder import ViTCameraEncoder
from components.mmperc.fusion.latent_fusion import LatentFusion
from components.mmperc.model.transformer_model import (
    SMALL_GPU_PTV3_CONFIG,
    SMALL_GPU_VIT_CONFIG,
    PointTransformerBEVEncoder,
)
from components.utils.config import load_yaml
from components.utils.logger import logger
from components.utils.run import setup_run
from components.vit.vit_config import ViTConfig
from torch.utils.data import DataLoader

SENSOR_NAMES = [
    "front_center",
    "front_right",
    "front_left",
    "side_right",
    "side_left",
    "rear_center",
]


def _points_from_npz(value: dict) -> torch.Tensor:
    if "points" in value:
        points = value["points"]
    else:
        names = [name for name in ("x", "y", "z", "intensity") if name in value]
        if len(names) < 3:
            raise KeyError("Lidar archive must contain 'points' or x/y/z arrays")
        points = np.column_stack([value[name] for name in names])
    return torch.as_tensor(points, dtype=torch.float32)


def _zero_camera_tensor(ref_hw: tuple[int, int] | None = None) -> torch.Tensor:
    hw = ref_hw or (1, 1)
    return torch.zeros((3, hw[0], hw[1]), dtype=torch.float32)


def _append_sensor_sample(
    sample: dict,
    sensor_name: str,
    cameras: dict[str, list[torch.Tensor]],
    lidar_points: dict[str, list[torch.Tensor]],
    cam_meta: dict[str, list[dict[str, object]]],
    ref_hw: tuple[int, int] | None,
) -> tuple[int, int] | None:
    camera = sample.get(("camera", sensor_name))
    if camera is not None:
        camera_tensor = torch.as_tensor(camera, dtype=torch.float32).permute(2, 0, 1) / 255.0
        if ref_hw is None:
            ref_hw = camera_tensor.shape[-2:]
        cameras[sensor_name].append(camera_tensor)
    else:
        if ref_hw is None:
            ref_hw = (1, 1)
        cameras[sensor_name].append(_zero_camera_tensor(ref_hw))

    lidar = sample.get(("lidar", sensor_name))
    if lidar is not None:
        lidar_points[sensor_name].append(_points_from_npz(lidar))
    else:
        lidar_points[sensor_name].append(torch.full((1, 4), float("nan"), dtype=torch.float32))

    meta = (sample.get("cam_meta") or {}).get(sensor_name)
    if meta is None:
        meta = {
            "camera_id": sensor_name,
            "pose": np.eye(4, dtype=np.float32).reshape(-1).tolist(),
            "intrinsics": None,
            "resolution": ref_hw,
        }
    cam_meta[sensor_name].append(meta)
    return ref_hw


def ssl_collate(
    samples: list[dict],
    use_can: bool = True,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor] | None,
    dict[str, list[dict[str, object]]],
]:
    cameras: dict[str, list[torch.Tensor]] = {name: [] for name in SENSOR_NAMES}
    lidar_points: dict[str, list[torch.Tensor]] = {name: [] for name in SENSOR_NAMES}
    can_values: dict[str, list[float]] = {name: [] for name in CANEncoder.DEFAULT_KEYS}
    cam_meta: dict[str, list[dict[str, object]]] = {name: [] for name in SENSOR_NAMES}

    ref_hw: tuple[int, int] | None = None
    for sample in samples:
        for sensor_name in SENSOR_NAMES:
            ref_hw = _append_sensor_sample(sample, sensor_name, cameras, lidar_points, cam_meta, ref_hw)

        if use_can:
            can_in = sample.get("can_in")
            if can_in is None:
                raise ValueError("Missing can_in data")
            for name in CANEncoder.DEFAULT_KEYS:
                value = can_in.get(name)
                if value is None:
                    raise ValueError(f"Missing CAN value for {name}")
                can_values[name].append(float(value))

    camera_batch = {name: torch.stack(values) for name, values in cameras.items()}
    lidar_batch = {
        name: torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=float("nan"))
        for name, values in lidar_points.items()
    }
    can_batch = (
        {name: torch.tensor(values, dtype=torch.float32) for name, values in can_values.items()} if use_can else None
    )
    return lidar_batch, camera_batch, can_batch, cam_meta


def build_model(
    params: MmpercParams,
    vit_config: ViTConfig = SMALL_GPU_VIT_CONFIG,
    ptv3_config: PointTransformerV3Config = SMALL_GPU_PTV3_CONFIG,
    use_can: bool = True,
) -> LeJEPA:
    model_params = replace(params, image_scale=1.0)
    camera_encoder = MultiCameraEncoder(
        {
            name: ViTCameraEncoder(
                params=model_params,
                sensor_name=name,
                patch_size=vit_config.patch_size,
                embed_dim=vit_config.embed_dim,
                depth=vit_config.depth,
                num_heads=vit_config.num_heads,
                mlp_ratio=vit_config.mlp_ratio,
                drop_path_rate=vit_config.drop_path_rate,
                base_res=vit_config.base_res,
                attn_drop=vit_config.attn_drop,
                proj_drop=vit_config.proj_drop,
                qkv_bias=vit_config.qkv_bias,
                add_cls_token=vit_config.add_cls_token,
            )
            for name in SENSOR_NAMES
        }
    )
    lidar_encoder = PointTransformerBEVEncoder(
        params=model_params,
        sensor_names=SENSOR_NAMES,
        config=ptv3_config,
    )
    dim = params.bev_params.bev_channels
    can_encoder = CANEncoder(dim=dim) if use_can else None
    fusion = LatentFusion(
        dim=dim,
        camera_names=SENSOR_NAMES,
        camera_channels=vit_config.embed_dim,
        lidar_channels=dim,
        can_channels=dim if use_can else None,
        num_latents=32,
        num_heads=8,
        depth=2,
        share_weights=True,
    )
    encoder = JEPAEncoder(lidar_encoder, camera_encoder, fusion, can_encoder=can_encoder)
    return LeJEPA(encoder, dim=dim, sigreg_weight=0.1)


def train(params: MmpercParams, checkpoint_dir: str = "checkpoints-jepa", use_can: bool = True) -> None:
    train_config = params.train_config
    device = train_config.get_device()
    num_workers = train_config.num_workers or 0
    if num_workers < 0:
        raise ValueError("train_config.num_workers must be non-negative")
    if num_workers > 0 and train_config.prefetch_factor < 1:
        raise ValueError("train_config.prefetch_factor must be positive when num_workers is non-zero")

    dataset = A2D2DatasetUnlabeled(params=params, decode_images=True)
    loader = DataLoader(
        dataset,
        batch_size=train_config.batch_size,
        shuffle=train_config.shuffle,
        num_workers=num_workers,
        pin_memory=train_config.pin_memory and device.type == "cuda",
        persistent_workers=train_config.persistent_workers and num_workers > 0,
        prefetch_factor=train_config.prefetch_factor if num_workers > 0 else None,
        collate_fn=partial(ssl_collate, use_can=use_can),
    )
    model = build_model(params, use_can=use_can).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    os.makedirs(checkpoint_dir, exist_ok=True)

    metric_names = ("loss", "prediction_loss", "sigreg_loss")
    for epoch in range(train_config.num_epoch):
        model.train()
        batches = 0
        epoch_totals = torch.zeros(len(metric_names), device=device)
        for lidar_points, camera_images, can_values, cam_meta in loader:
            lidar_points = {name: value.to(device, non_blocking=True) for name, value in lidar_points.items()}
            camera_images = {name: value.to(device, non_blocking=True) for name, value in camera_images.items()}
            if can_values is not None:
                can_values = {name: value.to(device, non_blocking=True) for name, value in can_values.items()}
            cam_meta = {name: [meta for meta in values] for name, values in cam_meta.items()}
            output = model(lidar_points, camera_images, cam_meta=cam_meta, can_tokens=can_values, mask_ratio=0.5)
            optimizer.zero_grad(set_to_none=True)
            output["loss"].backward()
            optimizer.step()
            batches += 1
            epoch_totals.add_(torch.stack([output[name].detach() for name in metric_names]))

        if batches == 0:
            raise RuntimeError("The training DataLoader produced no batches")
        epoch_values = (epoch_totals / batches).cpu().tolist()
        epoch_means = dict(zip(metric_names, epoch_values, strict=True))

        logger.info(
            f"epoch={epoch} loss={epoch_means['loss']:.4f} "
            f"prediction={epoch_means['prediction_loss']:.4f} "
            f"sigreg={epoch_means['sigreg_loss']:.4f}"
        )
        torch.save(model.state_dict(), Path(checkpoint_dir) / f"lejepa_epoch_{epoch:04d}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal LeJEPA pretraining")
    parser.add_argument(
        "--path-config",
        type=str,
        default="./experiments/mmperc/mmperc_config.yaml",
        help="Path to MMPERC config YAML",
    )
    parser.add_argument("--checkpoint-dir", default="checkpoints-jepa")
    parser.add_argument("--no-can", action="store_true", help="Train without CAN signals")
    args = parser.parse_args()
    cfg = load_yaml(Path(args.path_config), MmpercParams)
    setup_run("mmperc_jepa_train", args.checkpoint_dir, cfg)
    train(cfg, checkpoint_dir=args.checkpoint_dir, use_can=not args.no_can)
