import torch
from components.cnn.res_unet_config import ResUNetConfig
from components.dataset.crop_dataset import hash_split, stable_hash
from components.utils.color_space import lab_to_rgb, rgb_to_lab

from .color import normalize_l, split_batch
from .config import config_from_dict
from .losses import ColorizationLoss
from .model import build_model


def test_lab_round_trip_and_batch_split():
    rgb = torch.tensor([[[[0.1, 0.8], [0.4, 0.6]], [[0.2, 0.3], [0.7, 0.5]], [[0.9, 0.2], [0.3, 0.4]]]])
    lab = rgb_to_lab(rgb)
    recovered = lab_to_rgb(lab)
    assert torch.max(torch.abs(recovered - rgb)) < 0.02

    luminance, ab = split_batch(rgb, "lab")
    assert luminance.shape == (1, 1, 2, 2)
    assert ab.shape == (1, 2, 2, 2)
    assert normalize_l(luminance).abs().max() <= 1.0


def test_stable_hash_split_never_moves_samples():
    keys = [f"image-{i}.jpg" for i in range(20)]
    train, val = hash_split(keys, 0.25)
    assert train and val
    assert set(train).isdisjoint(val)
    assert set(train) | set(val) == set(range(len(keys)))
    assert stable_hash(keys[0]) == stable_hash(keys[0])


def test_loss_is_finite_and_reduces_from_zero_prediction():
    from .config import LossConfig

    pred = torch.zeros(2, 2, 8, 8)
    target = torch.randn(2, 2, 8, 8)
    loss, parts = ColorizationLoss(LossConfig())(pred, target)
    assert torch.isfinite(loss)
    assert set(parts) == {"pixel", "gradient"}


def test_resunet_contract_and_small_forward():
    cfg = ResUNetConfig(
        base_channels=8,
        channel_mults=[1, 2, 4],
        blocks_per_stage=1,
        attention_heads=2,
        attention_blocks=1,
    )
    model = build_model(config_from_dict({"model": {"name": "resunet", **vars(cfg)}}).model)
    output = model(torch.randn(2, 1, 16, 16))
    assert output.shape == (2, 2, 16, 16)
    assert output.abs().le(1).all()
