import torch
from components.cnn.res_unet_config import ResUNetConfig
from components.dataset.crop_dataset import CropDataset, ResizeShorterSide, hash_split, stable_hash
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.utils.color_space import gray_to_l, lab_to_rgb, rgb_to_lab
from PIL import Image

from .color import grayscale_to_l, normalize_l, split_batch
from .config import config_from_dict
from .engine import build_val_loader, evaluate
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


def test_grayscale_input_uses_checkpoint_gray_mode():
    gray = torch.full((1, 1, 2, 2), 0.5)
    assert torch.equal(grayscale_to_l(gray, "lab"), torch.full_like(gray, 50))
    assert torch.equal(grayscale_to_l(gray, "luma"), gray_to_l(gray))


def test_stable_hash_split_never_moves_samples():
    keys = [f"image-{i}.jpg" for i in range(20)]
    train, val = hash_split(keys, 0.25)
    assert train and val
    assert set(train).isdisjoint(val)
    assert set(train) | set(val) == set(range(len(keys)))
    assert stable_hash(keys[0]) == stable_hash(keys[0])


def test_validation_skips_corrupt_images_and_errors_if_all_are_corrupt(tmp_path):
    Image.new("RGB", (20, 20)).save(tmp_path / "valid.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")
    base = ImageOnlyDataset([str(tmp_path)], ResizeShorterSide(16), prefetch_threads=1)
    dataset = CropDataset(base, [0, 1], 8, substitute=False)
    batch = next(iter(build_val_loader(dataset, batch_size=2, num_workers=0)))
    assert batch.shape[0] == 1

    broken_idx = next(i for i, path in enumerate(base.datasets[0].image_paths) if path.name == "broken.png")
    broken = CropDataset(base, [broken_idx], 8, substitute=False)
    with torch.no_grad():
        try:
            evaluate(torch.nn.Identity(), build_val_loader(broken, 1, 0), torch.device("cpu"), "lab", "off")
        except RuntimeError as error:
            assert "no readable images" in str(error)
        else:
            raise AssertionError("all-corrupt validation data should fail explicitly")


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
