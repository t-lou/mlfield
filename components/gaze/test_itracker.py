"""Shape and wiring tests of the iTracker draft (no accuracy claims)."""

import pytest
import torch

from components.gaze.itracker import ITracker, euclidean_loss, feature_map_size, mean_error_cm
from components.gaze.itracker_config import ITrackerConfig


def _inputs(batch: int, size: int, grid: int = 25, dtype=torch.float32):
    def image():
        if dtype == torch.uint8:
            return torch.randint(0, 255, (batch, 3, size, size), dtype=dtype)
        return torch.rand(batch, 3, size, size)

    return image(), image(), image(), (torch.rand(batch, grid, grid) > 0.5).float()


def test_paper_geometry():
    assert feature_map_size(224) == 12  # 12x12x64 feature map per image stream
    model = ITracker()
    assert model.eye_stream.net[4].groups == model.face_stream.net[4].groups == 2
    assert model.eye_fc[1].in_features == 2 * 64 * 12 * 12
    assert model.face_fc[1].in_features == 64 * 12 * 12
    assert model.grid_fc[1].in_features == 25 * 25
    assert model.head[0].in_features == 128 + 64 + 128 and model.head[-1].out_features == 2


def test_forward_float_and_uint8():
    model = ITracker().eval()
    assert model(*_inputs(2, 224)).shape == (2, 2)
    assert model(*_inputs(2, 224, dtype=torch.uint8)).shape == (2, 2)


def test_eye_stream_is_shared_and_eyes_are_not_swapped():
    model = ITracker(ITrackerConfig(image_size=64)).eval()
    face, left, right, grid = _inputs(2, 64)
    with torch.no_grad():
        assert not torch.allclose(model(face, left, right, grid), model(face, right, left, grid))
    assert sum(p.numel() for p in model.eye_stream.parameters()) == sum(
        p.numel() for p in model.face_stream.parameters()
    )  # same architecture, but separate weights from the face stream


def test_custom_sizes_and_too_small_image():
    cfg = ITrackerConfig(image_size=96, grid_size=13, use_lrn=False, dropout=0.1)
    assert ITracker(cfg)(*_inputs(2, 96, grid=13)).shape == (2, 2)
    with pytest.raises(ValueError):
        ITracker(ITrackerConfig(image_size=32))


def test_loss_and_error():
    pred, target = torch.tensor([[3.0, 4.0]]), torch.zeros(1, 2)
    assert euclidean_loss(pred, target).item() == pytest.approx(12.5)
    assert mean_error_cm(pred, target).item() == pytest.approx(5.0)


def test_channel_lrn_matches_torch_local_response_norm():
    import torch

    from components.gaze.itracker import ChannelLRN

    x = torch.rand(3, 24, 7, 7)
    expected = torch.nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=1.0)(x * 50)
    torch.testing.assert_close(ChannelLRN(24)(x * 50), expected, atol=1e-5, rtol=1e-5)


def test_gazetr_shapes_grid_token_and_eyes_ignored():
    from components.gaze.gazetr import GazeTR, trunk_side
    from components.gaze.gazetr_config import GazeTRConfig

    assert trunk_side(224) == 7 and trunk_side(64) == 2
    cfg = GazeTRConfig(image_size=64, depth=2, pretrained=False)
    model = GazeTR(cfg).eval()
    face = torch.randint(0, 255, (3, 3, 64, 64), dtype=torch.uint8)
    grid = torch.rand(3, 25, 25)
    out = model(face, None, None, grid)
    assert out.shape == (3, 2) and model.pos_embed.shape[1] == 1 + 1 + 4  # extra + grid + 2x2 tokens
    torch.testing.assert_close(out, model(face, torch.zeros(1), torch.zeros(1), grid))  # eyes do not matter
    out[0].sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    no_grid = GazeTR(GazeTRConfig(image_size=64, depth=1, use_grid=False, pretrained=False)).eval()
    assert no_grid(face).shape == (3, 2)
    with pytest.raises(ValueError, match="face_grid"):
        model(face)
