import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.vit.deit import deit_tiny
from experiments.unlabeled_distillation import distill
from experiments.unlabeled_distillation.common import lr_at, param_groups
from experiments.unlabeled_distillation.config import DistillationConfig, load_config
from experiments.unlabeled_distillation.data import (
    BlockMaskGenerator,
    DistillTransform,
    normalize_on_device,
    split_indices,
    train_ops,
    val_ops,
    with_transform,
)
from experiments.unlabeled_distillation.distill import DistillationModel, teacher_targets
from experiments.unlabeled_distillation.fake_teacher import PATCH, TEACHER_DIM, FakeTeacher
from PIL import Image

GRID = 4
SIZE = GRID * PATCH


def _student(drop_path_rate=0.0):
    return deit_tiny(num_classes=0, distilled=False, patch_size=PATCH, base_res=SIZE, drop_path_rate=drop_path_rate)


def _model(**kwargs):
    torch.manual_seed(0)
    return DistillationModel(_student(), TEACHER_DIM, **kwargs)


def _batch(batch=2):
    torch.manual_seed(1)
    images = torch.randn(batch, 3, SIZE, SIZE)
    masks = torch.zeros(batch, GRID * GRID, dtype=torch.bool)
    masks[:, 3:7] = True
    return images, masks, torch.randn(batch, TEACHER_DIM), torch.randn(batch, GRID * GRID, TEACHER_DIM)


# ----------------------------------------------------------------------------- model
def test_encode_without_mask_matches_student_forward_features():
    model = _model().eval()
    images = _batch()[0]
    with torch.no_grad():
        torch.testing.assert_close(model.encode(images), model.student.forward_features(images))
        none_masked = torch.zeros(2, GRID * GRID, dtype=torch.bool)
        torch.testing.assert_close(model.encode(images, none_masked), model.encode(images))
        assert not torch.allclose(model.encode(images, _batch()[1]), model.encode(images))


def test_all_losses_are_finite_and_every_parameter_gets_a_gradient():
    model = _model()
    out = model(*_batch())
    assert {"loss", "token", "feature", "patch", "cos_cls", "cos_feat", "cos_patch"} <= set(out)
    assert all(torch.isfinite(v) for v in out.values())
    out["loss"].backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing  # also guarantees DDP needs no find_unused_parameters


def test_loss_is_sum_of_the_three_terms_and_weights_work():
    inputs = _batch()
    out = _model()(*inputs)
    torch.testing.assert_close(out["loss"], out["token"] + out["feature"] + out["patch"])
    weighted = _model(token_weight=0.0, feature_weight=2.0, patch_weight=0.5)(*inputs)
    assert "token" not in weighted
    torch.testing.assert_close(weighted["loss"], 2.0 * weighted["feature"] + 0.5 * weighted["patch"])


def test_masked_patch_loss_ignores_unmasked_targets_and_no_patch_weight_needs_no_masks():
    images, masks, t_cls, t_patches = _batch()
    model = _model().eval()
    base = model(images, masks, t_cls, t_patches)["patch"]
    changed = t_patches.clone()
    changed[~masks] += 100.0
    torch.testing.assert_close(model(images, masks, t_cls, changed)["patch"], base)
    everything = _model(patch_loss_on="all").eval()(images, masks, t_cls, changed)["patch"]
    assert everything > base * 10

    no_patch = _model(patch_weight=0.0)
    assert no_patch.mask_token is None and no_patch.proj_patch is None
    out = no_patch(images, None, t_cls, t_patches)
    out["loss"].backward()
    assert all(p.grad is not None for p in no_patch.parameters())


def test_loss_kinds_match_their_definitions():
    pred, target = torch.randn(5, 7), torch.randn(5, 7)
    torch.testing.assert_close(distill.distance(pred, target, "mse"), (pred - target).pow(2).mean())
    torch.testing.assert_close(
        distill.distance(pred, target, "cosine"), (1 - F.cosine_similarity(pred, target, dim=-1)).mean()
    )
    assert distill.distance(pred, target, "smooth_l1") > 0


def test_teacher_targets_resample_to_student_grid_and_normalise():
    teacher = FakeTeacher()
    images = torch.randn(2, 3, SIZE, SIZE)
    cls, patches = teacher_targets(teacher, images, (GRID, GRID), "none")
    assert cls.shape == (2, TEACHER_DIM) and patches.shape == (2, GRID * GRID, TEACHER_DIM)
    _, coarse = teacher_targets(teacher, images, (2, 2), "none")  # student grid coarser than the teacher's
    assert coarse.shape == (2, 4, TEACHER_DIM)
    cls_n, patches_n = teacher_targets(teacher, images, (GRID, GRID), "layernorm")
    torch.testing.assert_close(patches_n.mean(-1), torch.zeros(2, GRID * GRID), atol=1e-5, rtol=0)
    torch.testing.assert_close(cls_n.std(-1, unbiased=False), torch.ones(2), atol=1e-3, rtol=0)


# ----------------------------------------------------------------------------- data
def test_block_mask_generator_respects_ratio_and_shape():
    gen = BlockMaskGenerator((14, 14), min_ratio=0.1, max_ratio=0.5, min_block=4)
    ratios = []
    for _ in range(200):
        mask = gen()
        assert mask.dtype == torch.bool and mask.shape == (196,) and mask.any()
        ratios.append(mask.float().mean().item())
    assert min(ratios) >= 0.08 and max(ratios) <= 0.52
    assert 0.2 < np.mean(ratios) < 0.4
    tiny = BlockMaskGenerator((2, 2), 0.1, 0.5)
    assert all(tiny().any() for _ in range(20))


def _write_images(folder, count, size=80):
    rng = np.random.default_rng(0)
    for i in range(count):
        Image.fromarray(rng.integers(0, 255, (size, size + i % 7, 3), dtype=np.uint8)).save(folder / f"{i}.jpg")


def test_transforms_return_uint8_and_masks_and_normalisation_matches_imagenet(tmp_path):
    _write_images(tmp_path, 4)
    mask_gen = BlockMaskGenerator((GRID, GRID))
    train_tf = DistillTransform(train_ops(SIZE, "deit"), mask_gen)
    image, mask = train_tf(Image.open(tmp_path / "0.jpg").convert("RGB"))
    assert image.dtype == torch.uint8 and image.shape == (3, SIZE, SIZE) and mask.shape == (GRID * GRID,)
    assert val_ops(SIZE)(Image.open(tmp_path / "0.jpg").convert("RGB")).shape == (3, SIZE, SIZE)
    assert DistillTransform(train_ops(SIZE, "crop"))(Image.open(tmp_path / "0.jpg").convert("RGB")).dtype == torch.uint8

    mean_colour = torch.tensor([124, 116, 104], dtype=torch.uint8).view(1, 3, 1, 1).expand(1, 3, 2, 2)
    assert normalize_on_device(mean_colour, torch.device("cpu")).abs().max() < 0.03  # ~0 = what RandomErasing fills
    x = torch.randint(0, 256, (2, 3, 4, 4), dtype=torch.uint8)
    expected = (x.float() / 255 - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(1, 3, 1, 1)
    torch.testing.assert_close(normalize_on_device(x, torch.device("cpu")), expected)


def test_val_view_shares_indexes_but_not_the_transform(tmp_path):
    _write_images(tmp_path, 20)
    mask_gen = BlockMaskGenerator((GRID, GRID))
    train_tf = DistillTransform(train_ops(SIZE, "crop"), mask_gen)
    val_tf = DistillTransform(val_ops(SIZE))
    base = ImageOnlyDataset([str(tmp_path)], transform=train_tf)
    view = with_transform(base, val_tf)
    assert isinstance(base[0], tuple) and not isinstance(view[0], tuple)
    assert isinstance(base.__getitems__([0, 1])[0], tuple) and not isinstance(view.__getitems__([0, 1])[0], tuple)
    assert base.datasets[0].image_paths is view.datasets[0].image_paths and len(view) == len(base)
    train_idx, val_idx = split_indices(len(base), 5, seed=0)
    assert not set(train_idx) & set(val_idx) and len(train_idx) + len(val_idx) == len(base)
    assert split_indices(len(base), 5, seed=0) == (train_idx, val_idx)


# ----------------------------------------------------------------------------- config / schedule
def test_config_validation_legacy_keys_and_lr_scaling():
    cfg = DistillationConfig(data_dirs=["x"])
    cfg.validate()
    assert cfg.peak_lr(world_size=1) == pytest.approx(5e-4 * 128 / 512)
    assert cfg.peak_lr(world_size=4) == pytest.approx(5e-4 * 512 / 512)
    assert DistillationConfig(data_dirs=["x"], lr=1e-4).peak_lr(8) == 1e-4  # explicit absolute lr wins
    with pytest.raises(ValueError):
        DistillationConfig(data_dirs=["x"], teacher_input_size=225).validate()
    with pytest.raises(ValueError):
        DistillationConfig(data_dirs=["x"], token_weight=0, feature_weight=0, patch_weight=0).validate()
    with pytest.raises(ValueError):
        DistillationConfig(data_dirs=["x"], warmup_epochs=100).validate()


def test_load_config_maps_old_global_weight_and_rejects_typos(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"data_dirs": ["x"], "global_weight": 0.25}))
    with pytest.warns(UserWarning):
        assert load_config(str(path)).token_weight == 0.25
    path.write_text(json.dumps({"data_dirs": ["x"], "batchsize": 4}))
    with pytest.raises(ValueError, match="Unknown"):
        load_config(str(path))


def test_lr_schedule_warms_up_then_decays_to_the_floor():
    peak, floor = 1e-3, 1e-6
    assert lr_at(0, 1000, 100, peak, floor) == pytest.approx(peak / 100)
    assert lr_at(99, 1000, 100, peak, floor) == pytest.approx(peak)
    assert lr_at(100, 1000, 100, peak, floor) == pytest.approx(peak)
    assert lr_at(550, 1000, 100, peak, floor) == pytest.approx((peak + floor) / 2, rel=1e-3)
    assert lr_at(999, 1000, 100, peak, floor) == pytest.approx(floor, rel=1e-2)
    assert lr_at(5, 100, 0, peak, floor) < peak


def test_param_groups_exclude_norms_biases_and_tokens_from_weight_decay():
    model = _model()
    decay, no_decay = param_groups(model, 0.05)
    names = {id(p): n for n, p in model.named_parameters()}
    no_decay_names = {names[id(p)] for p in no_decay["params"]}
    assert {"mask_token", "student.cls_token", "student.pos_embed"} <= no_decay_names
    assert all(p.ndim >= 2 for p in decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


# ----------------------------------------------------------------------------- end to end
def test_training_run_end_to_end_on_cpu(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    _write_images(images, 48, size=80)
    monkeypatch.setattr(distill, "create_teacher_model", lambda *args, **kwargs: FakeTeacher())
    out = tmp_path / "run"
    cfg = DistillationConfig(
        data_dirs=[str(images)],
        image_size=SIZE,
        teacher="dino-v1",
        teacher_input_size=SIZE,
        student_variant="T",
        student_patch_size=PATCH,
        batch_size=8,
        grad_accum_steps=2,
        num_workers=0,
        num_epochs=2,
        warmup_epochs=1,
        val_images=4,
        log_every=1,
        save_every=1,
        amp="off",
        output_dir=str(out),
    )
    cfg.validate()
    distill.train(cfg)

    assert (out / "last.pt").exists() and (out / "epoch_001.pt").exists() and (out / "student.pt").exists()
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["val"] and "cos_patch" in rows[0]["val"]
    assert all(np.isfinite(v) for row in rows for v in row["train"].values())
    exported = torch.load(out / "student.pt", weights_only=False)
    student = _student()
    student.load_state_dict(exported["student"])  # a plain DeiT, loadable without the distillation heads

    # resume continues after the last finished epoch
    cfg.resume = str(out / "epoch_000.pt")
    cfg.num_epochs = 2
    distill.train(cfg)
    assert len((out / "metrics.jsonl").read_text().splitlines()) == 3


def test_fused_views_and_weighted_masked_mean_equal_the_straightforward_versions():
    inputs = _batch()
    fused, separate = _model(fuse_views=True).eval(), _model(fuse_views=False).eval()
    a, b = fused(*inputs), separate(*inputs)
    for key in a:
        torch.testing.assert_close(a[key], b[key], atol=1e-5, rtol=1e-5)

    pred, target = torch.randn(2, 16, 8), torch.randn(2, 16, 8)
    mask = inputs[1]
    expected = (pred[mask] - target[mask]).pow(2).mean()
    torch.testing.assert_close(distill.distance(pred, target, "mse", mask), expected)

    fused_train = _model(fuse_views=True)
    fused_train(*inputs)["loss"].backward()
    assert fused_train.mask_token.grad is not None and fused_train.mask_token.grad.abs().sum() > 0
