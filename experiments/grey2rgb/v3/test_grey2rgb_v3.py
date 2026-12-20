"""CPU tests with tiny networks and random images. The semantic teacher is replaced by a differentiable stub."""

import json
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from components.colorization.color_bins import ColorBins
from components.utils.checkpoint_io import load_checkpoint, save_checkpoint
from PIL import Image

from . import trainer as trainer_module
from .checkpoint import load_model
from .config import config_from_dict, load_config
from .losses import FlowMatchingLoss
from .model import FlowColorizer, build_model, predict

TINY_MODEL = [
    "model.base_channels=8", "model.channel_mults=[1,2,4]", "model.blocks_per_stage=1", "model.context_depth=1",
    "model.context_heads=2", "model.scene_tokens=4", "model.refine_blocks=1", "model.time_dim=16",
]  # fmt: skip


class StubTeacher:
    """Differentiable stand-in for the SSL ViT: pooled image as 'features'."""

    dim = 3

    def __init__(self, *args):
        pass

    def features(self, rgb, grad=False):
        out = F.adaptive_avg_pool2d(rgb, (4, 4))
        return out if grad else out.detach()


def make_images(folder, count=16, size=80, seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(folder / f"img_{i:03d}.png")
    return folder


def tiny_config(tmp_path, name="run", extra=()):
    data = make_images(tmp_path / "data")
    return load_config(
        overrides=[
            *TINY_MODEL, f"train.output_dir={tmp_path / name}", f"data.train_paths=[\"{data}\"]", "train.max_steps=4",
            "train.warmup_steps=1", "train.val_every=2", "train.save_every=2", "train.log_every=1", "train.amp=\"off\"",
            "data.image_size=32", "data.resize_size=40", "train.batch_size=4", "train.num_workers=0",
            "data.prefetch_threads=1", "data.val_fraction=0.25", "data.max_val_images=4", "train.preview_images=2",
            "flow.sample_steps=2", "flow.val_sample_steps=2", "flow.num_samples=2", "flow.val_sample_batches=1",
            "loss.prior_images=8", *extra,
        ]
    )  # fmt: skip


def run_trainer(cfg, monkeypatch=None, teacher=False):
    if teacher:
        monkeypatch.setattr(trainer_module, "SemanticTeacher", StubTeacher)
    trainer = trainer_module.Trainer(cfg)
    trainer.fit()
    return trainer


def records_of(path):
    return [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]


# --- config -------------------------------------------------------------------------------------------------


def test_config_defaults_round_trip_and_validation():
    cfg = load_config()
    assert cfg.version == 3 and cfg.loss.kind == "flow" and cfg.loss.perceptual_weight == 0
    assert asdict(config_from_dict(asdict(cfg))) == asdict(cfg)
    # a v3 checkpoint from before ``semantic`` / ``loss.kind`` existed still loads (missing keys = defaults)
    old = asdict(cfg)
    del old["semantic"], old["loss"]["kind"], old["loss"]["bin_weight"], old["flow"]["bin_guidance"]
    assert config_from_dict(old).loss.kind == "flow"
    for bad in ('loss.kind="nope"', "loss.bin_stride=3", "flow.bin_guidance=1.5", "loss.perceptual_weight=0.1"):
        with pytest.raises(ValueError):
            load_config(overrides=[bad])
    # the v1/v2 switch works unchanged
    assert load_config(overrides=['loss.kind="color_bins"']).loss.temperature == 0.38


# --- model and sampler --------------------------------------------------------------------------------------


def test_plain_model_is_unchanged_and_bin_model_only_adds_keys():
    plain = build_model(load_config(overrides=TINY_MODEL).model)
    cfg = load_config(overrides=[*TINY_MODEL, 'loss.kind="color_bins"'])
    binned = build_model(cfg.model, cfg.loss)
    assert set(plain.state_dict()) < set(binned.state_dict())
    assert {k for k in binned.state_dict() if k not in plain.state_dict()} <= {
        k for k in binned.state_dict() if k.startswith("aux_head.")
    }
    x, l_norm, t = torch.randn(2, 2, 32, 32), torch.randn(2, 1, 32, 32), torch.rand(2)
    assert predict(plain, x, l_norm, t)[1] == {}
    velocity, aux = predict(binned, x, l_norm, t)
    logits = aux["bins"]
    assert velocity.shape == (2, 2, 32, 32) and logits.shape == (2, ColorBins(cfg.loss.bin_size).size, 8, 8)
    assert torch.equal(logits, torch.zeros_like(logits))  # zero init: uniform distribution to start from


def peaked_colorizer(guidance, steps=4, ab=(40.0, -30.0)):
    """A model whose bin head always predicts the bin nearest to ``ab`` (and a zero velocity head)."""
    cfg = load_config(overrides=[*TINY_MODEL, 'loss.kind="color_bins"', f"flow.sample_steps={steps}",
                                 f"flow.bin_guidance={guidance}"])  # fmt: skip
    net = build_model(cfg.model, cfg.loss)
    bins = ColorBins(cfg.loss.bin_size)
    target = torch.tensor(ab).expand(1, 2)
    index = int(torch.cdist(bins.centers, target).argmin())
    with torch.no_grad():
        net.aux_head[-1].bias[index] = 20.0
    return FlowColorizer.from_config(net, cfg).eval(), bins.centers[index]


def test_guidance_zero_is_the_plain_flow_and_one_ends_on_the_bin_color():
    l_norm = torch.randn(1, 1, 32, 32)
    model, center = peaked_colorizer(0.0)
    plain = FlowColorizer(model.net, model.cfg)  # same weights, no bins: the head's output is ignored
    assert torch.equal(model.sample(l_norm, 2, seed=1), plain.sample(l_norm, 2, seed=1))

    model.cfg.bin_guidance = 1.0
    samples = model.sample(l_norm, 2, seed=1)
    expected = (center / 110).view(1, 1, 2, 1, 1).expand_as(samples)
    assert torch.allclose(samples, expected, atol=1e-3)  # whatever the noise: the last step lands on the estimate

    model.cfg.bin_guidance = 0.5
    half = model.sample(l_norm, 2, seed=1)
    assert not torch.allclose(half, samples) and not torch.allclose(half, plain.sample(l_norm, 2, seed=1))
    assert torch.isfinite(half).all() and half.abs().max() <= 1


def test_guided_velocity_stays_bounded_at_the_end_of_the_path():
    """``1 - t`` is floored at one step: a solver that evaluates t = 1 must not divide by (almost) zero."""
    model, _ = peaked_colorizer(1.0, steps=4)
    x = torch.randn(1, 2, 32, 32)
    velocity = model._velocity_fn(torch.randn(1, 1, 32, 32))(x, torch.ones(1))
    assert torch.isfinite(velocity).all() and velocity.abs().max() < 4 * (x.abs().max() + 10)


def test_guidance_shrinks_the_spread_between_samples():
    l_norm = torch.randn(1, 1, 32, 32)
    model, _ = peaked_colorizer(0.0)  # zero velocity head: with g = 0 the samples are just the noise
    spread = []
    for g in (0.0, 0.5, 1.0):
        model.cfg.bin_guidance = g
        spread.append(float(model.sample(l_norm, 4, seed=3).std(dim=0).mean()))
    assert spread[0] > spread[1] > spread[2] and spread[2] < 1e-3


# --- losses -------------------------------------------------------------------------------------------------


def loss_inputs(batch=2, size=32):
    torch.manual_seed(0)
    x1 = torch.randn(batch, 2, size, size) * 0.5
    noise = torch.randn_like(x1)
    t = torch.tensor([0.5] * batch)
    x_t = 0.5 * noise + 0.5 * x1
    return x_t, x1 - noise, t, torch.rand(batch, 1, size, size) * 100, x1 / 5 * 110, torch.rand(batch, 3, size, size)


def perceptual_value(loss, pred, x_t, t, input_l, target_ab, rgb):
    keep = loss.keep(target_ab).float()
    return loss.perceptual(loss.estimate_rgb(pred, x_t, t, input_l), t, keep, loss.teacher.features(rgb))


def test_flow_loss_value_is_independent_of_the_optional_terms():
    x_t, velocity, t, input_l, target_ab, rgb = loss_inputs()
    pred = torch.randn_like(velocity)
    plain = FlowMatchingLoss(load_config().loss)
    total, parts = plain(pred, velocity, target_ab)
    assert set(parts) == {"flow"} and torch.equal(total, plain.flow(pred, velocity, target_ab))

    cfg = load_config(overrides=['loss.kind="color_bins"', 'semantic.teacher="dino"', "loss.perceptual_weight=0.5"])
    bins = ColorBins(cfg.loss.bin_size)
    from components.colorization.color_bins import ColorBinLoss

    bin_loss = ColorBinLoss(bins, torch.ones(bins.size), 0.5, cfg.loss.bin_stride, cfg.loss.min_image_chroma)
    full = FlowMatchingLoss(cfg.loss, StubTeacher(), bin_loss)
    logits = torch.zeros(2, bins.size, 8, 8, requires_grad=True)
    pred.requires_grad_(True)
    total2, parts2 = full(
        pred, velocity, target_ab, x_t=x_t, t=t, input_l=input_l, target_rgb=rgb, aux={"bins": logits}
    )
    assert set(parts2) == {"flow", "color_ce", "perceptual"}
    assert torch.equal(full.flow(pred, velocity, target_ab), plain.flow(pred, velocity, target_ab))
    expected = parts2["flow"] + cfg.loss.bin_weight * parts2["color_ce"] + 0.5 * parts2["perceptual"]
    assert torch.allclose(total2, expected, rtol=1e-5)
    assert parts2["color_ce"] > 0 and parts2["perceptual"] > 0
    total2.backward()
    assert pred.grad.abs().sum() > 0 and logits.grad.abs().sum() > 0


def test_perceptual_term_is_weighted_by_time_and_skips_gray_images():
    x_t, velocity, _, input_l, target_ab, rgb = loss_inputs()
    cfg = load_config(overrides=['semantic.teacher="dino"', "loss.perceptual_weight=1.0"])
    loss = FlowMatchingLoss(cfg.loss, StubTeacher())
    pred = torch.randn_like(velocity)

    def perceptual(t_value, ab=target_ab):
        t = torch.full((2,), t_value)
        return float(perceptual_value(loss, pred, x_t, t, input_l, ab, rgb))

    assert perceptual(0.0) == 0.0  # pure noise input: estimate is not asked to look like the scene
    assert perceptual(0.9) > perceptual(0.3) > 0
    assert perceptual(0.9, target_ab * 0) == 0.0  # (near-)gray images carry no color signal


def test_gradient_reaches_the_prediction_only_through_the_remaining_time():
    x_t, velocity, _, input_l, target_ab, rgb = loss_inputs()
    cfg = load_config(overrides=['semantic.teacher="dino"', "loss.perceptual_weight=1.0"])
    loss = FlowMatchingLoss(cfg.loss, StubTeacher())
    pred = torch.randn_like(velocity, requires_grad=True)
    perceptual_value(loss, pred, x_t, torch.full((2,), 0.5), input_l, target_ab, rgb).backward()
    assert pred.grad.abs().sum() > 0


# --- training, checkpoints, CLIs ----------------------------------------------------------------------------


def test_plain_trainer_still_works_and_logs_flow_only(tmp_path):
    trainer = run_trainer(tiny_config(tmp_path))
    out = tmp_path / "run"
    assert trainer.step == 4 and (out / "best.pt").exists() and not (out / "color_prior.pt").exists()
    train = [r for r in records_of(out) if r["split"] == "train"]
    assert all(np.isfinite(r["loss"]) and "color_ce" not in r and "perceptual" not in r for r in train)
    model, cfg = load_model(out / "best.pt", torch.device("cpu"))
    assert isinstance(model, FlowColorizer) and model.bins is None and cfg.loss.kind == "flow"


def test_color_bins_and_teacher_end_to_end_with_resume(tmp_path, monkeypatch):
    extra = ['loss.kind="color_bins"', 'semantic.teacher="dino"', "loss.perceptual_weight=0.1", "flow.bin_guidance=0.5"]
    trainer = run_trainer(tiny_config(tmp_path, "bins", extra), monkeypatch, teacher=True)
    out = tmp_path / "bins"
    assert (out / "color_prior.pt").exists() and (out / "last.pt").exists() and (out / "best.pt").exists()
    records = records_of(out)
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"][-1]
    assert all(np.isfinite(r["loss"]) and {"flow", "color_ce", "perceptual"} <= set(r) for r in train)
    assert {"flow_loss", "delta_e", "diversity_ab", "sem_dist"} <= set(val) and np.isfinite(val["flow_loss"])
    assert any(k.startswith("aux_head.") for k in trainer.model.state_dict())

    # the checkpoint rebuilds the classifier head and the sampler uses it
    model, cfg = load_model(out / "best.pt", torch.device("cpu"))
    assert model.bins is not None and model.net.aux_head is not None and cfg.flow.bin_guidance == 0.5
    assert model.sample(torch.randn(1, 1, 32, 32), 2).shape == (2, 1, 2, 32, 32)

    # resume continues from the stored step and keeps the cached color prior
    stored = config_from_dict(load_checkpoint(out / "last.pt")["config"])
    stored.train.max_steps = 6
    prior_mtime = (out / "color_prior.pt").stat().st_mtime_ns
    monkeypatch.setattr(trainer_module, "SemanticTeacher", StubTeacher)
    resumed = trainer_module.Trainer(stored, resume=str(out / "last.pt"))
    assert resumed.step == 4
    resumed.fit()
    assert resumed.step == 6 and (out / "color_prior.pt").stat().st_mtime_ns == prior_mtime


def test_warm_start_from_v3_flow_checkpoint_into_a_color_bins_run(tmp_path):
    src = tmp_path / "flow"
    run_trainer(tiny_config(tmp_path, "flow"))
    cfg = tiny_config(tmp_path, "bins", ['loss.kind="color_bins"', f'train.init_from="{src / "best.pt"}"'])
    trainer = trainer_module.Trainer(cfg)
    assert trainer.init_loaded and not any(k.startswith("aux_head.") for k in trainer.init_loaded)  # new: trainable
    trainer.fit()
    assert trainer.step == 4


def test_old_v3_checkpoint_without_new_sections_loads(tmp_path):
    cfg = load_config(overrides=TINY_MODEL)
    net = build_model(cfg.model)
    stored = asdict(cfg)
    del stored["semantic"], stored["loss"]["kind"]
    path = tmp_path / "old.pt"
    save_checkpoint(path, stored, model=net.state_dict(), ema=net.state_dict())
    model, loaded = load_model(path, torch.device("cpu"))
    assert model.bins is None and loaded.loss.kind == "flow"


def test_evaluate_and_colorize_clis_with_bin_guidance(tmp_path, monkeypatch, capsys):
    from . import colorize, evaluate

    run_trainer(tiny_config(tmp_path, "bins", ['loss.kind="color_bins"']))
    run_trainer(tiny_config(tmp_path, "flow"))
    test_images = make_images(tmp_path / "test", count=4, size=48, seed=5)
    reports = {}
    for g in (0.0, 1.0):
        out = tmp_path / f"eval_{g}"
        monkeypatch.setattr(sys, "argv", ["evaluate", "--checkpoint", str(tmp_path / "bins" / "best.pt"), "--data",
                                          str(test_images), "--output-dir", str(out), "--num-samples", "2", "--steps",
                                          "2", "--batch-size", "2", "--bin-guidance", str(g)])  # fmt: skip
        evaluate.main()
        reports[g] = json.loads((out / "report.json").read_text())
    assert [reports[g]["bin_guidance"] for g in reports] == [0.0, 1.0]
    in_dist = {g: r["sets"]["in_dist"]["metrics"] for g, r in reports.items()}
    assert in_dist[1.0]["diversity_ab"] < in_dist[0.0]["diversity_ab"]  # guidance trades diversity for the bin colors

    # the option is refused for checkpoints without a bin head
    monkeypatch.setattr(sys, "argv", ["evaluate", "--checkpoint", str(tmp_path / "flow" / "best.pt"), "--data",
                                      str(test_images), "--output-dir", str(tmp_path / "x"), "--bin-guidance", "0.5"])  # fmt: skip
    with pytest.raises(SystemExit):
        evaluate.main()

    out = tmp_path / "colored"
    monkeypatch.setattr(sys, "argv", ["colorize", "--checkpoint", str(tmp_path / "bins" / "best.pt"), "--input",
                                      str(test_images), "--output", str(out), "--num-samples", "2", "--steps", "2",
                                      "--bin-guidance", "0.7"])  # fmt: skip
    colorize.main()
    assert len(list(out.glob("*_s0.png"))) == 4 and len(list(out.glob("*_uncertainty.png"))) == 4


# --- research measures: semantic input, REPA, CFG, x-prediction, colorfulness ---------------------------------

STRONG = [
    'semantic.teacher="dino"', "model.semantic_input=true", "loss.repa_weight=0.5", "loss.colorfulness_weight=0.5",
    "loss.perceptual_weight=0.1", 'flow.prediction="x"', "flow.cond_dropout=0.3", "flow.guidance_scale=1.5",
]  # fmt: skip


def randomize(net):
    """Zero-initialized layers would hide differences: give every parameter some value."""
    torch.manual_seed(1)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return net.eval()


def test_new_config_validation_and_defaults_are_off():
    cfg = load_config()
    assert cfg.flow.prediction == "v" and cfg.flow.cond_dropout == 0 and cfg.flow.guidance_scale == 1
    assert not cfg.model.semantic_input and cfg.loss.repa_weight == 0 and cfg.loss.colorfulness_weight == 0
    for bad in ('flow.prediction="y"', "flow.cond_dropout=1.0", "flow.guidance_scale=1.5",  # needs the null case
                "model.semantic_input=true", "loss.repa_weight=0.1", 'loss.colorfulness_mode="x"', "flow.x_floor=0"):  # fmt: skip
        with pytest.raises(ValueError):
            load_config(overrides=[bad])
    assert load_config(overrides=['semantic.teacher="dino"', *STRONG[1:]]).flow.guidance_scale == 1.5


def test_x_prediction_converts_the_clean_estimate_into_the_velocity():
    torch.manual_seed(0)
    x1, noise = torch.randn(2, 2, 8, 8), torch.randn(2, 2, 8, 8)
    t = torch.tensor([0.3, 0.7])
    x_t = (1 - t.view(-1, 1, 1, 1)) * noise + t.view(-1, 1, 1, 1) * x1

    class Perfect(torch.nn.Module):
        def forward(self, inputs, t, cond=None, null=None):
            return x1  # the network "knows" the clean image

    velocity, _ = predict(Perfect(), x_t, torch.zeros(2, 1, 8, 8), t, prediction="x")
    assert torch.allclose(velocity, x1 - noise, atol=1e-5)
    # near the end of the path the division is floored, so the velocity stays finite and bounded
    close = torch.tensor([0.999, 1.0])
    x_close = x1 + 0.01
    velocity, _ = predict(Perfect(), x_close, torch.zeros(2, 1, 8, 8), close, prediction="x", x_floor=0.05)
    assert torch.isfinite(velocity).all() and velocity.abs().max() <= (x1 - x_close).abs().max() / 0.05 + 1e-4


def test_condition_input_starts_as_a_no_op_and_the_null_case_ignores_image_and_features():
    plain = randomize(build_model(load_config(overrides=TINY_MODEL).model))
    cfg = load_config(overrides=[*TINY_MODEL, "model.cond_dim=3", "model.repa_dim=5", "flow.cond_dropout=0.1"])
    net = build_model(cfg.model, cfg.loss, cfg.flow)
    extra = {k for k in net.state_dict() if k not in plain.state_dict()}
    assert extra == {"cond_proj.0.weight", "cond_proj.0.bias", "cond_proj.1.weight", "cond_proj.1.bias",
                     "repa_head.weight", "repa_head.bias", "null_emb"}  # fmt: skip
    net.load_state_dict(plain.state_dict(), strict=False)
    net.eval()
    x, l_norm, t = torch.randn(2, 2, 32, 32), torch.randn(2, 1, 32, 32), torch.rand(2)
    cond = torch.randn(2, 3, 5, 5)  # any feature grid: it is resized to the bottleneck
    with torch.no_grad():
        reference = predict(plain, x, l_norm, t)[0]
        assert torch.equal(predict(net, x, l_norm, t, cond=cond)[0], reference)  # zero-init conv: no-op
        with pytest.raises(ValueError):
            predict(net, x, l_norm, t)  # the features are required, not silently dropped
        net.cond_proj[1].weight.normal_(0, 0.1)
        net.null_emb.normal_(0, 0.5)
        shifted = predict(net, x, l_norm, t, cond=cond)[0]
        assert not torch.allclose(shifted, reference)

        # null samples: neither the image nor the features matter, the others still depend on both
        null = torch.tensor([True, False])
        base = predict(net, x, l_norm, t, cond=cond, null=null)[0]
        other = predict(net, x, l_norm + 1, t, cond=cond * 2 + 1, null=null)[0]
        assert torch.equal(base[0], other[0]) and not torch.allclose(base[1], other[1])
        assert not torch.allclose(base[0], shifted[0])  # and the null case differs from the conditional one
    net.train()
    assert "repa" in predict(net, x, l_norm, t, cond=cond)[1]  # training only: the eval network skips the head
    assert predict(net, x, l_norm, t, cond=cond)[1]["repa"].shape == (2, 5, 8, 8)


def guided_colorizer(scale):
    cfg = load_config(overrides=[*TINY_MODEL, "model.cond_dim=3", "flow.cond_dropout=0.1", f"flow.guidance_scale={scale}",
                                 "flow.sample_steps=3"])  # fmt: skip
    net = randomize(build_model(cfg.model, cfg.loss, cfg.flow))
    return FlowColorizer.from_config(net, cfg, teacher=StubTeacher()).eval()


def test_classifier_free_guidance_extrapolates_from_the_null_velocity():
    model = guided_colorizer(1.0)
    x, l_norm, t = torch.randn(2, 2, 32, 32), torch.randn(2, 1, 32, 32), torch.full((2,), 0.4)
    cond = torch.randn(2, 3, 4, 4)
    with torch.no_grad():
        v_c = predict(model.net, x, l_norm, t, cond=cond)[0]
        v_u = predict(model.net, x, l_norm, t, cond=cond, null=torch.ones(2, dtype=torch.bool))[0]
        assert not torch.allclose(v_c, v_u)
        assert torch.allclose(model._velocity_fn(l_norm, cond)(x, t), v_c, atol=1e-5)  # w = 1: the plain call
        for w in (0.0, 2.5):
            model.cfg.guidance_scale = w
            guided = model._velocity_fn(l_norm, cond)(x, t)
            assert torch.allclose(guided, v_u + w * (v_c - v_u), atol=1e-4)
    # the scale is a pure sampling option: end to end it changes the result, the gray features are computed once
    l_small = torch.randn(1, 1, 32, 32)
    model.cfg.guidance_scale = 1.0
    plain = model.sample(l_small, 2, seed=2)
    model.cfg.guidance_scale = 3.0
    strong = model.sample(l_small, 2, seed=2)
    assert plain.shape == strong.shape == (2, 1, 2, 32, 32) and not torch.allclose(plain, strong)
    model.teacher = None
    with pytest.raises(ValueError):
        model.sample(l_small, 1)  # a model with semantic input cannot run without its teacher


def test_spatial_normalization_and_repa_loss():
    from .losses import spatial_normalize

    tokens = torch.randn(2, 6, 4, 4) * 3 + 5
    full = spatial_normalize(tokens, 1.0)
    assert torch.allclose(full.mean(dim=(2, 3)), torch.zeros(2, 6), atol=1e-5)
    assert torch.allclose(full.std(dim=(2, 3), unbiased=False), torch.ones(2, 6), atol=1e-3)
    partial = spatial_normalize(tokens, 0.7)  # keeps a share of the mean: gamma < 1 is the iREPA setting
    assert (partial.mean(dim=(2, 3)).abs() > 0.1).all()

    cfg = load_config(overrides=['semantic.teacher="dino"', "loss.repa_weight=1.0", "loss.repa_gamma=0.7"])
    loss = FlowMatchingLoss(cfg.loss, StubTeacher())
    reference = torch.randn(2, 3, 4, 4)
    keep = torch.ones(2)
    aligned = spatial_normalize(reference, 0.7).requires_grad_(True)
    assert float(loss.repa(aligned.detach(), reference, keep)) < 1e-5  # the student already matches
    assert float(loss.repa(-aligned.detach(), reference, keep)) > 1.9  # opposite direction: 1 - cos = 2
    student = torch.randn(2, 3, 2, 2, requires_grad=True)  # a different grid: resized to the teacher's
    loss.repa(student, reference, keep).backward()
    assert student.grad.abs().sum() > 0
    assert float(loss.repa(aligned.detach() + 1, reference, torch.tensor([0.0, 0.0]))) == 0.0


def test_repa_and_colorfulness_terms_are_masked_stoppable_and_logged():
    x_t, velocity, t, input_l, target_ab, rgb = loss_inputs()
    cfg = load_config(overrides=['semantic.teacher="dino"', "loss.repa_weight=1.0", "loss.colorfulness_weight=1.0"])
    loss = FlowMatchingLoss(cfg.loss, StubTeacher())
    pred = torch.randn_like(velocity)
    aux = {"repa": torch.randn(2, 3, 2, 2, requires_grad=True)}
    kwargs = {"x_t": x_t, "t": t, "input_l": input_l, "target_rgb": rgb, "aux": aux}
    total, parts = loss(pred, velocity, target_ab, **kwargs)
    assert {"repa", "colorfulness"} <= set(parts) and parts["repa"] > 0
    assert torch.allclose(total, parts["flow"] + parts["repa"] + parts["colorfulness"], rtol=1e-5)
    _, stopped = loss(pred, velocity, target_ab, **kwargs, repa_active=False)  # HASTE: alignment switched off
    assert "repa" not in stopped and "colorfulness" in stopped
    # unconditional samples train the flow only; their "colorization of this image" is not judged
    every = torch.ones(2, dtype=torch.bool)
    _, masked = loss(pred, velocity, target_ab, **kwargs, null=every)
    assert masked["repa"] == 0 and masked["colorfulness"] == 0 and masked["flow"] == parts["flow"]
    half = torch.tensor([True, False])
    _, one = loss(pred, velocity, target_ab, **kwargs, null=half)
    assert float(one["repa"]) > 0


def test_colorfulness_matches_the_metric_and_the_deficit_form_only_punishes_dull_estimates():
    from components.utils.image_metrics import colorfulness as metric

    from .losses import colorfulness

    torch.manual_seed(0)
    colored, gray = torch.rand(3, 3, 16, 16), torch.full((1, 3, 16, 16), 0.4)
    assert torch.allclose(colorfulness(colored), metric(colored), rtol=1e-4)
    assert float(colorfulness(gray)) < 0.05 and torch.isfinite(colorfulness(gray)).all()

    x_t, velocity, _, input_l, _, rgb = loss_inputs()
    deficit = FlowMatchingLoss(load_config(overrides=["loss.colorfulness_weight=1.0"]).loss)
    absolute = FlowMatchingLoss(load_config(overrides=["loss.colorfulness_weight=1.0",
                                                       'loss.colorfulness_mode="absolute"']).loss)  # fmt: skip
    keep = torch.ones(2)
    dull = torch.full((2, 3, 16, 16), 0.5)
    vivid = torch.rand(2, 3, 16, 16)
    truth = torch.rand(2, 3, 16, 16)
    one = torch.ones(2)
    assert float(deficit.colorfulness(dull, truth, one, keep)) > 0.1
    assert float(deficit.colorfulness(vivid * 0 + torch.rand(2, 3, 16, 16), truth * 0.3 + 0.35, one, keep)) == 0.0
    assert float(absolute.colorfulness(dull, truth, one, keep)) == pytest.approx(1.0, abs=1e-2)
    assert float(deficit.colorfulness(dull, truth, torch.zeros(2), keep)) == 0.0  # time weight: pure noise input
    pred = torch.randn_like(velocity, requires_grad=True)
    pred_rgb = deficit.estimate_rgb(pred, x_t * 0, torch.full((2,), 0.5), input_l)
    deficit.colorfulness(pred_rgb, rgb, torch.full((2,), 0.5), keep).backward()  # gradient reaches the network
    assert torch.isfinite(pred.grad).all()


def patch_teachers(monkeypatch):
    from . import checkpoint as checkpoint_module

    monkeypatch.setattr(trainer_module, "SemanticTeacher", StubTeacher)
    monkeypatch.setattr(checkpoint_module, "SemanticTeacher", StubTeacher)


def test_all_measures_train_resume_reload_and_sample_with_guidance(tmp_path, monkeypatch):
    patch_teachers(monkeypatch)
    extra = [*STRONG, "loss.repa_stop_step=2", 'loss.kind="color_bins"']
    trainer = run_trainer(tiny_config(tmp_path, "strong", extra))
    out = tmp_path / "strong"
    train = [r for r in records_of(out) if r["split"] == "train"]
    assert all(np.isfinite(r["loss"]) for r in train)
    assert all("repa" in r for r in train[:2]) and all("repa" not in r for r in train[2:])  # stopped after step 2
    assert all({"flow", "perceptual", "colorfulness", "color_ce"} <= set(r) for r in train)
    val = [r for r in records_of(out) if r["split"] == "val"][-1]
    assert np.isfinite(val["flow_loss"]) and {"delta_e", "diversity_ab"} <= set(val)

    stored = load_checkpoint(out / "best.pt")["config"]
    assert stored["model"]["cond_dim"] == 3 and stored["model"]["repa_dim"] == 3  # from the teacher, kept for loading
    model, cfg = load_model(out / "best.pt", torch.device("cpu"))
    assert model.teacher is not None and model.net.null_emb is not None and cfg.flow.guidance_scale == 1.5
    samples = model.sample(torch.randn(1, 1, 32, 32), 2)
    assert samples.shape == (2, 1, 2, 32, 32) and torch.isfinite(samples).all() and samples.abs().max() <= 1
    assert trainer.step == 4

    # resume keeps the architecture (the teacher size is recomputed, the stored values already agree)
    resumed_cfg = config_from_dict(load_checkpoint(out / "last.pt")["config"])
    resumed_cfg.train.max_steps = 6
    resumed = trainer_module.Trainer(resumed_cfg, resume=str(out / "last.pt"))
    resumed.fit()
    assert resumed.step == 6


def test_teacher_size_mismatch_is_reported(tmp_path, monkeypatch):
    patch_teachers(monkeypatch)
    run_trainer(tiny_config(tmp_path, "strong", ['semantic.teacher="dino"', "model.semantic_input=true"]))

    class Bigger(StubTeacher):
        dim = 7

    from . import checkpoint as checkpoint_module

    monkeypatch.setattr(checkpoint_module, "SemanticTeacher", Bigger)
    with pytest.raises(ValueError, match="does not match"):
        load_model(tmp_path / "strong" / "best.pt", torch.device("cpu"))


def test_cfg_option_of_the_clis(tmp_path, monkeypatch):
    from . import colorize, evaluate

    patch_teachers(monkeypatch)
    run_trainer(tiny_config(tmp_path, "strong", STRONG))
    run_trainer(tiny_config(tmp_path, "flow"))
    test_images = make_images(tmp_path / "test", count=4, size=48, seed=5)
    checkpoint = str(tmp_path / "strong" / "best.pt")
    reports = {}
    for w in (1.0, 3.0):
        out = tmp_path / f"eval_{w}"
        monkeypatch.setattr(sys, "argv", ["evaluate", "--checkpoint", checkpoint, "--data", str(test_images),
                                          "--output-dir", str(out), "--num-samples", "2", "--steps", "2",
                                          "--batch-size", "2", "--cfg", str(w), "--teacher-checkpoint", "x.pt"])  # fmt: skip
        evaluate.main()
        reports[w] = json.loads((out / "report.json").read_text())
    assert [reports[w]["guidance_scale"] for w in reports] == [1.0, 3.0]
    assert reports[1.0]["sets"]["in_dist"]["metrics"] != reports[3.0]["sets"]["in_dist"]["metrics"]

    monkeypatch.setattr(sys, "argv", ["evaluate", "--checkpoint", str(tmp_path / "flow" / "best.pt"), "--data",
                                      str(test_images), "--output-dir", str(tmp_path / "x"), "--cfg", "2"])  # fmt: skip
    with pytest.raises(SystemExit):
        evaluate.main()

    out = tmp_path / "colored"
    monkeypatch.setattr(sys, "argv", ["colorize", "--checkpoint", checkpoint, "--input", str(test_images), "--output",
                                      str(out), "--num-samples", "2", "--steps", "2", "--cfg", "2"])  # fmt: skip
    colorize.main()
    assert len(list(out.glob("*_s1.png"))) == 4


def test_strong_recipe_file_loads_and_turns_every_measure_on():
    from pathlib import Path

    cfg = load_config(Path(__file__).parent / "configs" / "strong.yaml", preset="tiny")
    assert cfg.model.semantic_input and cfg.flow.prediction == "x" and cfg.flow.guidance_scale > 1
    assert cfg.loss.repa_weight > 0 and cfg.loss.colorfulness_weight > 0 and cfg.loss.kind == "color_bins"
    assert 0 < cfg.loss.repa_stop_step < cfg.train.max_steps


# --- runtime and memory: the optimizations must not change any result ----------------------------------------


def test_sampling_with_cached_autocast_weights_is_identical_and_restores_the_flags():
    model = guided_colorizer(1.5)
    model.net.requires_grad_(False)  # like the EMA copy
    during = []
    forward = model.net.forward

    def spy(*args, **kwargs):
        during.append(all(p.requires_grad for p in model.net.parameters()))
        return forward(*args, **kwargs)

    model.net.forward = spy
    l_norm = torch.randn(1, 1, 32, 32)
    with torch.inference_mode():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            cached = model.sample(l_norm, 2, seed=4)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):  # the behavior before the change
            reference = model.sample(l_norm, 2, seed=4)
    assert torch.equal(cached, reference) and during and all(during)
    assert not any(p.requires_grad for p in model.net.parameters())  # restored
    model.net.null_emb.requires_grad_(True)  # a partly trainable net keeps exactly its own flags
    with torch.inference_mode():
        model.sample(l_norm, 1)
    assert [p.requires_grad for p in model.net.parameters()].count(True) == 1


def test_evaluate_samples_scores_the_target_features_once_and_gets_the_same_numbers():
    from components.colorization.color import split_batch
    from components.utils.train_utils import to_float

    from . import engine

    class Counting(StubTeacher):
        calls = 0

        def features(self, rgb, grad=False):
            Counting.calls += 1
            return super().features(rgb, grad)

    model = guided_colorizer(1.0)
    rgb = torch.rand(4, 3, 32, 32)
    loader = [(rgb * 255).to(torch.uint8)]
    metrics, _ = engine.evaluate_samples(model, loader, torch.device("cpu"), "lab", "off", 3, teacher=Counting())
    assert Counting.calls == 1 + 3  # target once, then one call per sample (before: 3 x (prediction + target))

    # the cached features give exactly the metric of the old per-sample computation
    from experiments.grey2rgb.v2.metrics import compute_metrics_v2

    input_l, _ = split_batch(to_float(loader[0], torch.device("cpu")), "lab")
    ab = torch.randn(4, 2, 32, 32) * 20
    teacher = StubTeacher()
    old = compute_metrics_v2(input_l, ab, to_float(loader[0], torch.device("cpu")), teacher)
    new = compute_metrics_v2(
        input_l,
        ab,
        to_float(loader[0], torch.device("cpu")),
        teacher,
        teacher.features(to_float(loader[0], torch.device("cpu"))),
    )
    assert all(torch.equal(old[k], new[k]) for k in old) and "sem_dist" in metrics


def test_gray_features_run_in_float32_under_autocast():
    from .model import gray_features

    seen = []

    class Spy(StubTeacher):
        def features(self, rgb, grad=False):
            seen.append(rgb.dtype)
            return super().features(rgb, grad)

    l_norm = torch.rand(2, 1, 16, 16) * 2 - 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inside = gray_features(Spy(), l_norm)
    assert seen == [torch.float32] and torch.equal(inside, gray_features(Spy(), l_norm))


def test_benchmark_tool_runs_both_scenarios_with_the_stand_in_teacher(monkeypatch, capsys):
    from . import benchmark

    common = ["--preset", "tiny", "--batch-size", "4", "--image-size", "32", "--steps", "2", "--num-samples", "2",
              "--warmup", "0", "--repeat", "1", "--amp", "off", "--teacher-size", "T",
              "--set", *TINY_MODEL, 'semantic.teacher="dino"', "model.semantic_input=true", "loss.repa_weight=0.5"]  # fmt: skip
    for scenario in ("train", "sample"):
        monkeypatch.setattr(sys, "argv", ["benchmark", "--scenario", scenario, *common])
        benchmark.main()
        result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert result["scenario"] == scenario and result["median_s"] > 0 and result["peak_mb"] > 0
    assert "checksum" in result and "images_per_s" not in result
