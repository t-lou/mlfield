import json
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from components.cnn.context_unet import ContextUNet
from components.utils.checkpoint_io import save_checkpoint
from PIL import Image

from experiments.grey2rgb.v1.config import config_from_dict as v1_config_from_dict
from experiments.grey2rgb.v1.model import build_model as build_v1_model

from .augment import LuminanceAugment
from .checkpoint import load_model, load_pretrained
from .compare import paired_bootstrap, verdict
from .config import AugmentConfig, config_from_dict, load_config, save_config
from .losses import ColorizationLossV2
from .metrics import compute_metrics_v2
from .model import build_model
from .pretrain import block_mask


class StubTeacher:
    """Differentiable stand-in for the SSL ViT: 3-channel pooled image as 'features'."""

    dim = 3

    def features(self, rgb, grad=False):
        out = F.adaptive_avg_pool2d(rgb, (4, 4))
        return out if grad else out.detach()


TINY = {
    "model": {"base_channels": 8, "channel_mults": [1, 2, 4], "blocks_per_stage": 1, "context_depth": 1,
              "context_heads": 2, "scene_tokens": 4, "refine_blocks": 1},
}  # fmt: skip


def make_images(folder, count=16, size=80, seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        base = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        Image.fromarray(base).save(folder / f"img_{i:03d}.png")
    return folder


def tiny_overrides(output_dir, extra=()):
    return [
        f"train.output_dir={output_dir}", "train.max_steps=4", "train.warmup_steps=1", "train.val_every=2",
        "train.save_every=2", "train.log_every=1", "train.amp=\"off\"", "data.image_size=32", "data.resize_size=40",
        "train.batch_size=4", "train.num_workers=0", "data.prefetch_threads=1", "data.val_fraction=0.25",
        "data.max_val_images=4", "train.preview_images=2", *extra,
    ]  # fmt: skip


def tiny_config(tmp_path, name="run", extra=(), base=None):
    return load_config(overrides=tiny_overrides(tmp_path / name, extra), base={**TINY, **(base or {})})


# --- config -------------------------------------------------------------------------------------------------


def test_config_round_trip_and_unknown_key():
    cfg = load_config(preset="tiny", overrides=["loss.distill_weight=0", "augment.enabled=true"])
    again = config_from_dict(asdict(cfg))
    assert asdict(again) == asdict(cfg) and cfg.version == 2 and cfg.model.context_depth == 2
    predefined = load_config("experiments/grey2rgb/v2/configs/full.yaml")
    assert predefined.model.name == "ctxunet"
    assert predefined.model.context_depth == 6
    with pytest.raises(KeyError):
        load_config(overrides=["model.nope=1"])


def test_missing_yaml_creates_default_and_save_round_trip(tmp_path):
    path = tmp_path / "missing.yaml"
    cfg = load_config(str(path))
    assert path.exists()
    saved = tmp_path / "saved.yaml"
    save_config(cfg, saved)
    again = load_config(str(saved))
    assert asdict(again) == asdict(cfg)


def test_semantic_losses_require_teacher():
    with pytest.raises(ValueError):
        load_config(overrides=["loss.perceptual_weight=0.1"])
    with pytest.raises(ValueError):
        load_config(overrides=['semantic.teacher="dino"', "loss.distill_weight=0.1", 'model.name="resunet"'])


# --- augment ------------------------------------------------------------------------------------------------


def test_augment_identity_when_disabled_and_deterministic_when_enabled():
    x = torch.rand(6, 1, 16, 16) * 2 - 1
    assert LuminanceAugment(AugmentConfig(enabled=False), 1)(x, 0) is x
    aug = LuminanceAugment(AugmentConfig(enabled=True, prob=1.0), seed=3)
    a, b, c = aug(x, 5), aug(x, 5), aug(x, 6)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.shape == x.shape and a.min() >= -1 and a.max() <= 1 and not torch.allclose(a, x)
    assert torch.allclose(LuminanceAugment(AugmentConfig(enabled=True, prob=0.0), 3)(x, 0), x, atol=1e-6)


# --- loss and metrics ---------------------------------------------------------------------------------------


def loss_inputs(batch=2, size=16):
    torch.manual_seed(0)
    return (torch.rand(batch, 1, size, size) * 100, torch.randn(batch, 2, size, size) * 30,
            torch.rand(batch, 3, size, size))  # fmt: skip


def test_v2_loss_equals_v1_loss_without_semantic_terms_and_has_gradients_with_them():
    input_l, target_ab, rgb = loss_inputs()
    pred = torch.zeros(2, 2, 16, 16, requires_grad=True)
    plain = ColorizationLossV2(load_config().loss)
    total, parts = plain(pred, target_ab, input_l, rgb)
    assert set(parts) == {"pixel", "gradient"}

    cfg = load_config(overrides=['semantic.teacher="dino"', "loss.perceptual_weight=0.5", "loss.distill_weight=0.5"])
    loss = ColorizationLossV2(cfg.loss, StubTeacher())
    semantic = torch.randn(2, 3, 4, 4, requires_grad=True)
    total2, parts2 = loss(pred, target_ab, input_l, rgb, {"semantic": semantic})
    assert set(parts2) == {"pixel", "gradient", "perceptual", "distill"} and total2 > total
    total2.backward()
    assert pred.grad.abs().sum() > 0 and semantic.grad.abs().sum() > 0


def test_semantic_terms_skip_gray_images():
    input_l, target_ab, rgb = loss_inputs()
    cfg = load_config(overrides=['semantic.teacher="dino"', "loss.perceptual_weight=1.0"])
    _, parts = ColorizationLossV2(cfg.loss, StubTeacher())(torch.zeros(2, 2, 16, 16), target_ab * 0, input_l, rgb)
    assert parts["perceptual"] == 0  # every image counts as gray: nothing to learn


def test_metrics_v2_keys_and_ranges():
    input_l, target_ab, rgb = loss_inputs()
    metrics = compute_metrics_v2(input_l, target_ab, rgb, StubTeacher())
    assert {"delta_e", "gross_error", "sem_dist", "gray_delta_e"} <= set(metrics)
    assert all(v.shape == (2,) for v in metrics.values())
    assert ((metrics["gross_error"] >= 0) & (metrics["gross_error"] <= 1)).all()


# --- checkpoints --------------------------------------------------------------------------------------------


def test_load_model_dispatches_v1_and_v2_and_warm_start(tmp_path):
    v1_cfg = v1_config_from_dict({"model": {"base_channels": 8, "channel_mults": [1, 2, 4], "blocks_per_stage": 1,
                                            "attention_heads": 2, "attention_blocks": 1}})  # fmt: skip
    v1_model = build_v1_model(v1_cfg.model)
    for p in v1_model.parameters():
        torch.nn.init.normal_(p, std=0.1) if p.ndim > 1 else None
    v1_path = tmp_path / "v1.pt"
    save_checkpoint(v1_path, asdict(v1_cfg), model=v1_model.state_dict(), ema=v1_model.state_dict())

    loaded, cfg = load_model(v1_path, torch.device("cpu"))
    assert type(loaded).__name__ == "ResUNet" and not hasattr(cfg, "version")

    v2_cfg = tiny_config(tmp_path)
    v2_model = build_model(v2_cfg.model)
    report = load_pretrained(v2_model, v1_path)
    assert "stem.weight" in report["loaded"] and any(k.startswith("middle.1") for k in report["ignored"])
    assert any(k.startswith("context.") for k in report["new"]) and not any(
        k.startswith("context.") for k in report["loaded"]
    )

    v2_path = tmp_path / "v2.pt"
    save_checkpoint(v2_path, asdict(v2_cfg), model=v2_model.state_dict(), ema=v2_model.state_dict())
    reloaded, cfg2 = load_model(v2_path, torch.device("cpu"))
    assert isinstance(reloaded, ContextUNet) and cfg2.version == 2


def test_pretrain_checkpoint_skips_one_channel_head(tmp_path):
    cfg = tiny_config(tmp_path)
    body = build_model(cfg.model, out_channels=1)
    path = tmp_path / "pre.pt"
    save_checkpoint(path, asdict(cfg), model=body.state_dict(), ema=body.state_dict())
    report = load_pretrained(build_model(cfg.model), path)
    assert (
        "head.2.weight" in report["ignored"]
        and "head.2.weight" in report["new"]
        and "head.0.weight" in report["loaded"]
    )


def test_block_mask_ratio_and_size_check():
    mask = block_mask((4, 1, 32, 32), 8, 0.5, torch.Generator().manual_seed(0), "cpu")
    assert mask.shape == (4, 1, 32, 32) and 0.2 < mask.mean() < 0.8
    with pytest.raises(ValueError):
        block_mask((1, 1, 30, 30), 8, 0.5, torch.Generator(), "cpu")


# --- compare ------------------------------------------------------------------------------------------------


def test_compare_bootstrap_and_verdict():
    low, high = paired_bootstrap(np.full(50, -0.5))
    assert high < 0 and verdict("delta_e", low, high) == "better" and verdict("psnr", low, high) == "WORSE"
    assert verdict("delta_e", -1.0, 1.0) == "n.s."


# --- end to end ---------------------------------------------------------------------------------------------


def run_trainer(cfg, monkeypatch=None, teacher=False):
    from . import trainer as trainer_module

    if teacher:
        monkeypatch.setattr(trainer_module, "SemanticTeacher", lambda cfg_, device: StubTeacher())
    trainer = trainer_module.Trainer(cfg)
    trainer.fit()
    return trainer


def test_trainer_end_to_end_with_all_features_and_resume(tmp_path, monkeypatch):
    data = make_images(tmp_path / "data")
    extra = [f"data.train_paths=[\"{data}\"]", "augment.enabled=true", "semantic.teacher=\"dino\"",
             "loss.perceptual_weight=0.1", "loss.distill_weight=0.2", "train.freeze_init_steps=2",
             "train.init_lr_mult=0.5"]  # fmt: skip
    # warm start source: a v2 model of the same shape
    cfg0 = tiny_config(tmp_path, "src", extra=[f'data.train_paths=["{data}"]'])
    src = build_model(cfg0.model)
    for p in src.parameters():
        torch.nn.init.normal_(p, std=0.05)
    src_path = tmp_path / "src.pt"
    save_checkpoint(src_path, asdict(cfg0), model=src.state_dict(), ema=src.state_dict())

    cfg = tiny_config(tmp_path, "full", extra=extra + [f'train.init_from="{src_path}"'])
    trainer = run_trainer(cfg, monkeypatch, teacher=True)
    out = tmp_path / "full"
    assert (out / "last.pt").exists() and (out / "best.pt").exists() and (out / "metrics.jsonl").exists()
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    val = [r for r in records if r["split"] == "val"][-1]
    assert {"delta_e", "gross_error", "sem_dist"} <= set(val) and np.isfinite(val["delta_e"])
    assert all(np.isfinite(r["loss"]) for r in records if r["split"] == "train")
    assert trainer.cfg.model.semantic_dim == 3
    assert all(p.requires_grad for p in trainer.model.parameters())  # unfrozen after freeze_init_steps

    # resume continues from the stored step (config comes from the checkpoint)
    from components.utils.checkpoint_io import load_checkpoint

    from . import trainer as trainer_module

    stored = load_checkpoint(out / "last.pt")["config"]
    resumed_cfg = config_from_dict(stored)
    resumed_cfg.train.max_steps = 6
    src_path.unlink()
    monkeypatch.setattr(trainer_module, "SemanticTeacher", lambda cfg_, device: StubTeacher())
    resumed = trainer_module.Trainer(resumed_cfg, resume=str(out / "last.pt"))
    assert resumed.step == 4
    resumed.fit()
    assert resumed.step == 6


def test_trainer_resunet_baseline_under_v2_recipe(tmp_path):
    data = make_images(tmp_path / "data")
    cfg = tiny_config(tmp_path, "res", extra=[f"data.train_paths=[\"{data}\"]", "model.name=\"resunet\"",
                                              "model.attention_blocks=1", "augment.enabled=true"])  # fmt: skip
    trainer = run_trainer(cfg)
    assert type(trainer.model).__name__ == "ResUNet" and trainer.step == 4


def test_pretrain_then_evaluate_compare_cli(tmp_path):
    from .pretrain import pretrain

    data = make_images(tmp_path / "data")
    ood = make_images(tmp_path / "ood", count=6, seed=1)
    cfg = tiny_config(tmp_path, "pre", extra=[f"data.train_paths=[\"{data}\"]", "pretrain.max_steps=3",
                                               "pretrain.mask_block=8", "train.save_every=3"])  # fmt: skip
    pretrain(cfg)
    assert (tmp_path / "pre" / "last.pt").exists()

    # train v2 from the pretraining checkpoint, then evaluate it and a v1 checkpoint with the same CLI
    cfg2 = tiny_config(
        tmp_path, "ft", extra=[f'data.train_paths=["{data}"]', f'train.init_from="{tmp_path / "pre" / "last.pt"}"']
    )
    run_trainer(cfg2)

    v1_cfg = v1_config_from_dict({"model": {"base_channels": 8, "channel_mults": [1, 2, 4], "blocks_per_stage": 1,
                                            "attention_heads": 2, "attention_blocks": 1},
                                  "data": {"image_size": 32, "resize_size": 40, "num_workers": 0,
                                           "prefetch_threads": 1, "batch_size": 4}})  # fmt: skip
    v1_model = build_v1_model(v1_cfg.model)
    v1_path = tmp_path / "v1.pt"
    save_checkpoint(v1_path, asdict(v1_cfg), model=v1_model.state_dict(), ema=v1_model.state_dict())

    for name, checkpoint in {"v1": v1_path, "v2": tmp_path / "ft" / "best.pt"}.items():
        subprocess.run(
            [sys.executable, "-m", "experiments.grey2rgb.v2.evaluate", "--checkpoint", str(checkpoint), "--data",
             str(data), "--ood", f"other={ood}", "--output-dir", str(tmp_path / f"eval_{name}"), "--batch-size", "4"],
            check=True, capture_output=True, text=True,
        )  # fmt: skip
    report = json.loads((tmp_path / "eval_v2" / "report.json").read_text())
    assert report["version"] == 2 and set(report["sets"]) == {"in_dist", "other"}
    assert json.loads((tmp_path / "eval_v1" / "report.json").read_text())["version"] == 1

    out_md = tmp_path / "comparison.md"
    subprocess.run(
        [sys.executable, "-m", "experiments.grey2rgb.v2.compare", "--run", f"v1={tmp_path / 'eval_v1'}",
         f"v2={tmp_path / 'eval_v2'}", "--output", str(out_md)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    text = out_md.read_text()
    assert "### in_dist" in text and "### other" in text and "Generalization gap" in text


def test_ablations_cli_lists_and_prints_commands():
    out = subprocess.run([sys.executable, "-m", "experiments.grey2rgb.v2.ablations", "--list"],
                         check=True, capture_output=True, text=True).stdout  # fmt: skip
    assert "ctx_full" in out
    commands = subprocess.run([sys.executable, "-m", "experiments.grey2rgb.v2.ablations", "--seeds", "1", "2"],
                              check=True, capture_output=True, text=True).stdout.splitlines()  # fmt: skip
    from .ablations import ABLATIONS

    assert len(commands) == 2 * len(ABLATIONS) and all(
        c.startswith("python -m experiments.grey2rgb.v2.train") for c in commands
    )


# --- additional logic checks --------------------------------------------------------------------------------


def test_real_teacher_wrapper_gradient_path(tmp_path):
    from components.self_supervised.dino_defs import DINOConfig
    from components.self_supervised.dino_model import DINOModel

    from .config import SemanticConfig
    from .teacher import SemanticTeacher

    dino = DINOConfig(
        embed_dim=192, depth=1, num_heads=3, teacher_base_res=32, out_dim=4, hidden_dim=8, bottleneck_dim=4
    )
    path = tmp_path / "teacher.pth"
    torch.save({"teacher": DINOModel(dino).state_dict()}, path)
    teacher = SemanticTeacher(SemanticConfig("dino", str(path), "auto", 32), torch.device("cpu"))
    x = torch.rand(2, 3, 48, 48, requires_grad=True)
    plain, differentiable = teacher.features(x), teacher.features(x, grad=True)
    assert teacher.dim == 192 and not plain.requires_grad and differentiable.requires_grad
    assert torch.allclose(plain, differentiable, atol=1e-5)
    differentiable.sum().backward()
    assert x.grad.abs().sum() > 0 and all(p.grad is None for p in teacher.teacher.parameters())


def test_warm_started_weights_stay_frozen_then_train(tmp_path):
    data = make_images(tmp_path / "data")
    base = [f'data.train_paths=["{data}"]']
    cfg0 = tiny_config(tmp_path, "src", extra=base)
    source = build_model(cfg0.model, out_channels=1)  # like a pretraining checkpoint: the head does not fit
    for p in source.parameters():
        torch.nn.init.normal_(p, std=0.05)
    path = tmp_path / "src.pt"
    save_checkpoint(path, asdict(cfg0), model=source.state_dict(), ema=source.state_dict())
    expected = {k: v.clone() for k, v in source.state_dict().items()}

    def trained(name, freeze):
        cfg = tiny_config(tmp_path, name, extra=[*base, f"train.init_from=\"{path}\"", f"train.freeze_init_steps={freeze}",
                                                  "train.max_steps=2", "train.init_lr_mult=0.5", "train.weight_decay=0.0"])  # fmt: skip
        return run_trainer(cfg)

    def changed(trainer):
        return {n for n, p in trainer.model.named_parameters() if n in expected and p.shape == expected[n].shape
                and not torch.equal(p, expected[n])}  # fmt: skip

    frozen = trained("frozen", freeze=10)
    assert frozen.init_loaded and not changed(frozen)  # warm-started tensors untouched during the freeze
    assert "head.2.weight" not in frozen.init_loaded and frozen.model.head[2].weight.abs().sum() > 0  # new head trained
    assert {g["lr_mult"] for g in frozen.optimizer.param_groups} == {1.0, 0.5}
    assert changed(trained("free", freeze=0))


def test_freeze_is_ignored_when_everything_is_warm_started(tmp_path):
    data = make_images(tmp_path / "data")
    base = [f'data.train_paths=["{data}"]']
    cfg0 = tiny_config(tmp_path, "src", extra=base)
    source = build_model(cfg0.model)
    path = tmp_path / "src.pt"
    save_checkpoint(path, asdict(cfg0), model=source.state_dict(), ema=source.state_dict())
    cfg = tiny_config(tmp_path, "same", extra=[*base, f'train.init_from="{path}"', "train.freeze_init_steps=5"])
    trainer = run_trainer(cfg)  # would crash in backward() without the guard
    assert trainer.freeze_steps == 0 and trainer.step == 4


def test_logged_learning_rate_is_the_largest_group_rate(tmp_path):
    data = make_images(tmp_path / "data")
    cfg = tiny_config(
        tmp_path, "lr", extra=[f'data.train_paths=["{data}"]', "train.warmup_steps=2", "train.max_steps=2"]
    )
    run_trainer(cfg)
    records = [json.loads(line) for line in (tmp_path / "lr" / "metrics.jsonl").read_text().splitlines()]
    assert all(r["lr"] > 0 for r in records if r["split"] == "train")


@pytest.mark.parametrize("preset", ["tiny", "small", "base"])
def test_presets_build_and_run(preset):
    cfg = load_config(preset=preset)
    model = build_model(cfg.model).eval()
    out = model(torch.randn(1, 1, 32, 32))
    assert out.shape == (1, 2, 32, 32)


def test_activation_checkpointing_train_step():
    cfg = load_config(overrides=["model.base_channels=8", "model.channel_mults=[1,2,4]", "model.blocks_per_stage=1",
                                 "model.context_heads=2", "model.activation_checkpointing=true"])  # fmt: skip
    model = build_model(cfg.model).train()
    model(torch.randn(2, 1, 16, 16)).sum().backward()


def test_semantic_dim_survives_checkpoint_round_trip(tmp_path):
    cfg = tiny_config(tmp_path, extra=["model.semantic_dim=7"])
    model = build_model(cfg.model)
    path = tmp_path / "m.pt"
    save_checkpoint(path, asdict(cfg), model=model.state_dict(), ema=model.state_dict())
    loaded, _ = load_model(path, torch.device("cpu"))
    assert loaded(torch.randn(1, 1, 16, 16), return_aux=True)[1]["semantic"].shape[1] == 7


def test_colorize_cli_runs_v1_and_v2_checkpoints(tmp_path):
    image_dir = make_images(tmp_path / "gray", count=2, size=70)
    cfg = tiny_config(tmp_path, extra=["data.image_size=32"])
    model = build_model(cfg.model)
    path = tmp_path / "m.pt"
    save_checkpoint(path, asdict(cfg), model=model.state_dict(), ema=model.state_dict())
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "experiments.grey2rgb.v2.colorize", "--checkpoint", str(path), "--input",
                    str(image_dir), "--output", str(out)], check=True, capture_output=True, text=True)  # fmt: skip
    assert len(list(out.glob("*.png"))) == 2 and Image.open(next(out.glob("*.png"))).size == (70, 70)


def test_trainer_with_real_teacher_class_and_semantic_losses(tmp_path):
    """No stub: SemanticTeacher + create_teacher_model + a tiny in-house DINO checkpoint."""
    from components.self_supervised.dino_defs import DINOConfig
    from components.self_supervised.dino_model import DINOModel

    dino = DINOConfig(
        embed_dim=192, depth=1, num_heads=3, teacher_base_res=32, out_dim=4, hidden_dim=8, bottleneck_dim=4
    )
    teacher_path = tmp_path / "teacher.pth"
    torch.save({"teacher": DINOModel(dino).state_dict()}, teacher_path)
    data = make_images(tmp_path / "data")
    cfg = tiny_config(tmp_path, "real", extra=[f"data.train_paths=[\"{data}\"]", "semantic.teacher=\"dino\"",
                                               f"semantic.checkpoint=\"{teacher_path}\"", "semantic.input_size=32",
                                               "loss.perceptual_weight=0.1", "loss.distill_weight=0.2"])  # fmt: skip
    trainer = run_trainer(cfg)
    assert trainer.cfg.model.semantic_dim == 192 and trainer.step == 4
    records = [json.loads(line) for line in (tmp_path / "real" / "metrics.jsonl").read_text().splitlines()]
    assert {"perceptual", "distill"} <= set(records[0]) and "sem_dist" in [r for r in records if r["split"] == "val"][
        -1
    ]


# --- performance options ------------------------------------------------------------------------------------


def test_teacher_recompute_grad_gives_the_same_gradients(tmp_path):
    from components.self_supervised.dino_defs import DINOConfig
    from components.self_supervised.dino_model import DINOModel

    from .config import SemanticConfig
    from .teacher import SemanticTeacher

    dino = DINOConfig(
        embed_dim=192, depth=2, num_heads=3, teacher_base_res=32, out_dim=4, hidden_dim=8, bottleneck_dim=4
    )
    path = tmp_path / "teacher.pth"
    torch.save({"teacher": DINOModel(dino).state_dict()}, path)
    plain = SemanticTeacher(SemanticConfig("dino", str(path), "auto", 32), torch.device("cpu"))
    lean = SemanticTeacher(SemanticConfig("dino", str(path), "auto", 32, recompute_grad=True), torch.device("cpu"))
    x = torch.rand(2, 3, 40, 40)
    results = []
    for teacher in (plain, lean):
        image = x.clone().requires_grad_(True)
        features = teacher.features(image, grad=True)
        features.square().sum().backward()
        results.append((features.detach(), image.grad))
    assert torch.allclose(results[0][0], results[1][0]) and torch.allclose(results[0][1], results[1][1], atol=1e-6)


def test_channels_last_trainer_runs_and_matches_default_outputs(tmp_path):
    data = make_images(tmp_path / "data")
    base = [f'data.train_paths=["{data}"]']
    trainer = run_trainer(tiny_config(tmp_path, "cl", extra=[*base, "train.channels_last=true"]))
    assert trainer.model.stem.weight.is_contiguous(memory_format=torch.channels_last)
    x = torch.randn(2, 1, 32, 32)
    plain = build_model(trainer.cfg.model).eval()
    plain.load_state_dict(trainer.model.state_dict())
    torch.testing.assert_close(
        trainer.model.eval()(x.contiguous(memory_format=torch.channels_last)), plain(x), atol=1e-5, rtol=1e-4
    )


def test_non_finite_loss_is_caught_at_the_next_log_boundary(tmp_path, monkeypatch):
    from . import trainer as trainer_module

    data = make_images(tmp_path / "data")
    cfg = tiny_config(tmp_path, "nan", extra=[f'data.train_paths=["{data}"]'])
    trainer = trainer_module.Trainer(cfg)
    real = trainer.criterion
    trainer.criterion = lambda *a, **k: (real(*a, **k)[0] * float("nan"), {})  # log_every=1 in the tiny config
    with pytest.raises(FloatingPointError):
        trainer.fit()


def test_evaluate_loader_accumulates_on_device_and_matches_per_image(tmp_path):
    from experiments.grey2rgb.v1.data import build_datasets

    from .engine import build_val_loader, evaluate_loader

    data = make_images(tmp_path / "data")
    cfg = tiny_config(tmp_path, "ev", extra=[f'data.train_paths=["{data}"]'])
    _, val_set = build_datasets(cfg.data, 0)
    model = build_model(cfg.model).eval()
    loader = build_val_loader(val_set, 2, 0)
    means, per_image = evaluate_loader(
        model, loader, torch.device("cpu"), cfg.data.gray_mode, "off", keep_per_image=True
    )
    assert all(len(v) == len(val_set) for v in per_image.values())
    for name, values in per_image.items():
        assert abs(sum(values) / len(values) - means[name]) < 1e-4 * max(1.0, abs(means[name]))
