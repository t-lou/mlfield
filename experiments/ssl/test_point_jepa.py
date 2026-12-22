import copy
import json
import sys
from dataclasses import asdict

import pytest
import torch
import yaml
from components.mmperc.encoder.point_transformer_v3 import PointGridSpec, PointTransformerV3Config
from experiments.ssl.compare_ssl import main as compare_main
from experiments.ssl.point_jepa import (
    PointJEPA,
    PointJEPAConfig,
    PointJEPAExperimentConfig,
    PointJEPATrainConfig,
    batched_patch_indices,
    batched_sequence_order,
    build_optimizer,
    cloud_batch,
    effective_rank,
    load_checkpoint,
    patch_indices,
    sample_batch_blocks,
    sample_blocks,
    sequence_centers,
    train,
)
from experiments.ssl.sonata import (
    Sonata,
    SonataConfig,
    SonataDataConfig,
    SonataExperimentConfig,
    SonataTrainConfig,
    SonataTrainer,
)


def small_config():
    return PointJEPAConfig(
        num_patches=4,
        patch_size=4,
        embed_dim=8,
        encoder_depth=1,
        encoder_heads=2,
        predictor_dim=8,
        predictor_depth=1,
        predictor_heads=2,
        target_blocks=2,
        target_ratio=(0.25, 0.25),
        context_ratio=(0.5, 0.75),
        min_context_patches=1,
    )


def test_patches_sequence_and_disjoint_blocks():
    xyz = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]])
    centers, neighbors = patch_indices(xyz, 4, 2)
    assert len(centers.unique(dim=0)) == 4
    assert all(i in neighbors[j] for j, i in enumerate([0, 3, 1, 2]))
    order = sequence_centers(centers)
    torch.testing.assert_close(centers[order, 0], torch.tensor([0.0, 1.0, 2.0, 3.0]))
    for seed in range(20):
        torch.manual_seed(seed)
        context, targets = sample_blocks(4, small_config(), xyz.device)
        assert len(context) > 0
        assert not set(context.tolist()).intersection(torch.cat(targets).tolist())
    with pytest.raises(ValueError, match="expected"):
        patch_indices(xyz, 5, 2)


def test_prediction_gradients_and_ema():
    torch.manual_seed(7)
    model = PointJEPA(small_config()).train()
    initial = next(model.target_encoder.parameters()).detach().clone()
    loss = model(torch.randn(16, 3))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.patch_encoder.first[0].weight.grad.abs().sum() > 0
    assert model.predict_out.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.target_encoder.parameters())
    with torch.no_grad():
        next(model.context_encoder.parameters()).add_(1)
    source = next(model.context_encoder.parameters()).detach().clone()
    model.ema_update(0.75)
    torch.testing.assert_close(next(model.target_encoder.parameters()), initial * 0.75 + source * 0.25)
    assert not model.target_encoder.training


def test_grouped_predictor_matches_separate_blocks_and_gradients(monkeypatch):
    import experiments.ssl.point_jepa as point_jepa

    torch.manual_seed(19)
    cfg = PointJEPAConfig(**{**asdict(small_config()), "target_blocks": 3})
    model = PointJEPA(cfg).train()
    reference = copy.deepcopy(model)
    clouds = torch.randn(2, 16, 3)
    context = torch.tensor([[0], [1]])
    targets = [
        torch.tensor([[1], [0]]),
        torch.tensor([[2, 3], [2, 3]]),
        torch.tensor([[2], [3]]),
    ]
    monkeypatch.setattr(point_jepa, "sample_batch_blocks", lambda *args: (context, targets))
    predict = reference.predictor.forward
    monkeypatch.setattr(
        reference.predictor, "forward", lambda x: torch.cat([predict(part) for part in x.split(len(clouds))])
    )
    loss, expected = model(clouds), reference(clouds)
    loss.backward()
    expected.backward()
    torch.testing.assert_close(loss, expected)
    for (name, param), (_, ref) in zip(model.named_parameters(), reference.named_parameters()):
        if param.grad is not None:
            torch.testing.assert_close(param.grad, ref.grad, atol=1e-6, rtol=1e-4, msg=name)
        else:
            assert ref.grad is None
    torch.testing.assert_close(model.last_stats["pred_std"], reference.last_stats["pred_std"])
    model(clouds, collect_stats=False)
    assert model.last_stats == {}


def test_batched_patching_matches_single_clouds():
    torch.manual_seed(3)
    xyz = torch.randn(3, 40, 3) * torch.tensor([9.0, 9.0, 1.0])
    centers, neighbors = batched_patch_indices(xyz, 8, 5)
    order = batched_sequence_order(centers)
    for b in range(3):
        c, n = patch_indices(xyz[b], 8, 5)
        torch.testing.assert_close(centers[b], c)
        assert torch.equal(neighbors[b], n)
        assert torch.equal(order[b], sequence_centers(c))
        assert sorted(order[b].tolist()) == list(range(8))  # a permutation of the patches
    with pytest.raises(ValueError, match="expected"):
        batched_patch_indices(xyz[0], 8, 5)


def test_farthest_point_sampling_never_repeats_a_point_even_with_duplicates():
    xyz = torch.tensor([[[0.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0], [5.0, 0, 0], [5.0, 0, 0], [9.0, 0, 0]]])
    _, _, selected = batched_patch_indices(xyz, 6, 2, return_selected=True)
    assert sorted(selected[0].tolist()) == list(range(6))


def test_batch_masks_share_sizes_and_respect_the_minimum_context():
    cfg = PointJEPAConfig(
        num_patches=32,
        patch_size=4,
        target_blocks=3,
        target_ratio=(0.1, 0.2),
        min_context_patches=6,
        embed_dim=8,
        encoder_heads=2,
        predictor_dim=8,
        predictor_heads=2,
    )
    for seed in range(30):
        torch.manual_seed(seed)
        context, targets = sample_batch_blocks(5, 32, cfg, torch.device("cpu"))
        assert context.shape[0] == 5 and context.shape[1] >= 6
        assert all(t.shape[0] == 5 for t in targets) and len(targets) == 3
        for b in range(5):
            used = torch.cat([t[b] for t in targets])
            assert not set(context[b].tolist()) & set(used.tolist())  # context never sees a target patch
            assert context[b].tolist() == sorted(set(context[b].tolist()))  # unique and in sequence order
    impossible = PointJEPAConfig(
        num_patches=8,
        patch_size=2,
        target_blocks=4,
        target_ratio=(0.5, 0.5),
        min_context_patches=7,
        embed_dim=8,
        encoder_heads=2,
        predictor_dim=8,
        predictor_heads=2,
    )
    with pytest.raises(ValueError, match="large enough context"):
        sample_blocks(8, impossible, torch.device("cpu"))
    with pytest.raises(ValueError, match="min_context_patches"):
        PointJEPAConfig(num_patches=8, min_context_patches=8)


def test_batch_forward_equals_independent_clouds_and_ignores_pose():
    torch.manual_seed(0)
    cfg = small_config()
    model = PointJEPA(cfg).eval()
    clouds = torch.randn(3, 16, 3)
    _, f_batch = model.extract_features(clouds)
    for b in range(3):
        _, f_single = model.extract_features(clouds[b])
        torch.testing.assert_close(f_batch[b], f_single, atol=1e-5, rtol=1e-4)
    # centering and scaling the cloud are removed inside the model; the returned centers keep the input units
    shifted = clouds[0] * 25 + torch.tensor([300.0, -40.0, 7.0])
    c0, f0 = model.extract_features(clouds[0])
    c1, f1 = model.extract_features(shifted)
    torch.testing.assert_close(f0, f1, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(c1, c0 * 25 + torch.tensor([300.0, -40.0, 7.0]), atol=1e-3, rtol=1e-4)
    raw = PointJEPA(PointJEPAConfig(**{**asdict(cfg), "normalize_scene": False})).eval()
    assert not torch.allclose(raw.extract_features(clouds[0])[1], raw.extract_features(shifted)[1], atol=1e-2)
    with pytest.raises(ValueError, match="encoder"):
        model.extract_features(clouds[0], encoder="student")


def test_target_normalization_modes_and_collapse_diagnostics():
    torch.manual_seed(1)
    clouds = torch.randn(4, 16, 3)
    seen = {}
    for mode in ("layer", "global", "dim"):
        model = PointJEPA(PointJEPAConfig(**{**asdict(small_config()), "target_norm": mode})).train()
        model(clouds)
        seen[mode] = model.last_stats
    layer = seen["layer"]["target"]
    torch.testing.assert_close(layer.mean(dim=1), torch.zeros(len(layer)), atol=1e-4, rtol=0)  # per token
    assert seen["dim"]["target_std"].item() == pytest.approx(1.0, abs=1e-3)  # every dimension has unit spread
    assert seen["dim"]["target"].mean(dim=0).abs().max() < 1e-4
    centered = seen["global"]["target"]
    assert centered.mean(dim=0).abs().max() < 1e-4 and centered.std().item() == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(ValueError, match="target_norm"):
        PointJEPAConfig(target_norm="batch")
    assert effective_rank(torch.randn(200, 8)) > 6
    assert effective_rank(torch.randn(200, 1) * torch.ones(1, 8)) < 1.01  # one direction only
    assert effective_rank(torch.ones(50, 8)) < 1.01  # constant features


def test_patch_shapes_are_scale_free_but_the_radius_is_kept():
    torch.manual_seed(5)
    cfg = small_config()
    model = PointJEPA(cfg).eval()
    cloud = torch.randn(16, 3)
    _, tokens, _, _ = model.tokenize(cloud[None])
    flat = PointJEPA(PointJEPAConfig(**{**asdict(cfg), "normalize_patches": False})).eval()
    assert model.patch_radius is not None and flat.patch_radius is None
    assert tokens.shape == (1, cfg.num_patches, cfg.embed_dim)
    assert not any(k.startswith("patch_radius") for k in flat.state_dict())


def test_gradient_flow_loss_decreases_and_optimizer_groups():
    torch.manual_seed(2)
    model = PointJEPA(small_config()).train()
    optimizer = build_optimizer(model, PointJEPATrainConfig(lr=2e-3, weight_decay=0.1))
    decayed, plain = optimizer.param_groups
    assert decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0
    plain_ids = {id(p) for p in plain["params"]}
    assert id(model.mask_token) in plain_ids and id(model.predict_out.bias) in plain_ids
    assert id(model.predict_out.weight) in {id(p) for p in decayed["params"]}
    assert not any(id(p) in plain_ids | {id(q) for q in decayed["params"]} for p in model.target_encoder.parameters())
    clouds = torch.randn(4, 16, 3)
    first = torch.stack([model(clouds) for _ in range(8)]).mean().item()
    for _ in range(60):
        optimizer.zero_grad()
        model(clouds).backward()
        optimizer.step()
        model.ema_update(0.9)
    last = torch.stack([model(clouds) for _ in range(8)]).mean().item()
    assert last < first * 0.8


def test_cloud_batch_drops_small_clouds_and_cuts_to_common_size():
    view = {"coord": torch.arange(30.0).reshape(10, 3), "batch": torch.tensor([0] * 2 + [1] * 5 + [2] * 3)}
    stacked = cloud_batch(view, 3)
    assert stacked.shape == (2, 3, 3)  # the 2-point cloud is dropped, the 5-point cloud is cut to 3 points
    assert set(stacked[0].flatten().tolist()) <= set(range(6, 21))  # cloud 1 owns rows 2-6 (values 6..20)
    assert set(stacked[1].flatten().tolist()) <= set(range(21, 30))  # cloud 2 owns rows 7-9 (values 21..29)
    assert stacked[1].flatten().sort().values.tolist() == list(range(21, 30))
    assert cloud_batch(view, 6) is None


def test_old_checkpoints_keep_their_unnormalized_features(tmp_path):
    legacy = PointJEPAConfig(**{**asdict(small_config()), "normalize_scene": False, "normalize_patches": False})
    model = PointJEPA(legacy)
    cfg = asdict(model.cfg)
    for key in ("normalize_scene", "normalize_patches", "target_norm", "min_context_patches"):
        cfg.pop(key)
    path = tmp_path / "legacy.pt"
    torch.save({"method": "point_jepa", "model": model.state_dict(), "model_config": cfg, "step": 7}, path)
    loaded, checkpoint = load_checkpoint(path, torch.device("cpu"))
    assert loaded.cfg.normalize_scene is False and loaded.cfg.normalize_patches is False
    assert loaded.cfg.target_norm == "layer" and loaded.patch_radius is None and checkpoint["step"] == 7


def test_training_resume_and_comparison(tmp_path, monkeypatch):
    clouds = tmp_path / "clouds"
    clouds.mkdir()
    for index in range(2):
        rows = [f"{x} {y} {z} {x + y + index}" for x in range(3) for y in range(3) for z in range(2)]
        (clouds / f"{index}.pcd").write_text(
            "VERSION .7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
            "WIDTH 18\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 18\nDATA ascii\n" + "\n".join(rows) + "\n",
            encoding="ascii",
        )
    backbone = PointTransformerV3Config(
        in_channels=1,
        order=("z",),
        enc_depths=(1,),
        enc_channels=(4,),
        enc_num_head=(1,),
        enc_patch_size=(16,),
        stem_kernel=3,
        drop_path=0.0,
        enc_mode=True,
    )
    sonata_config = SonataConfig(
        backbone=backbone,
        input_grid=PointGridSpec((0, 0, 0), (4, 4, 4), (1, 1, 1)),
        up_cast_level=0,
        num_prototypes=4,
        head_hidden=8,
        head_bottleneck=4,
    )
    experiment = SonataExperimentConfig(
        model=sonata_config,
        data=SonataDataConfig(data_dir=str(clouds), num_workers=0),
    )
    config_path = tmp_path / "sonata.yml"
    config_path.write_text(yaml.safe_dump(asdict(experiment)), encoding="utf-8")
    sonata_checkpoint = tmp_path / "sonata.pt"
    SonataTrainer(Sonata(sonata_config), [], SonataTrainConfig(max_steps=1), device="cpu").save(str(sonata_checkpoint))
    train_config = PointJEPATrainConfig(
        sonata_config=str(config_path),
        points_per_cloud=18,
        batch_size=2,
        num_workers=0,
        max_steps=1,
        warmup_steps=0,
        log_every=1,
        save_every=1,
        out_dir=str(tmp_path / "jepa"),
    )
    config = PointJEPAExperimentConfig(model=small_config(), train=train_config)
    train(config, torch.device("cpu"))
    first = tmp_path / "jepa" / "step_0000001.pt"
    _, checkpoint = load_checkpoint(first, torch.device("cpu"))
    assert checkpoint["step"] == 1
    train_config.resume = str(first)
    train_config.max_steps = 2
    train(config, torch.device("cpu"))
    second = tmp_path / "jepa" / "step_0000002.pt"
    assert load_checkpoint(second, torch.device("cpu"))[1]["step"] == 2
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_ssl",
            "--sonata-checkpoint",
            str(sonata_checkpoint),
            "--point-jepa-checkpoint",
            str(second),
            "--sonata-config",
            str(config_path),
            "--data-dir",
            str(clouds),
            "--output",
            str(report_path),
            "--points-per-cloud",
            "18",
            "--max-clouds",
            "2",
            "--device",
            "cpu",
        ],
    )
    compare_main()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(report["clouds"]) == 2
    assert set(report["metrics"]) == {"sonata", "point_jepa"}
    assert "probe_r2_mean" in report["metrics"]["point_jepa"]


def test_comparison_can_use_the_target_encoder():
    from experiments.ssl.compare_ssl import point_features

    torch.manual_seed(4)
    model = PointJEPA(small_config()).eval()
    cloud = torch.randn(16, 3)
    context = point_features(model, cloud)
    target = point_features(model, cloud, "target")
    assert context.shape == target.shape == (16, small_config().embed_dim)
    with torch.no_grad():
        next(model.context_encoder.parameters()).add_(1)  # the EMA copy stays behind, the two now differ
    assert not torch.allclose(point_features(model, cloud), point_features(model, cloud, "target"))
