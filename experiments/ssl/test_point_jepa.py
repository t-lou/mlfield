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
    load_checkpoint,
    patch_indices,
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
