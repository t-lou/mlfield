import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from components.definitions.bev_params import BevParams
from components.mmperc.encoder.point_transformer_v3 import (
    BEVGridSpec,
    Point,
    PointGridSpec,
    PointTransformerV3Config,
    build_neighbors,
)
from components.utils.config import load_yaml
from components.utils.onnx_export import export_onnx
from experiments.ssl import vis_sonata
from experiments.ssl.sonata import (
    Sonata,
    SonataBackboneExport,
    SonataConfig,
    SonataExperimentConfig,
    SonataFullExport,
    SonataNet,
    _single_item_collate,
    build_train_loader,
    concat_views,
    match_points,
    upcast,
)
from experiments.ssl.vis_sonata import (
    _effective_config,
    _export_lattice,
    _load_ascii_ply,
    _load_cloud,
    _map_to_export_lattice,
    _read_config,
    _read_teacher_temperature,
    _run_onnx_with_logits,
    _voxelize_cloud,
    build_verdict,
    compute_metrics,
    output_point_map,
)


class _FakePcdDataset:
    def __init__(self, path: Path, array: np.ndarray, fields: tuple[str, ...]):
        self.datasets = [SimpleNamespace(pcd_paths=[path])]
        self.array = array
        self.fields = fields

    def __len__(self):
        return 1

    def __getitem__(self, index: int):
        assert index == 0
        return self.array, self.fields


def test_upcast_matches_recursive_concatenation_and_gradients():
    fine = Point(feat=torch.randn(7, 2, requires_grad=True))
    middle = Point(
        feat=torch.randn(4, 3, requires_grad=True),
        pooling_parent=fine,
        pooling_inverse=torch.tensor([2, 0, 1, 3, 0, 2, 1]),
    )
    top = Point(
        feat=torch.randn(2, 4, requires_grad=True),
        pooling_parent=middle,
        pooling_inverse=torch.tensor([1, 0, 1, 0]),
    )
    origin = torch.randn(7, 3)
    view = torch.zeros(7, dtype=torch.long)
    scene = torch.ones(7, dtype=torch.long)
    mask = torch.tensor([True, False, True, False, True, False, True])
    expected = top.feat
    for up, parent, inverse in (
        (0, None, None),
        (1, middle, top.pooling_inverse),
        (2, fine, middle.pooling_inverse),
    ):
        if parent is not None:
            expected = torch.cat((parent.feat, expected[inverse]), dim=1)
        result = upcast(top, up, origin, view, scene, mask)
        torch.testing.assert_close(result.feat, expected)
        grad = torch.randn_like(expected)
        params = [point.feat for point in (fine, middle, top)][2 - up :]
        actual_grad = torch.autograd.grad(result.feat, params, grad, retain_graph=True)
        expected_grad = torch.autograd.grad(expected, params, grad, retain_graph=True)
        for actual, reference in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(result.origin, origin)
    assert torch.equal(result.mask, mask)
    assert torch.equal(result.scene, scene)
    assert torch.equal(result.view, view)


def test_matching_bounds_both_distance_dimensions_and_preserves_neighbors():
    generator = torch.Generator().manual_seed(7)
    oa = torch.rand(23, 3, generator=generator)
    ob = torch.rand(29, 3, generator=generator)
    sa = torch.tensor([0] * 12 + [1] * 10 + [2])
    sb = torch.tensor([0] * 20 + [1] * 9)
    expected = set()
    for scene in (0, 1):
        a = (sa == scene).nonzero().squeeze(1)
        b = (sb == scene).nonzero().squeeze(1)
        distances, indices = torch.cdist(oa[a], ob[b]).topk(9, largest=False)
        valid = distances <= 0.6
        expected.update(zip(a[:, None].expand_as(indices)[valid].tolist(), b[indices][valid].tolist()))
    with patch("experiments.ssl.sonata.torch.cdist", wraps=torch.cdist) as cdist:
        ia, ib = match_points(oa, sa, ob, sb, k=9, radius=0.6, chunk=7)
    assert set(zip(ia.tolist(), ib.tolist())) == expected
    # the distance matrix of every call stays within the memory bound (~2**26 elements) of match_points
    assert all(call.args[0].shape[0] * call.args[1].shape[0] <= 1 << 26 for call in cdist.call_args_list)
    ia, ib = match_points(oa, sa, ob, sb + 5, k=1, radius=0.6, chunk=7)
    assert ia.numel() == ib.numel() == 0


def test_sonata_skips_unused_teacher_head_and_keeps_student_gradients():
    cfg = SonataConfig(
        backbone=PointTransformerV3Config(
            in_channels=1,
            order=("z",),
            enc_depths=(1,),
            enc_channels=(4,),
            enc_num_head=(1,),
            enc_patch_size=(8,),
            stem_kernel=3,
            drop_path=0.0,
        ),
        up_cast_level=0,
        num_prototypes=8,
        head_hidden=8,
        head_bottleneck=4,
        mask_ratio=1.0,
        match_radius=2.0,
    )
    model = Sonata(cfg)
    grid = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(2))
    view = dict(
        coord=grid.float(),
        grid_coord=grid,
        feat=torch.randn(8, 1),
        batch=torch.zeros(8, dtype=torch.long),
    )
    with patch.object(model.teacher.unmask_head, "forward", wraps=model.teacher.unmask_head.forward) as unmask:
        out = model({"global_views": [view, view]}, teacher_temp=0.07)
    unmask.assert_not_called()
    out["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.student.parameters())
    assert all(p.grad is None for p in model.teacher.parameters())


def test_ply_semantic_labels_are_not_model_features():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "sample.ply"
        path.write_text(
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 2\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar semantic\n"
            "property uchar intensity\n"
            "end_header\n"
            "0 0 0 1 4\n"
            "1 0 0 2 5\n"
        )

        fake_dataset = _FakePcdDataset(
            path,
            np.array([[0, 0, 0, 1, 4], [1, 0, 0, 2, 5]], dtype=np.float32),
            ("x", "y", "z", "semantic", "intensity"),
        )
        with patch("experiments.ssl.sonata.PcdOnlyDataset", return_value=fake_dataset):
            dataset, loader = build_train_loader(
                temp_dir,
                points_per_cloud=2,
                batch_size=2,
                feature_fields=("intensity",),
                num_workers=2,
                prefetch_factor=3,
                pin_memory=True,
            )
            item = dataset[0]

        assert dataset.feature_fields == ("intensity",)
        assert dataset.in_channels == 1
        assert loader.batch_size == 2
        assert loader.num_workers == 2
        assert loader.prefetch_factor == 3
        assert loader.persistent_workers
        assert loader.pin_memory
        assert item["global_views"][0]["feat"].shape == (2, 1)
        assert item["global_views"][0]["grid_coord"].shape == (2, 3)


def test_sonata_dataset_aggregates_and_filters_with_bev_grid():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "sample.ply"
        path.write_text(
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar intensity\n"
            "end_header\n"
            "0.1 0 0 4\n"
            "0.9 0 0 6\n"
            "150 0 0 9\n"
        )

        fake_dataset = _FakePcdDataset(
            path,
            np.array([[0.1, 0, 0, 4], [0.9, 0, 0, 6], [150, 0, 0, 9]], dtype=np.float32),
            ("x", "y", "z", "intensity"),
        )
        with patch("experiments.ssl.sonata.PcdOnlyDataset", return_value=fake_dataset):
            dataset, _ = build_train_loader(temp_dir, points_per_cloud=8)
            view = dataset[0]["global_views"][0]

        assert view["coord"].shape == (1, 3)
        assert view["feat"].shape == (1, 1)
        assert view["grid_coord"].tolist() == [[0, 48, 0]]


def test_xyz_only_loader_preserves_voxel_coordinates_and_omits_unused_views():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "sample.pcd"
        array = np.array([[0.1, 0, 0, 4], [0.9, 0, 0, 6], [2, 0, 0, 7], [150, 0, 0, 9]], dtype=np.float32)
        fake_dataset = _FakePcdDataset(path, array, ("x", "y", "z", "intensity"))
        with patch("experiments.ssl.sonata.PcdOnlyDataset", return_value=fake_dataset):
            full, _ = build_train_loader(temp_dir, points_per_cloud=8, num_workers=0)
            xyz, loader = build_train_loader(temp_dir, points_per_cloud=8, batch_size=2, num_workers=0, xyz_only=True)
            coords = torch.from_numpy(array[:, :3].copy())
            expected, _, _ = full._voxelize(coords, torch.ones((len(coords), 1)), path)
            actual, _, _ = xyz._voxelize(coords, None, path)
            torch.testing.assert_close(actual, expected)
            batch = next(iter(loader))
            collated = _single_item_collate([xyz[0], xyz[0]])
        assert len(batch["global_views"]) == 1 and not batch["local_views"]
        assert set(batch["global_views"][0]) == {"coord", "batch"}
        assert batch["global_views"][0]["coord"].shape == (2, 3)
        assert collated["global_views"][0]["coord"].shape == (4, 3)


def test_sonata_and_ptv3_default_to_shared_bev_geometry():
    params = BevParams()
    grid = PointGridSpec.from_bev_params(params)
    bev_grid = BEVGridSpec.from_bev_params(params)
    config = SonataConfig()

    assert grid.dimensions == (128, 96, 1)
    assert bev_grid.height == 48
    assert bev_grid.width == 64
    assert config.input_grid == grid
    assert config.backbone.serial_depth == grid.serial_depth


def test_sonata_experiment_config_loads_nested_yaml_sections():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "sonata.yaml"
        path.write_text(
            "model:\n"
            "  num_prototypes: 32\n"
            "train:\n"
            "  max_steps: 12\n"
            "data:\n"
            "  data_dir: /tmp/pointclouds\n"
            "  points_per_cloud: 128\n"
            "  batch_size: 2\n"
            "  coord_fields: [px, py, pz]\n"
            "export:\n"
            "  backbone_path: /tmp/teacher.pt\n",
            encoding="utf-8",
        )

        config = load_yaml(path, SonataExperimentConfig)

    assert isinstance(config.model, SonataConfig)
    assert isinstance(config.model.backbone, PointTransformerV3Config)
    assert config.model.num_prototypes == 32
    assert config.train.max_steps == 12
    assert config.data.data_dir == "/tmp/pointclouds"
    assert config.data.points_per_cloud == 128
    assert config.data.batch_size == 2
    assert config.data.coord_fields == ("px", "py", "pz")
    assert config.export.backbone_path == "/tmp/teacher.pt"


def test_sonata_batch_collation_does_not_pad_model_points():
    def make_item(point_count: int) -> dict:
        coord = torch.arange(point_count, dtype=torch.float32).unsqueeze(1).expand(-1, 3)
        view = {
            "coord": coord,
            "origin_coord": coord,
            "feat": coord[:, :1],
            "grid_coord": torch.arange(point_count).unsqueeze(1).expand(-1, 3),
            "batch": torch.zeros(point_count, dtype=torch.long),
        }
        return {"global_views": [view, view], "local_views": [view]}

    batch = _single_item_collate([make_item(2), make_item(3)])
    data, _, view_id, scene = concat_views(batch["global_views"])

    assert batch["global_views"][0]["coord"].shape == (5, 3)
    assert batch["local_views"][0]["coord"].shape == (5, 3)
    assert batch["global_views"][0]["batch"].tolist() == [0, 0, 1, 1, 1]
    assert data["batch"].tolist() == [0, 0, 1, 1, 1, 2, 2, 3, 3, 3]
    assert view_id.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert scene.tolist() == [0, 0, 1, 1, 1, 0, 0, 1, 1, 1]


def test_visualizer_reads_experiment_and_model_only_yaml_configs():
    with TemporaryDirectory() as temp_dir:
        experiment_path = Path(temp_dir) / "experiment.yaml"
        experiment_path.write_text("model:\n  num_prototypes: 32\n", encoding="utf-8")
        model_path = Path(temp_dir) / "model.yaml"
        model_path.write_text("num_prototypes: 16\n", encoding="utf-8")

        experiment_config = _read_config(experiment_path)
        model_config = _read_config(model_path)

    assert experiment_config.num_prototypes == 32
    assert model_config.num_prototypes == 16


def test_visualizer_uses_teacher_temperature_and_skips_unavailable_view_agreement():
    logits = np.zeros((4, 4), dtype=np.float32)
    np.fill_diagonal(logits, 0.6)
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)

    metrics, _ = compute_metrics(xyz, logits, logits, None, knn_k=1, teacher_temp=0.07)
    _, rows = build_verdict(metrics)
    checks = {name: (level, value) for level, name, value, _ in rows}

    assert metrics["entropy_norm_unmask"] < 0.01
    assert checks["assignment sharpness"][0] == "PASS"
    assert checks["mask/unmask view agreement"] == (
        "INFO",
        "not assessed (export provides unmasked features only)",
    )
    assert "agreement" not in metrics


def test_visualizer_reads_teacher_temperature_from_experiment_config():
    assert _read_teacher_temperature(None) == 0.07

    with TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "experiment.yaml"
        config_path.write_text("model: {}\ntrain:\n  teacher_temp_end: 0.05\n", encoding="utf-8")

        assert _read_teacher_temperature(config_path) == 0.05


def test_visualizer_uses_training_feature_order_and_scaling():
    values = np.array([[2, 0, 0, 0, 10], [4, 1, 0, 0, np.inf]], dtype=np.float32)
    xyz, features, names = vis_sonata._prepare_cloud_array(
        Path("cloud.pcd"), values, ("b", "x", "y", "z", "a"), ("x", "y", "z"), ("a", "b")
    )
    assert names == ("b", "a")
    np.testing.assert_allclose(features, [[0.02, 0.1], [0.04, 0.0]])
    assert xyz.shape == (2, 3)


def test_visualizer_main_loads_default_experiment_config(tmp_path, monkeypatch):
    config_dir = tmp_path / "experiments" / "ssl"
    config_dir.mkdir(parents=True)
    (config_dir / "sonata_config.yml").write_text(
        "model:\n  input_grid:\n    min_xyz: [0, 0, 0]\n    max_xyz: [10, 10, 10]\n"
        "    voxel_size_xyz: [1, 1, 1]\n"
        "train:\n  teacher_temp_end: 0.12\n"
        "data:\n  coord_fields: [px, py, pz]\n  feature_fields: [reflectance]\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["vis_sonata", "model.onnx", "cloud.pcd"])
    xyz = np.array([[1, 1, 1], [2, 2, 2]], dtype=np.float32)
    feat = np.array([[0.2], [0.4]], dtype=np.float32)
    observed = {}

    def load_cloud(path, coord_fields, feature_fields):
        observed["fields"] = (coord_fields, feature_fields)
        return xyz, feat, feature_fields

    def run_onnx(path, xyz, feat, grid_coord, requested_points, seed, config):
        observed["grid"] = config.input_grid
        observed["grid_coord"] = grid_coord
        logits = np.array([[1, 0], [0, 1]], dtype=np.float32)
        return xyz, logits, logits, None

    monkeypatch.setattr(vis_sonata, "_load_cloud", load_cloud)
    monkeypatch.setattr(vis_sonata, "_run_onnx_with_logits", run_onnx)
    monkeypatch.setattr(vis_sonata, "_render", lambda *args: None)
    original_compute_metrics = vis_sonata.compute_metrics

    def compute_metrics(*args):
        observed["temperature"] = args[-1]
        return original_compute_metrics(*args)

    monkeypatch.setattr(vis_sonata, "compute_metrics", compute_metrics)
    assert vis_sonata.main() == 0
    assert observed["fields"] == (("px", "py", "pz"), ("reflectance",))
    assert tuple(observed["grid"].max_xyz) == (10, 10, 10)
    assert observed["grid_coord"].tolist() == [[1, 1, 1], [2, 2, 2]]
    assert observed["temperature"] == 0.12

    custom_config = tmp_path / "custom.yml"
    custom_config.write_text(
        "train:\n  teacher_temp_end: 0.2\ndata:\n  coord_fields: [x, y, z]\n  feature_fields: [signal]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        ["vis_sonata", "model.onnx", "cloud.pcd", "--cfg", str(custom_config), "--coord-fields", "a,b,c"],
    )
    assert vis_sonata.main() == 0
    assert observed["fields"] == (("a", "b", "c"), ("signal",))
    assert observed["temperature"] == 0.2


def test_visualizer_maps_pooled_logits_without_reordering_full_resolution_features():
    class FakeSession:
        def __init__(self, path, providers):
            pass

        def get_inputs(self):
            return [
                SimpleNamespace(name=name, shape=shape)
                for name, shape in (("features", (4, 1)), ("grid_coord", (4, 3)), ("batch", (4,)))
            ]

        def get_outputs(self):
            return [SimpleNamespace(name=name) for name in ("mask_logits", "unmask_logits", "encoded_features")]

        def run(self, names, feed):
            logits = np.array([[10, 0], [20, 0], [30, 0], [40, 0]], dtype=np.float32)
            return [logits, logits, np.arange(4, dtype=np.float32)[:, None]]

    config = SonataConfig(
        backbone=PointTransformerV3Config(
            enc_depths=(1, 1), enc_channels=(4, 8), enc_num_head=(1, 2), enc_patch_size=(8, 8), stride=(1,)
        ),
        up_cast_level=0,
    )
    runtime = ModuleType("onnxruntime")
    runtime.InferenceSession = FakeSession
    grid = np.array([[3, 0, 0], [2, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=np.int64)
    with patch.dict("sys.modules", {"onnxruntime": runtime}):
        _, logits, _, features = _run_onnx_with_logits(
            Path("model.onnx"), grid.astype(np.float32), np.ones((4, 1), dtype=np.float32), grid, config=config
        )
    np.testing.assert_array_equal(logits[:, 0], [40, 30, 20, 10])
    np.testing.assert_array_equal(features[:, 0], [0, 1, 2, 3])


def test_visualizer_uses_yaml_model_config_for_inference_geometry():
    with TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "sonata.yaml"
        config_path.write_text(
            "model:\n"
            "  backbone:\n"
            "    in_channels: 2\n"
            "    enc_depths: [1, 1]\n"
            "    enc_channels: [4, 8]\n"
            "    enc_num_head: [1, 2]\n"
            "    enc_patch_size: [8, 8]\n"
            "    stride: [2]\n"
            "    order: [z]\n"
            "    serial_depth: 8\n"
            "    stem_kernel: 3\n"
            "    drop_path: 0.0\n"
            "  input_grid: null\n"
            "  up_cast_level: 1\n"
            "  num_prototypes: 4\n"
            "  head_hidden: 8\n"
            "  head_bottleneck: 4\n",
            encoding="utf-8",
        )

        config = _read_config(config_path)
        config, input_grid = _effective_config(config, None)

    assert config.backbone.in_channels == 2
    assert tuple(config.backbone.enc_depths) == (1, 1)
    assert config.up_cast_level == 1
    assert input_grid == config.input_grid


def test_visualizer_accepts_symbolic_onnx_point_dimension():
    class FakeSession:
        def __init__(self, path, providers):
            self.inputs = [
                SimpleNamespace(name="features", shape=("num_points", 2)),
                SimpleNamespace(name="grid_coord", shape=("num_points", 3)),
                SimpleNamespace(name="batch", shape=("num_points",)),
            ]

        def get_inputs(self):
            return self.inputs

        def get_outputs(self):
            return [
                SimpleNamespace(name="mask_logits"),
                SimpleNamespace(name="unmask_logits"),
                SimpleNamespace(name="encoded_features"),
            ]

        def run(self, names, feed):
            assert feed["features"].shape == (4, 2)
            assert feed["grid_coord"].shape == (4, 3)
            return [
                np.ones((4, 3), dtype=np.float32),
                np.ones((4, 3), dtype=np.float32),
                np.ones((4, 5), dtype=np.float32),
            ]

    fake_runtime = ModuleType("onnxruntime")
    fake_runtime.InferenceSession = FakeSession
    with patch.dict("sys.modules", {"onnxruntime": fake_runtime}):
        xyz, mask_logits, unmask_logits, features = _run_onnx_with_logits(
            Path("model.onnx"),
            np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32),
            np.ones((3, 2), dtype=np.float32),
            np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.int64),
            requested_points=4,
            seed=0,
            config=None,
        )

    assert xyz.shape == (4, 3)
    assert mask_logits.shape == (4, 3)
    assert unmask_logits.shape == (4, 3)
    assert features.shape == (4, 5)


def test_visualizer_voxelizes_with_yaml_configured_grid():
    config = SonataConfig(
        backbone=PointTransformerV3Config(
            in_channels=3,
            order=("z",),
            enc_depths=(1, 1),
            enc_channels=(4, 8),
            enc_num_head=(1, 2),
            enc_patch_size=(8, 8),
            stride=(2,),
            drop_path=0.0,
            serial_depth=8,
            stem_kernel=3,
            enc_mode=True,
        ),
        up_cast_level=1,
        num_prototypes=4,
        head_hidden=8,
        head_bottleneck=4,
    )
    xyz = np.array([[0.1, -0.5, 0], [0.9, -0.5, 0], [150, -0.5, 0]], dtype=np.float32)
    feat = np.array([[1], [3], [9]], dtype=np.float32)
    voxel_xyz, voxel_feat, grid_coord = _voxelize_cloud(xyz, feat, config.input_grid)

    assert voxel_xyz.shape == (1, 3)
    assert voxel_feat.shape == (1, 1)
    assert grid_coord.tolist() == [[0, 47, 0]]

    assert config.input_grid is not None
    assert np.isfinite(voxel_xyz).all()
    assert np.isfinite(voxel_feat).all()


def test_sonata_backbone_onnx_export():
    backbone = PointTransformerV3Config(
        in_channels=3,
        order=("z", "hilbert"),
        enc_depths=(2, 1),
        enc_channels=(4, 8),
        enc_num_head=(1, 2),
        enc_patch_size=(8, 8),
        stride=(2,),
        drop_path=0.0,
        serial_depth=8,
        stem_kernel=3,
        enc_mode=True,
    )
    cfg = SonataConfig(
        backbone=backbone,
        up_cast_level=1,
        num_prototypes=4,
        head_hidden=8,
        head_bottleneck=4,
    )
    model = SonataBackboneExport(SonataNet(cfg).backbone).eval()
    point_ids = torch.arange(27)
    grid = torch.stack((point_ids // 9, (point_ids // 3) % 3, point_ids % 3), dim=1)
    feat = torch.randn(27, 3)
    batch = torch.zeros(27, dtype=torch.long)

    with TemporaryDirectory() as temp_dir:
        path = export_onnx(
            model,
            (
                feat,
                grid,
                batch,
            ),
            Path(temp_dir) / "sonata.onnx",
            input_names=("features", "grid_coord", "batch"),
            output_names=("encoded_features",),
            dynamic_axes={},
        )
        assert path.is_file()
        ort = __import__("onnxruntime")
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            eager = model(feat, grid, batch)
        exported = torch.as_tensor(
            session.run(
                ["encoded_features"],
                {
                    "features": feat.numpy(),
                    "grid_coord": grid.numpy(),
                    "batch": batch.numpy(),
                },
            )[0]
        )
        torch.testing.assert_close(eager, exported, rtol=1e-4, atol=1e-5)


def test_sonata_full_onnx_export():
    backbone = PointTransformerV3Config(
        in_channels=3,
        order=("z", "hilbert"),
        enc_depths=(2, 1),
        enc_channels=(4, 8),
        enc_num_head=(1, 2),
        enc_patch_size=(8, 8),
        stride=(2,),
        drop_path=0.0,
        serial_depth=8,
        stem_kernel=3,
        enc_mode=True,
    )
    cfg = SonataConfig(
        backbone=backbone,
        up_cast_level=1,
        num_prototypes=4,
        head_hidden=8,
        head_bottleneck=4,
    )
    net = SonataNet(cfg).eval()
    model = SonataFullExport(net, up_cast_level=1).eval()
    point_ids = torch.arange(27)
    grid = torch.stack((point_ids // 9, (point_ids // 3) % 3, point_ids % 3), dim=1)
    feat = torch.randn(27, 3)
    batch = torch.zeros(27, dtype=torch.long)

    with TemporaryDirectory() as temp_dir:
        path = export_onnx(
            model,
            (feat, grid, batch),
            Path(temp_dir) / "sonata_full.onnx",
            input_names=("features", "grid_coord", "batch"),
            output_names=("mask_logits", "unmask_logits", "encoded_features"),
            dynamic_axes={},
        )
        ort = __import__("onnxruntime")
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            eager_mask, eager_unmask, eager_features = model(feat, grid, batch)
        mask, unmask, features = session.run(
            ["mask_logits", "unmask_logits", "encoded_features"],
            {
                "features": feat.numpy(),
                "grid_coord": grid.numpy(),
                "batch": batch.numpy(),
            },
        )
        torch.testing.assert_close(eager_mask, torch.as_tensor(mask), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(eager_unmask, torch.as_tensor(unmask), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(eager_features, torch.as_tensor(features), rtol=1e-4, atol=1e-5)
        _, vis_mask, vis_unmask, vis_features = _run_onnx_with_logits(
            path, grid.numpy().astype(np.float32), feat.numpy(), grid.numpy(), config=cfg
        )
        np.testing.assert_allclose(vis_mask, mask, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(vis_unmask, unmask, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(vis_features, features, rtol=1e-4, atol=1e-5)


def test_neighbor_export_matches_eager():
    ort = __import__("onnxruntime")

    class NeighborProbe(nn.Module):
        def forward(self, grid_coord, batch):
            return build_neighbors(grid_coord, batch, 3, 16)

    torch.manual_seed(123)
    random_grid = torch.unique(torch.randint(0, 8, (64, 3), dtype=torch.long), dim=0)
    cases = [
        (
            torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 2, 2]], dtype=torch.long),
            torch.tensor([0, 0, 0, 1], dtype=torch.long),
        ),
        (
            random_grid,
            torch.zeros(random_grid.shape[0], dtype=torch.long),
        ),
    ]

    with TemporaryDirectory() as temp_dir:
        path = export_onnx(
            NeighborProbe().eval(),
            cases[1],
            Path(temp_dir) / "neighbors.onnx",
            input_names=("grid_coord", "batch"),
            output_names=("neighbors",),
            dynamic_axes={
                "grid_coord": {0: "points"},
                "batch": {0: "points"},
                "neighbors": {0: "points"},
            },
        )
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    for grid_coord, batch in cases:
        eager = build_neighbors(grid_coord, batch, 3, 16)
        exported = torch.as_tensor(
            session.run(
                ["neighbors"],
                {
                    "grid_coord": grid_coord.numpy(),
                    "batch": batch.numpy(),
                },
            )[0]
        )
        assert torch.equal(eager, exported)


def test_sonata_geometry_config():
    grid = PointGridSpec(
        min_xyz=(0.0, -48.0, -5.0),
        max_xyz=(128.0, 48.0, 3.0),
        voxel_size_xyz=(1.0, 1.0, 1.0),
    )
    cfg = SonataConfig(input_grid=grid, output_voxel_size_xyz=8.0)

    assert cfg.input_grid == grid
    assert cfg.backbone.serial_depth == 7
    assert cfg.backbone.stride is not None
    assert math.prod(cfg.backbone.stride) == 8


def test_sonata_rejects_anisotropic_geometry_output():
    grid = PointGridSpec(
        min_xyz=(0.0, -48.0, -5.0),
        max_xyz=(128.0, 48.0, 3.0),
        voxel_size_xyz=(1.0, 1.0, 1.0),
    )
    try:
        SonataConfig(input_grid=grid, output_voxel_size_xyz=(2.0, 4.0, 2.0))
    except ValueError as err:
        assert "isotropic" in str(err)
    else:
        raise AssertionError("Sonata must reject anisotropic scalar-stride output geometry")


def test_onnx_output_point_map_matches_voxel_pool_order():
    grid_coord = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [0, 4, 0]], dtype=np.int64)

    mapping = output_point_map(grid_coord, output_count=3)
    custom_stride_mapping = output_point_map(grid_coord, output_count=3, stride_factors=(3,))

    assert mapping.tolist() == [0, 0, 2, 2, 1]
    assert custom_stride_mapping.tolist() == [0, 0, 0, 2, 1]


def test_onnx_input_mapping_reproduces_export_lattice():
    grid_coord = np.array([[3, 0, 0], [1, 0, 0], [0, 2, 0], [2, 1, 0]], dtype=np.int64)

    mapped_grid = _map_to_export_lattice(grid_coord)

    assert sorted(map(tuple, mapped_grid.tolist())) == sorted(map(tuple, _export_lattice(len(grid_coord)).tolist()))


def test_visualizer_loads_ascii_ply_without_open3d():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "sample.ply"
        path.write_text(
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 2\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar semantic\n"
            "property uchar intensity\n"
            "end_header\n"
            "0 0 0 1 4\n"
            "1 0 0 2 5\n"
        )

        with patch(
            "experiments.ssl.vis_sonata.PcdOnlyFolderDataset.__getitem__", side_effect=ImportError("Open3D unavailable")
        ):
            xyz, features, names = _load_cloud(path, ("x", "y", "z"), None)

        assert names == ("intensity",)
        assert xyz.shape == (2, 3)
        assert features.shape == (2, 1)


def test_visualizer_reports_malformed_ascii_ply_header():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "malformed.ply"
        path.write_text("ply\nformat ascii 1.0\nelement vertex\nend_header\n")

        try:
            _load_ascii_ply(path)
        except ValueError as error:
            assert "malformed" in str(error).lower()
        else:
            raise AssertionError("malformed PLY element declaration should be rejected")


if __name__ == "__main__":
    test_ply_semantic_labels_are_not_model_features()
    test_sonata_backbone_onnx_export()
    test_sonata_full_onnx_export()
    test_neighbor_export_matches_eager()
    test_sonata_geometry_config()
    test_sonata_rejects_anisotropic_geometry_output()
    test_onnx_output_point_map_matches_voxel_pool_order()
    test_onnx_input_mapping_reproduces_export_lattice()
    test_visualizer_loads_ascii_ply_without_open3d()
