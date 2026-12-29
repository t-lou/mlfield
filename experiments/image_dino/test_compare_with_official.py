import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from components.self_supervised.dino_defs import DINOConfig
from components.self_supervised.dino_model import DINOModel, ViTBackbone
from experiments.image_dino.compare_with_official import (
    aligned_patches,
    class_split,
    compare_features,
    discover_images,
    knn_accuracy,
    load_official,
    main,
)
from PIL import Image
from torchvision.transforms.functional import normalize


def test_similarity_is_basis_invariant_and_allows_different_dimensions():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 8))
    rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    y = np.pad(3 * x @ rotation, ((0, 0), (0, 4)))
    report = compare_features(x, y)
    assert report["linear_cka"] == pytest.approx(1)
    assert report["cosine_rsa_spearman"] == pytest.approx(1)
    assert report["neighbor_overlap"] == pytest.approx(1)
    shuffled = compare_features(x, y[rng.permutation(len(y))])
    assert shuffled["linear_cka"] < 0.6
    assert shuffled["neighbor_overlap"] < 0.6
    translated = compare_features(x, y + 100)
    assert translated["linear_cka"] == pytest.approx(1)


def test_constant_and_single_image_cls_features_are_not_reported_as_similar():
    constant = compare_features(np.ones((10, 4)), np.ones((10, 6)))
    assert constant["linear_cka"] is None
    assert constant["cosine_rsa_spearman"] is None
    assert constant["neighbor_overlap"] is None
    assert constant["inhouse"]["effective_rank"] == 0
    assert constant["unavailable"]
    singleton = compare_features(np.ones((1, 4)), np.ones((1, 6)))
    assert singleton["linear_cka"] is None
    assert singleton["inhouse"]["effective_rank"] is None
    assert singleton["unavailable"]
    json.dumps(constant, allow_nan=False)


def test_invalid_features_fail_explicitly():
    with pytest.raises(ValueError, match="finite"):
        compare_features(np.array([[np.nan]]), np.ones((1, 2)))
    with pytest.raises(ValueError, match="corresponding"):
        compare_features(np.ones((3, 2)), np.ones((4, 2)))


def test_patch_alignment_pools_matching_regions_without_cls():
    tokens = torch.cat(
        [torch.full((1, 1, 2), 1000.0), torch.arange(16, dtype=torch.float32).reshape(1, 16, 1).expand(-1, -1, 2)],
        dim=1,
    )
    patches = aligned_patches(tokens, native_side=4, common_side=2)
    np.testing.assert_array_equal(patches[:, 0], [2.5, 4.5, 10.5, 12.5])
    with pytest.raises(ValueError, match="token shape"):
        aligned_patches(tokens, native_side=3, common_side=1)


def test_class_knn_uses_disjoint_queries_and_reports_accuracy(tmp_path):
    paths = [tmp_path / label / f"{i}.png" for label in ("cat", "dog") for i in range(5)]
    labels, reference, query = class_split(paths, tmp_path, seed=3)
    assert not set(reference) & set(query)
    assert set(reference) | set(query) == set(range(10))
    features = np.array([[1, 0]] * 5 + [[0, 1]] * 5)
    report = knn_accuracy(features, labels, reference, query, k=1)
    assert report["accuracy"] == 1
    assert report["balanced_accuracy"] == 1
    assert report["majority_baseline"] == 0.5
    assert report["query_images"] == 2
    with pytest.raises(ValueError, match="at least two"):
        class_split([tmp_path / "cat" / "0.png", tmp_path / "dog" / "0.png"], tmp_path, seed=0)


def test_image_discovery_deduplicates_and_does_not_silently_truncate(tmp_path):
    image = tmp_path / "image.png"
    image.touch()
    (tmp_path / "readme.txt").touch()
    assert discover_images([tmp_path, image], 1) == [image]
    (tmp_path / "second.png").touch()
    with pytest.raises(ValueError, match="exceeding"):
        discover_images([tmp_path], 1)


def test_official_local_weights_do_not_request_pretrained_download(tmp_path):
    weights = tmp_path / "weights.pth"
    model = torch.nn.Linear(2, 3)
    torch.save(model.state_dict(), weights)
    with patch("torch.hub.load", return_value=torch.nn.Linear(2, 3)) as hub:
        loaded = load_official("dino_vits16", str(tmp_path), weights, torch.device("cpu"))
    assert hub.call_args.kwargs["pretrained"] is False
    assert hub.call_args.kwargs["source"] == "local"
    torch.testing.assert_close(loaded.weight, model.weight)
    assert not loaded.training


def test_cli_loads_checkpoint_and_compares_patches_and_cls(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "embed_dim: 16\ndepth: 1\nnum_heads: 2\npatch_size: 16\n"
        "teacher_base_res: 32\nout_dim: 4\nhidden_dim: 8\nbottleneck_dim: 4\n",
        encoding="utf-8",
    )
    config = DINOConfig(
        embed_dim=16,
        depth=1,
        num_heads=2,
        patch_size=16,
        teacher_base_res=32,
        out_dim=4,
        hidden_dim=8,
        bottleneck_dim=4,
    )
    model = DINOModel(config)
    checkpoint = tmp_path / "checkpoint.pth"
    torch.save({"teacher": model.state_dict()}, checkpoint)
    images = tmp_path / "images"
    for label in ("cat", "dog"):
        (images / label).mkdir(parents=True)
        for i in range(2):
            pixels = np.random.default_rng(i + (label == "dog") * 2).integers(0, 256, (40, 48, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(images / label / f"{i}.png")
    observed_inputs = []

    class OfficialModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = ViTBackbone(config)

        def get_intermediate_layers(self, image, n):
            assert n == 1
            observed_inputs.append(image.clone())
            return [self.encoder.forward_full(image)]

    official = OfficialModel()
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: official)
    output = tmp_path / "report.json"
    features = tmp_path / "features.npz"
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare_with_official",
            "--path-config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--images",
            str(images),
            "--image-size",
            "32",
            "--class-root",
            str(images),
            "--knn",
            "1",
            "--output",
            str(output),
            "--features",
            str(features),
            "--device",
            "cpu",
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["cls_comparison"]["samples"] == 4
    assert len(report["images"]) == 4
    assert report["images"][0]["patch_comparison"]["samples"] == 4
    assert report["knn_evaluation"]["inhouse"]["query_images"] == 2
    from components.self_supervised.dino_inf import preprocess_image

    first_image, _ = preprocess_image(Path(report["images"][0]["image"]), 32)
    torch.testing.assert_close(
        observed_inputs[0], normalize(first_image.unsqueeze(0), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    )
    with np.load(features) as data:
        assert data["inhouse_cls"].shape == (4, 16)
        assert data["official_cls"].shape == (4, 16)
        assert len(data["paths"]) == 4
