"""Compare an in-house DINO checkpoint with the official DINOv1 ViT features.

Run from the project root; see README.md for interpretation and examples.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from components.self_supervised.dino_defs import DINOConfig
from components.self_supervised.dino_inf import load_from_checkpoint, preprocess_image
from components.utils.config import load_yaml
from components.utils.device import get_device
from scipy.stats import spearmanr
from torchvision.transforms.functional import normalize

OFFICIAL_MODELS = ("dino_vits16", "dino_vits8", "dino_vitb16", "dino_vitb8")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def discover_images(inputs: list[Path], max_images: int) -> list[Path]:
    paths = set()
    for path in inputs:
        if path.is_dir():
            paths.update(p.resolve() for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            paths.add(path.resolve())
        else:
            raise ValueError(f"Expected an image or image directory: {path}")
    if not paths:
        raise ValueError("No images found")
    if len(paths) > max_images:
        raise ValueError(
            f"Found {len(paths)} images, exceeding --max-images={max_images}; "
            "provide a smaller evaluation subset or explicitly raise the limit"
        )
    return sorted(paths)


def load_official(model_name: str, repository: str, weights: Path | None, device: torch.device) -> torch.nn.Module:
    """Use the official Hub entry point, optionally entirely offline."""
    local = Path(repository).is_dir()
    model = torch.hub.load(
        repository,
        model_name,
        source="local" if local else "github",
        pretrained=weights is None,
        trust_repo=True,
    )
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _validate_features(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite, nonempty (samples, dimensions) features, got {values.shape}")
    return values


def _cosine_matrix(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return (features / np.maximum(norms, 1e-12)) @ (features / np.maximum(norms, 1e-12)).T


def feature_health(features: np.ndarray) -> dict:
    values = _validate_features(features)
    centered = values - values.mean(axis=0)
    total = float(np.square(centered).sum())
    mean_norm = float(np.linalg.norm(values, axis=1).mean())
    result = {
        "samples": len(values),
        "dimensions": values.shape[1],
        "mean_norm": mean_norm,
        "zero_norm_samples": int((np.linalg.norm(values, axis=1) < 1e-12).sum()),
        "relative_spread": math.sqrt(total / len(values)) / max(mean_norm, 1e-12),
        "effective_rank": None,
        "max_centered_rank": min(len(values) - 1, values.shape[1]),
        "mean_pair_cosine": None,
    }
    if len(values) > 1:
        result["mean_pair_cosine"] = float(_cosine_matrix(values)[np.triu_indices(len(values), 1)].mean())
        gram = centered @ centered.T if len(values) <= values.shape[1] else centered.T @ centered
        eig = np.maximum(np.linalg.eigvalsh(gram), 0)
        if eig.sum() > 1e-20:
            probabilities = eig[eig > eig.max() * 1e-12] / eig.sum()
            result["effective_rank"] = float(np.exp(-(probabilities * np.log(probabilities)).sum()))
        else:
            result["effective_rank"] = 0.0
    return result


def compare_features(inhouse: np.ndarray, official: np.ndarray, knn: int = 5) -> dict:
    """Compare corresponding samples without assuming matching feature dimensions."""
    x, y = _validate_features(inhouse), _validate_features(official)
    if len(x) != len(y):
        raise ValueError("Feature matrices must contain the same corresponding samples")
    if knn < 1:
        raise ValueError("knn must be positive")
    result = {
        "samples": len(x),
        "inhouse": feature_health(x),
        "official": feature_health(y),
        "linear_cka": None,
        "cosine_rsa_spearman": None,
        "neighbor_overlap": None,
        "neighbor_k": None,
        "neighbor_chance": None,
        "unavailable": [],
    }
    if len(x) < 3:
        result["unavailable"].append("Similarity requires at least 3 samples; two-sample CKA is trivial.")
        return result
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    gx, gy = xc @ xc.T, yc @ yc.T
    denominator = np.linalg.norm(gx) * np.linalg.norm(gy)
    if denominator > 1e-20:
        result["linear_cka"] = float(np.clip(np.sum(gx * gy) / denominator, 0, 1))
    else:
        result["unavailable"].append("Linear CKA is undefined for constant features.")
    cx, cy = _cosine_matrix(x), _cosine_matrix(y)
    upper = np.triu_indices(len(x), 1)
    has_zero_norm = bool(result["inhouse"]["zero_norm_samples"] or result["official"]["zero_norm_samples"])
    cosine_defined = not has_zero_norm and np.ptp(cx[upper]) > 1e-12 and np.ptp(cy[upper]) > 1e-12
    if cosine_defined:
        result["cosine_rsa_spearman"] = float(spearmanr(cx[upper], cy[upper]).statistic)
    else:
        result["unavailable"].append(
            "Cosine RSA is undefined for zero-norm features or constant pairwise similarities."
        )
    # Full neighborhoods would always overlap perfectly, so leave at least one candidate out.
    k = min(knn, len(x) - 2)
    result["neighbor_k"] = k
    result["neighbor_chance"] = k / (len(x) - 1)
    if not cosine_defined:
        result["unavailable"].append(
            "Neighbor overlap is undefined for zero-norm features or constant pairwise similarities."
        )
    else:
        np.fill_diagonal(cx, -np.inf)
        np.fill_diagonal(cy, -np.inf)
        nx = np.argsort(-cx, axis=1, kind="stable")[:, :k]
        ny = np.argsort(-cy, axis=1, kind="stable")[:, :k]
        result["neighbor_overlap"] = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(nx, ny)]))
    return result


def class_split(paths: list[Path], root: Path, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split each class into disjoint reference/query images (80/20, at least one each)."""
    labels = []
    root = root.resolve()
    for path in paths:
        relative = path.relative_to(root)
        if len(relative.parts) < 2:
            raise ValueError("--class-root requires images under <root>/<class>/...")
        labels.append(relative.parts[0])
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("kNN evaluation requires at least two classes")
    rng = np.random.default_rng(seed)
    reference, query = [], []
    for label in classes:
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) < 2:
            raise ValueError(f"Class {label!r} needs at least two distinct images")
        n_query = max(1, math.ceil(len(indices) * 0.2))
        query.extend(indices[:n_query])
        reference.extend(indices[n_query:])
    return labels, np.asarray(reference), np.asarray(query)


def knn_accuracy(features: np.ndarray, labels: np.ndarray, reference: np.ndarray, query: np.ndarray, k: int) -> dict:
    features = _validate_features(features)
    if (np.linalg.norm(features, axis=1) < 1e-12).any():
        raise ValueError("Cosine kNN is undefined for zero-norm features")
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    similarities = features[query] @ features[reference].T
    k = min(k, len(reference))
    neighbors = np.argsort(-similarities, axis=1, kind="stable")[:, :k]
    classes, encoded = np.unique(labels, return_inverse=True)
    votes = np.eye(len(classes))[encoded[reference][neighbors]].sum(axis=1)
    predictions = votes.argmax(axis=1)
    correct = predictions == encoded[query]
    return {
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(np.mean([correct[labels[query] == label].mean() for label in classes])),
        "k": k,
        "reference_images": len(reference),
        "query_images": len(query),
        "classes": len(classes),
        "majority_baseline": float(max(np.mean(labels[query] == label) for label in classes)),
        "tie_break": "alphabetically first class",
    }


def aligned_patches(tokens: torch.Tensor, native_side: int, common_side: int) -> np.ndarray:
    if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[1] != native_side**2 + 1:
        raise ValueError(f"Unexpected token shape {tuple(tokens.shape)} for grid side {native_side}")
    if native_side % common_side:
        raise ValueError("Patch grids must be integer multiples for spatial alignment")
    patches = tokens[:, 1:].transpose(1, 2).reshape(1, -1, native_side, native_side)
    patches = F.adaptive_avg_pool2d(patches, (common_side, common_side))
    return patches.flatten(2).transpose(1, 2)[0].float().cpu().numpy()


@torch.inference_mode()
def extract_features(
    paths: list[Path],
    inhouse: torch.nn.Module,
    official: torch.nn.Module,
    image_size: int,
    inhouse_patch: int,
    official_patch: int,
    device: torch.device,
    max_patches: int,
    knn: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    common_side = image_size // max(inhouse_patch, official_patch)
    indices = np.sort(
        np.random.default_rng(seed).choice(common_side**2, min(max_patches, common_side**2), replace=False)
    )
    inhouse_cls, official_cls, reports = [], [], []
    for path in paths:
        image, _ = preprocess_image(path, image_size)
        image = image.unsqueeze(0).to(device)
        local_tokens = inhouse.forward_full(image)
        official_image = normalize(image, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        official_tokens = official.get_intermediate_layers(official_image, n=1)[0]
        local = aligned_patches(local_tokens, image_size // inhouse_patch, common_side)[indices]
        remote = aligned_patches(official_tokens, image_size // official_patch, common_side)[indices]
        inhouse_cls.append(local_tokens[0, 0].float().cpu().numpy())
        official_cls.append(official_tokens[0, 0].float().cpu().numpy())
        reports.append({"image": str(path), "patch_comparison": compare_features(local, remote, knn)})
    return np.stack(inhouse_cls), np.stack(official_cls), reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-config", type=Path, default=Path("./experiments/image_dino/dino_config.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="In-house DINOSession checkpoint")
    parser.add_argument("--part-name", choices=("teacher", "student"), default="teacher")
    parser.add_argument(
        "--images", type=Path, nargs="+", required=True, help="Image files or recursively searched folders"
    )
    parser.add_argument("--official-model", choices=OFFICIAL_MODELS, default="dino_vits16")
    parser.add_argument(
        "--official-repo",
        default="facebookresearch/dino:main",
        help="Official Torch Hub repo[:ref] or local checkout; Hub executes this repository's Python code",
    )
    parser.add_argument("--official-weights", type=Path, help="Optional official raw backbone state dict (no download)")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-images", type=int, default=256, help="Safety bound for quadratic image-level metrics")
    parser.add_argument("--max-patches", type=int, default=256, help="Sampled aligned patches per image")
    parser.add_argument("--knn", type=int, default=5)
    parser.add_argument("--class-root", type=Path, help="Optional <root>/<class>/... labels for held-out-image kNN")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", help="Torch device (default: project device selection)")
    parser.add_argument("--output", type=Path, default=Path("dino_comparison.json"))
    parser.add_argument("--features", type=Path, help="Optional .npz output of paired CLS embeddings and image paths")
    args = parser.parse_args()
    if min(args.image_size, args.max_images, args.max_patches, args.knn) < 1:
        parser.error("image-size, max-images, max-patches and knn must be positive")
    if not args.path_config.is_file():
        parser.error(f"Config does not exist: {args.path_config}")
    if args.features and args.features.suffix != ".npz":
        parser.error("--features must have a .npz suffix")
    if args.features and args.features.resolve() == args.output.resolve():
        parser.error("--features and --output must be different files")
    config = load_yaml(args.path_config, DINOConfig)
    official_patch = 8 if args.official_model.endswith("8") else 16
    if args.image_size % math.lcm(config.patch_size, official_patch):
        parser.error("image-size must be divisible by both models' patch sizes")
    if max(config.patch_size, official_patch) % min(config.patch_size, official_patch):
        parser.error("Patch sizes must be integer multiples to align spatial regions")
    paths = discover_images(args.images, args.max_images)
    split = class_split(paths, args.class_root, args.seed) if args.class_root else None
    device = torch.device(args.device) if args.device else get_device()
    torch.manual_seed(args.seed)
    inhouse = load_from_checkpoint(config, args.checkpoint, device, args.part_name).backbone.eval()
    official = load_official(args.official_model, args.official_repo, args.official_weights, device)
    x, y, patches = extract_features(
        paths,
        inhouse,
        official,
        args.image_size,
        config.patch_size,
        official_patch,
        device,
        args.max_patches,
        args.knn,
        args.seed,
    )
    report = {
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "images"
        },
        "preprocessing": "Shared resize-short-side/center-crop; in-house [0,1], official ImageNet normalization",
        "feature_layer": "Final normalized backbone tokens, before projection heads",
        "notes": [
            "Similarity is not semantic accuracy or implementation equivalence; training data and architectures differ.",
            "Linear CKA is invariant to translation, orthogonal basis changes and global scaling, not arbitrary mixing.",
            "Cosine RSA and neighbor overlap are invariant to orthogonal basis changes and positive global scaling.",
            "Biased linear CKA can be high with few samples in high dimensions. Compare on many varied images.",
            "Patch scores are within-image diagnostics; spatial/positional structure alone can produce agreement.",
            "Effective rank is bounded by min(samples-1, dimensions); low rank on one image is not proof of collapse.",
            "Class-folder kNN uses disjoint images, not necessarily disjoint scenes or training data.",
        ],
        "cls_comparison": compare_features(x, y, args.knn),
        "images": patches,
    }
    if split is not None:
        labels, reference, query = split
        report["knn_evaluation"] = {
            "inhouse": knn_accuracy(x, labels, reference, query, args.knn),
            "official": knn_accuracy(y, labels, reference, query, args.knn),
            "reference_paths": [str(paths[i]) for i in reference],
            "query_paths": [str(paths[i]) for i in query],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.features:
        args.features.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.features, inhouse_cls=x, official_cls=y, paths=np.asarray([str(p) for p in paths]))
    print(json.dumps(report["cls_comparison"], indent=2, allow_nan=False))
    if split is not None:
        print(json.dumps(report["knn_evaluation"], indent=2))
    print(f"Saved per-image patch comparisons and settings to {args.output}")


if __name__ == "__main__":
    main()
