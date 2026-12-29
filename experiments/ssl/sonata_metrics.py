"""Label-free SSL health metrics for Sonata (shared by vis_sonata.py and eval_sonata_checkpoints.py).

Pure numpy; no model, ONNX or rendering dependencies. Inputs are per-row prototype logits
(mask / unmask head), optional per-row features and the row coordinates.

Why these metrics (see also eval_sonata_checkpoints.py): collapse detectors (usage, entropy, rank) only show
that training did not fail. Because a random PTv3 already yields smooth local features, evidence of *learning* comes
from (a) the geometry probe and correspondence retrieval, compared against a random-init reference, and (b)
student/teacher agreement on masked regions.

Optional agreement metrics (only available when the PyTorch model is evaluated, not from the
ONNX export) are merged into the metric dict by the caller and picked up by ``build_verdict``:

    st_agree_masked, st_agree_chance, st_agree_masked_lift   student(masked) vs teacher prototypes
    cross_view_proto_agree, cross_view_chance, cross_view_lift teacher view 0 vs view 1
    cross_view_inputs_identical                                views carry the same model inputs
                                                               (cross-view check is then trivial)
"""

from __future__ import annotations

import math

import numpy as np

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


# --------------------------------------------------------------------------- #
# Math helpers
# --------------------------------------------------------------------------- #
def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"softmax temperature must be finite and positive, got {temperature}")
    z = np.asarray(logits, dtype=np.float32) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _usage(pid: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Prototype usage distribution and its perplexity (effective #prototypes)."""
    p = np.bincount(pid, minlength=k).astype(np.float64)
    p /= max(p.sum(), 1.0)
    nz = p[p > 0]
    return p, float(np.exp(-(nz * np.log(nz)).sum())) if len(nz) else 0.0


def agreement_chance(pid_a: np.ndarray, pid_b: np.ndarray, k: int) -> float:
    """Expected agreement of two independent assignments with the given marginals."""
    use_a, _ = _usage(pid_a, k)
    use_b, _ = _usage(pid_b, k)
    return float((use_a * use_b).sum())


def _pca(features: np.ndarray, n_fit: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Top-3 PCA projection of all points; returns (N,3) and full eigenvalue spectrum."""
    f = np.asarray(features, dtype=np.float32)
    sub = f[rng.choice(len(f), size=min(n_fit, len(f)), replace=False)]
    mean = sub.mean(axis=0)
    cov = ((sub - mean).T @ (sub - mean)) / max(1, len(sub) - 1)
    vals, vecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(vals)[::-1]
    vals = np.clip(vals[order], 0.0, None)
    proj = (f - mean) @ vecs[:, order[:3]].astype(np.float32)
    return proj, vals


def _effective_rank(eigvals: np.ndarray) -> float:
    s = eigvals.sum()
    if s <= 0:
        return 0.0
    p = eigvals / s
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def _knn_indices(xyz: np.ndarray, k: int) -> np.ndarray | None:
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    k = min(k, len(xyz) - 1)
    if k < 1:
        return None
    _, idx = cKDTree(xyz).query(xyz, k=k + 1)
    return idx[:, 1:]


def _neighbor_cosines(
    features: np.ndarray, idx: np.ndarray, rng: np.random.Generator, n_query: int = 20000
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine of each query point to its spatial neighbors vs. to random points.

    Features are *mean-centred* first. Post-activation / concatenated features share a large common
    direction, so the raw cosine of two random points is already 0.3-0.5 and neighbour-vs-random gaps mostly
    measure that offset instead of structure. After centring, random pairs sit near 0.
    """
    f = np.asarray(features, dtype=np.float32)
    f = f - f.mean(axis=0, keepdims=True)
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    q = rng.choice(len(f), size=min(n_query, len(f)), replace=False)
    nbr = np.empty((len(q), idx.shape[1]), dtype=np.float32)
    for s in range(0, len(q), 2000):  # chunk to bound memory (N*k*D)
        qs = q[s : s + 2000]
        nbr[s : s + 2000] = np.einsum("nd,nkd->nk", f[qs], f[idx[qs]])
    rand = np.einsum("nd,nd->n", f[q], f[rng.permutation(len(f))[: len(q)]])
    return nbr.ravel(), rand


def locality_auc(nbr: np.ndarray, rand: np.ndarray) -> float:
    """P(cos(neighbour pair) > cos(random pair)); scale free, 0.5 = no spatial structure, 1 = perfect."""
    r = np.sort(rand)
    return float(np.searchsorted(r, nbr, side="left").mean() / max(len(r), 1))


def usage_stats(pid: np.ndarray, k: int) -> dict:
    """Usage statistics of prototype ids. ``n_used`` counts prototypes with >= 10 % of a uniform share."""
    use, perp = _usage(pid, k)
    return {
        "n_used": int((use >= 0.1 / k).sum()),
        "perplexity": perp,
        "top1_share": float(use.max()) if len(use) else 0.0,
    }


# --------------------------------------------------------------------------- #
# Geometry probe: do frozen features linearly encode local geometry? (label free)
# --------------------------------------------------------------------------- #
GEOMETRY_TARGETS = ("height", "normal_z", "planarity", "linearity", "surface_variation")


def geometry_targets(xyz: np.ndarray, k: int = 16) -> np.ndarray | None:
    """Label-free pseudo targets from the k-neighbourhood of every point: height above the cloud's ground
    estimate, |normal_z|, planarity, linearity and surface variation (eigenvalue features). ``(N, 5)``."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    n = len(xyz)
    k = min(k, n)
    if k < 4:
        return None
    xyz = np.asarray(xyz, dtype=np.float64)
    _, idx = cKDTree(xyz).query(xyz, k=k)
    nb = xyz[idx] - xyz[idx].mean(axis=1, keepdims=True)  # (N, k, 3)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    vals, vecs = np.linalg.eigh(cov)  # ascending
    vals = np.clip(vals, 1e-12, None)
    l1, l2, l3 = vals[:, 2], vals[:, 1], vals[:, 0]
    out = np.stack(
        [
            xyz[:, 2] - np.percentile(xyz[:, 2], 5),
            np.abs(vecs[:, 2, 0]),  # z component of the smallest-eigenvalue eigenvector
            (l2 - l3) / l1,
            (l1 - l2) / l1,
            l3 / vals.sum(axis=1),
        ],
        axis=1,
    )
    return out.astype(np.float32)


def ridge_probe_r2(
    feats: list[np.ndarray], targets: list[np.ndarray], n_folds: int = 4, lam: float = 1e-2
) -> dict[str, float]:
    """Held-out R^2 of a ridge regression feats -> geometry targets, folds split *by cloud*.

    ``lam`` is relative to the number of training rows (features are standardised). With a single cloud the
    split falls back to interleaved rows, which is optimistic (neighbouring points leak).
    """
    if not feats:
        return {}
    if len(feats) == 1:
        x, y = feats[0], targets[0]
        folds = [np.arange(len(x)) % n_folds == i for i in range(n_folds)]
        groups = [(x[~m], y[~m], x[m], y[m]) for m in folds]
    else:
        n_folds = min(n_folds, len(feats))
        groups = []
        for i in range(n_folds):
            te = [j for j in range(len(feats)) if j % n_folds == i]
            tr = [j for j in range(len(feats)) if j % n_folds != i]
            groups.append(
                (
                    np.concatenate([feats[j] for j in tr]),
                    np.concatenate([targets[j] for j in tr]),
                    np.concatenate([feats[j] for j in te]),
                    np.concatenate([targets[j] for j in te]),
                )
            )
    pred, truth = [], []
    for xtr, ytr, xte, yte in groups:
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        a, b = (xtr - mu) / sd, (xte - mu) / sd
        ym = ytr.mean(0)
        gram = a.T @ a + lam * len(a) * np.eye(a.shape[1])
        w = np.linalg.solve(gram.astype(np.float64), (a.T @ (ytr - ym)).astype(np.float64))
        pred.append(b @ w + ym)
        truth.append(yte)
    pred, truth = np.concatenate(pred), np.concatenate(truth)
    sse = ((truth - pred) ** 2).sum(0)
    sst = ((truth - truth.mean(0)) ** 2).sum(0) + 1e-12
    r2 = 1.0 - sse / sst
    result = {f"probe_r2_{name}": float(v) for name, v in zip(GEOMETRY_TARGETS, r2, strict=True)}
    result["probe_r2_mean"] = float(r2.mean())
    return result


# --------------------------------------------------------------------------- #
# Correspondence retrieval under augmentation (threshold free, no prototypes involved)
# --------------------------------------------------------------------------- #
def correspondence_retrieval(
    feat_a: np.ndarray, origin_a: np.ndarray, feat_b: np.ndarray, origin_b: np.ndarray, radius: float
) -> dict[str, float]:
    """Feature-space nearest neighbour retrieval between two views of the same scene.

    For every point of view A, find its nearest neighbour among the points of view B by centred cosine
    similarity and check whether it lies within ``radius`` of the true location (``origin`` is a frame shared
    by both views). ``chance`` is the retrieval rate of a random guess (fraction of B inside the radius).
    Also reports the matched-pair centred cosine against random pairs (alignment) and the mean rank of the
    true nearest spatial neighbour.
    """
    mu = np.concatenate([feat_a, feat_b]).mean(0, keepdims=True)
    a = feat_a - mu
    b = feat_b - mu
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    dist = np.sqrt(((origin_a[:, None, :] - origin_b[None, :, :]) ** 2).sum(-1))  # (Na, Nb)
    near = dist <= radius
    has = near.any(1)
    if not has.any():
        return {}
    sim = a[has] @ b.T  # (M, Nb)
    best = sim.argmax(1)
    hit = near[has][np.arange(has.sum()), best]
    true_j = dist[has].argmin(1)
    true_sim = sim[np.arange(has.sum()), true_j]
    rank = (sim > true_sim[:, None]).sum(1)  # how many B points look more similar than the true match
    chance = near[has].mean(1)
    return {
        "corr_recall": float(hit.mean()),
        "corr_chance": float(chance.mean()),
        "corr_recall_lift": float(hit.mean() - chance.mean()),
        "corr_median_rank_pct": float(np.median(rank) / max(feat_b.shape[0], 1)),
        "corr_pair_cos": float(true_sim.mean()),
        "corr_match_fraction": float(has.mean()),
    }


# --------------------------------------------------------------------------- #
# Metrics + verdict
# --------------------------------------------------------------------------- #
def compute_metrics(
    xyz: np.ndarray,
    mask_logits: np.ndarray,
    unmask_logits: np.ndarray,
    features: np.ndarray | None,
    knn_k: int = 8,
    seed: int = 0,
    teacher_temp: float = 0.07,
) -> tuple[dict, dict]:
    """Label-free SSL health metrics. Returns (scalar metrics, arrays for plots/views)."""
    rng = np.random.default_rng(seed)
    n, k = unmask_logits.shape
    p_mask, p_unmask = _softmax(mask_logits, teacher_temp), _softmax(unmask_logits, teacher_temp)
    pid_m, pid_u = p_mask.argmax(1), p_unmask.argmax(1)

    use_m, perp_m = _usage(pid_m, k)
    use_u, perp_u = _usage(pid_u, k)
    conf_m, conf_u = p_mask.max(1), p_unmask.max(1)
    ent_u = -(p_unmask * np.log(p_unmask + 1e-10)).sum(1) / np.log(k)

    m: dict = {
        "n_points": int(n),
        "n_prototypes": int(k),
        "assignment_temperature": float(teacher_temp),
        "finite": bool(np.isfinite(mask_logits).all() and np.isfinite(unmask_logits).all()),
        "n_used_mask": int((use_m > 1e-3).sum()),
        "n_used_unmask": int((use_u > 1e-3).sum()),
        "perplexity_mask": perp_m,
        "perplexity_unmask": perp_u,
        "top1_share_mask": float(use_m.max()),
        "top1_share_unmask": float(use_u.max()),
        "conf_mean": float((conf_m.mean() + conf_u.mean()) / 2),
        "entropy_norm_unmask": float(ent_u.mean()),
    }

    extras: dict = {
        "pid_mask": pid_m,
        "pid_unmask": pid_u,
        "conf": (conf_m + conf_u) / 2,
        "usage_mask": use_m,
        "usage_unmask": use_u,
        "conf_mask": conf_m,
        "conf_unmask": conf_u,
    }

    idx = _knn_indices(xyz, knn_k)
    if idx is not None:
        same = (pid_u[idx] == pid_u[:, None]).mean()
        m["proto_neighbor_same"] = float(same)
        m["proto_neighbor_chance"] = float((use_u**2).sum())
        m["proto_coherence_lift"] = m["proto_neighbor_same"] - m["proto_neighbor_chance"]

    if features is not None:
        proj, eig = _pca(features, 20000, rng)
        extras["pca_proj"], extras["eigvals"] = proj, eig
        m["feature_dim"] = int(features.shape[1])
        m["effective_rank"] = _effective_rank(eig)
        m["pca_top3_var"] = float(eig[:3].sum() / max(eig.sum(), 1e-12))
        # spread relative to feature magnitude: ~0 means every point maps to the same vector
        m["feature_spread"] = float(np.sqrt(eig.sum()) / (np.linalg.norm(features, axis=1).mean() + 1e-12))
        if idx is not None:
            nbr, rand = _neighbor_cosines(features, idx, rng)
            extras["cos_nbr"], extras["cos_rand"] = nbr, rand
            m["cos_neighbor"], m["cos_random"] = float(nbr.mean()), float(rand.mean())
            m["locality_gap"] = m["cos_neighbor"] - m["cos_random"]
            m["locality_auc"] = locality_auc(nbr, rand)
    return m, extras


def _check_collapse(m: dict, add) -> None:
    # collapse is a dataset-level property: prefer the usage pooled over all clouds (per-cloud usage is biased
    # by the few thousand points per cloud when there are thousands of prototypes)
    top1 = max(
        m.get("pooled_top1_share_mask", m["top1_share_mask"]), m.get("pooled_top1_share_unmask", m["top1_share_unmask"])
    )
    used = min(m.get("pooled_n_used_mask", m["n_used_mask"]), m.get("pooled_n_used_unmask", m["n_used_unmask"]))
    lvl = FAIL if (top1 > 0.8 or used < 3) else WARN if (top1 > 0.5 or used < 8) else PASS
    add(
        lvl,
        "prototype collapse",
        f"top-1 share {top1:.0%}, {used:.0f}/{m['n_prototypes']:.0f} used",
        "one/few prototypes win everywhere: classic SSL collapse (check centering/temperature/Sinkhorn)",
    )


def _check_masked_agreement(m: dict, add) -> None:
    if "st_agree_masked_lift" in m:
        lift = m["st_agree_masked_lift"]
        lvl = FAIL if lift < 0.02 else WARN if lift < 0.1 else PASS
        add(
            lvl,
            "masked student/teacher agreement",
            f"{m['st_agree_masked']:.0%} vs chance {m['st_agree_chance']:.0%}",
            "student cannot predict the teacher prototype of masked regions: mask objective not learned",
        )
    else:
        add(
            "INFO",
            "mask/unmask view agreement",
            "not assessed (export provides unmasked features only)",
            "both exported heads see the same unmasked teacher features",
        )


def _check_cross_view(m: dict, add) -> None:
    if m.get("cross_view_inputs_identical"):
        add(
            "INFO",
            "cross-view teacher consistency",
            f"trivial ({m.get('cross_view_proto_agree', 1.0):.0%}): both global views feed identical grid_coord/feat",
            "the global views differ only in `coord` jitter, which the encoder never reads; "
            "augment them differently (crop / rotate / scale, recompute grid_coord) for a real invariance task",
        )
    elif "cross_view_lift" in m:
        lift = m["cross_view_lift"]
        lvl = FAIL if lift < 0.05 else WARN if lift < 0.2 else PASS
        add(
            lvl,
            "cross-view teacher consistency",
            f"{m['cross_view_proto_agree']:.0%} vs chance {m['cross_view_chance']:.0%}",
            "matched points of two augmented views get different prototypes: no view invariance",
        )


def _check_coherence(m: dict, add) -> None:
    if "proto_coherence_lift" in m:
        lift = m["proto_coherence_lift"]
        lvl = FAIL if lift < 0.05 else WARN if lift < 0.2 else PASS
        add(
            lvl,
            "prototype spatial coherence",
            f"{m['proto_neighbor_same']:.0%} neighbors share proto vs chance {m['proto_neighbor_chance']:.0%}",
            "prototype ids carry no spatial structure beyond chance (noise, or a single prototype)",
        )


def _check_sharpness(m: dict, add) -> None:
    ent = m["entropy_norm_unmask"]
    lvl = FAIL if ent > 0.95 else WARN if ent > 0.8 else PASS
    add(
        lvl,
        "assignment sharpness",
        f"normalized entropy {ent:.2f} (1 = uniform)",
        "assignments near uniform: prototypes are not discriminative",
    )


def _check_locality(m: dict, add) -> None:
    if "locality_gap" in m:
        gap = m["locality_gap"]
        auc = m.get("locality_auc", 1.0)
        lvl = FAIL if (gap < 0.05 or auc < 0.6) else WARN if (gap < 0.15 or auc < 0.75) else PASS
        add(
            lvl,
            "feature locality",
            f"centred cos neighbor {m['cos_neighbor']:.2f} vs random {m['cos_random']:.2f} (AUC {auc:.2f})",
            "nearby points are no more similar than random ones: no spatial/semantic structure "
            "(note: a random-init PTv3 is already local, this only detects total failure)",
        )


def _check_correspondence(m: dict, reference: dict | None, add) -> None:
    for prefix, name, gate in (
        ("corr_light_", "correspondence retrieval (voxel dropout)", True),
        ("corr_", "correspondence retrieval (rotation+scale)", False),
    ):
        if f"{prefix}recall" not in m:
            continue
        recall, lift = m[f"{prefix}recall"], m[f"{prefix}recall_lift"]
        ref_recall = (reference or {}).get(f"{prefix}recall")
        ref = f", random init {ref_recall:.0%}" if ref_recall is not None else ""
        value = f"top-1 recall {recall:.0%} vs chance {m[f'{prefix}chance']:.0%}{ref}"
        if not gate:  # the current training never asks for rotation/scale invariance: informational only
            add("INFO", name, value, "")
            continue
        # no "better than random init" gate: a random PTv3 keeps local geometry through its sparse convs and pooling,
        # so it is a strong matcher; only a failure relative to chance indicates damage
        lvl = FAIL if lift < 0.05 else WARN if lift < 0.2 else PASS
        add(
            lvl,
            name,
            value,
            "features of the same surface point in a sub-sampled view are not matchable: "
            "representation is not robust to density changes",
        )


def _check_probe(m: dict, reference: dict | None, add) -> None:
    if "probe_r2_mean" in m:
        r2 = m["probe_r2_mean"]
        if reference and "probe_r2_mean" in reference:
            ref_r2 = reference["probe_r2_mean"]
            lvl = WARN if r2 < ref_r2 - 0.05 else PASS
            add(
                lvl,
                "geometry probe (held-out R^2)",
                f"{r2:.2f} vs random init {ref_r2:.2f}",
                "frozen features encode clearly less local geometry than a random init: SSL destroyed information "
                "(equal to random init is expected: a random PTv3 already preserves geometry)",
            )
        else:
            add(
                "INFO",
                "geometry probe (held-out R^2)",
                f"{r2:.2f}",
                "only meaningful relative to a random-init baseline",
            )


def _check_spread(m: dict, add) -> None:
    if "feature_spread" in m:
        sp = m["feature_spread"]
        lvl = FAIL if sp < 0.02 else WARN if sp < 0.1 else PASS
        add(
            lvl,
            "feature variance",
            f"std/norm {sp:.3f}",
            "all points map to (almost) the same vector: representation collapse",
        )


def _check_rank(m: dict, add) -> None:
    if "effective_rank" in m:
        r = m["effective_rank"]
        lvl = FAIL if r < 3 else WARN if r < 10 else PASS
        add(
            lvl,
            "feature effective rank",
            f"{r:.1f} of {m['feature_dim']:.0f} dims (top-3 PCs: {m['pca_top3_var']:.0%} var)",
            "features live in a tiny subspace: dimensional collapse",
        )


def build_verdict(m: dict, reference: dict | None = None) -> tuple[str, list[tuple[str, str, str, str]]]:
    """Return (overall, [(level, check, value, hint)]). Thresholds are heuristics.

    ``reference`` (metrics of a randomly initialised model with the same architecture) enables the
    "better than random init" checks, which are far more informative than absolute thresholds: a random PTv3
    already produces smooth, local features, so locality / coherence numbers alone cannot show learning.
    """
    rows: list[tuple[str, str, str, str]] = []

    def add(level: str, name: str, value: str, hint: str) -> None:
        rows.append((level, name, value, hint if level != PASS else ""))

    if not m["finite"]:
        add(FAIL, "finite logits", "NaN/Inf", "training diverged or export is broken")

    _check_collapse(m, add)
    _check_masked_agreement(m, add)
    _check_cross_view(m, add)
    _check_coherence(m, add)
    _check_sharpness(m, add)
    _check_locality(m, add)
    _check_correspondence(m, reference, add)
    _check_probe(m, reference, add)
    _check_spread(m, add)
    _check_rank(m, add)

    overall = FAIL if any(r[0] == FAIL for r in rows) else WARN if any(r[0] == WARN for r in rows) else PASS
    return overall, rows


def print_report(m: dict, overall: str, rows: list[tuple[str, str, str, str]]) -> None:
    print(f"\n=== SSL health report ({m['n_points']:,.0f} points, {m['n_prototypes']:.0f} prototypes) ===")
    for level, name, value, hint in rows:
        print(f"[{level}] {name}: {value}" + (f"\n       -> {hint}" if hint else ""))
    print(f"\nOverall: {overall}  (no sign of collapse != proven useful; confirm with a probe / compare checkpoints)\n")
