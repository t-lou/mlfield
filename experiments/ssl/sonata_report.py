"""Enrich / render a Sonata checkpoint-sweep report (output of ``eval_sonata_checkpoints.py``).

Works on the saved JSON/YAML report only (no model, no torch):

  * ``rank_checkpoints``    composite "learning score" per checkpoint and a recommended checkpoint
  * ``convergence``         per metric: is it still improving, on a plateau, or degrading (last checkpoints)
  * ``write_csv``           one row per checkpoint, all mean metrics (spreadsheet / plotting friendly)
  * ``write_html``          self-contained HTML page: verdict table, recommendation, alerts, baseline comparison,
                            small-multiple trend charts (mean +- std over clouds, random-init baseline dashed)

Standalone use::

    python -m experiments.ssl.sonata_report checkpoints/sonata/ssl_report.yaml \\
        --html checkpoints/sonata/ssl_report.html --csv checkpoints/sonata/ssl_report.csv

The composite score is a *heuristic for picking a checkpoint*, not a quality guarantee: every metric is min-max
scaled across the evaluated checkpoints, so scores are only comparable inside one report.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from pathlib import Path

import yaml

# (metric, direction, weight). Weight 2 = signals a random-init model cannot fake; weight 1 = health / robustness.
SCORE_METRICS: tuple[tuple[str, int, float], ...] = (
    ("st_info_gain_masked", +1, 2.0),
    ("st_agree_masked_lift", +1, 2.0),
    ("pooled_perplexity_unmask", +1, 2.0),
    ("pooled_top1_share_unmask", -1, 1.0),
    ("probe_r2_mean", +1, 1.0),
    ("corr_light_recall", +1, 1.0),
    ("locality_auc", +1, 1.0),
    ("effective_rank", +1, 1.0),
    ("entropy_norm_unmask", -1, 0.5),
)

# Charts: (metric, title, better) with better in {"higher", "lower", None}
CHARTS: tuple[tuple[str, str, str | None], ...] = (
    ("st_info_gain_masked", "Masked student/teacher information gain (nats)", "higher"),
    ("st_agree_masked_lift", "Masked agreement lift over chance", "higher"),
    ("pooled_perplexity_unmask", "Prototype perplexity (pooled over clouds)", "higher"),
    ("pooled_top1_share_unmask", "Top-1 prototype share (pooled)", "lower"),
    ("entropy_norm_unmask", "Assignment entropy (normalised)", None),
    ("probe_r2_mean", "Geometry probe, held-out R^2", "higher"),
    ("corr_light_recall", "Correspondence recall, voxel dropout", "higher"),
    ("corr_recall", "Correspondence recall, rotation+scale", "higher"),
    ("locality_auc", "Locality AUC (centred cosine)", "higher"),
    ("effective_rank", "Feature effective rank", "higher"),
    ("eval_loss_total", "Eval loss (targets move, rough)", "lower"),
    ("ema_gap", "EMA gap |teacher - student| / |teacher|", None),
)

LEVEL_COLOR = {"PASS": "#2e7d32", "WARN": "#ef6c00", "FAIL": "#c62828", "INFO": "#546e7a", "ERROR": "#c62828"}


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
def load_report(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) if path.suffix.lower() in {".yml", ".yaml"} else json.load(file)


def _value(result: dict, key: str) -> float | None:
    raw = result.get("ema_gap") if key == "ema_gap" else result.get("mean", {}).get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    return float(raw)


def _std(result: dict, key: str) -> float:
    raw = result.get("std", {}).get(key, 0.0)
    return float(raw) if isinstance(raw, (int, float)) and math.isfinite(raw) else 0.0


def evaluated(report: dict) -> list[dict]:
    return sorted((r for r in report.get("checkpoints", []) if "mean" in r), key=lambda r: r["step"])


# --------------------------------------------------------------------------- #
# Ranking / recommendation
# --------------------------------------------------------------------------- #
def rank_checkpoints(report: dict) -> dict:
    """Composite score in [0, 1] per checkpoint (weighted mean of min-max scaled metrics) + recommendation.

    FAIL checkpoints get no score and are never recommended. Metrics that are constant over the evaluated
    checkpoints carry no information and are skipped. With fewer than two usable checkpoints the score is omitted.
    """
    results = evaluated(report)
    usable = [r for r in results if r.get("verdict") != "FAIL"]
    table = [{"step": r["step"], "verdict": r["verdict"], "score": None, "contributions": {}} for r in results]
    by_step = {row["step"]: row for row in table}
    if len(usable) < 2:
        rec = {"step": usable[0]["step"], "reason": "only usable checkpoint"} if usable else None
        return {"recommended": rec, "table": table, "metrics_used": []}

    used = []
    sums = {r["step"]: 0.0 for r in usable}
    weights = {r["step"]: 0.0 for r in usable}
    for key, sign, weight in SCORE_METRICS:
        vals = {r["step"]: _value(r, key) for r in usable}
        present = {s: v for s, v in vals.items() if v is not None}
        if len(present) < 2:
            continue
        lo, hi = min(present.values()), max(present.values())
        if hi - lo < 1e-12:
            continue
        used.append(key)
        for step, v in present.items():
            scaled = (v - lo) / (hi - lo)
            scaled = scaled if sign > 0 else 1.0 - scaled
            sums[step] += weight * scaled
            weights[step] += weight
            by_step[step]["contributions"][key] = round(scaled, 3)
    for step in sums:
        if weights[step] > 0:
            by_step[step]["score"] = round(sums[step] / weights[step], 4)
    scored = [row for row in table if row["score"] is not None]
    best = max(scored, key=lambda row: (row["score"], row["step"])) if scored else None
    rec = None
    if best:
        runner = sorted((row for row in scored if row is not best), key=lambda row: -row["score"])[:1]
        rec = {
            "step": best["step"],
            "score": best["score"],
            "margin_to_next": round(best["score"] - runner[0]["score"], 4) if runner else None,
            "is_last": best["step"] == results[-1]["step"],
            "reason": "highest composite learning score among non-FAIL checkpoints",
        }
    return {"recommended": rec, "table": table, "metrics_used": used}


# --------------------------------------------------------------------------- #
# Convergence
# --------------------------------------------------------------------------- #
def convergence(report: dict, window: int = 3, tol: float = 0.05) -> dict:
    """Per metric: slope over the last ``window`` checkpoints relative to the metric's total range.

    ``status``: ``improving`` / ``plateau`` / ``degrading`` (``|change| <= tol * range`` is a plateau). Metrics
    with an undefined direction are skipped. Needs at least ``window`` evaluated checkpoints.
    """
    results = evaluated(report)
    out: dict[str, dict] = {}
    if len(results) < max(window, 3):
        return out
    for key, sign, _ in SCORE_METRICS:
        pts = [(r["step"], _value(r, key)) for r in results]
        pts = [(s, v) for s, v in pts if v is not None]
        if len(pts) < max(window, 3):
            continue
        values = [v for _, v in pts]
        span = max(values) - min(values)
        if span < 1e-12:
            out[key] = {"status": "plateau", "relative_change": 0.0}
            continue
        tail = pts[-window:]
        change = sign * (tail[-1][1] - tail[0][1]) / span
        status = "improving" if change > tol else "degrading" if change < -tol else "plateau"
        if status == "improving" and len(tail) >= 3:
            first, last = sign * (tail[1][1] - tail[0][1]), sign * (tail[-1][1] - tail[-2][1])
            if first > 0 and last < 0.3 * first:  # gains are shrinking: the last interval gave < 30 % of the first
                status = "slowing"
        out[key] = {"status": status, "relative_change": round(change, 4), "window_steps": [tail[0][0], tail[-1][0]]}
    counts = {s: sum(v["status"] == s for v in out.values()) for s in ("improving", "slowing", "plateau", "degrading")}
    out["_overall"] = {
        **counts,
        "suggestion": (
            "metrics degrade: consider the recommended checkpoint instead of the last one"
            if counts["degrading"] * 2 > sum(counts.values())
            else "most metrics still improve: keep training"
            if counts["improving"] > counts["slowing"] + counts["plateau"]
            else "gains are slowing / plateaued: more steps help little; check LR schedule, EMA and data"
        ),
    }
    return out


def enrich(report: dict) -> dict:
    """Add ``ranking`` and ``convergence`` to the report (in place) and return it."""
    report["ranking"] = rank_checkpoints(report)
    report["convergence"] = convergence(report)
    return report


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def write_csv(report: dict, path: Path) -> None:
    results = [r for r in report.get("checkpoints", []) if "mean" in r]
    keys = list(dict.fromkeys(k for r in results for k, v in r["mean"].items() if not isinstance(v, bool)))
    scores = {row["step"]: row["score"] for row in report.get("ranking", {}).get("table", [])}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "verdict", "score", "ema_gap", *keys])
        base = report.get("baseline")
        if base:
            writer.writerow(["random_init", base.get("verdict", ""), "", "", *[base["mean"].get(k, "") for k in keys]])
        for r in sorted(results, key=lambda r: r["step"]):
            writer.writerow(
                [
                    r["step"],
                    r["verdict"],
                    scores.get(r["step"], ""),
                    r.get("ema_gap", ""),
                    *[r["mean"].get(k, "") for k in keys],
                ]
            )


# --------------------------------------------------------------------------- #
# HTML / SVG
# --------------------------------------------------------------------------- #
def _fmt(v: float | None) -> str:
    if v is None:
        return "-"
    if abs(v) >= 1000 or (v != 0 and abs(v) < 1e-3):
        return f"{v:.3g}"
    return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:.1f}"


def _baseline_mean(report: dict, key: str) -> float | None:
    base = (report.get("baseline") or {}).get("mean", {}).get(key)
    base = (
        float(base) if isinstance(base, (int, float)) and not isinstance(base, bool) and math.isfinite(base) else None
    )
    return base


def _value_range(pts: list, base: float | None) -> tuple[float, float]:
    lows = [v - sd for _, v, sd in pts] + ([base] if base is not None else [])
    highs = [v + sd for _, v, sd in pts] + ([base] if base is not None else [])
    lo, hi = min(lows), max(highs)
    if hi - lo < 1e-12:
        lo, hi = lo - 0.5, hi + 0.5
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    return lo, hi


def _band_and_line(pts: list, px, py) -> list[str]:
    parts = []
    upper = " ".join(f"{px(s):.1f},{py(v + sd):.1f}" for s, v, sd in pts)
    lower = " ".join(f"{px(s):.1f},{py(v - sd):.1f}" for s, v, sd in reversed(pts))
    parts.append(f'<polygon points="{upper} {lower}" class="band"/>')
    parts.append(f'<polyline points="{" ".join(f"{px(s):.1f},{py(v):.1f}" for s, v, _ in pts)}" class="line"/>')
    return parts


def _baseline_line(base: float, yb: float, x_start: float, x_end: float) -> list[str]:
    return [
        f'<line x1="{x_start}" x2="{x_end}" y1="{yb:.1f}" y2="{yb:.1f}" class="base"/>',
        f'<text x="{x_end}" y="{yb - 3:.1f}" class="ax" text-anchor="end">random init {_fmt(base)}</text>',
    ]


def _point_marks(pts: list, best_step: int | None, px, py) -> list[str]:
    parts = []
    for s, v, _ in pts:
        cls = "pt best" if s == best_step else "pt"
        parts.append(
            f'<circle cx="{px(s):.1f}" cy="{py(v):.1f}" r="{4 if s == best_step else 2.6}" class="{cls}"><title>step {s}: {_fmt(v)}</title></circle>'
        )
    return parts


def _chart(report: dict, key: str, title: str, better: str | None, best_step: int | None) -> str:
    results = evaluated(report)
    pts = [(r["step"], _value(r, key), _std(r, key)) for r in results]
    pts = [(s, v, sd) for s, v, sd in pts if v is not None]
    if not pts:
        return ""
    base = _baseline_mean(report, key)
    w, h, left, right, top, bottom = 340, 190, 46, 10, 30, 28
    lo, hi = _value_range(pts, base)
    x0, x1 = pts[0][0], pts[-1][0]

    def px(step: float) -> float:
        return left + ((step - x0) / (x1 - x0) if x1 > x0 else 0.5) * (w - left - right)

    def py(v: float) -> float:
        return top + (1 - (v - lo) / (hi - lo)) * (h - top - bottom)

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">']
    parts.append(f'<text x="{left}" y="16" class="ct">{html.escape(title)}</text>')
    for frac in (0, 0.5, 1):
        val = lo + frac * (hi - lo)
        y = py(val)
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 4}" y="{y + 3:.1f}" class="ax" text-anchor="end">{_fmt(val)}</text>')
    for s, _, _ in (pts[0], pts[-1]) if len(pts) > 1 else (pts[0],):
        parts.append(f'<text x="{px(s):.1f}" y="{h - 10}" class="ax" text-anchor="middle">{s}</text>')
    if len(pts) > 1:
        parts.extend(_band_and_line(pts, px, py))
    if base is not None:
        parts.extend(_baseline_line(base, py(base), left, w - right))
    parts.extend(_point_marks(pts, best_step, px, py))
    if better:
        parts.append(
            f'<text x="{(left + w - right) / 2:.0f}" y="{h - 10}" class="ax" text-anchor="middle">{better} is better</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


_CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1b1f23;background:#fff;max-width:1180px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px;border-bottom:1px solid #d0d7de;padding-bottom:4px}
.meta{color:#57606a;font-size:12px}.pill{display:inline-block;padding:1px 8px;border-radius:10px;color:#fff;font-size:12px}
table{border-collapse:collapse;font-size:13px}td,th{padding:3px 10px;border-bottom:1px solid #eaeef2;text-align:right}
th{background:#f6f8fa}td:first-child,th:first-child{text-align:left}.l{text-align:left}
.rec{background:#e8f5e9;border:1px solid #a5d6a7;padding:10px 14px;border-radius:6px}
.warn{background:#fff3e0;border:1px solid #ffcc80;padding:8px 12px;border-radius:6px;margin:6px 0}
.grid-charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
svg{width:100%;height:auto;background:#fafbfc;border:1px solid #eaeef2;border-radius:6px}
.ct{font-size:11px;font-weight:600;fill:#24292f}.ax{font-size:9px;fill:#57606a}.grid{stroke:#e1e4e8;stroke-width:1}
.line{fill:none;stroke:#1565c0;stroke-width:1.8}.band{fill:#1565c0;opacity:.12}.base{stroke:#8d6e63;stroke-width:1.2;stroke-dasharray:4 3}
.pt{fill:#1565c0}.pt.best{fill:#2e7d32;stroke:#fff;stroke-width:1.5}
"""


def _pill(level: str) -> str:
    return f'<span class="pill" style="background:{LEVEL_COLOR.get(level, "#546e7a")}">{html.escape(level)}</span>'


def _recommendation_section(rec: dict | None, conv: dict, evidence: dict) -> list[str]:
    esc = html.escape
    out = []
    out.append("<h2>Recommendation</h2>")
    if rec:
        extra = " It is also the last checkpoint." if rec.get("is_last") else " Later checkpoints scored lower."
        margin = f", margin to runner-up {rec['margin_to_next']:.3f}" if rec.get("margin_to_next") is not None else ""
        score = f" (composite score {rec['score']:.3f}{margin})" if rec.get("score") is not None else ""
        out.append(
            f"<div class='rec'><b>Step {rec['step']}</b>{score}.{extra}<br><span class='meta'>{esc(rec['reason'])}. "
            "Heuristic: min-max scaled over this report only, not a guarantee of downstream quality.</span></div>"
        )
    else:
        out.append("<div class='warn'>No usable (non-FAIL) checkpoint.</div>")
    overall = conv.get("_overall")
    if overall:
        out.append(
            f"<p>Convergence over the last checkpoints: {overall['improving']} metrics improving, {overall['slowing']} slowing, {overall['plateau']} plateaued, "
            f"{overall['degrading']} degrading &rarr; <b>{esc(overall['suggestion'])}</b>.</p>"
        )
    if evidence:
        out.append(
            f"<p>Beats random init on <b>{evidence['passed']} of {evidence['of']}</b> learning-evidence metrics at step {evidence['step']}.</p>"
        )
    return out


_COLUMNS = (
    ("score", None, "{:.3f}"),
    ("loss", "eval_loss_total", "{:.3f}"),
    ("perplexity", "pooled_perplexity_unmask", "{:.1f}"),
    ("top-1", "pooled_top1_share_unmask", "{:.0%}"),
    ("info gain", "st_info_gain_masked", "{:.3f}"),
    ("agree lift", "st_agree_masked_lift", "{:.3f}"),
    ("probe R2", "probe_r2_mean", "{:.2f}"),
    ("recall", "corr_light_recall", "{:.0%}"),
    ("loc. AUC", "locality_auc", "{:.2f}"),
    ("eff. rank", "effective_rank", "{:.1f}"),
)


def _row(cols: tuple, label: str, verdict: str, mean: dict, score, gap, bold=False) -> str:
    cells = []
    for name, key, fmt in cols:
        v = score if name == "score" else mean.get(key)
        cells.append(fmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else "-")
    label = f"<b>{label}</b>" if bold else label
    return (
        f"<tr><td>{label}</td><td>{_pill(verdict)}</td>"
        + "".join(f"<td>{c}</td>" for c in cells)
        + f"<td>{gap}</td></tr>"
    )


def _checkpoint_table(report: dict, results: list, failed: list, ranking: dict, best_step) -> list[str]:
    esc = html.escape
    out = []
    cols = _COLUMNS
    scores = {row["step"]: row["score"] for row in ranking.get("table", [])}
    out.append(
        "<h2>Checkpoints</h2><table><tr><th>step</th><th>verdict</th>"
        + "".join(f"<th>{c}</th>" for c, _, _ in cols)
        + "<th>EMA gap</th></tr>"
    )

    if report.get("baseline"):
        out.append(
            _row(
                cols,
                "random init",
                report["baseline"].get("verdict", "-"),
                report["baseline"].get("mean", {}),
                None,
                "-",
            )
        )
    for r in results:
        out.append(
            _row(
                cols,
                str(r["step"]),
                r["verdict"],
                r["mean"],
                scores.get(r["step"]),
                f"{r.get('ema_gap', 0):.4f}",
                r["step"] == best_step,
            )
        )
    for r in failed:
        out.append(
            f"<tr><td>{r['step']}</td><td>{_pill('ERROR')}</td><td class='l' colspan='{len(cols) + 1}'>{esc(str(r.get('error', '')))}</td></tr>"
        )
    out.append("</table>")
    return out


def _alert_section(alerts: list) -> list[str]:
    esc = html.escape
    out = []
    if alerts:
        out.append("<h2>Alerts (regressions between consecutive checkpoints)</h2>")
        for a in alerts:
            out.append(
                f"<div class='warn'>step {a['step']}: <b>{esc(str(a['metric']))}</b> {esc(_fmt(a['previous']) if isinstance(a['previous'], (int, float)) else str(a['previous']))} "
                f"&rarr; {esc(_fmt(a['current']) if isinstance(a['current'], (int, float)) else str(a['current']))}</div>"
            )
    return out


def _convergence_table(conv: dict) -> list[str]:
    esc = html.escape
    out = []
    out.append(
        "<h2>Convergence per metric</h2><table><tr><th>metric</th><th>status</th><th>relative change (last window)</th></tr>"
    )
    for key, info in conv.items():
        if key.startswith("_"):
            continue
        color = {"improving": "#2e7d32", "slowing": "#ef6c00", "degrading": "#c62828"}.get(info["status"], "#546e7a")
        out.append(
            f"<tr><td>{esc(key)}</td><td style='color:{color}'>{info['status']}</td><td>{info['relative_change']:+.3f}</td></tr>"
        )
    out.append("</table>")
    return out


def _last_checkpoint_section(results: list) -> list[str]:
    """Checks (and per-cloud verdicts) of the last checkpoint."""
    esc = html.escape
    out = []
    last = results[-1]
    out.append(
        f"<h2>Checks of the last checkpoint (step {last['step']})</h2><table><tr><th>check</th><th>level</th><th class='l'>value</th></tr>"
    )
    for chk in last.get("checks", []):
        out.append(
            f"<tr><td>{esc(chk['check'])}</td><td>{_pill(chk['level'])}</td><td class='l'>{esc(str(chk['value']))}</td></tr>"
        )
    out.append("</table>")
    if any(r.get("per_cloud") for r in results):
        out.append(
            "<h2>Per-cloud verdicts (last checkpoint)</h2><table><tr><th>cloud</th><th>verdict</th><th>top-1</th><th>info gain</th><th>agree lift</th><th>loc. AUC</th></tr>"
        )
        for pc in last.get("per_cloud", []):
            met = pc.get("metrics", {})
            out.append(
                f"<tr><td>{esc(Path(pc['cloud']).name)}</td><td>{_pill(pc.get('verdict', 'ERROR'))}</td>"
                f"<td>{_fmt(met.get('top1_share_unmask'))}</td><td>{_fmt(met.get('st_info_gain_masked'))}</td><td>{_fmt(met.get('st_agree_masked_lift'))}</td><td>{_fmt(met.get('locality_auc'))}</td></tr>"
            )
        out.append("</table>")
    return out


def render_html(report: dict) -> str:
    esc = html.escape
    meta = report.get("meta", {})
    results = evaluated(report)
    failed = [r for r in report.get("checkpoints", []) if "mean" not in r]
    ranking = report.get("ranking") or rank_checkpoints(report)
    conv = report.get("convergence") or convergence(report)
    rec = ranking.get("recommended")
    best_step = rec["step"] if rec else None
    out = [
        f"<!doctype html><html><head><meta charset='utf-8'><title>Sonata SSL report</title><style>{_CSS}</style></head><body>"
    ]
    out.append("<h1>Sonata SSL checkpoint report</h1>")
    out.append(
        f"<div class='meta'>{esc(str(meta.get('checkpoint_dir', '')))} on {len(meta.get('clouds', []))} clouds "
        f"({esc(str(meta.get('pcd_dir', '')))}), T={meta.get('assignment_temperature', '?')}, "
        f"{meta.get('points_per_cloud', '?')} points/cloud, created {esc(str(meta.get('created', '')))}</div>"
    )

    out.extend(_recommendation_section(rec, conv, report.get("learning_evidence") or {}))

    out.extend(_checkpoint_table(report, results, failed, ranking, best_step))

    out.extend(_alert_section(report.get("alerts") or []))

    out.append("<h2>Trends</h2><div class='grid-charts'>")
    out.extend(_chart(report, key, title, better, best_step) for key, title, better in CHARTS)
    out.append(
        "</div><p class='meta'>Line = mean over clouds, band = +-1 std over clouds, dashed = random-init reference, green = recommended checkpoint.</p>"
    )

    if conv:
        out.extend(_convergence_table(conv))

    if results:
        out.extend(_last_checkpoint_section(results))
    out.append(f"<p class='meta'>{esc(str(meta.get('note', '')))}</p></body></html>")
    return "".join(out)


def write_html(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", type=Path, help="ssl_report.json / .yaml from eval_sonata_checkpoints")
    parser.add_argument("--html", type=Path, help="Write a self-contained HTML report")
    parser.add_argument("--csv", type=Path, help="Write one row per checkpoint")
    parser.add_argument("--update", action="store_true", help="Write ranking/convergence back into the report file")
    args = parser.parse_args()
    try:
        report = enrich(load_report(args.report))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    rec = report["ranking"]["recommended"]
    print(f"recommended checkpoint: {rec['step'] if rec else 'none'}")
    if args.html:
        write_html(report, args.html)
        print(f"Saved {args.html}")
    if args.csv:
        write_csv(report, args.csv)
        print(f"Saved {args.csv}")
    if args.update:
        with args.report.open("w", encoding="utf-8") as file:
            if args.report.suffix.lower() in {".yml", ".yaml"}:
                yaml.safe_dump(report, file, sort_keys=False, width=120)
            else:
                json.dump(report, file, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
