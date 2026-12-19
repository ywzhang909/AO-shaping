"""Write the task-A figure set from the frozen run products under ``data/debug/jepa``.

Every figure reads only files a run already wrote (``baseline_metrics.json``,
``<arm>/rows.json``, ``<arm>/summary.json``, ``compare/rows.json``), so the figure
can be regenerated without a GPU and every value in it is traceable to a raw row
record.  Nothing here computes a metric: the numbers are copied from the rows.

Outputs land in ``out_dir`` (default ``data/debug/jepa/task_a_figures``):

* ``headline_arms.png`` -- per-arm mean ``shape_sum_delta`` with per-scenario
  spread, plus the frozen ``target_shape_sum`` reference;
* ``paired_vs_baseline.png`` -- paired differences against a chosen baseline arm,
  one marker per test scenario, with the median;
* ``per_family.png`` -- per-family mean ``shape_sum_delta`` per arm, the axis on
  which a shape-prior advantage would show up first;
* ``seed_agreement.png`` -- per-seed delta relative to the same baseline, when
  more than one seed has been run.

matplotlib only (already a repository dependency); the dark style is set here so
the figures do not depend on a user rc file.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_ROOT = Path("data/debug/jepa")
#: Metric the frozen protocol makes primary for task A (protocol §3.3).
PRIMARY = "shape_sum_delta"
#: Arm order for every figure, so panels line up across figures.
ARM_ORDER = (
    "A0_flat",
    "A1_gs_5",
    "A1_gs_20",
    "A1_gs_60",
    "A2_spgd_20",
    "A3_teacher300",
    "A4_supervised_unet",
    "A5_jepa_probe",
    "A6_jepa_world_model",
    "A6_ablate_ema",
    "A6_ablate_action",
    "A6_ablate_physical_prior",
)

#: ``ARM_ORDER`` names versus the names the run products actually use.  The
#: baseline writer appends a suffix to distinguish variants of one configured
#: value (``A0_flat_x`` for the plain flat frame), and an ordering that silently
#: missed it would drop that arm to the end of every panel.
_ALIASES = {"A0_flat": ("A0_flat_x",)}


def _order_key(arm: str) -> tuple[int, str]:
    for i, canonical in enumerate(ARM_ORDER):
        if arm == canonical or arm in _ALIASES.get(canonical, ()):
            return (i, arm)
    return (len(ARM_ORDER), arm)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#111318",
            "axes.facecolor": "#111318",
            "savefig.facecolor": "#111318",
            "axes.edgecolor": "#4a4f5a",
            "axes.labelcolor": "#d8dbe2",
            "axes.grid": True,
            "grid.color": "#2a2e37",
            "grid.linewidth": 0.6,
            "xtick.color": "#aab0bb",
            "ytick.color": "#aab0bb",
            "text.color": "#d8dbe2",
            "legend.facecolor": "#171a20",
            "legend.edgecolor": "#4a4f5a",
            "font.size": 9,
            "axes.titlesize": 10,
        }
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _runs_under(root: Path, run_ids: list[str] | None) -> list[Path]:
    """Run directories to read: ``root`` itself when it is one, else its children.

    ``--root`` may name either the parent of several runs (the default
    ``data/debug/jepa``) or a single run directory, and an explicit ``--run``
    always resolves relative to the parent form; guessing this wrong silently
    yields an empty figure set, so the test is on the run's own markers.
    """
    if run_ids:
        return [root / r for r in run_ids]
    if (root / "baseline_metrics.json").exists() or (root / "config.json").exists():
        return [root]
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def _arm_rows(root: Path, run_ids: list[str] | None) -> dict[str, list[dict]]:
    """Collect ``{arm: [row, ...]}`` from the run directories that carry rows.

    Two layouts exist under ``data/debug/jepa``: an arm run (``<run>/<arm>/rows.json``)
    and the frozen baseline (``<run>/baseline_metrics.json`` whose ``arms`` map
    holds the same row records).  Both are read here so a single figure draws the
    traditional and the learned arms side by side; each row keeps ``_run``,
    ``_arm`` and ``seed`` so the pairing key is explicit.
    """
    arms: dict[str, list[dict]] = defaultdict(list)
    for run in _runs_under(root, run_ids):
        baseline_path = run / "baseline_metrics.json"
        if baseline_path.exists():
            payload = _load_json(baseline_path)
            for arm_name, record in payload.get("arms", {}).items():
                for row in record.get("rows", []):
                    row = dict(row)
                    row["seed"] = record.get("seed", row.get("seed"))
                    row["_run"] = run.name
                    row["_arm"] = arm_name
                    arms[arm_name].append(row)
            continue
        for arm_dir in sorted(run.iterdir()):
            rows_path = arm_dir / "rows.json"
            if not arm_dir.is_dir() or not rows_path.exists():
                continue
            payload = _load_json(rows_path)
            rows = payload.get("rows", payload) if isinstance(payload, dict) else payload
            for row in rows:
                row = dict(row)
                row["_run"] = run.name
                row["_arm"] = arm_dir.name
                arms[arm_dir.name].append(row)
    return dict(arms)


def _arms_config(root: Path, run_ids: list[str] | None) -> dict:
    """``arms_config`` of the first run manifest found under ``root``."""
    for run in _runs_under(root, run_ids):
        manifest = run / "config.json"
        if manifest.exists():
            return _load_json(manifest).get("arms_config", {})
    return {}


def _ordered(names) -> list[str]:
    return sorted(names, key=_order_key)


def _arm_label(arm: str) -> str:
    return arm.replace("A6_ablate_", "A6−").replace("A0_flat_x", "A0 flat").replace("_", " ")


def _values(rows: list[dict], metric: str) -> np.ndarray:
    out = []
    for row in rows:
        value = row.get(metric)
        if value is None or not np.isfinite(value):
            out.append(np.nan)
        else:
            out.append(float(value))
    return np.asarray(out, dtype=float)


def _scenario_key(row: dict) -> tuple:
    """Pairing key shared by every arm on the same scenario (protocol §5).

    ``scenario`` is the frozen scenario index, identical across arms and runs;
    the seed joins it so a multi-seed table never pairs two seeds' scenario 40.
    """
    return (row.get("seed"), row.get("scenario", row.get("index")))


def _colour(i: int, n: int) -> str:
    palette = ["#5aa9e6", "#7ed3b2", "#f2c14e", "#ef8354", "#b8a4f5", "#e06c9f"]
    return palette[i % len(palette)]


def figure_headline(arms: dict[str, list[dict]], arms_cfg: dict, out_dir: Path) -> Path | None:
    names = [a for a in _ordered(arms) if arms[a]]
    if not names:
        return None
    target = arms_cfg.get("target_shape_sum")
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    for i, name in enumerate(names):
        vals = _values(arms[name], PRIMARY)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        colour = "#9aa3b2" if name.startswith(("A0", "A1", "A2", "A3")) else _colour(i, len(names))
        ax.scatter(
            np.full(vals.size, i) + np.random.default_rng(0).uniform(-0.16, 0.16, vals.size),
            vals,
            s=7,
            alpha=0.35,
            color=colour,
            linewidths=0,
        )
        ax.plot([i - 0.33, i + 0.33], [np.median(vals)] * 2, color=colour, lw=2.2)
        ax.annotate(
            f"{np.mean(vals):+.3f}",
            (i, np.median(vals)),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8,
            color=colour,
        )
    if target is not None:
        ax.axhline(0.0, color="#6d7686", lw=0.9, ls="--")
        ax.annotate(
            "target level (delta = 0)",
            (len(names) - 0.5, 0.0),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color="#8a93a3",
        )
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([_arm_label(n) for n in names], rotation=20, ha="right")
    ax.set_ylabel(f"{PRIMARY} (higher is better; 0 = target)")
    ax.set_title("Task A: per-scenario shape_sum_delta by arm (dots = scenarios, bar = median)")
    path = out_dir / "headline_arms.png"
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def figure_paired(arms: dict[str, list[dict]], baseline: str, out_dir: Path) -> Path | None:
    if baseline not in arms or not arms[baseline]:
        return None
    base = {}
    for row in arms[baseline]:
        value = row.get(PRIMARY)
        if value is not None and np.isfinite(value):
            base[_scenario_key(row)] = float(value)
    names = [a for a in _ordered(arms) if a != baseline and arms[a]]
    deltas: list[tuple[str, np.ndarray]] = []
    for name in names:
        diff = []
        for row in arms[name]:
            key = _scenario_key(row)
            value = row.get(PRIMARY)
            if key in base and value is not None and np.isfinite(value):
                diff.append(float(value) - base[key])
        if diff:
            deltas.append((name, np.asarray(diff)))
    if not deltas:
        return None
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.axhline(0.0, color="#6d7686", lw=1.0, ls="--")
    for i, (name, diff) in enumerate(deltas):
        colour = _colour(i, len(deltas))
        jitter = np.random.default_rng(i + 1).uniform(-0.15, 0.15, diff.size)
        ax.scatter(np.full(diff.size, i) + jitter, diff, s=10, alpha=0.55, color=colour, linewidths=0)
        ax.plot([i - 0.3, i + 0.3], [np.median(diff)] * 2, color=colour, lw=2.4)
        ax.annotate(
            f"med {np.median(diff):+.3f}\nwin {np.mean(diff < 0) * 100:.0f}%",
            (i, np.median(diff)),
            # Negate the offset for arms whose median sits high in the panel, so
            # the label never collides with the panel title or the zero line.
            textcoords="offset points",
            xytext=(0, -26 if np.median(diff) > 0.6 * float(diff.max()) else 10),
            ha="center",
            fontsize=8,
            color=colour,
        )
    ax.set_xticks(range(len(deltas)))
    ax.set_xticklabels([_arm_label(n) for n, _ in deltas], rotation=20, ha="right")
    ax.set_ylabel(f"{PRIMARY} minus {_arm_label(baseline)} (negative = better)")
    ax.set_title(f"Task A: paired per-scenario difference against {_arm_label(baseline)}")
    path = out_dir / "paired_vs_baseline.png"
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def figure_family(arms: dict[str, list[dict]], out_dir: Path) -> Path | None:
    families = sorted({r.get("family") for rows in arms.values() for r in rows if r.get("family")})
    names = [a for a in _ordered(arms) if arms[a]]
    if not families or not names:
        return None
    matrix = np.full((len(names), len(families)), np.nan)
    for i, name in enumerate(names):
        buckets: dict[str, list[float]] = defaultdict(list)
        for row in arms[name]:
            value = row.get(PRIMARY)
            if value is not None and np.isfinite(value) and row.get("family"):
                buckets[row["family"]].append(float(value))
        for j, family in enumerate(families):
            if buckets.get(family):
                matrix[i, j] = np.mean(buckets[family])
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    finite = matrix[np.isfinite(matrix)]
    lo = finite.min() if finite.size else -1.0
    hi = finite.max() if finite.size else 0.0
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=lo, vmax=hi)
    ax.set_xticks(range(len(families)))
    ax.set_xticklabels(families, rotation=20, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([_arm_label(n) for n in names])
    for i in range(len(names)):
        for j in range(len(families)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=7, color="#0d0f13")
    ax.set_title(f"Task A: mean {PRIMARY} per target family (arm x family)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=PRIMARY)
    path = out_dir / "per_family.png"
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def figure_seeds(arms: dict[str, list[dict]], baseline: str, out_dir: Path) -> Path | str:
    """Seed-agreement panel; returns a skip reason instead of a path when N/A."""
    if len({r.get("seed") for rows in arms.values() for r in rows if r.get("seed") is not None}) < 2:
        return "only one seed present: the seed-agreement panel needs at least two"
    names = [a for a in _ordered(arms) if a != baseline and arms[a]]
    per_seed: dict[str, dict[int, float]] = defaultdict(dict)
    for name in names:
        by_seed: dict[int, list[float]] = defaultdict(list)
        for row in arms[name]:
            seed = row.get("seed")
            value = row.get(PRIMARY)
            if seed is not None and value is not None and np.isfinite(value):
                by_seed[int(seed)].append(float(value))
        for seed, vals in by_seed.items():
            per_seed[name][seed] = float(np.mean(vals))
    seed_ids = sorted({s for d in per_seed.values() for s in d})
    if len(seed_ids) < 2 or not names:
        return "no arm carries rows for two different seeds"
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.axhline(0.0, color="#6d7686", lw=0.9, ls="--")
    for i, name in enumerate(names):
        ys = [per_seed[name].get(s, np.nan) for s in seed_ids]
        ax.plot(range(len(seed_ids)), ys, marker="o", lw=1.6, ms=5, color=_colour(i, len(names)), label=_arm_label(name))
    ax.set_xticks(range(len(seed_ids)))
    ax.set_xticklabels([f"seed {s}" for s in seed_ids])
    ax.set_ylabel(PRIMARY)
    ax.set_title("Task A: per-seed mean shape_sum_delta (seed agreement)")
    ax.legend(fontsize=7, ncol=2)
    path = out_dir / "seed_agreement.png"
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return str(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--run", nargs="*", default=None, help="run ids under --root (default: all)")
    parser.add_argument("--compare", default=None, help="compare_arms output dir (rows.json)")
    parser.add_argument("--baseline", default="A3_teacher300")
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT / "task_a_figures")
    args = parser.parse_args(argv)

    _style()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = _arm_rows(Path(args.root), args.run)
    arms_cfg = _arms_config(Path(args.root), args.run)
    written: list[str] = []
    skipped: list[str] = []
    headline = figure_headline(arms, arms_cfg, out_dir)
    paired = figure_paired(arms, args.baseline, out_dir)
    family = figure_family(arms, out_dir)
    for name, result in (
        ("headline_arms.png", headline),
        ("paired_vs_baseline.png", paired),
        ("per_family.png", family),
    ):
        if result is not None:
            written.append(str(result))
        else:
            skipped.append(f"{name}: no arm carried the primary metric")
    seed_figure = figure_seeds(arms, args.baseline, out_dir)
    if seed_figure.endswith(".png"):
        written.append(seed_figure)
    else:
        skipped.append(f"seed_agreement.png: {seed_figure}")
    print(
        json.dumps(
            {"figures": written, "skipped": skipped, "arms": _ordered(arms)},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
