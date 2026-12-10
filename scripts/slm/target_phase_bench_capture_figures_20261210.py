"""Figures for the 2026-12-10 target→phase 44-frame bench capture report.

Read-only: reads ``capture_manifest.json`` already on disk.  Never opens the
SLM or CCD, never takes the bench lock.

Outputs two figures into ``report/shape_trials/target_phase_bench_capture_20261209/figures/``:

1. ``fig1_relative_judgment.png``
   Ruling-C relative metrics: EE_ROI and core-CV delta of the shaped frame vs
   the *blaze geometric control* (``_3_transfer``, NOT the transfer-shaping
   algorithm baseline), per shape (seed/final).  Positive everywhere (incl. the
   unseen ``cross``) is a constructive result (blaze pushes the beam out of the
   target box), not a completion claim.
2. ``fig2_metric_landscape.png``
   Absolute frozen-denominator EE_ROI and core CV by role (zero/self/other/
   transfer=blaze control) per shape, showing that absolute EE_ROI ~1e-3 is
   structural (target box is a tiny subset of the full frame), not a quality
   signal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 以文件形式启动时只有脚本自己的目录在 ``sys.path`` 上, 仓库根与 ``src``/``scripts``
# 都要自己补 (与 ``scripts/`` 下其它脚本同一约定)。
for _entry in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import matplotlib

matplotlib.use("Agg")
from scripts._common.plot_style import setup_cjk_font

setup_cjk_font()
import matplotlib.pyplot as plt
import numpy as np

SHAPES = ("square", "triangle", "circle", "star", "cross")
ROLE_ORDER = ("zero", "self", "other", "transfer")


def _load_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "capture_manifest.json").read_text(encoding="utf-8"))


def _group_table(manifest: dict) -> list[dict]:
    """Flatten plan_a groups into per-(shape, variant) rows with role metrics."""
    rows: list[dict] = []
    for g in manifest["plan_a"]["groups"]:
        role_metrics: dict[str, dict] = {}
        for r in g["metric_rows"]:
            role_metrics[r["role"]] = r["metrics"]
        rows.append(
            {
                "shape": g["shape"],
                "variant": g["variant"],
                "role_metrics": role_metrics,
                "relative": g["relative"],
                "pearson": g["two_phase_pearson"],
                "drift": g["drift_zero_to_flatpre_px"],
            }
        )
    return rows


def _plot_fig1(rows: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(SHAPES))
    width = 0.35
    for ax, key, ylabel, title in (
        (axes[0], "self_ee_vs_transfer", r"$\Delta$ EE$_{ROI}$ (self − blaze)", "EE_ROI 相对 blaze 几何对照"),
        (axes[1], "self_cv_vs_transfer", r"$\Delta$ 核心 CV (self − blaze)", "核心 CV 相对 blaze 几何对照"),
    ):
        seed_vals: list[float] = []
        final_vals: list[float] = []
        for s in SHAPES:
            gs = [r for r in rows if r["shape"] == s]
            sv = [r["relative"][key] for r in gs if r["variant"] == "seed"]
            fv = [r["relative"][key] for r in gs if r["variant"] == "final"]
            seed_vals.append(sv[0] if sv else float("nan"))
            final_vals.append(fv[0] if fv else float("nan"))
        ax.bar(x - width / 2, seed_vals, width, label="seed", color="#4C72B0")
        ax.bar(x + width / 2, final_vals, width, label="final", color="#DD8452")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(SHAPES)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_fig2(rows: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, ylabel, title in (
        (axes[0], "ee_roi", "EE$_{ROI}$（冻结全帧分母）", "绝对 EE$_{ROI}$（结构量级）"),
        (axes[1], "cv", "核心 CV", "绝对核心 CV"),
    ):
        x = np.arange(len(SHAPES))
        width = 0.2
        offsets = np.linspace(-1.5 * width, 1.5 * width, len(ROLE_ORDER))
        colors = ["#C44E52", "#4C72B0", "#55A868", "#8172B3"]
        for off, role, col in zip(offsets, ROLE_ORDER, colors):
            vals: list[float] = []
            for s in SHAPES:
                gs = [r for r in rows if r["shape"] == s]
                sel = [r["role_metrics"][role][metric] for r in gs if role in r["role_metrics"]]
                vals.append(float(np.mean(sel)) if sel else np.nan)
            ax.bar(x + off, vals, width, label=("transfer(blaze)" if role == "transfer" else role), color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(SHAPES)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(
            "data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z"
        ),
        help="capture run directory holding capture_manifest.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "report/shape_trials/target_phase_bench_capture_20261209/figures"
        ),
        help="directory to write the two PNG figures",
    )
    args = parser.parse_args(argv)

    manifest = _load_manifest(args.run_dir)
    rows = _group_table(manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    f1 = args.out_dir / "fig1_relative_judgment.png"
    f2 = args.out_dir / "fig2_metric_landscape.png"
    _plot_fig1(rows, f1)
    _plot_fig2(rows, f2)
    print(f"wrote {f1} ({f1.stat().st_size} bytes)")
    print(f"wrote {f2} ({f2.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
