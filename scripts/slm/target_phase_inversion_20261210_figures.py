"""Generate report figures for the offline target→phase inversion study.

Reads the JSON artefacts under ``data/debug/target_phase_inversion_20261210`` and
writes PNGs into ``report/shape_trials/target_phase_inversion_20261210/figures``.
Purely offline; no device, no second FFT.

Usage (repo root, project .venv)::
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_inversion_20261210_figures.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts._common.plot_style import setup_cjk_font  # noqa: E402

DATA = ROOT / "data/debug/target_phase_inversion_20261210"
DEFAULT_FIG = ROOT / "report/shape_trials/target_phase_inversion_20261210/figures"


def _read(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def fig_radius_scan(fig_dir: Path) -> None:
    rs = _read("radius_scan.json")
    anchors = rs["anchors"]
    scan = rs["scan"]
    pr = [s["mean_pearson"] for s in scan]
    ratio = [s["mean_total_ratio"] for s in scan]

    knee = rs["knee_evidence"]
    kr, ke = knee["radii"], knee["e_ratio"]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a0 = ax[0]
    a0.plot(anchors, pr, "o-", color="#1f77b4", label="few-shot 远场 Pearson")
    a0.axvline(PHYS := rs["physical_radius"], color="#888", ls="--", lw=1,
               label=f"实测光瞳 R={PHYS:.0f}")
    a0.axvline(rs["selected_radius"], color="#d62728", ls=":", lw=1.5,
               label=f"选定 R={rs['selected_radius']:.0f}")
    a0.set_xlabel("光瞳门控半径 R（面板 px）")
    a0.set_ylabel("锚点平均 Pearson（未扣减）")
    a0.set_title("(a) few-shot 半径锚点扫描")
    a0.grid(alpha=.25); a0.legend(fontsize=8)

    a1 = ax[1]
    a1.plot(kr, ke, "s-", color="#2ca02c")
    a1.axhline(0.5, color="#d62728", ls="--", lw=1, label="E(r)/E(0)=0.5")
    a1.set_xlabel("面板半径 r（px）")
    a1.set_ylabel("实测 E(r)/E(0)")
    a1.set_title("(b) 实测能量占比扫描（与离线 R 不同口径）")
    a1.grid(alpha=.25); a1.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_radius_scan.png", dpi=150)
    plt.close(fig)


def fig_metric_comparison(fig_dir: Path) -> None:
    v = _read("validation.json")
    methods = [
        ("本方法反演", v["inverted"]["cross_seed"]),
        ("迁移 shaping 基线", v["transfer_shaping"]),
        ("0 相位（模型）", v["zero_phase"]),
        ("blaze 几何对照（实测）", v["blaze_geometric_control"]),
    ]
    labels = [m[0] for m in methods]
    ee = [m[1]["metrics"]["ee_roi"] for m in methods]
    cv = [m[1]["metrics"]["cv"] for m in methods]
    pear = [m[1]["metrics"]["target_pearson"] for m in methods]

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.0))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    specs = [
        (ax[0], ee, "EE_ROI（窗口能量占比，未扣减）"),
        (ax[1], cv, "核心 CV（越低越均匀）"),
        (ax[2], pear, "目标 Pearson（形状相关性）"),
    ]
    for a, vals, title in specs:
        a.bar(labels, vals, color=colors, alpha=.85)
        a.set_title(title, fontsize=10)
        a.tick_params(axis="x", labelrotation=18, labelsize=8)
        for i, val in enumerate(vals):
            a.text(i, val, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        a.grid(alpha=.2, axis="y")
    fig.suptitle("留出形状 cross：模型空间指标对比（同一适配前向，未扣减判据）", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_metric_comparison.png", dpi=150)
    plt.close(fig)


def fig_forward_fidelity(fig_dir: Path) -> None:
    v = _read("validation.json")
    hv = v["heldout_forward_fidelity"]
    before, after = hv["before_unadapted"], hv["after_adapted"]

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    a = ax[0]
    a.bar(["未适配", "适配后"], [before["pearson"], after["pearson"]],
          color=["#bbb", "#1f77b4"], alpha=.9)
    a.set_ylabel("前向对实测帧 Pearson")
    a.set_title("(a) 留出帧形状一致性")
    for i, val in enumerate([before["pearson"], after["pearson"]]):
        a.text(i, val, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    a.grid(alpha=.2, axis="y")

    a = ax[1]
    a.bar(["未适配", "适配后"], [before["total_ratio"], after["total_ratio"]],
          color=["#bbb", "#2ca02c"], alpha=.9)
    a.axhline(1.0, color="#d62728", ls="--", lw=1)
    a.set_ylabel("预测/实测 总量比")
    a.set_title("(b) 总量标定（1.0 为理想）")
    for i, val in enumerate([before["total_ratio"], after["total_ratio"]]):
        a.text(i, val, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    a.grid(alpha=.2, axis="y")

    fig.suptitle("留出形状 cross seed 帧：从未参与 nuisance 拟合", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_forward_fidelity.png", dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_FIG)
    args = ap.parse_args()
    setup_cjk_font()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_radius_scan(args.out)
    fig_metric_comparison(args.out)
    fig_forward_fidelity(args.out)
    for p in sorted(args.out.glob("*.png")):
        print(f"[figure] {p.name} {p.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
