"""复测分析：对比 2026-12-03 两轮 shape-only 短闭环（同口径）。

- 上一轮 run1：weight 0.4/0.6、exposure 0.05 ms、stamp 20261203_201728
- 本轮   run2：weight 0.2/0.8、exposure 0.08 ms、stamp 20261203_230621

只读 data/model_in_loop_hw 下两轮的 NPY，不改原始数据、不碰设备。
指标口径直接复用 square_metrics_at_zero_order / compute_square_metrics，
与 runbook 日志同源。输出写入 report/shape_trials/pupil_b_shortloop_20261203/retest/。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ao_shaping.optimizer.wfless.model_in_loop_shaping import square_metrics_at_zero_order
from ao_shaping.utils.image.beam_metrics import compute_square_metrics

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "data" / "model_in_loop_hw"
OUT = ROOT / "report/shape_trials/pupil_b_shortloop_20261203/retest"
FIG = OUT / "figures"
FULL_SCALE = 4095  # 12-bit Daheng
TARGET_SIDE = 40

RUNS = {
    "run1_default": {"stamp": "20261203_201728", "weights": [0.4, 0.6], "exposure_ms": 0.05},
    "run2_ee_weight": {"stamp": "20261203_230621", "weights": [0.2, 0.8], "exposure_ms": 0.08},
}


def metrics(frame: np.ndarray):
    return square_metrics_at_zero_order(frame, TARGET_SIDE)


def load(stamp: str):
    before = np.load(HW / f"hw_before_{stamp}.npy")
    shaped = np.load(HW / f"hw_shaped_{stamp}.npy")
    phase = np.load(HW / f"hw_phase_{stamp}.npy")
    return before, shaped, phase


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"full_scale": FULL_SCALE, "target_side": TARGET_SIDE, "runs": {}}
    per = {}
    for name, info in RUNS.items():
        before, shaped, phase = load(info["stamp"])
        mb, cb = metrics(before)
        ms, cs = metrics(shaped)
        ms_same = compute_square_metrics(shaped, TARGET_SIDE, cb)
        rec = {
            "stamp": info["stamp"],
            "weights_u_e": info["weights"],
            "exposure_ms": info["exposure_ms"],
            "centers": {"before": list(cb), "shaped": list(cs)},
            "peak_adu": {"before": float(before.max()), "shaped": float(shaped.max())},
            "peak_fraction_fs": {
                "before": float(before.max() / FULL_SCALE),
                "shaped": float(shaped.max() / FULL_SCALE),
            },
            "phase_range_rad": float(phase.max() - phase.min()),
            "metrics": {"before": mb, "shaped": ms, "shaped_at_before_center": ms_same},
            "delta": {
                "cv": float(ms["uniformity_cv"] - mb["uniformity_cv"]),
                "flat": float(ms["flatness_factor"] - mb["flatness_factor"]),
                "ee": float(ms["encircled_energy"] - mb["encircled_energy"]),
            },
        }
        summary["runs"][name] = rec
        per[name] = (before, shaped, cb, cs, rec)

    # Fig 1: 两轮 shaped 的 CCD ROI（±60 px），统一色标
    vmax = max(float(per[n][1].max()) for n in RUNS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, name in zip(axes, RUNS):
        _, shaped, _, cs, rec = per[name]
        half = 60
        cy, cx = cs[1], cs[0]
        roi = shaped[max(cy - half, 0): cy + half, max(cx - half, 0): cx + half]
        ax.imshow(roi, cmap="inferno", vmin=0, vmax=vmax * 0.4)
        ax.set_title(
            f"{name}\nw={rec['weights_u_e']} exp={rec['exposure_ms']}ms\n"
            f"EE={rec['delta']['ee']:+.4f} cv={rec['delta']['cv']:+.4f}"
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Shaped ROI ±60 camera px: run1 (default) vs run2 (EE-weighted)")
    fig.tight_layout()
    p = FIG / "fig1_shaped_roi_compare.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)

    # Fig 2: 四组指标条形对比（before/shaped × 两轮）
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    keys = [("uniformity_cv", "CV (lower=flatter)"),
            ("flatness_factor", "flatness (higher)"),
            ("encircled_energy", "EE@90% (higher)")]
    x = np.arange(2)
    for ax, (key, label) in zip(axes, keys):
        r1 = summary["runs"]["run1_default"]
        r2 = summary["runs"]["run2_ee_weight"]
        b = [r1["metrics"]["before"][key], r2["metrics"]["before"][key]]
        s = [r1["metrics"]["shaped"][key], r2["metrics"]["shaped"][key]]
        ax.bar(x - 0.18, b, 0.36, label="before", color="#888888")
        ax.bar(x + 0.18, s, 0.36, label="shaped", color="#4477aa")
        ax.set_xticks(x, ["run1", "run2"])
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2, axis="y")
    fig.suptitle("Metrics: run1 (0.4/0.6, 0.05ms) vs run2 (0.2/0.8, 0.08ms)")
    fig.tight_layout()
    p = FIG / "fig2_metrics_compare.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)

    summary["figures"] = [p.name for p in sorted(FIG.glob("*.png"))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"WROTE {OUT / 'analysis.json'}", flush=True)


if __name__ == "__main__":
    main()