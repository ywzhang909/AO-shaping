"""离线分析 2026-12-03 shape-only 短闭环的实拍与派生图。

只读 ``data/model_in_loop_hw`` 下本会话保存的 NPY / PNG，不改原始数据、不碰设备。
输出写入 ``report/shape_trials/pupil_b_shortloop_20261203/figures`` 与同目录的
``analysis.json``：

    python scripts/slm/analyze_shortloop_20261203.py

指标口径直接复用仓库 ``square_metrics_at_zero_order`` / ``compute_square_metrics``，
与 runbook 日志中的 EE / cv / flat 完全同源。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ao_shaping.optimizer.wfless.model_in_loop_shaping import (
    square_metrics_at_zero_order,
)
from ao_shaping.utils.image.beam_metrics import compute_square_metrics

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "data" / "model_in_loop_hw"
STAMP = "20261203_201728"
OUT = ROOT / "report" / "shape_trials" / "pupil_b_shortloop_20261203"
FIG = OUT / "figures"

BEFORE = HW / f"hw_before_{STAMP}.npy"
SHAPED = HW / f"hw_shaped_{STAMP}.npy"
PHASE = HW / f"hw_phase_{STAMP}.npy"
TARGET_SIDE = 40  # --target-cam-px 40，side_cam=int(round(40))
FULL_SCALE = 4095  # 12-bit Daheng


def _metrics(frame: np.ndarray) -> tuple[dict[str, float], tuple[int, int]]:
    return square_metrics_at_zero_order(frame, TARGET_SIDE)


def _crop(image: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    y0, y1 = max(cy - half, 0), min(cy + half, image.shape[0])
    x0, x1 = max(cx - half, 0), min(cx + half, image.shape[1])
    return image[y0:y1, x0:x1]


def _radial_profile(frame: np.ndarray, cx: int, cy: int, n_r: int = 160) -> np.ndarray:
    y, x = np.ogrid[: frame.shape[0], : frame.shape[1]]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)
    out = np.bincount(r.ravel(), frame.ravel(), minlength=n_r)[:n_r]
    count = np.bincount(r.ravel(), minlength=n_r)[:n_r]
    return out / np.maximum(count, 1)


def make_all() -> dict[str, object]:
    FIG.mkdir(parents=True, exist_ok=True)
    before = np.load(BEFORE)
    shaped = np.load(SHAPED)
    phase = np.load(PHASE)

    mb, cb = _metrics(before)
    ms, cs = _metrics(shaped)
    # 用同一中心复算，避免中心一像素漂移混入 CV / EE 对比
    ms_same_center = compute_square_metrics(shaped, TARGET_SIDE, cb)

    summary: dict[str, object] = {
        "frames": {
            "before": {"shape": list(before.shape), "min": float(before.min()),
                       "max": float(before.max()), "peak_fraction_full_scale": float(before.max() / FULL_SCALE)},
            "shaped": {"shape": list(shaped.shape), "min": float(shaped.min()),
                       "max": float(shaped.max()), "peak_fraction_full_scale": float(shaped.max() / FULL_SCALE)},
            "phase": {"shape": list(phase.shape), "min": float(phase.min()),
                      "max": float(phase.max()), "range_rad": float(phase.max() - phase.min())},
        },
        "centers": {"before": list(cb), "shaped": list(cs)},
        "metrics": {
            "before": mb,
            "shaped": ms,
            "shaped_at_before_center": ms_same_center,
        },
        "delta": {
            "cv": float(ms["uniformity_cv"] - mb["uniformity_cv"]),
            "flat": float(ms["flatness_factor"] - mb["flatness_factor"]),
            "ee": float(ms["encircled_energy"] - mb["encircled_energy"]),
        },
        "source_npy": [str(BEFORE.relative_to(ROOT)), str(SHAPED.relative_to(ROOT)), str(PHASE.relative_to(ROOT))],
        "figures": [],
    }

    # ---- Fig 1: 全幅 CCD 实拍对比，统一色标，标注 ROI ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    vmax = max(float(before.max()), float(shaped.max()))
    for ax, img, center, title in (
        (axes[0], before, cb, "before (flat SLM)"),
        (axes[1], shaped, cs, "shaped (150 Step-B iters)"),
    ):
        ax.imshow(img, cmap="inferno", vmin=0, vmax=vmax)
        ax.add_patch(plt.Rectangle((center[0] - 20, center[1] - 20), 40, 40,
                                   fill=False, edgecolor="cyan", linewidth=1.2))
        ax.set_title(f"{title}\ncenter=({center[0]},{center[1]})  peak={img.max():.0f}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("CCD 12-bit 0.05 ms: before vs shaped (cyan box = 40x40 target ROI)", fontsize=11)
    fig.tight_layout()
    p = FIG / "fig1_ccd_full_compare.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    summary["figures"].append(p.name)

    # ---- Fig 2: ROI 放大（±60 px），统一色标 ----
    half = 60
    b_roi = _crop(before, cb[0], cb[1], half)
    s_roi = _crop(shaped, cs[0], cs[1], half)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, roi, title in (
        (axes[0], b_roi, "before ROI"),
        (axes[1], s_roi, "shaped ROI"),
    ):
        ax.imshow(roi, cmap="inferno", vmin=0, vmax=vmax * 0.35)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Enlarged ROI ±60 camera px around zero order (fixed color scale)", fontsize=11)
    fig.tight_layout()
    p = FIG / "fig2_roi_zoom.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    summary["figures"].append(p.name)

    # ---- Fig 3: 横纵剖面 ----
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    for ax, axis_name, idx in ((axes[0], "horizontal (row through center)", 0),
                               (axes[1], "vertical (column through center)", 1)):
        span = 100
        if idx == 0:
            bx = before[cb[1], max(cb[0] - span, 0): cb[0] + span]
            sx = shaped[cs[1], max(cs[0] - span, 0): cs[0] + span]
        else:
            bx = before[max(cb[1] - span, 0): cb[1] + span, cb[0]]
            sx = shaped[max(cs[1] - span, 0): cs[1] + span, cs[0]]
        xs = np.arange(-len(bx) // 2, len(bx) // 2)
        ax.plot(xs, bx, label="before", lw=1.0)
        ax.plot(xs, sx, label="shaped", lw=1.0)
        ax.axvline(-TARGET_SIDE / 2, color="cyan", lw=0.7, ls="--")
        ax.axvline(TARGET_SIDE / 2, color="cyan", lw=0.7, ls="--")
        ax.set_ylabel("ADU")
        ax.set_title(axis_name)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    axes[1].set_xlabel("camera px from zero-order center")
    fig.suptitle("Intensity cross-sections (dashed cyan = ±20 px target edge)", fontsize=11)
    fig.tight_layout()
    p = FIG / "fig3_profiles.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    summary["figures"].append(p.name)

    # ---- Fig 4: SLM 相位（包裹显示 + 直方图）----
    wrapped = np.mod(phase, 2 * np.pi)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    im = axes[0].imshow(wrapped, cmap="twilight", vmin=0, vmax=2 * np.pi)
    axes[0].set_title(f"wrapped phase (mod 2pi), range {phase.min():.2f}..{phase.max():.2f} rad")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    axes[1].hist(wrapped.ravel(), bins=48, range=(0, 2 * np.pi), color="#4477aa")
    axes[1].set_title("wrapped phase histogram")
    axes[1].set_xlabel("rad")
    fig.tight_layout()
    p = FIG / "fig4_slm_phase.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    summary["figures"].append(p.name)

    # ---- Fig 5: 指标对比 ----
    labels = ["CV (lower=flatter)", "flatness (higher)", "EE@90% (higher)"]
    bv = [mb["uniformity_cv"], mb["flatness_factor"], mb["encircled_energy"]]
    sv = [ms["uniformity_cv"], ms["flatness_factor"], ms["encircled_energy"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.bar(x - 0.18, bv, 0.36, label="before", color="#888888")
    ax.bar(x + 0.18, sv, 0.36, label="shaped", color="#cc6633")
    for i, (b, s) in enumerate(zip(bv, sv)):
        ax.text(i - 0.18, b, f"{b:.4f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.18, s, f"{s:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("Measured square metrics, 40x40 camera-px ROI")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig5_metrics.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    summary["figures"].append(p.name)

    # ---- Fig 6: 径向平均强度 ----
    rb = _radial_profile(before, cb[0], cb[1])
    rs = _radial_profile(shaped, cs[0], cs[1])
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(rb[:120], label="before", lw=1.2)
    ax.plot(rs[:120], label="shaped", lw=1.2)
    ax.axvline(TARGET_SIDE / 2, color="cyan", lw=0.8, ls="--", label="target half-side")
    ax.set_yscale("log")
    ax.set_xlabel("radius from zero order (camera px)")
    ax.set_ylabel("mean ADU (log)")
    ax.set_title("Radially averaged intensity: energy spread out of the core")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig6_radial.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    summary["figures"].append(p.name)

    (OUT / "analysis.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = make_all()
    print(json.dumps({k: result[k] for k in ("centers", "metrics", "delta", "figures")},
                     indent=2, ensure_ascii=False))
