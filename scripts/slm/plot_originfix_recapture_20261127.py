"""绘制 origin 修复后重采结果：CV 轨迹对照与「模型预测 vs 实测」远场对照（离线只读）。

读取
* ``data/debug/time_to_target_20261127_originfix/r1_hist``（2026-11-27 15:56 重采，origin 已同步）
* ``dump/data_debug/time_to_target_20261127/random_seed_r1``（同配方、origin 未同步的旧变体）
* 冻结 checkpoint ``multishape_nogs_20261104/.../model640/frozen_parameters.json``

输出两张图，落在 ``report/shape_trials/time_to_target_20261127/``。
不 import 设备驱动、不打开硬件。

用法::

    .venv\\Scripts\\python.exe scripts/slm/plot_originfix_recapture_20261127.py
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

import shape_transition_timing_20261106 as drv
from analyze_time_to_target_20261127 import THRESHOLDS, load_rows

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
    recentre_window,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    target_at,
)

OUT_ROOT = ROOT / "report/shape_trials/time_to_target_20261127"
RUN = ROOT / "data/debug/time_to_target_20261127_originfix/r1_hist"
OLD_R1 = ROOT / "dump/data_debug/time_to_target_20261127/random_seed_r1"
HIST = ROOT / "data/debug/slm_transfer/shape_transition_20261107_randseed"
CKPT = (
    ROOT
    / "data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model640/frozen_parameters.json"
)
SPOT = (1229.0, 1105.0)
SIDE = 61.032
EXPOSURE_MS = 0.08


def plot_cv_trajectory() -> None:
    """模型 CV 与实测 CV 的分离：模型收敛、实测停滞。"""
    rows = load_rows(RUN)
    old = load_rows(OLD_R1)
    hist = load_rows(HIST)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    t = [r["seconds_from_shape_start"] for r in rows]
    ax.plot(t, [r["measured_cv"] for r in rows], "o-", ms=3.5, lw=2.0,
            color="#c53030", label="origin 修复后·实测核心 CV（61 px）")
    ax.plot(t, [r["model_cv"] for r in rows], "s--", ms=3, lw=1.6,
            color="#2b6cb0", label="origin 修复后·模型 CV（同一掩膜）")
    ax.plot([r["seconds_from_shape_start"] for r in old],
            [r["measured_cv"] for r in old], "^-", ms=3, lw=1.4, alpha=0.8,
            color="#718096", label="origin 未同步·同配方旧变体（已归档）")
    ax.plot([r["seconds_from_shape_start"] for r in hist],
            [r["measured_cv"] for r in hist], ".-", ms=3, lw=1.4,
            color="#805ad5", label="历史 2026-11-07·实测 CV（400 px 口径）")
    for name, threshold in THRESHOLDS.items():
        ax.axhline(threshold, ls=":", lw=1, color="#4a5568", alpha=0.7)
        ax.text(0.98, threshold, f"{name} {threshold}", transform=ax.get_yaxis_transform(),
                va="bottom", ha="right", fontsize=8, color="#4a5568")
    ax.set_yscale("log")
    ax.set_xlabel("变体内墙钟时间 (s)")
    ax.set_ylabel("CV = std/mean")
    ax.set_title("origin 修复后重采：模型 CV → 0.056，实测 CV 停在 1.451")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    labels = ["历史 best·core400\n(400 px·0.5 ms·8-bit)", "今日 best·core61\n(61 px·0.08 ms·12-bit)"]
    core_mean = [0.385, 75.894]     # 各自目标口径下去背景后的核心均值 (counts)
    bg_mean = [0.40, 14.80]         # 背景中位 (counts)
    peak = [16.4, 897.8]
    x = np.arange(2)
    ax2.bar(x - 0.18, core_mean, width=0.36, color="#2b6cb0", label="核心去背景均值")
    ax2.bar(x + 0.18, bg_mean, width=0.36, color="#a0aec0", label="背景中位")
    for i, v in enumerate(peak):
        ax2.annotate(f"核心峰 {v:g}", (x[i] - 0.18, core_mean[i]),
                     textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9,
                     color="#c53030")
    ax2.set_xticks(x, labels, fontsize=9)
    ax2.set_ylabel("counts（对数轴）")
    ax2.set_yscale("log")
    ax2.set_ylim(0.1, 2000)
    ax2.set_title("历史 0.529 的 core400 均值 0.385 counts ≈ 背景 0.40")
    ax2.grid(alpha=0.25, axis="y")
    ax2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    target = OUT_ROOT / "fig_recapture_originfix_cv.png"
    fig.savefig(target, dpi=150)
    plt.close(fig)
    print(target.relative_to(ROOT))


def _predict(forward: FrozenDefocusForward, grid: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        out = forward.predict(
            torch.tensor(grid[None], dtype=torch.float32, device="cpu"), exposure_ms=EXPOSURE_MS
        )[0]
    return out.detach().cpu().numpy().astype(np.float64)


def plot_farfield() -> None:
    """同一相机窗、同一方形掩膜下的模型预测与实测对照。"""
    params = dataclasses.replace(load_frozen_parameters(CKPT), origin_xy=SPOT)
    camera_xy = recentre_window(SPOT, half_span_px=260.0, step_px=2.0)
    forward = FrozenDefocusForward(params, camera_xy, device="cpu")
    forward.exposure_ms = EXPOSURE_MS
    objective = ShapeObjective(target_at(camera_xy, "square", SPOT, SIDE).astype(np.float32))
    grid_best = np.load(RUN / "phase/stage0_square_best_grid.npy").astype(np.float32)
    win_base = drv.sample_ccd_to_window(np.load(RUN / "base.npy").astype(np.float64), camera_xy)
    win_best = drv.sample_ccd_to_window(
        np.load(RUN / "phase/measured_0_square_block25.npy").astype(np.float64), camera_xy
    )
    panels = [
        ("实测·零相位", win_base),
        ("实测·最优相位（260 步）", win_best),
        ("模型·最优相位", _predict(forward, grid_best)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.4))
    for ax, (label, img) in zip(axes[0], panels, strict=True):
        _show(ax, img, label, objective)
    for ax, (label, img) in zip(axes[1], panels, strict=True):
        mid = img.shape[0] // 2
        off = float(np.median(img[~objective.box]))
        ax.plot(img[mid] - off, lw=1.6, color="#2b6cb0")
        ax.set_yscale("log")
        ax.set_title(f"{label}·中心行剖面（去背景 {off:.2f}）", fontsize=10)
        ax.set_xlabel("窗内列下标（2 px/点）")
        ax.set_ylabel("counts")
        ax.grid(alpha=0.25)
    fig.suptitle(
        "origin 同步后：模型最优相位在窗内只剩 6 counts 峰（光被摊平），实测仍有约 890 counts",
        fontsize=11,
    )
    fig.tight_layout()
    target = OUT_ROOT / "fig_model_vs_measured_farfield.png"
    fig.savefig(target, dpi=150)
    plt.close(fig)
    print(target.relative_to(ROOT))


def _show(ax, img: np.ndarray, label: str, objective: ShapeObjective) -> None:
    mid = img.shape[0] // 2
    half = int(SIDE / 2 / 2) + 1
    view = img[mid - 70 : mid + 70, mid - 70 : mid + 70]
    ax.imshow(np.log10(np.maximum(view, 1e-3)), cmap="inferno", origin="upper")
    rect = plt.Rectangle((70 - half, 70 - half), 2 * half, 2 * half,
                         fill=False, edgecolor="#63b3ed", lw=1.4)
    ax.add_patch(rect)
    core = drv.monitor_cv(np.maximum(img, 0.0), objective.core)
    ax.set_title(f"{label}\n核心 CV={core:.4f}  窗内峰={float(img.max()):.1f}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


if __name__ == "__main__":
    plot_cv_trajectory()
    plot_farfield()
