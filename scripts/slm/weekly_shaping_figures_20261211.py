# -*- coding: utf-8 -*-
"""周报实测图生成：只用已落盘的 CCD 帧，重画形状图、幅值序列与机上公平对照图。

用途
----
把 2026-12-07..11 周内已有采集整理成可引用的实测图，供
``report/shape_trials/weekly_shaping_20261211/README.md`` 嵌入：

1. ``fig1_stage3_shapes.png``   6 形状 × A=2.0 rad 与平场，401×401 CCD 窗；
2. ``fig2_amplitude_series.png`` 十字形 8 个幅值档的演化（同一窗、同一色标）；
3. ``fig3_fair_comparison.png``  迁移整形 vs 反演的目标掩膜、实测窗与三指标；
4. ``fig4_metric_deltas.png``    两形状的三指标增量（取自机上冻结分析）。

判读口径
--------
数值一律来自已落盘采集与分析产物，不在本脚本里重算判据：

* stage3 形状/幅值帧：``data/capture/multishape_20261210/``（曝光 0.1 ms）；
* 机上公平对照：``data/debug/target_phase_bench_capture_20261209/
  verify_20261210T055351ZZ/``（曝光 0.12 ms），指标取该目录 ``analysis.json``
  的冻结值（EE_ROI 分母 E(0)=76,259,109 counts）。

本脚本纯离线，不占 SLM / CCD / 激光，只读 npy 与 json。
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "report" / "shape_trials" / "weekly_shaping_20261211"
FIG_DIR = REPORT_DIR / "figures"
STAGE3_DIR = ROOT / "data" / "capture" / "multishape_20261210"
VERIFY_DIR = (
    ROOT
    / "data"
    / "debug"
    / "target_phase_bench_capture_20261209"
    / "verify_20261210T055351ZZ"
)
TARGET_DIR = ROOT / "data" / "debug" / "target_phase_bench_capture_20261209" / "phases"

SHAPES = ("square", "triangle", "circle", "star", "cross", "annular")
AMPLITUDES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
WINDOW_HALF_PX = 100
CORE_RADIUS_PX = 50.0
LOG_DYNAMIC_RANGE = 50.0

logger = logging.getLogger("weekly_shaping_figures")


def _sha256(path: Path) -> str:
    """返回文件的 SHA256，用于 manifest 溯源。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_frame(path: Path) -> np.ndarray:
    """读取单帧 CCD 图像为 float64。"""
    return np.asarray(np.load(path), dtype=np.float64)


def _window(image: np.ndarray, cy: int, cx: int) -> np.ndarray:
    """以 (cy, cx) 为中心取 401×401 窗。"""
    half = WINDOW_HALF_PX
    return image[cy - half : cy + half + 1, cx - half : cx + half + 1]


def _log_norm(window: np.ndarray) -> tuple[float, float]:
    """给出对数显示的下限与上限：上限取窗口峰值，动态范围 ``LOG_DYNAMIC_RANGE``。"""
    vmax = max(float(window.max()), 1.0)
    return max(vmax / LOG_DYNAMIC_RANGE, 1.0), vmax


def _show(ax: plt.Axes, window: np.ndarray, vmin: float, vmax: float) -> None:
    """对数拉伸显示一帧窗口，隐藏刻度。"""
    ax.imshow(window, cmap="inferno", norm=matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax))
    ax.set_xticks([])
    ax.set_yticks([])


def _window_stats(window: np.ndarray) -> dict[str, float]:
    """窗口内峰值与 r<=100 px 能量占比，用于图注核对。"""
    half = WINDOW_HALF_PX
    yy, xx = np.mgrid[0 : window.shape[0], 0 : window.shape[1]]
    peak_y, peak_x = np.unravel_index(int(np.argmax(window)), window.shape)
    radius = np.hypot(xx - peak_x, yy - peak_y)
    inside = float(window[radius <= CORE_RADIUS_PX].sum())
    return {
        "peak_counts": float(window.max()),
        f"energy_frac_within_r{int(CORE_RADIUS_PX)}": inside / float(window.sum()),
        "peak_offset_px": float(np.hypot(peak_x - half, peak_y - half)),
    }


def figure_stage3_shapes(flat: np.ndarray, peak_xy: tuple[int, int]) -> dict[str, Any]:
    """图 1：平场与 6 形状 A=2.0 rad 的同窗实测。"""
    figure, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    flat_window = _window(flat, *peak_xy)
    panels: list[tuple[str, np.ndarray]] = [("flat field", flat_window)]
    for shape in SHAPES:
        panels.append(
            (
                f"{shape}  A=2.0 rad",
                _window(_load_frame(STAGE3_DIR / "frames" / f"{shape}__A08.npy"), *peak_xy),
            )
        )
    stats: dict[str, Any] = {}
    for ax, (title, window) in zip(axes.ravel(), panels):
        vmin, vmax = _log_norm(window)
        _show(ax, window, vmin, vmax)
        ax.set_title(title, fontsize=10)
    axes.ravel()[-1].axis("off")
    for title, window in panels[1:]:
        stats[title.split()[0]] = _window_stats(window)
    figure.suptitle(
        f"Stage3 measured far field: {2 * WINDOW_HALF_PX + 1}x{2 * WINDOW_HALF_PX + 1} "
        "CCD window at flat-field peak, same exposure 0.1 ms, log stretch (50x)",
        fontsize=11,
    )
    figure.tight_layout()
    path = FIG_DIR / "fig1_stage3_shapes.png"
    figure.savefig(path, dpi=170)
    plt.close(figure)
    logger.info("wrote %s", path)
    return {"figure": str(path.relative_to(ROOT)), "panels": stats}


def figure_amplitude_series(flat: np.ndarray, peak_xy: tuple[int, int]) -> dict[str, Any]:
    """图 2：十字形 8 个幅值档，同一窗、同一色标。"""
    flat_window = _window(flat, *peak_xy)
    windows = [
        _window(_load_frame(STAGE3_DIR / "frames" / f"cross__A{index:02d}.npy"), *peak_xy)
        for index in range(1, len(AMPLITUDES) + 1)
    ]
    vmin = min(_log_norm(window)[0] for window in [flat_window, *windows])
    vmax = max(_log_norm(window)[1] for window in [flat_window, *windows])
    figure, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    stats: dict[str, Any] = {}
    for index, (ax, amplitude, window) in enumerate(
        zip(axes.ravel(), AMPLITUDES, windows), start=1
    ):
        _show(ax, window, vmin, vmax)
        ax.set_title(f"cross  A={amplitude} rad", fontsize=10)
        stats[f"A{index:02d}"] = _window_stats(window)
    figure.suptitle(
        "Amplitude series, cross mask: phase_rad = A * mask, same window and colour scale",
        fontsize=11,
    )
    figure.tight_layout()
    path = FIG_DIR / "fig2_amplitude_series.png"
    figure.savefig(path, dpi=170)
    plt.close(figure)
    logger.info("wrote %s", path)
    return {"figure": str(path.relative_to(ROOT)), "panels": stats}


def _sampled_window(image: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """按冻结 camera_xy 网格（221×221）采样实测帧。"""
    iy = np.rint(camera_xy[..., 1]).astype(int)
    ix = np.rint(camera_xy[..., 0]).astype(int)
    return image[iy, ix]


def figure_fair_comparison() -> dict[str, Any]:
    """图 3：目标掩膜、迁移整形与反演的同窗实测，附冻结三指标。"""
    camera_xy = np.load(TARGET_DIR / "camera_xy.npy")
    analysis = json.loads((VERIFY_DIR / "analysis.json").read_text(encoding="utf-8"))
    shapes = ("cross", "star")
    figure, axes = plt.subplots(len(shapes), 3, figsize=(12, 8))
    table: dict[str, Any] = {}
    for row, shape in enumerate(shapes):
        target = np.asarray(
            np.load(TARGET_DIR / f"{shape}_seed.npz", allow_pickle=True)["target"],
            dtype=np.float64,
        )
        axes[row, 0].imshow(target, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row, 0].set_title(f"{shape}: frozen target mask", fontsize=10)
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        measured = {
            arm: _sampled_window(_load_frame(VERIFY_DIR / f"{shape}_{arm}.npy"), camera_xy)
            for arm in ("transfer", "inverted")
        }
        vmax = max(float(np.percentile(window, 99.9)) for window in measured.values())
        vmin = max(vmax / 300.0, 1.0)
        masks = {"cross": (0.5,), "star": (0.5,)}
        for column, arm in enumerate(("transfer", "inverted"), start=1):
            window = measured[arm]
            ax = axes[row, column]
            _show(ax, window, vmin, vmax)
            ax.contour(target, masks[shape], colors="cyan", linewidths=0.7)
            verdict = analysis["shapes"][shape][arm]["verdict"]
            ax.set_title(
                f"{shape} {arm}\n"
                f"EE_ROI {verdict['ee_roi_frozen_e0']:.6f}  "
                f"CV {verdict['core_cv']:.3f}  "
                f"P {verdict['target_pearson']:.3f}",
                fontsize=9,
            )
        table[shape] = {
            arm: {
                key: float(value)
                for key, value in analysis["shapes"][shape][arm]["verdict"].items()
            }
            for arm in ("transfer", "inverted")
        }
    figure.suptitle(
        "On-machine fair comparison (2026-12-10): same target mask, same exposure 0.12 ms, "
        "cyan = target outline",
        fontsize=11,
        y=0.98,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    path = FIG_DIR / "fig3_fair_comparison.png"
    figure.savefig(path, dpi=170)
    plt.close(figure)
    logger.info("wrote %s", path)
    return {
        "figure": str(path.relative_to(ROOT)),
        "frozen_e0": analysis["frozen_e0"],
        "exposure_ms": analysis["exposure_ms"],
        "verdicts": table,
    }


def figure_metric_deltas() -> dict[str, Any]:
    """图 4：反演减迁移的三指标增量，严格取自 analysis.json。"""
    analysis = json.loads((VERIFY_DIR / "analysis.json").read_text(encoding="utf-8"))
    shapes = ("cross", "star")
    deltas = {
        "dEE_ROI (x1e3)": [],
        "dCoreCV": [],
        "dTargetPearson": [],
    }
    raw: dict[str, Any] = {}
    for shape in shapes:
        transfer = analysis["shapes"][shape]["transfer"]["verdict"]
        inverted = analysis["shapes"][shape]["inverted"]["verdict"]
        raw[shape] = {
            "ee": float(inverted["ee_roi_frozen_e0"] - transfer["ee_roi_frozen_e0"]),
            "cv": float(inverted["core_cv"] - transfer["core_cv"]),
            "pearson": float(inverted["target_pearson"] - transfer["target_pearson"]),
        }
        deltas["dEE_ROI (x1e3)"].append(raw[shape]["ee"] * 1e3)
        deltas["dCoreCV"].append(raw[shape]["cv"])
        deltas["dTargetPearson"].append(raw[shape]["pearson"])
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    colours = ("#4c78a8", "#e45756")
    for ax, (label, values) in zip(axes, deltas.items()):
        bars = ax.bar(shapes, values, color=colours)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(label, fontsize=10)
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:+.4f}",
                (bar.get_x() + bar.get_width() / 2, value),
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=9,
            )
    figure.suptitle("Inversion minus transfer shaping (frozen bench metrics)", fontsize=11)
    figure.tight_layout()
    path = FIG_DIR / "fig4_metric_deltas.png"
    figure.savefig(path, dpi=170)
    plt.close(figure)
    logger.info("wrote %s", path)
    return {"figure": str(path.relative_to(ROOT)), "deltas": raw}


def main() -> int:
    """生成四张图并写 manifest。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    flat = _load_frame(STAGE3_DIR / "references" / "flat_start.npy")
    peak_y, peak_x = np.unravel_index(int(np.argmax(flat)), flat.shape)
    peak_xy = (int(peak_y), int(peak_x))
    manifest: dict[str, Any] = {
        "task": "weekly_shaping_figures_20261211",
        "hardware": "none (offline, reads existing captures only)",
        "stage3_dir": str(STAGE3_DIR.relative_to(ROOT)),
        "stage3_flat_start_sha256": _sha256(STAGE3_DIR / "references" / "flat_start.npy"),
        "verify_dir": str(VERIFY_DIR.relative_to(ROOT)),
        "verify_analysis_sha256": _sha256(VERIFY_DIR / "analysis.json"),
        "flat_peak_xy": [peak_xy[1], peak_xy[0]],
        "window_half_px": WINDOW_HALF_PX,
        "figures": [],
    }
    manifest["figures"].append(figure_stage3_shapes(flat, peak_xy))
    manifest["figures"].append(figure_amplitude_series(flat, peak_xy))
    manifest["figures"].append(figure_fair_comparison())
    manifest["figures"].append(figure_metric_deltas())
    manifest_path = REPORT_DIR / "figures_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("wrote %s", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
