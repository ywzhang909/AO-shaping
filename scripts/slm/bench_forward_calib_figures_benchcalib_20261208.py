"""Render the 2026-12-08 bench forward-calibration comparison figures.

The numbers are read only -- from ``verify.json`` (gate on/off metrics) and the
three illumination-pupil sweeps (12-02 and the two 12-08 re-measurements).  This
script never touches the bench: SLM / CCD / laser stay free.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "debug" / "bench_forward_calib_20261208"
REPORT_DIR = ROOT / "report" / "shape_trials" / "bench_forward_calib_20261208"
FIG_DIR = REPORT_DIR / "figures"

PUPIL_1202 = ROOT / "data" / "debug" / "pupil_size_20261202" / "illumination_pupil_20261202_225047.json"
PUPIL_TODAY_DIR = DATA_DIR / "pupil"

_SHORT_LABEL = {
    "phase_square_seed": "square\nseed",
    "phase_square_final": "square\nfinal",
    "phase_triangle_seed": "triangle\nseed",
    "phase_triangle_final": "triangle\nfinal",
    "phase_circle_seed": "circle\nseed",
    "phase_circle_final": "circle\nfinal",
    "phase_star_seed": "star\nseed",
    "phase_star_final": "star\nfinal",
}

_MEASURED = "#3b3b3b"
_UNGATED = "#4c78a8"
_GATED = "#e07b39"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def _figure_gate_metrics(verify: dict) -> Path:
    rows = [
        row
        for row in verify["anchored"]["pilot_20261128_peak"]["rows"]
        if row["label"] in _SHORT_LABEL
    ]
    labels = [_SHORT_LABEL[row["label"]] for row in rows]
    x = np.arange(len(rows))
    width = 0.26

    panels = (
        ("EE_ROI", "ee_roi", "EE_ROI"),
        ("核心区 CV", "core_cv", "CV"),
        ("整窗 Pearson", "window_pearson", "Pearson"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6), sharex=True)
    for ax, (title, key, ylabel) in zip(axes, panels, strict=True):
        if key == "window_pearson":
            # Pearson is a predicted-vs-measured correlation: no separate
            # "measured" series exists, only the two model variants.
            ungated = [row["ungated"][key] for row in rows]
            gated = [row["gated"][key] for row in rows]
            ax.bar(x - width / 2, ungated, width, color=_UNGATED, label="代理（未门控）")
            ax.bar(x + width / 2, gated, width, color=_GATED, label="代理（门控）")
            ax.set_ylim(0.4, 1.0)
        else:
            measured = [row["ungated"][key]["measured"] for row in rows]
            ungated = [row["ungated"][key]["predicted"] for row in rows]
            gated = [row["gated"][key]["predicted"] for row in rows]
            ax.bar(x - width, measured, width, color=_MEASURED, label="实测")
            ax.bar(x, ungated, width, color=_UNGATED, label="代理（未门控）")
            ax.bar(x + width, gated, width, color=_GATED, label="代理（门控）")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels, fontsize=7)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("8 组已知相位：门控前后代理与实测对照（2026-12-08 台架重放）", fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / "fig1_gate_metrics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _figure_psf_geometry(analysis: dict, verify: dict) -> Path:
    psf = analysis["flat_full_frame"]
    task = verify["task_roi_geometry"]["task_window"]
    target = verify["task_roi_geometry"]["task_target"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    extents = (
        ("任务窗口", task["full_um"], "#9ecae1"),
        ("目标边长", target["physical_span_um"], "#fdae6b"),
        ("实测 PSF FWHM (x)", psf["ccd_um_xy"][0], "#756bb1"),
        ("实测 PSF FWHM (y)", psf["ccd_um_xy"][1], "#bcbddc"),
    )
    ypos = np.arange(len(extents))[::-1]
    for y, (name, value, color) in zip(ypos, extents, strict=True):
        ax.barh(y, value, color=color, height=0.6)
        ax.text(value + 3, y, f"{value:.1f} μm", va="center", fontsize=8)
    ax.set_yticks(ypos, [name for name, _, _ in extents], fontsize=8)
    ax.set_xlabel("CCD 平面尺度（μm）")
    ax.set_xlim(0, task["full_um"] * 1.16)
    ax.set_title("任务尺度与实测 PSF")
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)

    ax = axes[1]
    ratios = (
        ("窗口 / PSF$_x$", task["full_ccd_px"] / psf["ccd_px_xy"][0]),
        ("窗口 / PSF$_y$", task["full_ccd_px"] / psf["ccd_px_xy"][1]),
        ("目标 / PSF$_x$", target["physical_span_ccd_px"] / psf["ccd_px_xy"][0]),
        ("目标 / PSF$_y$", target["physical_span_ccd_px"] / psf["ccd_px_xy"][1]),
    )
    ypos = np.arange(len(ratios))[::-1]
    bars = ax.barh(ypos, [value for _, value in ratios], color=["#9ecae1", "#9ecae1", "#fdae6b", "#fdae6b"])
    for y, bar, (_, value) in zip(ypos, bars, ratios, strict=True):
        ax.text(value + 0.08, y, f"{value:.2f}×", va="center", fontsize=8)
    ax.set_yticks(ypos, [name for name, _ in ratios], fontsize=8)
    ax.set_xlim(0, max(value for _, value in ratios) * 1.18)
    ax.set_xlabel("PSF FWHM 的倍数")
    ax.set_title("几何可达性：≥2× PSF 视为可整形")
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    fig.suptitle("220 μm 任务窗口 / 80 μm 目标 vs 本批实测 PSF", fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / "fig2_psf_geometry.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _figure_pupil_profiles(today: list[dict]) -> Path:
    runs = [("2026-12-02（x270 / y262）", _read(PUPIL_1202), "#3b3b3b")]
    colors = ["#4c78a8", "#e07b39"]
    for color, data in zip(colors, today, strict=True):
        runs.append((f"2026-12-08 复测 {data['exposure_ms']} ms", data, color))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
    for ax, axis in zip(axes, ("x", "y"), strict=True):
        for name, data, color in runs:
            profile = data["axes"][axis]
            ax.plot(
                profile["positions_px"],
                profile["profile_rel"],
                marker="o",
                markersize=2.5,
                linewidth=1.1,
                color=color,
                label=f"{name}（floor={profile['floor_rel']:.3f}）",
            )
        ax.axhline(1.0, color="#999999", linewidth=0.7, linestyle="--")
        ax.set_xlabel(f"面板 {axis} 坐标（px）")
        ax.set_ylabel("相对核心区通量")
        ax.set_title(f"{axis.upper()} 轴半平面边界扫描")
        ax.set_ylim(0.6, 1.08)
        ax.grid(alpha=0.2, linewidth=0.6)
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("受照光瞳复测：12-02 与今日两条扫描的落差深度对比", fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / "fig3_pupil_profiles.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    verify = _read(DATA_DIR / "verify.json")
    analysis = _read(DATA_DIR / "analysis.json")
    today = sorted(
        (_read(path) for path in PUPIL_TODAY_DIR.rglob("*") if path.is_file()),
        key=lambda data: data["exposure_ms"],
    )
    for path in (
        _figure_gate_metrics(verify),
        _figure_psf_geometry(analysis, verify),
        _figure_pupil_profiles(today),
    ):
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
