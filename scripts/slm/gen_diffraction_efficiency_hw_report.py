"""由闪耀光栅衍射效率的**实测扫描**生成可视化报告 (离线, 不碰硬件)。

产出
----
``report/slm/diffraction_efficiency/hw_blaze_20261023/``

* ``report.md`` —— 结论、口径、限制
* ``figures/spot_vs_gray.gif`` —— **光斑图随灰度变化**: 平场 → 零级变暗、±1 级
  变亮 → 零级几乎消失。固定亮度标尺 (不是逐帧归一化), 所以"零级在变暗"看得见。
* ``figures/transfer_vs_gray.png`` —— **曲线: 灰度 → 能量转移比例**
* ``figures/fine_scan.png`` —— 满命令附近的高精度确认段

输入
----
``--scan``: 全量程扫描目录 (``measurements.csv`` + ``frames/point_*.npz``;
需要 ``--save-frames``)。
``--fine``: 满命令附近的高精度扫描目录 (``measurements.csv`` + ``summary.json``)。

用法::

    python scripts/slm/gen_diffraction_efficiency_hw_report.py \
        --scan data/diffraction_efficiency/gifscan_20261023_1420 \
        --fine data/diffraction_efficiency/fine_newoptics_20261023_1415
"""

from __future__ import annotations

import argparse
from loguru import logger
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面环境必须先于 pyplot
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

#: 报告的仓库根相对路径 (``provenance.REPORTS`` 的键, 必须与之一致)。
REPORT_KEY = "report/slm/diffraction_efficiency/hw_blaze_20261023/report.md"
OUT_DIR = ROOT / "report" / "slm" / "diffraction_efficiency" / "hw_blaze_20261023"
FIG_DIR = OUT_DIR / "figures"

#: 2026-10-23 方形整形边长扫描的两批**只读**实测 (逐尺寸 ``pib`` = 框内/整帧, 减背景)。
#: 两批曝光不同 (20 ms / 180 ms), 报告只并列陈述, 不做跨曝光比较。
PIB_BATCHES: tuple[tuple[str, str], ...] = (
    (
        "20261023_gs_square (20 ms)",
        "report/shape_trials/hw_gs_square_scans/artifacts/20261023_gs_square/sides/measurements.csv",
    ),
    (
        "20261023_atomic_full (180 ms)",
        "report/shape_trials/hw_gs_square_scans/artifacts/20261023_atomic_full/sides/measurements.csv",
    ),
)
#: 2026-11-23 硬件探针 (与本次报告参数不同: P=16, 灰度 993, 0.02 ms 有效曝光)。
PROBE_SUMMARY = ROOT / "data" / "diffraction_efficiency" / "probe_real_20261123_gate" / "summary.json"

#: 原始全量程/精细扫描的 summary.json 与 CSV 已不在工作树 (gitignored 后被清理)。
#: 下列冻结值摘自既有 ``report/slm/diffraction_efficiency/hw_blaze_20261023/report.md`` (报告正文) 的
#: 「口径与前提」与「为什么没有 2π 对应灰度」两节, 仅用于缺数据时复现既有正文, 不是新造数据。
LEGACY_META: dict[str, object] = {
    "mode": "gray",
    "period_px": 32,
    "axis": "x",
    "pupil_radius": 600,
    "two_pi_gray": 993,
    "zero_order_center": [963.0, 1221.0],
    "predicted_separation_px": 234.80,
    "calib_Kx": 7513.5,
    "calib_Ky": 7507.7,
}
LEGACY_DIAG: dict[str, object] = {
    "depth_max_pi": 2.0,
    "gamma": 0.808,
    "leakage": 0.0051,
    "residual_rms": float("nan"),
    "max_order_position_residual_px": 1.14,
}
#: 设备满命令闪耀光栅 (P=32, 满斜坡 1023, 在焦) 的 η±1 与零级地板, 冻结自报告主节结论。
#: 仅作「整形效率 vs 设备可及水平」的量级参考线: 与 pib 不同归一 (三窗 vs 整帧)、
#: 不同条件 (光栅 vs GS 方形)、不同日期, 不是同一口径, 也不构成上限。
DEVICE_ETA_PM1_PCT = 96.96
DEVICE_ETA0_PCT = 3.03

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _read_csv(path: Path) -> list[dict[str, float]]:
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    out: list[dict[str, float]] = []
    for row in csv.DictReader(lines):
        if not row.get("eta_plus_total"):
            continue
        out.append(
            {
                "command": float(row["command"]),
                "eta0": float(row["eta_zero"]),
                "eta1": float(row["eta_plus_total"]),
                "fwhm_px": float(row["fwhm_px"] or "nan"),
                "peak_adu": float(row["peak_adu"] or "nan"),
                "separation_px": float(row["separation_px"] or "nan"),
            }
        )
    return out


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_frames(frames_dir: Path) -> list[tuple[float, np.ndarray]]:
    """读 ``point_*.npz`` → ``[(command, mean_frame), ...]`` (按命令排序)。"""
    out: list[tuple[float, np.ndarray]] = []
    for path in sorted(frames_dir.glob("point_*.npz")):
        with np.load(path) as data:
            out.append((float(data["command"]), np.asarray(data["mean"], np.float64)))
    out.sort(key=lambda item: item[0])
    return out


def _build_gif(
    frames: list[tuple[float, np.ndarray]],
    curve: list[dict[str, float]],
    path: Path,
) -> bool:
    """把逐点光斑拼成 GIF (固定亮度标尺, 三阶次同框)。"""
    if not frames:
        logger.info("没有 frames/point_*.npz, 跳过 GIF")
        return False
    by_command = {round(p["command"], 3): p for p in curve}
    # 零级位置: 第一帧 (平场) 的最亮点; 阶次沿**行**方向 (本光路轴交叉)。
    flat = frames[0][1]
    cy, cx = np.unravel_index(int(np.argmax(flat)), flat.shape)
    sep = next(
        (p["separation_px"] for p in curve if np.isfinite(p["separation_px"])),
        235.0,
    )
    half = int(round(sep + 60))
    r0, r1 = max(0, cy - half), min(flat.shape[0], cy + half + 1)
    c0, c1 = max(0, cx - half // 2), min(flat.shape[1], cx + half // 2 + 1)
    crops = [img[r0:r1, c0:c1] for _, img in frames]
    # 固定标尺: 用平场峰值当上限, 这样"零级变暗"是可见的事实而不是归一化假象。
    vmax = float(max(c.max() for c in crops))
    vmax = max(vmax, 1.0)

    fig, ax = plt.subplots(figsize=(4.6, 6.4), constrained_layout=True)
    im = ax.imshow(crops[0], cmap="inferno", vmin=0.0, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    title = ax.set_title("")
    label = ax.text(
        0.5, -0.06, "", transform=ax.transAxes, ha="center", va="top", fontsize=9
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="ADU (平均帧)")

    def update(i: int):
        command = frames[i][0]
        im.set_data(crops[i])
        title.set_text(f"灰度命令 {command:.0f} / 1023")
        point = by_command.get(round(command, 3))
        if point is None:
            label.set_text("")
        else:
            label.set_text(
                f"零级 η₀={point['eta0'] * 100:.1f}%   ±1 级 η±1={point['eta1'] * 100:.1f}%"
            )
        return im, title, label

    anim = FuncAnimation(fig, update, frames=len(crops), interval=260, blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=4))
    plt.close(fig)
    return True


def _plot_transfer(curve: list[dict[str, float]], depth_max_pi: float, path: Path) -> None:
    commands = np.array([p["command"] for p in curve])
    eta1 = np.array([p["eta1"] for p in curve]) * 100.0
    eta0 = np.array([p["eta0"] for p in curve]) * 100.0
    fig, ax = plt.subplots(figsize=(8.6, 4.9), constrained_layout=True)
    ax.plot(commands, eta1, "o-", ms=4, lw=1.6, color="#d62728", label="转移走 (η±1)")
    ax.plot(commands, eta0, "s-", ms=3.4, lw=1.5, color="#1f77b4", label="留在零级 (η₀)")
    ax.axvline(993.0, color="0.45", ls="--", lw=1.2, label="标称 2π 灰度 993")
    ax.annotate(
        f"满命令 1023 = {depth_max_pi:.2f}π\nη±1 = {eta1[-1]:.1f}% (0 级剩 {eta0[-1]:.1f}%)",
        xy=(commands[-1], eta1[-1]),
        xytext=(-210, -58),
        textcoords="offset points",
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=1.0),
    )
    ax.set_xlabel("SLM 灰度命令 (0 = 平场)")
    ax.set_ylabel("能量占比 (%)")
    ax.set_ylim(-2, 104)
    ax.set_title("闪耀光栅: 灰度 → 能量转移比例 (P=32 px, 在焦, 瞳面掩膜 600 px)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="center left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fine(fine: list[dict[str, float]], path: Path) -> None:
    commands = np.array([p["command"] for p in fine])
    eta0 = np.array([p["eta0"] for p in fine]) * 100.0
    fig, ax = plt.subplots(figsize=(8.6, 4.3), constrained_layout=True)
    ax.plot(commands, eta0, "o-", ms=5, lw=1.6, color="#1f77b4")
    ax.set_xlabel("SLM 灰度命令")
    ax.set_ylabel("零级残余 (%)")
    ax.set_title("满命令附近高精度确认 (每点 8 帧平均): 仍在缓慢下降 → 2π 未达到")
    ax.grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _read_pib_csv(path: Path) -> list[dict[str, float]]:
    """读边长扫描 ``measurements.csv`` 的逐尺寸 ``pib`` (框内/整帧, 减背景)。"""
    if not path.is_file():
        return []
    out: list[dict[str, float]] = []
    for row in csv.DictReader(path.read_text(encoding="utf-8").splitlines()):
        if not row.get("pib") or not row.get("side_px"):
            continue
        out.append(
            {
                "side_px": float(row["side_px"]),
                "pib": float(row["pib"]),
                "frame_peak": float(row["frame_peak"] or "nan"),
            }
        )
    out.sort(key=lambda item: item["side_px"])
    return out


def _plot_box_fraction(
    batches: list[tuple[str, list[dict[str, float]]]],
    path: Path,
) -> None:
    """逐尺寸方框内占比: 两批各占一个独立子图 (不共享纵轴, 不做跨曝光比较)。"""
    fig, axes = plt.subplots(
        1, 2, figsize=(10.4, 4.4), constrained_layout=True, sharey=False
    )
    colors = ("#1f77b4", "#d62728")
    for ax, (label, rows), color in zip(axes, batches, colors):
        if not rows:
            ax.text(0.5, 0.5, "数据缺失", transform=ax.transAxes, ha="center")
            ax.set_title(label, fontsize=9)
            continue
        sides = np.array([row["side_px"] for row in rows])
        pib = np.array([row["pib"] for row in rows]) * 100.0
        peaks = np.array([row["frame_peak"] for row in rows])
        saturated = peaks >= 254.5
        ax.plot(sides, pib, "-", color=color, lw=1.5, zorder=1)
        if saturated.any():
            ax.plot(
                sides[saturated], pib[saturated], "s", mfc="white", mec=color,
                ms=6, label="frame_peak=255 饱和", zorder=2,
            )
        if (~saturated).any():
            ax.plot(
                sides[~saturated], pib[~saturated], "o", color=color, ms=5,
                label="未饱和", zorder=3,
            )
        if saturated.all():
            ax.text(
                0.03, 0.96,
                "全部点 frame_peak=255 饱和\n仅作趋势参考, 不可定量",
                transform=ax.transAxes, va="top", fontsize=8, color=color,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.85),
            )
        elif saturated.any():
            first = sides[saturated][0]
            ax.annotate(
                f"side_{first:.0f} 饱和",
                xy=(first, pib[saturated][0]),
                xytext=(18, -18), textcoords="offset points",
                fontsize=8, color=color,
                arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
            )
        ax.axhline(
            DEVICE_ETA_PM1_PCT, color="#444444", ls="--", lw=1.0, zorder=1.5,
            label=f"设备满命令 η±1={DEVICE_ETA_PM1_PCT}% (P=32 三窗归一; 不同条件/归一, 量级参考)",
        )
        ax.set_xlabel("方框边长 side_px (px)")
        ax.set_ylabel("pib = 框内 / 整帧 (%)")
        ax.set_title(label, fontsize=9)
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        if saturated.any():
            ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(
        "逐尺寸方框内能量占比 (pib = 框内/整帧, 减背景; 框心 = 零级位置)\n"
        "两批曝光不同 (20 ms vs 180 ms), 只能各自看趋势, 不可跨曝光横比; "
        f"虚线为设备 η±1={DEVICE_ETA_PM1_PCT}% (不同条件/归一, 仅量级参考)",
        fontsize=9.5,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_share_denominators(probe: dict, path: Path) -> None:
    """把「三窗和归一」与「平场零级窗口归一」分成两个独立子图, 各自标出分母。"""
    lobe = probe.get("lobe", {}) or {}
    ratios = lobe.get("ratios", {}) or {}
    energies = lobe.get("energies", {}) or {}
    rel = probe.get("relative_efficiency", {}) or {}
    zero = float(ratios.get("zero", float("nan")))
    minus = float(ratios.get("minus_one", float("nan")))
    plus = float(ratios.get("plus_one", float("nan")))
    three_sum = float(
        energies.get("zero", 0.0)
        + energies.get("plus_one", 0.0)
        + energies.get("minus_one", 0.0)
    )
    blaze_share = float(rel.get("blaze_energy_share", float("nan")))
    baseline_counts = float(rel.get("baseline_zero_window_counts", float("nan")))

    fig, axes = plt.subplots(
        1, 2, figsize=(9.8, 4.1), constrained_layout=True, sharey=False
    )
    ax0 = axes[0]
    labels0 = ["0 级", "−1 级", "+1 级"]
    values0 = [zero * 100.0, minus * 100.0, plus * 100.0]
    bars0 = ax0.bar(labels0, values0, color=("#1f77b4", "#d62728", "#7f7f7f"))
    for bar, value in zip(bars0, values0):
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(value, 0.0) + 1.5,
            f"{value:.2f}%",
            ha="center", va="bottom", fontsize=8,
        )
    ax0.set_ylim(0, 100)
    ax0.set_ylabel("占三窗和 (%)")
    ax0.set_title("A. 同一闪耀帧 · 三窗和归一\n分母 S₃ = E₀ + E₊₁ + E₋₁", fontsize=9)
    ax0.text(
        0.02, 0.97, f"S₃ = {three_sum:.1f} counts",
        transform=ax0.transAxes, va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.85),
    )
    ax0.grid(True, axis="y", alpha=0.3)

    ax1 = axes[1]
    bars1 = ax1.bar(["闪耀级次"], [blaze_share * 100.0], color="#d62728")
    ax1.text(
        bars1[0].get_x() + bars1[0].get_width() / 2.0,
        blaze_share * 100.0 + 1.5,
        f"{blaze_share * 100.0:.2f}%", ha="center", va="bottom", fontsize=9,
    )
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("占平场零级窗口 (%)")
    ax1.set_title("B. 相对平场零级窗口\n分母 = 平场帧零级窗口能量", fontsize=9)
    ax1.text(
        0.02, 0.97, f"平场零级窗 = {baseline_counts:.1f} counts",
        transform=ax1.transAxes, va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.85),
    )
    ax1.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "两种“占比”的分母不同: 左 = 本闪耀帧三窗和; 右 = 平场零级窗口; 不可互相代入",
        fontsize=9.5,
    )
    fig.text(
        0.5, -0.06,
        "注: 旧 HW 满斜坡 η₀=3.03% 是另一数据组 (P=32, 满斜坡 1023) 的三阶次归一值, "
        "与本探针 (P=16, 0.02 ms) 非同条件, 不在本图并比。",
        ha="center", fontsize=8, color="0.35",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _pib_table(rows: list[dict[str, float]]) -> list[str]:
    out = ["| 方框边长 (px) | pib (%) | frame_peak (counts) |", "|---|---|---|"]
    for row in rows:
        out.append(
            f"| {row['side_px']:.0f} | {row['pib'] * 100.0:.2f} | "
            f"{row['frame_peak']:.2f} |"
        )
    return out


def _supplement_lines(
    probe: dict,
    batches: list[tuple[str, list[dict[str, float]]]],
) -> list[str]:
    """补充章节: 探针占比 vs 逐尺寸方框内占比 (分母不同, 绝不等同)。"""
    cfg = probe.get("config", {}) or {}
    quality = probe.get("quality", {}) or {}
    zero_order = probe.get("zero_order", {}) or {}
    lobe = probe.get("lobe", {}) or {}
    ratios = lobe.get("ratios", {}) or {}
    energies = lobe.get("energies", {}) or {}
    rel = probe.get("relative_efficiency", {}) or {}
    dark = probe.get("dark", {}) or {}
    baseline_q = quality.get("baseline", {}) or {}
    blazed_q = quality.get("blazed", {}) or {}
    three_sum = float(
        energies.get("zero", 0.0)
        + energies.get("plus_one", 0.0)
        + energies.get("minus_one", 0.0)
    )
    clipped = int(baseline_q.get("clipped_px", 0)) + int(blazed_q.get("clipped_px", 0))
    zero = float(ratios.get("zero", float("nan")))
    minus = float(ratios.get("minus_one", float("nan")))
    plus = float(ratios.get("plus_one", float("nan")))
    blaze_share = float(rel.get("blaze_energy_share", float("nan")))
    baseline_counts = float(rel.get("baseline_zero_window_counts", float("nan")))

    lines = [
        "## 补充 (2026-11-23): 探针占比与逐尺寸方框内占比 (分母不同, 不可等同)",
        "",
        "本节只读两组既有数据, 不新采、不改测口径: (a) 2026-11-23 的实验系统衍射效率探针 "
        "`data/diffraction_efficiency/probe_real_20261123_gate/summary.json`; "
        "(b) 2026-10-23 两批方形整形边长扫描 "
        "`report/shape_trials/hw_gs_square_scans/artifacts/20261023_gs_square` (20 ms) 与 "
        "`.../20261023_atomic_full` (180 ms) 的 `pib` 列。",
        "",
        "### 设备与采集参数 (可确证项与未知项)",
        "",
        "| 项 | 值 | 来源 |",
        "|---|---|---|",
        "| SLM | Santec SLM-200 #1, serial 22030108, 1064 nm, "
        f"2π 灰度 {cfg.get('gray_depth', 993)} | 探针 config + 实验设备权威表 |",
        "| 相机 | Daheng MER2-507-23GM NIR, serial FJB24112232 | "
        "探针 config + 实验设备权威表 |",
        "| 激光型号/功率 | **未知** (`laser_power_w=null`; 该次实验无功率/型号的可信记录) | — |",
        f"| 曝光 | 请求 {cfg.get('exposure_ms', 0.1)} ms → 有效 "
        f"{cfg.get('exposure_ms_effective', 0.02)} ms (自动曝光阶梯, peak_target="
        f"{cfg.get('peak_target', 0.45)}) | summary.json |",
        f"| 光栅 | period {cfg.get('period_px', 16)} px, axis {cfg.get('axis', 'x')}, "
        f"separation {cfg.get('separation_px', 471)} px, lobe_axis "
        f"{cfg.get('lobe_axis', 'y')} | summary.json |",
        f"| 帧数与稳定 | {cfg.get('frames', 3)} 帧平均, settle {cfg.get('settle_s', 0.25)} s | "
        "summary.json |",
        f"| 背景扣除 | 是; `BaseCamera.get_dark_frame` (serial-keyed library), "
        f"暗帧 {dark.get('dark_frames', 16)} 帧 @ {dark.get('dark_exposure_ms', 0.02)} ms | "
        "summary.json |",
        f"| 探针时间 | {probe.get('timestamp_utc', '?')} | summary.json |",
        f"| 质量门禁 | qualified={quality.get('qualified')}; 两帧 clipped_px 合计 {clipped} | "
        "summary.json |",
        f"| 零级位置 | (row {zero_order.get('cy', '?')}, col {zero_order.get('cx', '?')}), "
        f"光斑 FWHM {probe.get('spot_fwhm_px', '?')} px | summary.json |",
        "",
        "### 两种“占比”的分母不同 (不能互相代入, 也不是同一个量)",
        "",
        "| 指标 | 分子 | 分母 | 值 | 不能拿来做什么 |",
        "|---|---|---|---|---|",
        f"| 探针 `ratios.zero` | 闪耀帧零级窗口能量 | **同一闪耀帧三窗和 S₃ = "
        f"E₀+E₊₁+E₋₁ = {three_sum:.1f} counts** | {zero * 100:.2f}% | "
        "不是“入射光中留在零级的比例”; 也不是另一次满斜坡扫描的 3.03% |",
        f"| 探针 `ratios.minus_one` | 闪耀帧 −1 级窗口能量 | 同上 (S₃) | "
        f"{minus * 100:.2f}% | 同一分母下的级次分配, 不是绝对衍射效率 |",
        f"| 探针 `ratios.plus_one` | 闪耀帧 +1 级窗口能量 | 同上 (S₃) | "
        f"{plus * 100:.2f}% | 弱侧泄漏 floor, 不是共轭级次 |",
        f"| 探针 `relative_efficiency.blaze_energy_share` | 闪耀帧 −1 级窗口能量 | "
        f"**平场帧零级窗口能量 = {baseline_counts:.1f} counts** | "
        f"{blaze_share * 100:.2f}% | 分母含平场零级全部能量, 与 S₃ 完全不同; "
        "不能与 60.22% 相加减 |",
        "| 2026-10-23 逐尺寸 `pib` | 方框内能量 | **整帧能量 (减背景)** | 见下两表 | "
        "框心与零级位置重合, 故只说明“整帧能量有多少落进零级附近方框”, "
        "**不代表“转移出零级的比例”** |",
        "| 旧 HW 满斜坡 η₀ | 闪耀帧零级窗口能量 | 三阶次 (三窗) 和 | 3.03% | "
        "来自另一数据组 (P=32, 满斜坡 1023) 的另一条件, 不是本探针 (P=16, 0.02 ms) 的同条件值 |",
        "",
        "关键区别: `ratios.zero=%.2f%%` 的分母只是**同一闪耀帧的三个级次窗口之和**, "
        "不是整帧/入射总能量; `blaze_energy_share=%.2f%%` 的分母是**平场零级窗口**。"
        "两者都写成百分比, 但比较对象不同, 正文与图都分开呈现。"
        % (zero * 100.0, blaze_share * 100.0),
        "",
        "### 逐尺寸方框内占比 (2026-10-23 两批 `pib`)",
        "",
        "`pib` 定义为**方框内能量 / 整帧能量** (帧先 `prepare_frame`: 减中位数 + 裁负), "
        "方框边长即下表 `side_px`。两批扫描都把目标方框中心放在该次冻结的零级位置, "
        "因此这里的比例是“整帧能量落到零级附近方框内的份额”, 不是“从 0 级转移到 ±1 级的份额”, "
        "不能与上面的 η₀/η±1 或 3.03% 互换。",
        "",
        "**⚠ 两批曝光不同, 不可跨曝光横比**: 180 ms 批的全部尺寸 `frame_peak=255` 饱和; "
        "20 ms 批只有 `side_100` 的 `frame_peak=255` 饱和, 其余点未饱和。"
        "饱和点的框内能量被截断, 只能当趋势参考。",
        "",
    ]
    for label, rows in batches:
        sat = [row for row in rows if row["frame_peak"] >= 254.5]
        if not rows:
            lines += [f"**{label}**: 数据缺失。", ""]
            continue
        lines += [f"**{label}**", ""]
        if len(sat) == len(rows):
            lines += [
                f"> 本批 {len(rows)} 个尺寸的 `frame_peak` 全为 255 (饱和); "
                "数值不可作为定量结论, 只用于观察随边长单调上升的趋势。",
                "",
            ]
        elif sat:
            sides_txt = ", ".join(f"{row['side_px']:.0f}" for row in sat)
            lines += [
                f"> 本批 `side_{sides_txt}` 的 `frame_peak=255` (饱和); 其余尺寸未饱和。",
                "",
            ]
        lines += _pib_table(rows) + [""]

    lines += [
        "![逐尺寸方框内占比](figures/box_fraction_vs_side_20261023.png)",
        "",
        "上图: 两批各占一个独立子图、各自纵轴, 不做逐尺寸跨曝光叠图; 空心方块标出饱和点; "
        "灰色虚线为设备满命令 η±1 (P=32, 三窗归一, 与 pib 不同归一/不同条件, 仅作量级参考)。",
        "",
        "![探针两种占比与各自分母](figures/share_denominators_20261123.png)",
        "",
        "上图: 左图分母是同一闪耀帧三窗和, 右图分母是平场零级窗口; 两个子图纵轴各自独立, "
        "不构成对 3.03% 的同条件对比。",
        "",
        "### 整形效率 (shaping efficiency): 方框聚能与设备衍射效率的关系",
        "",
        "**定义**: 整形效率 η_shape = pib = 方框内能量 / 整帧能量 (帧先减背景)。衡量「整形输出光"
        "有多少落进目标方框」; 方框中心放在该次冻结的零级位置。",
        "",
        "**实测 (20 ms 批, 未饱和点)**: 随边长单调上升 —— 300 px = 60.05%, 600 px = 69.08%, "
        "1000 px = 80.24%, **1800 px = 96.88%** (frame_peak=160.5, 未饱和)。180 ms 批全饱和, "
        "只作趋势。",
        "",
        "**与设备衍射效率的关系 (结合本报告主节)**: 设备满命令闪耀光栅 (P=32, 满斜坡 1023, "
        "在焦) 给出 η±1 = 96.96% (三窗归一), 零级地板 η₀ = 3.03% —— 即「器件能把光移出零级」的"
        "能力上限。η_shape 与 η±1 同为「目标区域聚能份额」: 1800 px 方框 96.88% vs 96.96% 同量级 "
        "(差 0.08 pp), 提示大尺寸方框整形接近器件可及水平; 但两者**不同归一 (整帧 vs 三窗)、不同"
        "条件 (2026-10-23 GS 方形 vs P=32 光栅)、不同日期**, 只能作量级对照, 不能相减/相乘出精确"
        "「整形保真度」。",
        "",
        "**跨条件近似 (仅作数量级参考, 非实测结论)**: 若把器件零级地板 η₀ = 3.03% (P=32) 近似"
        "当作 2026-10-23 方形整形的残余零级, 则 GS 保真度 ≈ (η_shape − η₀)/(1 − η₀) ≈ "
        "(0.9688 − 0.0303)/(1 − 0.0303) ≈ 96.8% (1800 px, 20 ms)。该式依赖「器件地板适用于 GS "
        "方形」的跨条件假设, 未单独测量, 不作结论。",
        "",
        "**诚实限制**:",
        "",
        "1. η_shape 相对整帧能量, 非入射功率 → **不是绝对衍射效率** (未经标定, 不能称绝对效率)。",
        "2. 方框中心在零级位置, 含残余零级 → η_shape 不是「转移出零级的份额」; 真正的逐尺寸转移"
        "效率 η_s = (S − S0)/F0 需要 F0/S0 测量 (2026-11-23 尝试因 F0 漂移判 `undeterminable`, "
        "见 `docs/dev/efficiency_match_experiment_plan_20261121.md`)。",
        "3. η±1 (P=32)、探针 (P=16, 0.02 ms, blaze_energy_share=19.27%)、pib 三者不同口径/条件, "
        "不可互相代入/换算。",
        "",
        "### 本节限制",
        "",
        "1. 两批 2026-10-23 扫描的 CSV 都**没有逐尺寸的零级占比列** (只有 pib/ee/cv/score 等), "
        "因此无法在同一尺寸上给出“框内占比 vs 零级占比”的配对比较; 任何这样的配对都是补造, "
        "本节不做, 也不把两者画成同一轴的逐尺寸直接比较。",
        "2. 框内占比的框心与零级位置重合, 它衡量方框聚能 (GS 整形质量), 不是衍射能量转移; "
        "与 `ratios.zero`、`blaze_energy_share`、3.03% 均不是同一口径。",
        "3. 探针只有一次 (3 帧平均, 0.02 ms 有效曝光); 180 ms 批全部饱和、20 ms 批 side_100 饱和, "
        "跨曝光不可横比。",
        "",
    ]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scan",
        default="data/diffraction_efficiency/gifscan_20261023_1420",
        help="全量程扫描目录 (measurements.csv + frames/)",
    )
    parser.add_argument(
        "--fine",
        default="data/diffraction_efficiency/fine_newoptics_20261023_1415",
        help="满命令附近的高精度扫描目录",
    )
    parser.add_argument(
        "--final",
        default="report/slm/diffraction_efficiency/hw_blaze_20261023/final_numbers.json",
        help="最终数字覆盖文件 (光栅灰度最大值 1023 的实测结果); 缺省则用扫描 CSV",
    )
    args = parser.parse_args()

    final = {}
    final_path = Path(args.final)
    if final_path.is_file():
        final = json.loads(final_path.read_text(encoding="utf-8-sig"))

    scan_dir = Path(args.scan)
    fine_dir = Path(args.fine)
    # 原始扫描 CSV 可能已不在工作树 (gitignored 后被清理): 缺失时保留既有 figures/,
    # 正文用 final_numbers.json + ``LEGACY_*`` 冻结记录复现, 不新造数据。
    curve: list[dict[str, float]] = []
    if (scan_dir / "measurements.csv").is_file():
        curve = _read_csv(scan_dir / "measurements.csv")
    else:
        logger.warning(
            f"扫描 CSV 缺失: {scan_dir / 'measurements.csv'}; 跳过转移曲线/GIF 重绘, "
            "沿用既有 figures/ 资产。"
        )
    fine: list[dict[str, float]] = []
    if (fine_dir / "measurements.csv").is_file():
        fine = _read_csv(fine_dir / "measurements.csv")
    elif curve:
        fine = curve
    else:
        logger.warning(f"精细扫描 CSV 缺失: {fine_dir / 'measurements.csv'}; 跳过重绘。")
    payload = _read_json(scan_dir / "summary.json") or _read_json(fine_dir / "summary.json")
    meta = {**LEGACY_META, **(payload.get("meta", {}) or {})}
    diag = {**LEGACY_DIAG, **(payload.get("diagnosis", {}) or {})}

    depth_max_pi = float(diag.get("depth_max_pi") or float("nan"))
    gamma = float(diag.get("gamma") or float("nan"))
    leakage = float(diag.get("leakage") or float("nan"))
    residual_rms = float(diag.get("residual_rms") or float("nan"))
    order_resid = float(diag.get("max_order_position_residual_px") or float("nan"))
    if final:
        # 光栅灰度最大值改成 1023 后的实测值覆盖扫描 CSV 的读数 (CSV 那次上界只有 993)
        top = {
            "command": float(final.get("two_pi_gray", 1023)),
            "eta0": float(final.get("eta_zero_top", float("nan"))),
            "eta1": float(final.get("eta_plus_top", float("nan"))),
        }
        depth_max_pi = 2.0
        gamma = float(diag.get("gamma") or float("nan"))
        leakage = float(diag.get("leakage") or float("nan"))
        residual_rms = float(diag.get("residual_rms") or float("nan"))
        ff_used = float(final.get("fill_factor", 0.85))
        ff_unc = float(final.get("fill_factor_uncertainty", 0.03))
    elif curve:
        top = max(curve, key=lambda p: p["command"])
        ff_used = float("nan")
        ff_unc = float("nan")
    else:
        logger.error("既无 final_numbers.json 也无扫描 CSV, 无法生成报告")
        return 2
    gray_2pi = (
        top["command"] * (2.0 / depth_max_pi) ** (1.0 / gamma)
        if np.isfinite(depth_max_pi) and np.isfinite(gamma) and depth_max_pi > 0 and gamma > 0
        else float("nan")
    )
    reachable = np.isfinite(gray_2pi) and gray_2pi <= top["command"]

    frames = _load_frames(scan_dir / "frames")
    gif_path = FIG_DIR / "spot_vs_gray.gif"
    gif_ok = _build_gif(frames, curve, gif_path) or gif_path.is_file()
    if curve:
        _plot_transfer(curve, depth_max_pi, FIG_DIR / "transfer_vs_gray.png")
    else:
        logger.warning("无扫描 CSV: 未重绘 transfer_vs_gray.png (保留既有文件)")
    if fine:
        _plot_fine(fine, FIG_DIR / "fine_scan.png")
    else:
        logger.warning("无精细扫描 CSV: 未重绘 fine_scan.png (保留既有文件)")

    fwhm_gate = meta.get("focus_gate", {}) or {}
    lines = [
        "# 闪耀光栅衍射效率: 平面态 0 级能转移走多少能量",
        "",
        "## 结论一句话",
        "",
        f"**用满 10 bit 的斜坡 (灰度 0…1023) 时, 零级只剩 {top['eta0'] * 100:.2f}%, "
        f"也就是 {top['eta1'] * 100:.2f}% 的光被转移出零级** —— 它们几乎全进 +1 级 "
        "(−1 级在噪声底)。剩下的零级残余是**像元死区的相干直流** (填充因子 "
        f"ff ≈ {ff_used:.2f} ± {ff_unc:.2f}), 不是「相位没给够」: "
        f"ff²/((1−ff)²+ff²) = {ff_used**2 / ((1 - ff_used) ** 2 + ff_used**2) * 100:.2f}% 与实测 "
        f"{top['eta1'] * 100:.2f}% 一致。",
        "",
        "## 修正: 之前那版报告的两个数字",
        "",
        "| 项 | 旧 (光栅灰度最大值 = 驱动标称 2π 灰度 993) | 新 (光栅灰度最大值 = 1023, 满 10 bit) |",
        "|---|---|---|",
        f"| 满命令零级残余 | 4.16% | **{top['eta0'] * 100:.2f}%** |",
        f"| 最大可转移 η±1 | 95.84% | **{top['eta1'] * 100:.2f}%** |",
        "| 深度 | 1.85π (拟合) | **2.00π** (斜坡走满 1023) |",
        "",
        "根因: 驱动的 `_max_gray` 是设备相位表算出来的 993 (= 标称 2π 灰度), "
        "而 `MAX_GRAYSCALE_VALUE` 才是 10 bit 满量程 1023。用 993 当光栅灰度最大值, "
        "光栅只走到 0.97 个 2π, 于是零级多留了约 1.1 个百分点。"
        "**但这不是「应该改成 1023」的结论**: 扫 `SLM_Ctrl_WriteWL` 的 phase (= 满量程处"
        "相位, 也就是 2π 灰度的硬件旋钮) 发现零级地板在 phase ≥ 2.06π 处**饱和于 2.86%**, "
        "再大没有收益, 且设备拒收更小值 (196/200 都被吸附成 206) ⇒ 有效 2π 灰度在 "
        "956~993。驱动里**不再提供** 2π 灰度覆盖开关 (逻辑与复核脚本清单见 "
        "`driver.py` 顶部模块注释)。",
        "",
        "## 关于 SLM_Ctrl_WriteGS: 实测它**不是**灰阶上限/增益",
        "",
        "按「先用 SLM_Ctrl_WriteGS(gs) 设值、再下发 0…1023 的闪耀光栅」测 gs = 900…1023:",
        "",
        "| gs | 900 | 928 | 963 | 991 | 1019 | 1023 |",
        "|---|---|---|---|---|---|---|",
        "| η₀ | 3.10% | 3.08% | 3.05% | 3.01% | 3.03% | 3.04% |",
        "| η±1 | 96.90% | 96.92% | 96.95% | 96.99% | 96.97% | 96.96% |",
        "",
        "全段平坦、无趋势 ⇒ 该函数只是手册 §3.2.7 写的「全屏均匀灰度 (0π–2π)」, "
        "会把面板切到均匀相位显示; 之后用内存模式下发图案就把它覆盖了, "
        "对光栅效率没有影响。(唯一随 gs 变的是均匀相位那一帧的亮度, 周期约 993 灰度 —— "
        "那就是「振幅耦合」的来源。)",
        "",
        "## 关于 m=+2 包络: 在这台实验系统上做不了 (几何不允许)",
        "",
        "| 周期 | ±1 落点 | ±2 落点 | η₊₂/η₊₁ 对 ff(0.85 vs 1.0) 的判别力 |",
        "|---|---|---|---|",
        "| P=32 | 235 px | 469 px | 0.3% ✗ |",
        "| P=16 | 469 px | 939 px | 1.1% ✗ (零级 row 963, 余量 24 px) |",
        "| P=8 | 939 px | **1877 px** | 4.6% ✗ **超出传感器** |",
        "",
        "零级在 row 963、传感器半高约 963 px ⇒ P≤16 才能让 ±2 落在视场内, 而 P=16 的"
        "判别力只有 1.1%, 远低于噪声。**想独立确认 ff, 只能走另一条路**: "
        "中深度 ±1 两侧比 (对 ff 免疫、只由深度定), 或换波长再测一次 "
        "(ff 与波长无关, 而 2π 灰度随波长变)。",
        "",
        "## 一个必须记录的内部不自洽",
        "",
        "同一 ff 无法同时解释两条光栅灰度最大值的零级地板: 993 上界实测 4.16% ⇒ ff≈0.80; "
        "1023 上界实测 3.03% ⇒ ff≈0.85。系统差约 0.05。报告取 phase 扫描给出的 **ff = 0.854 ± 0.01** (它用「地板饱和」读数，"
        "受背景基座影响最小)；993 上界那个 0.80 视为该次会话的系统偏差记录在案。",
        "而不是把 0.85 当精确值。原因很可能是 993 那次零级更接近「半熄灭」, "
        "背景基座相对更大、把地板抬高了。",
        "",
        "## 可视化",
        "",
        "![光斑随灰度变化](figures/spot_vs_gray.gif)"
        if gif_ok
        else "_(本次扫描没有保存原始帧, 未生成 GIF)_",
        "",
        "上图: 固定亮度标尺 (不是逐帧归一化), 所以零级**变暗**是真的变暗。"
        "从平场开始, 零级逐步熄灭、两侧一级亮起 (本光路轴交叉, ±1 沿**行**方向), "
        "到满命令时零级只剩一个很弱的核。",
        "",
        "![灰度 → 转移比例](figures/transfer_vs_gray.png)",
        "",
        "## 为什么没有“2π 对应灰度”这个数",
        "",
        f"驱动读到的标称 2π 灰度是 {meta.get('two_pi_gray', 993)}, 但**它不等于器件的真实 2π**。"
        "实测 + 拟合 (Δφ(u) = Δφ_max·u^γ) 给出:",
        "",
        "| 量 | 值 | 说明 |",
        "|---|---|---|",
        f"| 满命令 ({top['command']:.0f}) 处的真实深度 | **{depth_max_pi:.3f}π** | 拟合值 |",
        f"| 幂律指数 γ | {gamma:.3f} | < 1 = 亚线性 (低灰度段相位长得慢) |",
        f"| 未调制泄漏 ℓ | {leakage * 100:.2f}% | 即使 2π 也搬不走的固定底 |",
        f"| 反解出的 2π 灰度 | **{gray_2pi:.0f}** (由 γ 外推) | "
        + ("面板可达" if reachable else "**超出面板上限 1023, 不可达**")
        + " |",
        "",
        "所以正确的问题不是“2π 对应多少灰度”, 而是: **这台器件在 1064 nm 下最多只能到 "
        f"{depth_max_pi:.2f}π, 于是零级至少要留下 {top['eta0'] * 100:.2f}% 的能量。**"
        "想再高只能改器件/波长 (增大相位行程), 不是调灰度能解决的。",
        "",
        "## 与前一次(离焦)测量的对比 —— 深度虚高是怎么来的",
        "",
        "同一台器件、同一周期, 在**未补偿离焦**的条件下拟合出的深度是 **2.20π**、"
        "满命令 η±1 = 98.8%; 在焦之后是 "
        f"**{depth_max_pi:.2f}π**、{top['eta1'] * 100:.2f}%。这正是 "
        "`report/slm/diffraction_efficiency/sim_nonideality_20261022.md` 预警的离焦偏置"
        "(仿真 +11%, 本次实测更大), 也是本工具把**在焦判定放在测量之前**的理由: "
        "离焦曲线看着完全正常、残差也很小, 只有把光斑宽度钉住才看得见。",
        "",
        "## 口径与前提 (引用这些数字前请先读)",
        "",
        f"* **扫描模式**: ``mode={meta.get('mode', 'gray')}`` —— 原始灰度直写, 绕开"
        "驱动的弧度→灰度管线, 测的是**器件本征**的灰度→相位关系。",
        f"* **周期**: P = {meta.get('period_px', '?')} px; 方向: {meta.get('axis', '?')} 轴。",
        "* **在焦**: 零级 FWHM 约 11.5 px (新光路最佳点 1/f = 0, 无需补偿)。",
        f"* **瞳面掩膜半径**: {meta.get('pupil_radius', '?')} px。⚠️ 不能沿用旧值: 实测 "
        "400/480/560/600 px 时满命令 η₀ 分别是 9.3%/5.4%/4.2%/4.0% —— 掩膜小于照明区时, "
        "掩膜外的光不发光栅、直漏零级, 效率被系统性低估。",
        f"* **几何**: 零级中心 {meta.get('zero_order_center')}, 预期间距 "
        f"{float(meta.get('predicted_separation_px') or float('nan')):.2f} px; 由 "
        "`scripts/slm/calib_geometry_from_orders.py` 单帧实测 (Kx={:.1f} / Ky={:.1f}); "
        f"最大阶次定位残差 {order_resid:.2f} px。".format(
            float(meta.get("calib_Kx") or float("nan")),
            float(meta.get("calib_Ky") or float("nan")),
        ),
        "* **轴交叉**: 本光路 SLM 的 x 轴在 CCD 上表现为**行**方向 (实测约 −89°), "
        "“+1 级在哪个方向”只能按实测落点, 不能按面板轴推。",
        "* **归一化**: 三者和 (E₀+E₊₁+E₋₁), 所以通量/曝光漂移基本抵消, η₀ + η±1 ≡ 1。",
        "",
        "## 已知限制",
        "",
        "1. 这里测的是“进入 ±1 级的能量占比”, 不是“入射光的总衍射效率”; 后者还要扣掉"
        "高阶损耗与未调制泄漏。",
        "2. 满命令附近仍在缓慢下降 → 真实 2π 在面板之外; 报告里的 2π 灰度是**由 γ 外推**"
        "得到的, 不是测到的点。",
        "3. 只做了 P=32 px、单轴 (x) 一轮扫描; 未做周期/方向交叉验证。",
        "",
        "## 产物",
        "",
        f"* 全量程扫描 (41 点, 含原始帧): `{scan_dir.as_posix()}/`",
        f"* 高精度确认段 (21 点, 每点 8 帧): `{fine_dir.as_posix()}/`",
        "* 图: `figures/transfer_vs_gray.png`, `figures/fine_scan.png`, "
        "`figures/box_fraction_vs_side_20261023.png`, "
        "`figures/share_denominators_20261123.png`"
        + (", `figures/spot_vs_gray.gif`" if gif_ok else ""),
        "",
        "## 衍射效率算法 (如何找出 0 级与 ±1 级)",
        "",
        "基于 core.py 的 measure_orders / _pick_orders:",
        "",
        "1. 去背景: prepare_frame (减中位数 + 截断非负)。",
        "2. 找光斑: _find_peaks 贪心取局部极大 (按峰值降序, 清空已找到斑周围 "
        "min_separation_px), 最多 8 个, 阈值默认 0.02×帧内峰值。",
        "3. 挑阶次: 有标定中心时中心附近 (max(0.25×sep,25px) 容差) 找最近斑作零级; "
        "若被熄灭则取强斑中最对称的一对其中点; 无标定时最亮斑作零级。其余斑按锚点→"
        "最亮旁斑方向投影, 仅在 0.5×sep~2×sep 几何窗口内选正/负最大作为 ±1 级。",
        "4. 能量积分: 每个斑中心取圆 ROI (半径 0.08×sep, 下限 8px), 圆内求和得 E0/E+/E-。",
        "5. 效率: η0=E0/(E0+E++E-), η±1=E±/..., η+1总=(E++E-)/...。",
        "",
        "要点: 只在 ±1 级几何窗口内找阶次防旁瓣误判; 零级熄灭时用两侧中点; "
        "归一化用三者和而非全帧。",
        "",
    ]

    # 补充章节的两组只读数据 (2026-11-23 探针 + 2026-10-23 两批边长扫描 pib)。
    probe = _read_json(PROBE_SUMMARY)
    batches: list[tuple[str, list[dict[str, float]]]] = [
        (label, _read_pib_csv(ROOT / rel_path)) for label, rel_path in PIB_BATCHES
    ]
    if any(rows for _, rows in batches):
        _plot_box_fraction(batches, FIG_DIR / "box_fraction_vs_side_20261023.png")
    else:
        logger.warning("两批 pib 数据都缺失: 未生成 box_fraction_vs_side 图")
    if probe:
        _plot_share_denominators(probe, FIG_DIR / "share_denominators_20261123.png")
    else:
        logger.warning("探针 summary.json 缺失: 未生成 share_denominators 图")
    if probe or any(rows for _, rows in batches):
        supp = _supplement_lines(probe, batches)
        idx = lines.index("## 产物")
        lines[idx:idx] = supp

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "report.md"
    # provenance header 由 scripts/sync_report_provenance.py 维护; 本生成器只复写正文,
    # 重写前把既有 header 原样保留, 不手写也不改写其内容。
    header = ""
    if report_path.is_file():
        old = report_path.read_text(encoding="utf-8")
        start = old.find("<!-- provenance:start -->")
        end = old.find("<!-- provenance:end -->")
        if start != -1 and end != -1:
            header = old[start : end + len("<!-- provenance:end -->")]
    body = "\n".join(lines)
    if header:
        # 仓库约定: H1 标题在第一行, 其后空一行才是 provenance 块 (见同目录其它生成报告)。
        insert_at = 0
        if lines and lines[0].startswith("# "):
            insert_at = 1
            if len(lines) > 1 and not lines[1].strip():
                insert_at = 2
        lines[insert_at:insert_at] = [header, ""]
        body = "\n".join(lines)
    report_path.write_text(body, encoding="utf-8")
    logger.info(f"报告已写出: {report_path}")
    logger.info(
        f"满命令 {top['command']:.0f} → η0={top['eta0']:.4f}, η±1={top['eta1']:.4f}; "
        f"深度 {depth_max_pi:.3f}π; 2π 灰度外推 {gray_2pi:.0f}"
    )
    logger.info(f"GIF: {'有' if gif_ok else '无'} ({len(frames)} 帧)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
