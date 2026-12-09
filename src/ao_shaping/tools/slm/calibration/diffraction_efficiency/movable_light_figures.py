"""可搬光实测（``efficiency_match`` 离轴批）的标注图渲染（报告图 3）。

2x2 版式：三张同裁切的实拍帧（平相位 / 整形 / 闪耀）+ 8 行数量表，底部三行
图注说明窗口口径、8 项对账与「+1 窗与零级窗交叠」的读图注意。

逐字移植自 ``docs/beam_shaping/energy_utilization_20261126/artifacts/
make_moved_light_annotated_figure.py``（L249-543）：同配色 ``NAVY/CYAN/LIME/
ORANGE/GRAY``、同标签文字与位置、同裁切规则；数据来源换成
``MovableLightReport``，帧图仍从采集目录重读（``Capture`` 由调用方传入或自行读取）。

三层结构里的位置：本模块只做渲染（matplotlib Agg），不参与任何数值判据。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.patches import Circle, Rectangle
from loguru import logger

from ao_shaping.tools.slm.calibration.diffraction_efficiency.capture import (
    Capture,
    CaptureFrame,
    load_image,
    read_capture,
)
from ao_shaping.tools.slm.calibration.diffraction_efficiency.movable_light import (
    FrameFlux,
    MovableLightReport,
)

NAVY = "#1F3A5F"
CYAN = "#00C2D1"
LIME = "#8CE000"
ORANGE = "#E8A33D"
GRAY = "#6E7B80"
CROP_SIDE = 460.0


def _tag(
    ax: Any, text: str, xy_frac: tuple[float, float], color: str, **kw: Any
) -> None:
    """在坐标轴分数位置放一个带边框的数量标签。"""
    ax.text(
        xy_frac[0],
        xy_frac[1],
        text,
        transform=ax.transAxes,
        ha=kw.pop("ha", "left"),
        va=kw.pop("va", "top"),
        fontsize=kw.pop("fontsize", 8.4),
        color=color,
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": color,
            "lw": 1.0,
            "alpha": 0.94,
        },
        zorder=8,
        **kw,
    )


def _arrow_to(
    ax: Any, xy: tuple[float, float], xy_frac: tuple[float, float], color: str
) -> None:
    """从标签指向真实窗位置（xy 为 row/col 像素）。"""
    ax.annotate(
        "",
        xy=(xy[1], xy[0]),
        xycoords="data",
        xytext=xy_frac,
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.1, "shrinkB": 2.0},
        zorder=7,
    )


def _window_frames(capture: Capture) -> list[CaptureFrame]:
    """参与光度学的帧（flat / shaping / blaze），顺序与 ``report.frames`` 一致。"""
    return [
        f
        for f in capture.frames
        if f.role.startswith("flat") or f.role in ("shaping", "blaze")
    ]


def _frame_image(frame: CaptureFrame, dark: np.ndarray) -> np.ndarray:
    """原始帧暗减：``np.clip(image - dark, 0, None)``（与报告同一口径）。"""
    return np.clip(load_image(frame.path) - dark, 0.0, None)


def _draw_zero(ax: Any, center: tuple[float, float], r0_px: float) -> None:
    """画零级窗圆（cyan 虚线）。"""
    ax.add_patch(
        Circle(
            (center[1], center[0]),
            r0_px,
            fill=False,
            ec=CYAN,
            lw=1.6,
            ls="--",
            zorder=6,
        )
    )


def _draw_target(ax: Any, target: tuple[float, float], side_px: float) -> None:
    """画目标框（lime 方块）。"""
    ax.add_patch(
        Rectangle(
            (target[1] - side_px / 2, target[0] - side_px / 2),
            side_px,
            side_px,
            fill=False,
            ec=LIME,
            lw=1.6,
            zorder=6,
        )
    )


def _crop_bounds(
    flats: list[tuple[CaptureFrame, FrameFlux]],
    shapes: list[tuple[CaptureFrame, FrameFlux]],
    rf: FrameFlux,
    rs: FrameFlux,
    rb: FrameFlux,
    images: dict[int, np.ndarray],
    r1_px: float,
) -> tuple[int, int, int, int]:
    """统一裁切窗：返回 ``(r0_crop, c0_crop, r1_crop, c1_crop)`` 整数界。"""
    anchors = [
        rf.center_rc,
        rf.target_rc,
        rs.target_rc,
        rb.plus1_rc,
        rb.center_rc,
        *(flux.center_rc for _frame, flux in flats),
        *(flux.target_rc for _frame, flux in shapes),
    ]
    rows = [p[0] for p in anchors]
    cols = [p[1] for p in anchors]
    side = max(
        CROP_SIDE,
        max(rows) - min(rows) + 2 * (r1_px + 60),
        max(cols) - min(cols) + 2 * (r1_px + 60),
    )
    cr = (min(rows) + max(rows)) / 2
    cc = (min(cols) + max(cols)) / 2
    height, width = images[id(rf)].shape
    r0_crop = int(max(0, min(height - side, cr - side / 2)))
    c0_crop = int(max(0, min(width - side, cc - side / 2)))
    r1_crop, c1_crop = r0_crop + int(side), c0_crop + int(side)
    logger.info(
        "裁切窗 rows {}..{}  cols {}..{}（{}×{} px）",
        r0_crop,
        r1_crop,
        c0_crop,
        c1_crop,
        int(side),
        int(side),
    )
    return r0_crop, c0_crop, r1_crop, c1_crop


def _draw_flat_panel(
    ax: Any, rf: FrameFlux, r0_px: float, side_px: float, f0: float, s0: float
) -> None:
    """(a) 平相位：F0 与 S0 的窗。"""
    ax.set_title("(a) 平相位实拍帧：零级窗给出 F0", fontsize=10.5, color=NAVY, pad=6)
    _draw_zero(ax, rf.center_rc, r0_px)
    _draw_target(ax, rf.target_rc, side_px)
    _tag(ax, f"零级窗 r0={r0_px:.0f} px\nF0 = {f0:,.2f}", (0.02, 0.98), CYAN)
    _tag(ax, f"目标框 side={side_px:.1f} px\nS0 = {s0:,.2f}", (0.02, 0.34), LIME)
    _arrow_to(ax, (rf.center_rc[0] - r0_px + 4, rf.center_rc[1]), (0.28, 0.90), CYAN)
    _arrow_to(ax, rf.target_rc, (0.30, 0.30), LIME)


def _draw_shaping_panel(
    ax: Any,
    rs: FrameFlux,
    r0_px: float,
    side_px: float,
    f0: float,
    g0: float,
    s_value: float,
    moved: float,
    delta_s: float,
) -> None:
    """(b) 整形：同一零级窗给出 G0，R = F0 − G0。"""
    ax.set_title(
        "(b) 整形实拍帧（P=32）：搬出量 R = F0 − G0", fontsize=10.5, color=NAVY, pad=6
    )
    _draw_zero(ax, rs.center_rc, r0_px)
    _draw_target(ax, rs.target_rc, side_px)
    _tag(ax, f"同一零级窗 r0={r0_px:.0f} px\nG0 = {g0:,.2f}", (0.02, 0.98), CYAN)
    _tag(
        ax, f"R 搬出零级 = {moved:,.2f}\n= {moved / f0:.2%} × F0", (0.02, 0.34), ORANGE
    )
    _tag(
        ax,
        f"目标框内 S = {s_value:,.2f}\nΔS = S − S0 = {delta_s:,.2f}\n= {delta_s / f0:.2%} × F0",
        (0.52, 0.98),
        LIME,
        ha="left",
    )
    _arrow_to(ax, (rs.center_rc[0] - r0_px + 4, rs.center_rc[1]), (0.26, 0.90), CYAN)
    _arrow_to(ax, rs.target_rc, (0.30, 0.30), LIME)


def _draw_blaze_panel(
    ax: Any,
    rb: FrameFlux,
    r0_px: float,
    r1_px: float,
    side_px: float,
    f0: float,
    m0: float,
    moved: float,
    sep_min: float,
    sep_max: float,
    g1_in_frac_mean: float,
    m0_clean: float,
) -> None:
    """(c) 闪耀：+1 级窗给出 M0（含两窗相交的读图警示标签）。"""
    ax.set_title(
        "(c) 闪耀光栅实拍帧：+1 级窗给出可搬光 M0", fontsize=10.5, color=NAVY, pad=6
    )
    _draw_zero(ax, rb.center_rc, r0_px)
    _draw_target(ax, rb.target_rc, side_px)
    ax.add_patch(
        Circle(
            (rb.plus1_rc[1], rb.plus1_rc[0]),
            r1_px,
            fill=False,
            ec=ORANGE,
            lw=1.8,
            zorder=7,
        )
    )
    _tag(
        ax,
        f"+1 级窗 r1={r1_px:.0f} px\nM0 = G1 四帧均值\n= {m0:,.2f}\n= {m0 / f0:.2%} × F0",
        (0.02, 0.98),
        ORANGE,
    )
    _tag(
        ax,
        f"R / M0 = {moved / f0:.2%} / {m0 / f0:.2%}\n= {moved / m0:.2%}",
        (0.02, 0.34),
        NAVY,
    )
    _tag(
        ax,
        f"注意：橙圆与零级窗相交（圆心距 {sep_min:.0f}–{sep_max:.0f} px < {r0_px + r1_px:.0f} px）\n"
        f"+1 窗内 {g1_in_frac_mean:.2%} 通量落在零级盘内\n"
        f"干净 +1 窗上限 {m0_clean:,.0f}（{m0_clean / f0:.2%} × F0）",
        (0.42, 0.30),
        "#B33B2E",
        fontsize=7.6,
    )
    _arrow_to(ax, (rb.plus1_rc[0] - r1_px + 4, rb.plus1_rc[1]), (0.34, 0.60), ORANGE)


def _draw_quantity_table(
    ax_table: Any,
    r0_px: float,
    r1_px: float,
    side_px: float,
    f0: float,
    g0: float,
    s0: float,
    s_value: float,
    moved: float,
    delta_s: float,
    m0: float,
) -> None:
    """(d) 数量汇总表 + 表下「R/M0 不是能量守恒式」提示。"""
    ax_table.axis("off")
    ax_table.set_title(
        "(d) 六块窗的数量（6 帧平相位 / 4 帧整形、闪耀 均值）",
        fontsize=10.5,
        color=NAVY,
        pad=6,
    )
    rows_table = [
        [f"零级窗 r0={r0_px:.0f}", "F0（平相位）", f"{f0:,.2f}", "100.00%"],
        [f"零级窗 r0={r0_px:.0f}", "G0（整形）", f"{g0:,.2f}", f"{g0 / f0:.2%}"],
        ["R = F0 − G0", "搬出零级量", f"{moved:,.2f}", f"{moved / f0:.2%}"],
        [f"目标框 {side_px:.1f}", "S0（平相位）", f"{s0:,.2f}", f"{s0 / f0:.2%}"],
        [
            f"目标框 {side_px:.1f}",
            "S（整形）",
            f"{s_value:,.2f}",
            f"{s_value / f0:.2%}",
        ],
        ["ΔS = S − S0", "落进目标框", f"{delta_s:,.2f}", f"{delta_s / f0:.2%}"],
        [f"+1 级窗 r1={r1_px:.0f}", "M0（闪耀）", f"{m0:,.2f}", f"{m0 / f0:.2%}"],
        [
            "R / M0",
            "可搬光里被搬出",
            f"{moved / m0:.2%}",
            f"{delta_s / m0:.2%}（ΔS/M0）",
        ],
    ]
    table = ax_table.table(
        cellText=rows_table,
        colLabels=["窗（位置）", "量", "counts", "占 F0"],
        loc="upper center",
        cellLoc="left",
        colWidths=[0.36, 0.30, 0.20, 0.19],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.62)
    for (row, _col), cell in table.get_celld().items():
        cell.set_edgecolor("#C9D2D6")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#EAF0F3")
            cell.set_text_props(color=NAVY, fontweight="bold")
        elif row == 3 or row == 7:
            cell.set_facecolor("#FDF3E3")
    ax_table.text(
        0.5,
        0.10,
        f"R / M0 = {moved / f0:.2%} ÷ {m0 / f0:.2%} = {moved / m0:.2%}\n"
        "分母 M0 与分子 R 是两块不同窗口，相除不是能量守恒式",
        transform=ax_table.transAxes,
        ha="center",
        va="top",
        fontsize=8.4,
        color=NAVY,
        linespacing=1.4,
    )


def _draw_colorbar(fig: Any, axes: list[Any], ims: list[Any]) -> None:
    """全图共用色标（挂在 (c) 图内下方）。"""
    cax = axes[2].inset_axes([0.34, 0.035, 0.42, 0.030])
    cbar = fig.colorbar(ims[2], cax=cax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=6.5, pad=1.5)
    cbar.outline.set_linewidth(0.6)
    cax.set_title("counts（三张同标度，γ=0.35）", fontsize=6.6, color=GRAY, pad=2)


def _draw_captions(
    fig: Any,
    report: MovableLightReport,
    report_json_name: str,
    rs: FrameFlux,
    r0_px: float,
    r1_px: float,
    side_px: float,
    f0: float,
    moved: float,
    m0: float,
    sep_min: float,
    sep_max: float,
    g1_in_mean: float,
    g1_in_frac_mean: float,
    m0_clean: float,
    gz_frac_mean: float,
) -> None:
    """总标题 + 底部三行图注（窗口口径 / 8 项对账 / 交叠读图注意）。"""
    fig.suptitle(
        "图 3  实拍帧上的搬出光计算位置与数量（离轴 P=32，0.04 ms，2026-11-28 06:59–07:00 UTC）",
        fontsize=12,
        color=NAVY,
        y=0.977,
    )
    delta_rc = (
        rs.target_rc[0] - rs.center_rc[0],
        rs.target_rc[1] - rs.center_rc[1],
    )
    fig.text(
        0.012,
        0.052,
        f"三块窗均由采集前冻结阈值给出：r0={r0_px:.0f} px 圆盘（cyan 虚线，圆心为该帧细化质心或该轮 c_pass）、"
        f"目标框 side={side_px:.1f} px（lime，中心 = c_pass + Δrc，Δrc=[{delta_rc[0]:.7f}, {delta_rc[1]:.0f}]）、"
        f"+1 级窗 r1={r1_px:.0f} px（橙实线，圆心 = find_order_peaks 的 +1 级峰）。",
        fontsize=8.0,
        color=GRAY,
        va="top",
    )
    fig.text(
        0.012,
        0.028,
        f"{len(report.checks)} 项聚合重算与 {report.analysis_json.name} 逐项相等（相对容差 1e-6），任一不符即退出码 1 且不出图；"
        "暗减 np.clip(image − dark, 0, None)；"
        f"窗口交叠量化写入同目录 {report_json_name}。",
        fontsize=8.0,
        color=GRAY,
        va="top",
    )
    fig.text(
        0.012,
        0.010,
        f"读图注意：(c) 中橙圆与零级窗圆心距仅 {sep_min:.1f}–{sep_max:.1f} px（< r0+r1 = {r0_px + r1_px:.0f} px），两窗相交；"
        f"+1 窗内 {g1_in_frac_mean:.2%} 的通量（均值 {g1_in_mean:,.0f} counts）落在零级盘内，"
        f"闪耀帧零级窗本身仍有 {gz_frac_mean:.2%} × F0。去掉交叠后的干净 +1 窗上限 {m0_clean:,.2f}（{m0_clean / f0:.2%} × F0）"
        f"小于 R（{moved / f0:.2%} × F0），故 R/M0 = {moved / m0:.2%} 不能读成「可搬光里搬走的比例」。",
        fontsize=8.0,
        color=GRAY,
        va="top",
    )


def render_annotated_figure(
    report: MovableLightReport,
    out_png: Path,
    capture: Capture | None = None,
    report_json_name: str = "movable_light.json",
) -> Path:
    """渲染图 3 并写出 PNG，返回实际写出的路径。

    ``capture`` 为 ``None`` 时按 ``report.capture_dir`` 自行读取；``report_json_name``
    只用于底部图注里「窗口交叠量化写入同目录 …」的文件名。
    """
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    if capture is None:
        capture = read_capture(report.capture_dir)
    if capture.dark is None:
        raise ValueError("缺暗帧：标注图只对同一曝光暗库的正式采集成立")

    pairs = list(zip(_window_frames(capture), report.frames, strict=True))
    images = {id(flux): _frame_image(frame, capture.dark) for frame, flux in pairs}

    flats = [(frame, flux) for frame, flux in pairs if frame.role.startswith("flat")]
    shapes = [(frame, flux) for frame, flux in pairs if frame.role == "shaping"]
    blazes = [(frame, flux) for frame, flux in pairs if frame.role == "blaze"]
    if not flats or not shapes or not blazes:
        raise ValueError("报告缺少 flat / shaping / blaze 帧，无法出图")
    rf_frame, rf = flats[0]
    _rs_frame, rs = shapes[0]
    _rb_frame, rb = blazes[0]
    if rb.plus1_rc is None:
        raise ValueError("闪耀帧没有 +1 级峰位置，无法出图")

    r0_px = report.r0_px
    r1_px = report.r1_px
    side_px = report.side_px
    f0 = report.f0
    g0 = report.g0
    s0 = report.s0
    s_value = report.s
    moved = report.moved
    delta_s = report.delta_s
    m0 = report.m0
    overlap = report.overlap
    sep_min = overlap.sep_px_min
    sep_max = overlap.sep_px_max
    g1_in_mean = overlap.g1_inside_zero_disk_mean
    g1_in_frac_mean = overlap.g1_inside_zero_disk_frac_mean
    m0_clean = overlap.m0_clean_upper_bound
    gz_frac_mean = overlap.blaze_zero_disk_over_f0_mean

    # ---------- 统一裁切窗 ----------
    r0_crop, c0_crop, r1_crop, c1_crop = _crop_bounds(
        flats, shapes, rf, rs, rb, images, r1_px
    )

    panels = [
        images[id(rf)][r0_crop:r1_crop, c0_crop:c1_crop],
        images[id(rs)][r0_crop:r1_crop, c0_crop:c1_crop],
        images[id(rb)][r0_crop:r1_crop, c0_crop:c1_crop],
    ]
    vmax = max(image.max() for image in panels)
    norm = PowerNorm(0.35, vmin=0, vmax=vmax)

    fig = plt.figure(figsize=(9.8, 10.2))
    gs = fig.add_gridspec(2, 2, hspace=0.26, wspace=0.18)
    axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(3)]
    ax_table = fig.add_subplot(gs[1, 1])

    ims = []
    for ax, image in zip(axes, panels, strict=True):
        ims.append(
            ax.imshow(
                image,
                cmap="inferno",
                norm=norm,
                extent=(c0_crop, c1_crop, r1_crop, r0_crop),
                interpolation="nearest",
            )
        )
        ax.set_xlabel("col px", fontsize=8.5)
        ax.set_ylabel("row px", fontsize=8.5)
        ax.tick_params(labelsize=7.5)

    # ---------- (a) 平相位：F0 与 S0 的窗 ----------
    _draw_flat_panel(axes[0], rf, r0_px, side_px, f0, s0)

    # ---------- (b) 整形：同一零级窗给出 G0，R = F0 − G0 ----------
    _draw_shaping_panel(axes[1], rs, r0_px, side_px, f0, g0, s_value, moved, delta_s)

    # ---------- (c) 闪耀：+1 级窗给出 M0 ----------
    _draw_blaze_panel(
        axes[2],
        rb,
        r0_px,
        r1_px,
        side_px,
        f0,
        m0,
        moved,
        sep_min,
        sep_max,
        g1_in_frac_mean,
        m0_clean,
    )

    # ---------- (d) 数量汇总表 ----------
    _draw_quantity_table(
        ax_table,
        r0_px,
        r1_px,
        side_px,
        f0,
        g0,
        s0,
        s_value,
        moved,
        delta_s,
        m0,
    )

    # ---------- 全图色标与图注 ----------
    _draw_colorbar(fig, axes, ims)
    _draw_captions(
        fig,
        report,
        report_json_name,
        rs,
        r0_px,
        r1_px,
        side_px,
        f0,
        moved,
        m0,
        sep_min,
        sep_max,
        g1_in_mean,
        g1_in_frac_mean,
        m0_clean,
        gz_frac_mean,
    )

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    logger.info("写出图 {}", out_png)
    return out_png


__all__ = ["render_annotated_figure"]
