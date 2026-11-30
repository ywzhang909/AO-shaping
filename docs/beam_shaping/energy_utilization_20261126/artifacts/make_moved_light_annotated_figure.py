"""生成实拍帧上的「搬出光计算位置与数量」标注图（报告 movable_light_20261128 的图 3）。

只读：
    data/debug/efficiency_match/offaxis_20261128_capture_P32
        raw 帧（flat / shaping / blaze）、同曝光暗库、journal.jsonl、config.json
    data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json
        （登记值，唯一真源）

口径：
    三块窗（零级 r0 圆盘、目标 side 方框、+1 级 r1 圆盘）全部由冻结 v1 光度学实现
    （disk_mask / square_mask / integrate / refine_centroid / global_peak /
    find_order_peaks）在三张实拍帧上现算；图上标签写的是 6 帧（平相位）/
    4 帧（整形、闪耀）均值，与报告正文同一口径，不写单帧值以免混淆。
    聚合重算与登记值逐项比对，任一不符即退出码 1（不写图）。

输出：
    figures/fig_moved_light_annotated_20261128.png

运行：
    .venv/Scripts/python.exe docs/beam_shaping/energy_utilization_20261126/artifacts/make_moved_light_annotated_figure.py
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import statistics
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[4]
CAP = ROOT / "data/debug/efficiency_match/offaxis_20261128_capture_P32"
ANA = ROOT / "data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json"
OUT = (
    pathlib.Path(__file__).resolve().parents[1] / "figures/fig_moved_light_annotated_20261128.png"
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1F3A5F"
CYAN = "#00C2D1"
LIME = "#8CE000"
ORANGE = "#E8A33D"
GRAY = "#6E7B80"
CROP_SIDE = 460.0


def load_frozen_analyzer() -> Any:
    """按文件路径加载冻结的 v1 光度学实现（与正式分析同一份代码）。"""
    name = "efficiency_match_analyze_20261123_annotated_fig"
    if name not in sys.modules:
        path = ROOT / "scripts/slm/efficiency_match_analyze_20261123.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def close(left: float, right: float, tol: float = 1e-6) -> bool:
    """相对容差比对。"""
    return abs(left - right) <= tol * max(abs(left), abs(right), 1.0)


def tag(ax: Any, text: str, xy_frac: tuple[float, float], color: str, **kw: Any) -> None:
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


def arrow_to(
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
        zorder=9,
    )


def main() -> int:
    em = load_frozen_analyzer()
    ana = json.loads(ANA.read_text(encoding="utf-8"))
    config = em.read_json(CAP / "config.json")
    journal = em.read_journal(CAP / "journal.jsonl")
    frames = em.build_frames(CAP, journal, config)
    dark, _dark_info = em.resolve_dark(CAP, frames, config)
    if dark is None:
        raise SystemExit("缺暗帧：本图只对同一曝光暗库的正式采集成立")
    th = em.thresholds_from_config(config)

    delta = np.array(ana["delta_rc"], dtype=float)
    c_pass = {
        int(p["pass"]): (float(p["c_pass"][0]), float(p["c_pass"][1])) for p in ana["passes"]
    }

    def target_of(pass_index: int) -> tuple[float, float]:
        cx, cy = c_pass[pass_index]
        return (cx + float(delta[0]), cy + float(delta[1]))

    flats = [f for f in frames if f.role.startswith("flat")]
    shaping = [f for f in frames if f.role == "shaping"]
    blazes = [f for f in frames if f.role == "blaze"]

    flat_recs: list[dict[str, Any]] = []
    for f in flats:
        img = np.clip(em.load_image(f) - dark, 0.0, None)
        center = em.refine_centroid(img, em.global_peak(img))
        flat_recs.append(
            {
                "pass": int(f.pass_index),
                "f0": float(em.integrate(img, em.disk_mask(img.shape, center, th.r0))),
                "s0": float(
                    em.integrate(img, em.square_mask(img.shape, target_of(f.pass_index), th.side))
                ),
                "center": center,
                "image": img,
                "target": target_of(f.pass_index),
            }
        )

    shape_recs: list[dict[str, Any]] = []
    for f in shaping:
        img = np.clip(em.load_image(f) - dark, 0.0, None)
        c0 = c_pass[int(f.pass_index)]
        shape_recs.append(
            {
                "pass": int(f.pass_index),
                "g0": float(em.integrate(img, em.disk_mask(img.shape, c0, th.r0))),
                "s": float(
                    em.integrate(img, em.square_mask(img.shape, target_of(f.pass_index), th.side))
                ),
                "image": img,
                "target": target_of(f.pass_index),
                "center": c0,
            }
        )

    blaze_recs: list[dict[str, Any]] = []
    g1_pass: dict[int, list[float]] = {}
    for f in blazes:
        img = np.clip(em.load_image(f) - dark, 0.0, None)
        pass_index = int(f.pass_index)
        plus, _minus = em.find_order_peaks(img, c_pass[pass_index], th)
        if plus is None:
            raise SystemExit(f"轮 {pass_index} 未找到 +1 级峰：窗与阈值可能不符，不出图")
        plus1 = (float(plus[1]), float(plus[2]))
        g1 = float(em.integrate(img, em.disk_mask(img.shape, plus1, th.r1)))
        blaze_recs.append(
            {
                "pass": pass_index,
                "g1": g1,
                "plus1": plus1,
                "image": img,
                "target": target_of(pass_index),
                "center": c_pass[pass_index],
            }
        )
        g1_pass.setdefault(pass_index, []).append(g1)

    # ---------- 聚合重算并与登记值逐项比对 ----------
    f0 = statistics.fmean(r["f0"] for r in flat_recs)
    g0 = statistics.fmean(r["g0"] for r in shape_recs)
    s0 = statistics.fmean(r["s0"] for r in flat_recs)
    s_value = statistics.fmean(r["s"] for r in shape_recs)
    m0 = statistics.fmean(g1_pass[1] + g1_pass[2])

    reg_shape = [r for r in ana["frames"] if str(r["role"]) == "shaping"]
    checks: list[tuple[str, float, float]] = [
        ("F0 均值", f0, float(ana["photometry"]["f0_mean"])),
        ("G0 均值", g0, statistics.fmean(float(r["b_zero"]) for r in reg_shape)),
        ("S0 均值", s0, float(ana["photometry"]["s0_offaxis_mean"])),
        ("S 均值", s_value, statistics.fmean(float(r["s"]) for r in reg_shape)),
    ]
    for pass_index, registered_f0 in sorted(
        (int(k), float(v)) for k, v in ana["photometry"]["f0_pass"].items()
    ):
        checks.append(
            (
                f"F0 轮{pass_index} 均值",
                statistics.fmean(r["f0"] for r in flat_recs if r["pass"] == pass_index),
                registered_f0,
            )
        )
    for pass_index, values in sorted(g1_pass.items()):
        registered_eta = next(p["eta_d"] for p in ana["passes"] if int(p["pass"]) == pass_index)
        checks.append(
            (
                f"G1 轮{pass_index} 均值",
                statistics.fmean(values),
                statistics.fmean(e * f0 for e in registered_eta),
            )
        )

    print("逐项复核（与 analysis_offaxis.json 登记值比对，相对容差 1e-6）")
    failures = 0
    for name, got, registered_value in checks:
        ok = close(got, registered_value)
        failures += 0 if ok else 1
        print(
            f"  {'ok  ' if ok else 'FAIL'} {name:<14} "
            f"重算={got:>14.4f} 登记={registered_value:>14.4f}"
        )
    if failures:
        print(f"\n{failures} 项不符：不出图，退出码 1")
        return 1
    print(f"  {len(checks)} 项全部 ok\n")

    moved = f0 - g0
    delta_s = s_value - s0
    print("聚合量（图上标签写的就是这些）")
    print(f"  F0={f0:,.2f}  G0={g0:,.2f}  R={moved:,.2f}  R/F0={moved / f0:.4f}")
    print(f"  S0={s0:,.2f}  S={s_value:,.2f}  dS={delta_s:,.2f}  dS/F0={delta_s / f0:.4f}")
    print(f"  M0={m0:,.2f}  M0/F0={m0 / f0:.4f}  R/M0={moved / m0:.4f}  dS/M0={delta_s / m0:.4f}")

    # ---------- 窗口交叠诊断：+1 级窗与零级窗的几何关系与通量归属 ----------
    height, width = flat_recs[0]["image"].shape
    rows_g, cols_g = np.ogrid[:height, :width]
    diag_frames: list[dict[str, Any]] = []
    for rb_rec in blaze_recs:
        image = rb_rec["image"]
        zero_c = rb_rec["center"]
        plus_c = rb_rec["plus1"]
        d_zero = np.hypot(rows_g - zero_c[0], cols_g - zero_c[1])
        d_plus = np.hypot(rows_g - plus_c[0], cols_g - plus_c[1])
        w1 = d_plus <= th.r1
        g1 = float(image[w1].sum())
        g1_in = float(image[w1 & (d_zero <= th.r0)].sum())
        gz = float(image[d_zero <= th.r0].sum())
        diag_frames.append(
            {
                "pass": rb_rec["pass"],
                "plus1_rc": [plus_c[0], plus_c[1]],
                "zero_center_rc": [zero_c[0], zero_c[1]],
                "sep_px": float(np.hypot(plus_c[0] - zero_c[0], plus_c[1] - zero_c[1])),
                "g1": g1,
                "g1_inside_zero_disk": g1_in,
                "g1_inside_zero_disk_frac": g1_in / g1,
                "g1_outside_zero_disk": g1 - g1_in,
                "blaze_zero_disk_flux": gz,
                "blaze_zero_disk_over_f0": gz / f0,
            }
        )
    g1_in_mean = statistics.fmean(d["g1_inside_zero_disk"] for d in diag_frames)
    g1_in_frac_mean = statistics.fmean(d["g1_inside_zero_disk_frac"] for d in diag_frames)
    m0_clean = statistics.fmean(d["g1_outside_zero_disk"] for d in diag_frames)
    gz_frac_mean = statistics.fmean(d["blaze_zero_disk_over_f0"] for d in diag_frames)
    sep_min = min(d["sep_px"] for d in diag_frames)
    sep_max = max(d["sep_px"] for d in diag_frames)
    print("窗口交叠诊断（+1 级窗 r1=60 px vs 零级窗 r0=48 px）")
    print(f"  圆心距 {sep_min:.2f}–{sep_max:.2f} px（< r0+r1={th.r0 + th.r1:.0f} px，两窗相交）")
    print(f"  +1 窗内通量落在零级盘内：均值 {g1_in_mean:,.2f} counts（{g1_in_frac_mean:.2%}）")
    print(f"  闪耀帧零级窗残余：均值 {gz_frac_mean:.2%} × F0")
    print(f"  去交叠后的干净 +1 级窗：{m0_clean:,.2f} = {m0_clean / f0:.2%} × F0")
    print(f"  R / 干净 +1 窗 = {moved / m0_clean:.2%}（>100% ⇒ 该闪耀不是可搬光上界）")
    diagnostics = {
        "source": "make_moved_light_annotated_figure.py（只读 raw 帧 + analysis_offaxis.json）",
        "windows": {"r0_px": th.r0, "r1_px": th.r1, "side_px": th.side},
        "f0_mean": f0,
        "m0_window": m0,
        "m0_window_over_f0": m0 / f0,
        "window_overlap": {
            "sep_px_min": sep_min,
            "sep_px_max": sep_max,
            "r0_plus_r1_px": th.r0 + th.r1,
            "g1_inside_zero_disk_mean": g1_in_mean,
            "g1_inside_zero_disk_frac_mean": g1_in_frac_mean,
            "blaze_zero_disk_over_f0_mean": gz_frac_mean,
            "m0_clean_upper_bound": m0_clean,
            "m0_clean_over_f0": m0_clean / f0,
            "r_over_m0_clean": moved / m0_clean,
            "note": "圆心距 < r0+r1，两窗相交；交叠区通量按帧逐项列出，"
            "m0_clean_upper_bound 是把整个交叠区都归给零级残余的最保守干净 +1 级窗读数",
        },
        "frames": diag_frames,
    }
    DIAG = OUT.with_suffix(".diagnostics.json")
    DIAG.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"写出 {DIAG.relative_to(ROOT)}\n")


    # ---------- 取三张实拍帧与统一裁切窗 ----------
    rf, rs, rb = flat_recs[0], shape_recs[0], blaze_recs[0]
    anchors = [
        rf["center"],
        rf["target"],
        rs["target"],
        rb["plus1"],
        rb["center"],
        *(r["center"] for r in flat_recs),
        *(r["target"] for r in shape_recs),
    ]
    rows = [p[0] for p in anchors]
    cols = [p[1] for p in anchors]
    side = max(CROP_SIDE, max(rows) - min(rows) + 2 * (th.r1 + 60), max(cols) - min(cols) + 2 * (th.r1 + 60))
    cr = (min(rows) + max(rows)) / 2
    cc = (min(cols) + max(cols)) / 2
    height, width = rf["image"].shape
    r0_px = int(max(0, min(height - side, cr - side / 2)))
    c0_px = int(max(0, min(width - side, cc - side / 2)))
    r1_px, c1_px = r0_px + int(side), c0_px + int(side)
    print(f"裁切窗 rows {r0_px}..{r1_px}  cols {c0_px}..{c1_px}（{int(side)}×{int(side)} px）")

    def frac(row: float, col: float) -> tuple[float, float]:
        return ((col - c0_px) / side, (r1_px - row) / side)

    images = [
        rf["image"][r0_px:r1_px, c0_px:c1_px],
        rs["image"][r0_px:r1_px, c0_px:c1_px],
        rb["image"][r0_px:r1_px, c0_px:c1_px],
    ]
    vmax = max(image.max() for image in images)
    norm = matplotlib.colors.PowerNorm(0.35, vmin=0, vmax=vmax)

    fig = plt.figure(figsize=(9.8, 10.2))
    gs = fig.add_gridspec(2, 2, hspace=0.26, wspace=0.18)
    axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(3)]
    ax_table = fig.add_subplot(gs[1, 1])

    ims = []
    for ax, image in zip(axes, images, strict=True):
        ims.append(
            ax.imshow(
                image,
                cmap="inferno",
                norm=norm,
                extent=(c0_px, c1_px, r1_px, r0_px),
                interpolation="nearest",
            )
        )
        ax.set_xlabel("col px", fontsize=8.5)
        ax.set_ylabel("row px", fontsize=8.5)
        ax.tick_params(labelsize=7.5)

    def draw_zero(ax: Any, center: tuple[float, float], **kw: Any) -> None:
        ax.add_patch(
            Circle(
                (center[1], center[0]),
                th.r0,
                fill=False,
                ec=CYAN,
                lw=1.6,
                ls="--",
                zorder=6,
                **kw,
            )
        )

    def draw_target(ax: Any, target: tuple[float, float]) -> None:
        ax.add_patch(
            Rectangle(
                (target[1] - th.side / 2, target[0] - th.side / 2),
                th.side,
                th.side,
                fill=False,
                ec=LIME,
                lw=1.6,
                zorder=6,
            )
        )

    # ---------- (a) 平相位：F0 与 S0 的窗 ----------
    ax = axes[0]
    ax.set_title("(a) 平相位实拍帧：零级窗给出 F0", fontsize=10.5, color=NAVY, pad=6)
    draw_zero(ax, rf["center"])
    draw_target(ax, rf["target"])
    tag(ax, f"零级窗 r0={th.r0:.0f} px\nF0 = {f0:,.2f}", (0.02, 0.98), CYAN)
    tag(ax, f"目标框 side={th.side:.1f} px\nS0 = {s0:,.2f}", (0.02, 0.34), LIME)
    arrow_to(ax, (rf["center"][0] - th.r0 + 4, rf["center"][1]), (0.28, 0.90), CYAN)
    arrow_to(ax, rf["target"], (0.30, 0.30), LIME)

    # ---------- (b) 整形：同一零级窗给出 G0，R = F0 − G0 ----------
    ax = axes[1]
    ax.set_title("(b) 整形实拍帧（P=32）：搬出量 R = F0 − G0", fontsize=10.5, color=NAVY, pad=6)
    draw_zero(ax, rs["center"])
    draw_target(ax, rs["target"])
    tag(ax, f"同一零级窗 r0={th.r0:.0f} px\nG0 = {g0:,.2f}", (0.02, 0.98), CYAN)
    tag(ax, f"R 搬出零级 = {moved:,.2f}\n= {moved / f0:.2%} × F0", (0.02, 0.34), ORANGE)
    tag(
        ax,
        f"目标框内 S = {s_value:,.2f}\nΔS = S − S0 = {delta_s:,.2f}\n= {delta_s / f0:.2%} × F0",
        (0.52, 0.98),
        LIME,
        ha="left",
    )
    arrow_to(ax, (rs["center"][0] - th.r0 + 4, rs["center"][1]), (0.26, 0.90), CYAN)
    arrow_to(ax, rs["target"], (0.30, 0.30), LIME)

    # ---------- (c) 闪耀：+1 级窗给出 M0 ----------
    ax = axes[2]
    ax.set_title("(c) 闪耀光栅实拍帧：+1 级窗给出可搬光 M0", fontsize=10.5, color=NAVY, pad=6)
    draw_zero(ax, rb["center"])
    draw_target(ax, rb["target"])
    ax.add_patch(
        Circle((rb["plus1"][1], rb["plus1"][0]), th.r1, fill=False, ec=ORANGE, lw=1.8, zorder=7)
    )
    tag(
        ax,
        f"+1 级窗 r1={th.r1:.0f} px\nM0 = G1 四帧均值\n= {m0:,.2f}\n= {m0 / f0:.2%} × F0",
        (0.02, 0.98),
        ORANGE,
    )
    tag(
        ax,
        f"R / M0 = {moved / f0:.2%} / {m0 / f0:.2%}\n= {moved / m0:.2%}",
        (0.02, 0.34),
        NAVY,
    )
    tag(
        ax,
        f"注意：橙圆与零级窗相交（圆心距 {sep_min:.0f}–{sep_max:.0f} px < {th.r0 + th.r1:.0f} px）\n"
        f"+1 窗内 {g1_in_frac_mean:.2%} 通量落在零级盘内\n"
        f"干净 +1 窗上限 {m0_clean:,.0f}（{m0_clean / f0:.2%} × F0）",
        (0.42, 0.30),
        "#B33B2E",
        fontsize=7.6,
    )
    arrow_to(ax, (rb["plus1"][0] - th.r1 + 4, rb["plus1"][1]), (0.34, 0.60), ORANGE)

    # ---------- (d) 数量汇总表 ----------
    ax_table.axis("off")
    ax_table.set_title("(d) 六块窗的数量（6 帧平相位 / 4 帧整形、闪耀 均值）", fontsize=10.5, color=NAVY, pad=6)
    rows_table = [
        ["零级窗 r0=48", "F0（平相位）", f"{f0:,.2f}", "100.00%"],
        ["零级窗 r0=48", "G0（整形）", f"{g0:,.2f}", f"{g0 / f0:.2%}"],
        ["R = F0 − G0", "搬出零级量", f"{moved:,.2f}", f"{moved / f0:.2%}"],
        ["目标框 61.2", "S0（平相位）", f"{s0:,.2f}", f"{s0 / f0:.2%}"],
        ["目标框 61.2", "S（整形）", f"{s_value:,.2f}", f"{s_value / f0:.2%}"],
        ["ΔS = S − S0", "落进目标框", f"{delta_s:,.2f}", f"{delta_s / f0:.2%}"],
        ["+1 级窗 r1=60", "M0（闪耀）", f"{m0:,.2f}", f"{m0 / f0:.2%}"],
        ["R / M0", "可搬光里被搬出", f"{moved / m0:.2%}", f"{delta_s / m0:.2%}（ΔS/M0）"],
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

    # ---------- 全图色标与图注 ----------
    cax = axes[2].inset_axes([0.34, 0.035, 0.42, 0.030])
    cbar = fig.colorbar(ims[2], cax=cax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=6.5, pad=1.5)
    cbar.outline.set_linewidth(0.6)
    cax.set_title("counts（三张同标度，γ=0.35）", fontsize=6.6, color=GRAY, pad=2)

    fig.suptitle(
        "图 3  实拍帧上的搬出光计算位置与数量（离轴 P=32，0.04 ms，2026-11-28 06:59–07:00 UTC）",
        fontsize=12,
        color=NAVY,
        y=0.977,
    )
    fig.text(
        0.012,
        0.052,
        f"三块窗均由采集前冻结阈值给出：r0={th.r0:.0f} px 圆盘（cyan 虚线，圆心为该帧细化质心或该轮 c_pass）、"
        f"目标框 side={th.side:.1f} px（lime，中心 = c_pass + Δrc，Δrc=[{delta[0]:.7f}, {delta[1]:.0f}]）、"
        f"+1 级窗 r1={th.r1:.0f} px（橙实线，圆心 = find_order_peaks 的 +1 级峰）。",
        fontsize=8.0,
        color=GRAY,
        va="top",
    )
    fig.text(
        0.012,
        0.028,
        f"{len(checks)} 项聚合重算与 analysis_offaxis.json 逐项相等（相对容差 1e-6），任一不符即退出码 1 且不出图；"
        "暗减 np.clip(image − dark, 0, None)；"
        f"窗口交叠量化写入同目录 {OUT.with_suffix('.diagnostics.json').name}。",
        fontsize=8.0,
        color=GRAY,
        va="top",
    )
    fig.text(
        0.012,
        0.010,
        f"读图注意：(c) 中橙圆与零级窗圆心距仅 {sep_min:.1f}–{sep_max:.1f} px（< r0+r1 = {th.r0 + th.r1:.0f} px），两窗相交；"
        f"+1 窗内 {g1_in_frac_mean:.2%} 的通量（均值 {g1_in_mean:,.0f} counts）落在零级盘内，"
        f"闪耀帧零级窗本身仍有 {gz_frac_mean:.2%} × F0。去掉交叠后的干净 +1 窗上限 {m0_clean:,.2f}（{m0_clean / f0:.2%} × F0）"
        f"小于 R（{moved / f0:.2%} × F0），故 R/M0 = {moved / m0:.2%} 不能读成「可搬光里搬走的比例」。",
        fontsize=8.0,
        color=GRAY,
        va="top",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"写出 {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
