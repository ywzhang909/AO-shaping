"""生成"可搬光落比"图：R / M0 与 ΔS / M0 的实测依据（报告 movable_light_20261128 附图）。

只读：
    data/debug/efficiency_match/offaxis_20261128_capture_P32      （raw 帧 + 同曝光暗库 + journal + config）
    data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json  （登记值，唯一真源）

口径：
    所有积分调用冻结的 v1 光度学实现（scripts/slm/efficiency_match_analyze_20261123.py）：
    零级窗 r0 圆盘、+1 级窗 r1 圆盘、目标方框 side 方框，中心与暗减方式与正式分析完全一致。
    逐帧结果与 analysis_offaxis.json 登记值逐项比对，任一不符即退出码 1（不写图）。

输出：
    figures/fig_movable_light_20261128.png

运行：
    .venv/Scripts/python.exe docs/beam_shaping/energy_utilization_20261126/artifacts/make_movable_light_figure.py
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
from matplotlib.ticker import FuncFormatter

ROOT = pathlib.Path(__file__).resolve().parents[4]
CAP = ROOT / "data/debug/efficiency_match/offaxis_20261128_capture_P32"
ANA = ROOT / "data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json"
OUT = pathlib.Path(__file__).resolve().parents[1] / "figures/fig_movable_light_20261128.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1F3A5F"
TEAL = "#2A9D8F"
TEAL_LIGHT = "#9FD8D0"
ORANGE = "#E76F51"
ORANGE_LIGHT = "#F2B3A3"
GRAY = "#7F8C8D"
GRAY_LIGHT = "#C9CFD2"

G1_SENSITIVITY_RADII = (60, 80, 100)


def load_frozen_analyzer() -> Any:
    """按文件路径加载冻结的 v1 光度学实现（与正式分析同一份代码）。"""
    name = "efficiency_match_analyze_20261123_movable"
    if name not in sys.modules:
        path = ROOT / "scripts/slm/efficiency_match_analyze_20261123.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def dark_subtract(image: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """冻结 v1 口径的暗减：``np.clip(image - dark, 0.0, None)``。"""
    return np.clip(image - dark, 0.0, None)


def close(left: float, right: float, tol: float = 1e-6) -> bool:
    """相对容差比对（登记值是 1e-4 级小数，1e-6 足够严格又不被舍入误伤）。"""
    return abs(left - right) <= tol * max(abs(left), abs(right), 1.0)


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
        int(p["pass"]): (float(p["c_pass"][0]), float(p["c_pass"][1]))
        for p in ana["passes"]
    }

    def target_of(pass_index: int) -> tuple[float, float]:
        cx, cy = c_pass[pass_index]
        return (cx + float(delta[0]), cy + float(delta[1]))

    flats = [f for f in frames if f.role.startswith("flat")]
    shaping = [f for f in frames if f.role == "shaping"]
    blaze = [f for f in frames if f.role == "blaze"]

    # ---------- 逐帧重算 ----------
    rows: list[dict[str, float]] = []
    f0_values: list[float] = []
    for f in flats:
        img = dark_subtract(em.load_image(f), dark)
        center = em.refine_centroid(img, em.global_peak(img))
        f0 = float(em.integrate(img, em.disk_mask(img.shape, center, th.r0)))
        f0_values.append(f0)
        box = em.square_mask(img.shape, target_of(f.pass_index), th.side)
        rows.append(
            {
                "kind": "flat",
                "pass": f.pass_index,
                "f0": f0,
                "s0": float(em.integrate(img, box)),
            }
        )

    g0_values: list[float] = []
    s_values: list[float] = []
    for f in shaping:
        img = dark_subtract(em.load_image(f), dark)
        g0 = float(em.integrate(img, em.disk_mask(img.shape, c_pass[f.pass_index], th.r0)))
        box = em.square_mask(img.shape, target_of(f.pass_index), th.side)
        s_value = float(em.integrate(img, box))
        g0_values.append(g0)
        s_values.append(s_value)
        rows.append({"kind": "shaping", "pass": f.pass_index, "g0": g0, "s": s_value})

    g1_by_radius: dict[int, list[float]] = {r: [] for r in G1_SENSITIVITY_RADII}
    g1_pass: dict[int, list[float]] = {}
    for f in blaze:
        img = dark_subtract(em.load_image(f), dark)
        plus, _minus = em.find_order_peaks(img, c_pass[f.pass_index], th)
        plus1 = (float(plus[1]), float(plus[2]))
        for radius in G1_SENSITIVITY_RADII:
            disk = em.disk_mask(img.shape, plus1, radius)
            g1_by_radius[radius].append(float(em.integrate(img, disk)))
        g1_primary = g1_by_radius[G1_SENSITIVITY_RADII[0]][-1]
        g1_pass.setdefault(f.pass_index, []).append(g1_primary)
        rows.append({"kind": "blaze", "pass": f.pass_index, "g1": g1_primary})

    # ---------- 与登记值逐项比对 ----------
    f0_pass = {int(k): float(v) for k, v in ana["photometry"]["f0_pass"].items()}
    rec_shaping = [r for r in ana["frames"] if r["role"] == "shaping"]
    checks: list[tuple[str, float, float]] = [
        ("F0 均值", statistics.fmean(f0_values), float(ana["photometry"]["f0_mean"])),
        ("G0 均值", statistics.fmean(g0_values), statistics.fmean([r["b_zero"] for r in rec_shaping])),
        (
            "S0 均值",
            statistics.fmean([r["s0"] for r in rows if r["kind"] == "flat"]),
            float(ana["photometry"]["s0_offaxis_mean"]),
        ),
        ("S 均值", statistics.fmean(s_values), statistics.fmean([r["s"] for r in rec_shaping])),
    ]
    for pass_index, value in sorted(f0_pass.items()):
        per_pass = [r["f0"] for r in rows if r["kind"] == "flat" and r["pass"] == pass_index]
        checks.append((f"F0 轮{pass_index} 均值", statistics.fmean(per_pass), value))
    for pass_index, values in sorted(g1_pass.items()):
        # 登记口径：eta_d = G1 / F0，分母是 6 帧 f0_mean（不是同轮 f0_pass）
        registered = [
            e * float(ana["photometry"]["f0_mean"])
            for e in next(p["eta_d"] for p in ana["passes"] if int(p["pass"]) == pass_index)
        ]
        checks.append((f"G1 轮{pass_index} 均值", statistics.fmean(values), statistics.fmean(registered)))

    print("逐项复核（与 analysis_offaxis.json 登记值比对，相对容差 1e-6）")
    failures = 0
    for name, got, registered in checks:
        ok = close(got, registered)
        failures += 0 if ok else 1
        print(f"  {'ok  ' if ok else 'FAIL'} {name:<14} 重算={got:>14.4f} 登记={registered:>14.4f}")
    if failures:
        print(f"\n{failures} 项不符：不出图，退出码 1")
        return 1
    print(f"  {len(checks)} 项全部 ok")

    # ---------- 派生量 ----------
    f0 = statistics.fmean(f0_values)
    g0 = statistics.fmean(g0_values)
    s0 = statistics.fmean([r["s0"] for r in rows if r["kind"] == "flat"])
    s_value = statistics.fmean(s_values)
    g1 = g1_by_radius[G1_SENSITIVITY_RADII[0]]
    m0 = statistics.fmean(g1)

    moved = f0 - g0
    delta_s = s_value - s0

    ratio_moved = moved / m0
    ratio_box = delta_s / m0
    ratio_outside = (moved - delta_s) / m0
    share_box_of_moved = delta_s / moved

    pass_ratios: list[tuple[int, list[float]]] = []
    for pass_index, values in sorted(g1_pass.items()):
        g0_pass = statistics.fmean(
            [r["g0"] for r in rows if r["kind"] == "shaping" and r["pass"] == pass_index]
        )
        moved_pass = f0_pass[pass_index] - g0_pass
        m0_pass = statistics.fmean(values)
        pass_ratios.append((pass_index, [moved_pass / v for v in values]))

    print("\n派生量")
    says: list[tuple[str, float]] = [
        ("F0 平相位零级窗（r=48 盘，6 帧均值）", f0),
        ("G0 整形帧零级窗（同盘，4 帧均值）", g0),
        ("R = F0 − G0 搬出零级量", moved),
        ("M0 可搬光（+1 级 r=60 盘，4 帧均值）", m0),
        ("ΔS = S − S0 目标框增量", delta_s),
        ("R / M0 可搬光里被搬出的比例", ratio_moved),
        ("ΔS / M0 可搬光里落进目标框的比例", ratio_box),
        ("ΔS / R 搬出光里落进目标框的比例", share_box_of_moved),
        ("R / F0 零级被搬走（圆盘口径）", moved / f0),
        ("ΔS / F0 目标框增量（方框口径）", delta_s / f0),
        ("M0 / F0 = eta_d（4 帧均值，与登记一致）", m0 / f0),
    ]
    for name, value in says:
        print(f"  {name:<40} {value:>12,.4f}" if value > 10 else f"  {name:<40} {value:>12.4f}")
    print("\n逐轮 R / M0")
    for pass_index, per_frame in pass_ratios:
        print(
            f"  轮{pass_index}: 逐帧 {' / '.join(f'{v:.4f}' for v in per_frame)}"
            f"  轮均值 {statistics.fmean(per_frame):.4f}"
        )
    print("\nG1 窗口半径敏感性（R / M0 的分母随窗放大）")
    sens_ratios: list[float] = []
    for radius in G1_SENSITIVITY_RADII:
        m0_r = statistics.fmean(g1_by_radius[radius])
        sens_ratios.append(moved / m0_r)
        print(f"  r={radius:>3} px  M0={m0_r:>12,.2f}  M0/F0={m0_r / f0:.4f}  R/M0={moved / m0_r:.4f}")

    # ---------- 出图 ----------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.2, 7.6),
        gridspec_kw={"width_ratios": [1.28, 1.0], "height_ratios": [1.0, 0.92]},
    )
    fig.subplots_adjust(left=0.105, right=0.975, top=0.86, bottom=0.115, wspace=0.30, hspace=0.42)

    # (a) F0 的去向
    ax = axes[0][0]
    ax.barh([1], [g0], color=GRAY_LIGHT, edgecolor=GRAY, height=0.46)
    ax.barh([1], [moved], left=[g0], color=TEAL, edgecolor=NAVY, height=0.46)
    ax.barh([0], [delta_s], left=[g0], color=ORANGE, edgecolor=NAVY, height=0.46)
    ax.barh([0], [moved - delta_s], left=[g0 + delta_s], color=TEAL_LIGHT, edgecolor=NAVY, height=0.46)
    ax.annotate(
        f"G0 留在零级\n{g0:,.0f}\n({g0 / f0:.1%} F0)",
        xy=(g0 / 2, 1),
        ha="center",
        va="center",
        fontsize=10,
        color=NAVY,
    )
    ax.annotate(
        f"R 搬出零级 {moved:,.0f}（{moved / f0:.1%} F0）",
        xy=(g0 + moved / 2, 1.32),
        ha="center",
        va="bottom",
        fontsize=10.5,
        color=NAVY,
        fontweight="bold",
    )
    ax.annotate(
        f"ΔS 进目标框\n{delta_s:,.0f}\n({delta_s / f0:.1%} F0)",
        xy=(g0 + delta_s / 2, 0),
        ha="center",
        va="center",
        fontsize=9.5,
        color="white",
        fontweight="bold",
    )
    ax.annotate(
        f"框外 {moved - delta_s:,.0f}\n({(moved - delta_s) / f0:.1%} F0)",
        xy=(g0 + delta_s + (moved - delta_s) / 2, 0.32),
        ha="center",
        va="bottom",
        fontsize=9.5,
        color=NAVY,
    )
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["F0 = G0 + R", "R = ΔS + 框外"], fontsize=10.5)
    ax.set_ylim(-0.55, 1.75)
    ax.set_xlim(0, f0 * 1.06)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}k"))
    ax.set_xlabel("暗减积分 counts（同一暗帧、同曝光）", fontsize=10)
    ax.set_title("(a) 平相位零级窗 F0 的去向", fontsize=11.5, color=NAVY, pad=8)
    ax.grid(axis="x", ls=":", alpha=0.35)
    ax.set_axisbelow(True)

    # (b) 可搬光口径
    ax = axes[0][1]
    labels = ["已搬出零级\nR / M0", "落进目标框\nΔS / M0", "落在框外\n(R−ΔS) / M0"]
    values = [ratio_moved, ratio_box, ratio_outside]
    colors = [TEAL, ORANGE, TEAL_LIGHT]
    positions = [2, 1, 0]
    bars = ax.barh(positions, values, color=colors, edgecolor=NAVY, height=0.5)
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            value + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}",
            va="center",
            fontsize=11,
            color=NAVY,
            fontweight="bold",
        )
    ax.axvline(1.0, color=GRAY, lw=0.8, ls="--")
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(0, 1.15)
    ax.set_ylim(-0.55, 2.80)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("占可搬光 M0", fontsize=10)
    ax.set_title("(b) 可搬光口径下的落比", fontsize=11.5, color=NAVY, pad=8)
    ax.text(
        0.02,
        2.76,
        f"M0 = {m0:,.0f} counts（F0 × {m0 / f0:.2%}）\n零级窗残留 G0/F0 = {g0 / f0:.2%}",
        fontsize=8.8,
        color=GRAY,
        va="top",
        linespacing=1.35,
    )
    ax.grid(axis="x", ls=":", alpha=0.35)
    ax.set_axisbelow(True)

    # (c) 逐轮稳定性
    ax = axes[1][0]
    xs: list[float] = []
    ys: list[float] = []
    for offset, (_pass_index, per_frame) in enumerate(pass_ratios):
        for k, value in enumerate(per_frame):
            xs.append(offset + (k - 0.5) * 0.20)
            ys.append(value)
        mean_ratio = statistics.fmean(per_frame)
        ax.plot(
            [offset - 0.38, offset + 0.38],
            [mean_ratio, mean_ratio],
            color=NAVY,
            lw=2.0,
            solid_capstyle="butt",
        )
        ax.text(offset + 0.41, mean_ratio, f"{mean_ratio:.1%}", va="center", fontsize=10, color=NAVY)
    ax.scatter(xs, ys, s=65, color=ORANGE, edgecolor=NAVY, zorder=3, label="单帧 R / M0")
    ax.axhline(ratio_moved, color=TEAL, lw=1.5, ls="--")
    ax.text(-0.55, ratio_moved + 0.010, f"四帧整体 {ratio_moved:.1%}", fontsize=9.5, color=TEAL)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["轮 1（2 帧）", "轮 2（2 帧）"], fontsize=10.5)
    ax.set_xlim(-0.62, 1.62)
    ax.set_ylim(0.68, 0.90)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("R / M0", fontsize=10)
    ax.set_title("(c) 逐轮稳定性（同轮 F0 与 G1 配对，未混批）", fontsize=11.5, color=NAVY, pad=8)
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=9, frameon=False)

    # (d) 半径敏感性
    ax = axes[1][1]
    xs_r = list(range(len(G1_SENSITIVITY_RADII)))
    bars = ax.bar(
        xs_r,
        sens_ratios,
        color=[TEAL, TEAL_LIGHT, GRAY_LIGHT],
        edgecolor=NAVY,
        width=0.55,
    )
    for bar, ratio, radius in zip(bars, sens_ratios, G1_SENSITIVITY_RADII, strict=True):
        m0_r = statistics.fmean(g1_by_radius[radius])
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            ratio + 0.012,
            f"{ratio:.1%}",
            ha="center",
            fontsize=10.5,
            color=NAVY,
            fontweight="bold",
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            0.025,
            f"M0={m0_r / 1e3:,.0f}k",
            ha="center",
            fontsize=9,
            color=NAVY if radius == G1_SENSITIVITY_RADII[0] else GRAY,
        )
    ax.set_xticks(xs_r)
    ax.set_xticklabels([f"r1={r} px" for r in G1_SENSITIVITY_RADII], fontsize=10.5)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("R / M0", fontsize=10)
    ax.set_title("(d) 分母窗半径敏感性（主口径 r1=60 px）", fontsize=11.5, color=NAVY, pad=8)
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.set_axisbelow(True)

    fig.suptitle(
        "整形把可搬光的多少搬出零级：同批同曝光实测（离轴 P=32，0.04 ms，14 帧 + 暗库，2026-11-28 06:59–07:00 UTC）",
        fontsize=12.5,
        color=NAVY,
        y=0.945,
    )
    fig.text(
        0.018,
        0.075,
        "窗与圆心取自采集前冻结阈值：r0=48 px 圆盘、r1=60 px 圆盘、side=61.2 px 方框、Δrc 预注册；"
        "暗减 np.clip(image−dark, 0, None)。\n"
        "图内 8 项与 analysis_offaxis.json 逐项相等（相对容差 1e-6），任一不符即退出码 1 且不出图。",
        fontsize=8.6,
        color=GRAY,
        va="top",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"\n写出 {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
