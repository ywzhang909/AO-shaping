"""生成符号定义图：F0 / G0 / S0 / S 的窗口位置与取值（PPT 定义页、报告附图）。

只读：``data/debug/efficiency_match/offaxis_20261128_capture_P32``（raw + 暗库 + journal + config）
与 ``data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json``。

口径：所有积分都调用冻结的 v1 光度学实现（``scripts/slm/efficiency_match_analyze_20261123.py``），
窗形与半径、方框边长、暗减方式与正式分析完全一致；逐帧结果与 ``analysis_offaxis.json``
的登记值逐项比对，任一不符即退出码 1（脚本不写图）。

输出：``figures/fig_symbols_20261128_windows.png``
运行：``.venv/Scripts/python.exe docs/beam_shaping/energy_utilization_20261126/artifacts/make_symbol_windows_figure.py``
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[4]
CAP = ROOT / "data/debug/efficiency_match/offaxis_20261128_capture_P32"
ANA = (
    ROOT
    / "data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json"
)
OUT = pathlib.Path(__file__).resolve().parents[1] / "figures/fig_symbols_20261128_windows.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1F3A5F"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
GRAY = "#7F8C8D"

# 显示裁剪窗（覆盖目标窗、零级窗与 +1 级窗；只影响显示，不改积分口径）
ROWS0, ROWS1 = 800, 1180
COLS0, COLS1 = 1120, 1350
GAP = 8


def load_frozen_analyzer() -> Any:
    """按文件路径加载冻结的 v1 光度学实现（与正式分析同一份代码）。"""
    name = "efficiency_match_analyze_20261123_symbols"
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
    shapings = [f for f in frames if f.role == "shaping"]
    blazes = [f for f in frames if f.role == "blaze"]
    rec_flat = [r for r in ana["frames"] if r["role"].startswith("flat")]
    rec_shape = [r for r in ana["frames"] if r["role"] == "shaping"]
    rec_blaze = [r for r in ana["frames"] if r["role"] == "blaze"]
    assert (len(flats), len(shapings), len(blazes)) == (
        len(rec_flat),
        len(rec_shape),
        len(rec_blaze),
    ), "帧数与 analysis_offaxis.json 不一致"

    # ---- 平相位帧：F0（半径 48 圆盘，圆心＝该帧细化质心）与 S0（61.2 方框，圆心＝c_pass+delta_rc）
    f0_values: list[float] = []
    s0_values: list[float] = []
    checks: list[tuple[str, float, float]] = []
    for frame, rec in zip(flats, rec_flat, strict=True):
        corrected = dark_subtract(em.load_image(frame), dark)
        center = em.refine_centroid(corrected, em.global_peak(corrected))
        f0 = em.integrate(corrected, em.disk_mask(corrected.shape, center, th.r0))
        s0 = em.integrate(
            corrected, em.square_mask(corrected.shape, target_of(int(rec["pass"])), th.side)
        )
        f0_values.append(f0)
        s0_values.append(s0)
        checks.append((f"{rec['id']} F0", f0, float(rec["f0"])))
        checks.append((f"{rec['id']} S0", s0, float(rec["s0_offaxis"])))

    # ---- 整形帧：S（同一离轴方框）与 G0（半径 48 圆盘，圆心＝c_pass）
    s_values: list[float] = []
    g0_values: list[float] = []
    for frame, rec in zip(shapings, rec_shape, strict=True):
        corrected = dark_subtract(em.load_image(frame), dark)
        pass_index = int(rec["pass"])
        s_val = em.integrate(
            corrected, em.square_mask(corrected.shape, target_of(pass_index), th.side)
        )
        g0 = em.integrate(corrected, em.disk_mask(corrected.shape, c_pass[pass_index], th.r0))
        s_values.append(s_val)
        g0_values.append(g0)
        checks.append((f"{rec['id']}#{rec['pass']} S", s_val, float(rec["s"])))
        checks.append((f"{rec['id']}#{rec['pass']} G0", g0, float(rec["b_zero"])))

    # ---- 倾斜帧：G1（半径 60 圆盘，圆心＝find_order_peaks 找到的 +1 级峰），η_d = G1/F0
    f0_mean = float(ana["photometry"]["f0_mean"])
    eta_d_values: list[float] = []
    g1_values: list[float] = []
    plus_peaks: list[tuple[float, float]] = []
    for frame, rec in zip(blazes, rec_blaze, strict=True):
        corrected = dark_subtract(em.load_image(frame), dark)
        plus, _minus = em.find_order_peaks(corrected, c_pass[int(rec["pass"])], th)
        assert plus is not None, f"倾斜帧 +1 级不可定位: {rec['id']}"
        point = (float(plus[1]), float(plus[2]))
        plus_peaks.append(point)
        g1_values.append(em.integrate(corrected, em.disk_mask(corrected.shape, point, th.r1)))
        eta_d_values.append(g1_values[-1] / f0_mean)
        checks.append((f"{rec['id']}#{rec['pass']} eta_d", eta_d_values[-1], float(rec["eta_d"])))

    failures = [(name, got, want) for name, got, want in checks if not close(got, want)]
    print(f"逐项复核 {len(checks)} 项（与 analysis_offaxis.json 登记值比对）")
    for name, got, want in checks:
        mark = "ok " if close(got, want) else "FAIL"
        print(f"  {mark} {name:32s} 重算={got:14.4f} 登记={want:14.4f}")
    if failures:
        print(f"\n{len(failures)} 项不符，不写图")
        return 1

    f0_mean_calc = float(np.mean(f0_values))
    g0_mean = float(np.mean(g0_values))
    s0_mean = float(np.mean(s0_values))
    s_mean = float(np.mean(s_values))
    eta_d_mean = float(np.mean(eta_d_values))
    assert close(f0_mean_calc, f0_mean)
    assert close(s0_mean, float(ana["photometry"]["s0_offaxis_mean"]))
    zero_drain = (f0_mean - g0_mean) / f0_mean
    print(
        f"\n均值：F0={f0_mean_calc:,.2f} G0={g0_mean:,.2f} S0={s0_mean:,.2f} "
        f"S={s_mean:,.2f} S-S0={s_mean - s0_mean:,.2f} eta_d={eta_d_mean:.4f}"
    )
    print(f"零级被搬走（R0=48 圆盘）= (F0-G0)/F0 = {zero_drain:.4f}")

    # ---------------- 图 ----------------
    strip_w = COLS1 - COLS0
    images = [
        ("(a) 平相位帧", dark_subtract(em.load_image(flats[0]), dark)),
        ("(b) 整形帧（P=32 载频）", dark_subtract(em.load_image(shapings[0]), dark)),
        ("(c) 倾斜帧（闪耀光栅）", dark_subtract(em.load_image(blazes[0]), dark)),
    ]
    comp = np.zeros((ROWS1 - ROWS0, 3 * strip_w + 2 * GAP), dtype=float)
    for k, (_label, image) in enumerate(images):
        start = k * (strip_w + GAP)
        comp[:, start : start + strip_w] = image[ROWS0:ROWS1, COLS0:COLS1]

    def ox(k: int, col: float) -> float:
        """原始列号 → 拼接图 x。"""
        return (col - COLS0) + k * (strip_w + GAP)

    fig = plt.figure(figsize=(13.2, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1.0], wspace=0.12)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(
        comp,
        cmap="inferno",
        norm=mcolors.PowerNorm(0.35, vmin=0.0, vmax=float(comp.max())),
        interpolation="nearest",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-6, comp.shape[1] + 6)
    ax.set_ylim(ROWS1 - ROWS0 + 4, -34)
    for spine in ax.spines.values():
        spine.set_color("#CCCCCC")
    total_w = comp.shape[1]
    for k, (label, _image) in enumerate(images):
        ax.text(
            ox(k, (COLS0 + COLS1) / 2),
            -14,
            label,
            fontsize=9.5,
            color=NAVY,
            ha="center",
            va="center",
            fontweight="bold",
        )
    ax.set_xlabel("列（CCD px，三态同一裁剪窗：行 800–1180 / 列 1120–1350）", fontsize=8.5, color=GRAY)
    ax.set_ylabel("行（CCD px）", fontsize=8.5, color=GRAY)

    def mark(
        k: int,
        center: tuple[float, float],
        radius: float | None = None,
        side: float | None = None,
        color: str = "cyan",
        label: str = "",
        xytext: tuple[float, float] = (8, 8),
        ls: str = "-",
    ) -> None:
        x = ox(k, center[1])
        y = center[0] - ROWS0
        if radius is not None:
            ax.add_patch(Circle((x, y), radius, fill=False, ec=color, lw=1.3, ls=ls))
            anchor = (x, y - radius)
        else:
            assert side is not None
            ax.add_patch(
                Rectangle((x - side / 2, y - side / 2), side, side, fill=False, ec=color, lw=1.3)
            )
            anchor = (x, y)
        ax.annotate(
            label,
            xy=anchor,
            xytext=xytext,
            textcoords="offset points",
            color=color,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="center",
            bbox={"facecolor": "black", "alpha": 0.5, "edgecolor": "none", "pad": 1.6},
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9},
        )

    c1 = c_pass[1]
    t1 = target_of(1)
    mark(0, c1, radius=th.r0, color="white", label="F0 窗（r=48 px 圆盘）", xytext=(10, -18), ls="--")
    mark(0, t1, side=th.side, color="lime", label="S0 窗（61.2 px 方框）", xytext=(10, 14))
    mark(1, c1, radius=th.r0, color="white", label="G0 窗（同 r=48 圆盘）", xytext=(10, -18), ls="--")
    mark(1, t1, side=th.side, color="lime", label="S 窗（同一方框）", xytext=(10, 14))
    mark(2, plus_peaks[0], radius=th.r1, color="cyan", label="G1 窗（r=60 px 圆盘）", xytext=(12, -6))

    # 逐帧取值条形图：证明上面四张窗口的数值就是逐帧积分后取均值
    ax_d = fig.add_subplot(gs[0, 1])
    groups = [
        ("F0\n平相位零级盘\n6 帧", f0_values, NAVY),
        ("G0\n整形帧零级盘\n4 帧", g0_values, TEAL),
        ("S0\n平相位离轴方框\n6 帧", s0_values, GRAY),
        ("S\n整形帧离轴方框\n4 帧", s_values, ORANGE),
    ]
    pos = 0
    ticks: list[float] = []
    for label, values, color in groups:
        xs = np.arange(pos, pos + len(values))
        ax_d.bar(xs, values, color=color, width=0.7)
        mean_value = float(np.mean(values))
        ax_d.plot(
            [xs[0] - 0.45, xs[-1] + 0.45], [mean_value, mean_value], color="black", lw=1.2, ls="--"
        )
        ax_d.text(
            xs[-1] + 0.65,
            mean_value,
            f"{mean_value:,.0f}",
            fontsize=8,
            va="center",
            color="black",
        )
        ticks.append(float(np.mean(xs)))
        pos += len(values) + 2
    ax_d.set_yscale("log")
    ax_d.set_xticks(ticks)
    ax_d.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax_d.set_xlim(-1.1, pos + 1.4)
    ax_d.set_ylabel("暗减积分 counts（对数轴）", fontsize=8.5, color=GRAY)
    ax_d.set_title("(d) 逐帧取值：条形=单帧，虚线=均值", fontsize=9.5, color=NAVY, fontweight="bold")
    ax_d.tick_params(labelsize=8)
    ax_d.grid(axis="y", which="major", color="#DDDDDD", lw=0.6)
    ax_d.set_axisbelow(True)
    ax_d.set_ylim(1e3, 8e5)

    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"\n写出 {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
