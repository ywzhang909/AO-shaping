"""生成离轴 P=32 实测远场证据图（报告 movable_light_20261128 的图 2）。

只读：
    data/debug/efficiency_match/offaxis_20261128_capture_P32
        raw 帧（flat / blaze / shaping）、同曝光暗库、journal.jsonl、config.json
    data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json
        （登记值，唯一真源）

口径：
    窗形、半径、方框边长、圆心平移全部由冻结 v1 光度学实现给出
    （scripts/slm/efficiency_match_analyze_20261123.py：disk_mask / square_mask /
    integrate / refine_centroid / global_peak / find_order_peaks），
    逐帧与聚合重算结果和登记值逐项比对，任一不符即退出码 1（不写图）。

输出：
    figures/fig_offaxis_20261128_farfield.png

运行：
    .venv/Scripts/python.exe docs/beam_shaping/energy_utilization_20261126/artifacts/make_offaxis_evidence_figure.py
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
OUT = pathlib.Path(__file__).resolve().parents[1] / "figures/fig_offaxis_20261128_farfield.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1F3A5F"
CYAN = "#00C2D1"
LIME = "#8CE000"
FLAT_COLOR = "#4C78A8"
SHAPE_COLOR = "#E45756"
GRAY = "#6E7B80"


def load_frozen_analyzer() -> Any:
    """按文件路径加载冻结的 v1 光度学实现（与正式分析同一份代码）。"""
    name = "efficiency_match_analyze_20261123_offaxis_fig"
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
    """相对容差比对（登记值为 1e-4 级小数，1e-6 足够严格又不被舍入误伤）。"""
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
        int(p["pass"]): (float(p["c_pass"][0]), float(p["c_pass"][1])) for p in ana["passes"]
    }

    def target_of(pass_index: int) -> tuple[float, float]:
        cx, cy = c_pass[pass_index]
        return (cx + float(delta[0]), cy + float(delta[1]))

    flats = [f for f in frames if f.role.startswith("flat")]
    shaping = [f for f in frames if f.role == "shaping"]
    blaze = [f for f in frames if f.role == "blaze"]

    # ---------- 逐帧重算（按 journal 帧序，不做字典去重） ----------
    flat_recs: list[dict[str, Any]] = []
    for f in flats:
        img = dark_subtract(em.load_image(f), dark)
        center = em.refine_centroid(img, em.global_peak(img))
        box = em.square_mask(img.shape, target_of(f.pass_index), th.side)
        flat_recs.append(
            {
                "pass": int(f.pass_index),
                "role": str(f.role),
                "f0": float(em.integrate(img, em.disk_mask(img.shape, center, th.r0))),
                "s0": float(em.integrate(img, box)),
                "center": center,
                "image": img,
            }
        )

    shape_recs: list[dict[str, Any]] = []
    for f in shaping:
        img = dark_subtract(em.load_image(f), dark)
        box = em.square_mask(img.shape, target_of(f.pass_index), th.side)
        shape_recs.append(
            {
                "pass": int(f.pass_index),
                "g0": float(
                    em.integrate(img, em.disk_mask(img.shape, c_pass[int(f.pass_index)], th.r0))
                ),
                "s": float(em.integrate(img, box)),
                "image": img,
            }
        )

    blaze_recs: list[dict[str, Any]] = []
    g1_pass: dict[int, list[float]] = {}
    for f in blaze:
        img = dark_subtract(em.load_image(f), dark)
        plus, _minus = em.find_order_peaks(img, c_pass[int(f.pass_index)], th)
        plus1 = (float(plus[1]), float(plus[2]))
        g1 = float(em.integrate(img, em.disk_mask(img.shape, plus1, th.r1)))
        blaze_recs.append({"pass": int(f.pass_index), "g1": g1, "plus1": plus1, "image": img})
        g1_pass.setdefault(int(f.pass_index), []).append(g1)

    # ---------- 与登记值逐项比对 ----------
    reg_flat = [r for r in ana["frames"] if str(r["role"]).startswith("flat")]
    reg_shape = [r for r in ana["frames"] if str(r["role"]) == "shaping"]

    checks: list[tuple[str, float, float]] = [
        ("F0 均值", statistics.fmean(r["f0"] for r in flat_recs), float(ana["photometry"]["f0_mean"])),
        (
            "G0 均值",
            statistics.fmean(r["g0"] for r in shape_recs),
            statistics.fmean(float(r["b_zero"]) for r in reg_shape),
        ),
        (
            "S0 均值",
            statistics.fmean(r["s0"] for r in flat_recs),
            float(ana["photometry"]["s0_offaxis_mean"]),
        ),
        (
            "S 均值",
            statistics.fmean(r["s"] for r in shape_recs),
            statistics.fmean(float(r["s"]) for r in reg_shape),
        ),
    ]
    for pass_index, value in sorted(
        (int(k), float(v)) for k, v in ana["photometry"]["f0_pass"].items()
    ):
        per_pass = [r["f0"] for r in flat_recs if r["pass"] == pass_index]
        checks.append((f"F0 轮{pass_index} 均值", statistics.fmean(per_pass), value))
    for pass_index, values in sorted(g1_pass.items()):
        # 登记口径：eta_d = G1 / F0，分母是 6 帧 f0_mean（不是同轮 f0_pass）
        registered = [
            e * float(ana["photometry"]["f0_mean"])
            for e in next(p["eta_d"] for p in ana["passes"] if int(p["pass"]) == pass_index)
        ]
        checks.append(
            (f"G1 轮{pass_index} 均值", statistics.fmean(values), statistics.fmean(registered))
        )

    # 逐帧：按轮次分组后排序比对（不依赖两边的帧序一致）
    for pass_index in sorted({r["pass"] for r in flat_recs}):
        got_f0 = sorted(r["f0"] for r in flat_recs if r["pass"] == pass_index)
        got_s0 = sorted(r["s0"] for r in flat_recs if r["pass"] == pass_index)
        reg_p = [r for r in reg_flat if int(r["pass"]) == pass_index]
        ref_f0 = sorted(float(r["f0"]) for r in reg_p)
        ref_s0 = sorted(float(r["s0_offaxis"]) for r in reg_p)
        for idx, (got, ref) in enumerate(zip(got_f0, ref_f0, strict=True), 1):
            checks.append((f"F0 轮{pass_index} 帧{idx}", got, ref))
        for idx, (got, ref) in enumerate(zip(got_s0, ref_s0, strict=True), 1):
            checks.append((f"S0 轮{pass_index} 帧{idx}", got, ref))
    for pass_index in sorted({r["pass"] for r in shape_recs}):
        got_g0 = sorted(r["g0"] for r in shape_recs if r["pass"] == pass_index)
        got_s = sorted(r["s"] for r in shape_recs if r["pass"] == pass_index)
        reg_p = [r for r in reg_shape if int(r["pass"]) == pass_index]
        ref_g0 = sorted(float(r["b_zero"]) for r in reg_p)
        ref_s = sorted(float(r["s"]) for r in reg_p)
        for idx, (got, ref) in enumerate(zip(got_g0, ref_g0, strict=True), 1):
            checks.append((f"G0 轮{pass_index} 帧{idx}", got, ref))
        for idx, (got, ref) in enumerate(zip(got_s, ref_s, strict=True), 1):
            checks.append((f"S 轮{pass_index} 帧{idx}", got, ref))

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

    # ---------- 派生量（供图上标注） ----------
    f0 = statistics.fmean(r["f0"] for r in flat_recs)
    g0 = statistics.fmean(r["g0"] for r in shape_recs)
    s0 = statistics.fmean(r["s0"] for r in flat_recs)
    s_value = statistics.fmean(r["s"] for r in shape_recs)
    g1 = statistics.fmean(g1_pass[1] + g1_pass[2])
    print("派生量")
    print(f"  F0={f0:,.2f}   G0={g0:,.2f}   S0={s0:,.2f}   S={s_value:,.2f}   G1={g1:,.2f}")
    print(f"  S0/F0={s0 / f0:.5f}   S/F0={s_value / f0:.5f}   S/S0={s_value / s0:.4f}")
    print(f"  R/F0={(f0 - g0) / f0:.4f}   eta_d={g1 / f0:.4f}   eta_s={(s_value - s0) / f0:.4f}")

    # ---------- 取参照帧 ----------
    ref_flat = flat_recs[0]
    ref_shape = shape_recs[0]
    ref_blaze = blaze_recs[0]
    ref_target = target_of(ref_flat["pass"])

    # ---------- 出图 ----------
    fig = plt.figure(figsize=(14.0, 8.6))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.96], hspace=0.32, wspace=0.22)
    vmax = max(ref_flat["image"].max(), ref_shape["image"].max(), ref_blaze["image"].max())

    def full(ax: Any, image: np.ndarray, title: str) -> None:
        im = ax.imshow(
            image, cmap="inferno", norm=matplotlib.colors.PowerNorm(0.35, vmin=0, vmax=vmax)
        )
        ax.add_patch(
            Rectangle(
                (ref_target[1] - th.side / 2, ref_target[0] - th.side / 2),
                th.side,
                th.side,
                fill=False,
                ec=LIME,
                lw=1.3,
            )
        )
        ax.set_title(title, fontsize=10.5, color=NAVY)
        ax.set_xlabel("col px", fontsize=8.5)
        ax.set_ylabel("row px", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

    # (a) 平相位：F0 的 r0 圆盘 + 目标框
    ax0 = fig.add_subplot(grid[0, 0])
    full(ax0, ref_flat["image"], "(a) 平相位远场（SLM 灰度 0）")
    ax0.add_patch(
        Circle(
            (ref_flat["center"][1], ref_flat["center"][0]),
            th.r0,
            fill=False,
            ec=CYAN,
            lw=1.2,
            ls="--",
        )
    )
    ax0.annotate(
        f"F0 零级窗\n(r0={th.r0:.0f} px 圆盘)",
        xy=(ref_flat["center"][1], ref_flat["center"][0] - th.r0),
        xytext=(ref_flat["center"][1] + 210, ref_flat["center"][0] - 300),
        color=CYAN,
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 0.9},
    )
    ax0.annotate(
        f"目标框\n(side={th.side:.1f} px)",
        xy=(ref_target[1], ref_target[0]),
        xytext=(ref_target[1] + 230, ref_target[0] + 150),
        color=LIME,
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": LIME, "lw": 0.9},
    )

    # (b) 整形：G0 的同一 r0 圆盘 + 目标框
    ax1 = fig.add_subplot(grid[0, 1])
    full(ax1, ref_shape["image"], "(b) 整形相位远场（P=32 载频）")
    c0 = c_pass[ref_shape["pass"]]
    ax1.add_patch(Circle((c0[1], c0[0]), th.r0, fill=False, ec=CYAN, lw=1.2, ls="--"))
    ax1.annotate(
        f"G0 零级窗\n(r0={th.r0:.0f} px 圆盘)",
        xy=(c0[1], c0[0] - th.r0),
        xytext=(c0[1] + 210, c0[0] - 300),
        color=CYAN,
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 0.9},
    )

    # (c) 闪耀：G1 的 r1 圆盘 + 目标框（位置参照）
    ax2 = fig.add_subplot(grid[0, 2])
    full(ax2, ref_blaze["image"], "(c) 闪耀光栅远场（eta_d = G1/F0）")
    plus1 = ref_blaze["plus1"]
    ax2.add_patch(Circle((plus1[1], plus1[0]), th.r1, fill=False, ec=CYAN, lw=1.3))
    ax2.annotate(
        f"G1 +1 级窗\n(r1={th.r1:.0f} px 圆盘)",
        xy=(plus1[1], plus1[0] - th.r1),
        xytext=(plus1[1] + 180, plus1[0] - 300),
        color=CYAN,
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 0.9},
    )

    # (d)(e) 目标区 zoom：同一裁剪窗、各自独立色标
    half = int(round(th.side / 2.0)) + 8

    def zoom(image: np.ndarray, center: tuple[float, float]) -> np.ndarray:
        r_start = int(round(center[0])) - half
        c_start = int(round(center[1])) - half
        return image[r_start : r_start + 2 * half, c_start : c_start + 2 * half]

    z_flat = zoom(ref_flat["image"], ref_target)
    z_shape = zoom(ref_shape["image"], ref_target)

    ax3 = fig.add_subplot(grid[1, 0])
    im3 = ax3.imshow(z_flat, cmap="inferno", vmin=0, vmax=6)
    ax3.set_title(
        f"(d) 目标区 zoom：平相位（{2 * half}×{2 * half} px）max={z_flat.max():.0f} cts",
        fontsize=10.5,
        color=NAVY,
    )
    ax3.set_xlabel("col px（相对目标框）", fontsize=8.5)
    ax3.set_ylabel("row px（相对目标框）", fontsize=8.5)
    ax3.tick_params(labelsize=7.5)
    plt.colorbar(im3, ax=ax3, fraction=0.045, pad=0.02)

    ax4 = fig.add_subplot(grid[1, 1])
    im4 = ax4.imshow(z_shape, cmap="inferno", vmin=0, vmax=120)
    ax4.set_title(
        f"(e) 目标区 zoom：整形 框内 {th.side:.1f} px sum={ref_shape['s']:,.0f} cts",
        fontsize=10.5,
        color=NAVY,
    )
    ax4.set_xlabel("col px（相对目标框）", fontsize=8.5)
    ax4.set_ylabel("row px（相对目标框）", fontsize=8.5)
    ax4.tick_params(labelsize=7.5)
    plt.colorbar(im4, ax=ax4, fraction=0.045, pad=0.02)

    # (f) 逐帧 S0 / S（同一冻结方框，圆心按轮次平移）
    ax5 = fig.add_subplot(grid[1, 2])
    short = {
        "flat_pre": "平 pre",
        "flat_mid": "平 mid",
        "flat_post": "平 post",
        "flat_pre_r2": "平 pre",
        "flat_mid_r2": "平 mid",
        "flat_post_r2": "平 post",
    }
    labels = [f"{short.get(r['role'], r['role'])}\n轮{r['pass']}" for r in flat_recs] + [
        f"整形\n轮{r['pass']}-{i + 1}" for i, r in enumerate(shape_recs)
    ]
    values = [r["s0"] for r in flat_recs] + [r["s"] for r in shape_recs]
    ax5.bar(
        range(len(values)),
        values,
        color=[FLAT_COLOR] * len(flat_recs) + [SHAPE_COLOR] * len(shape_recs),
    )
    ax5.set_yscale("log")
    ax5.set_ylim(1e3, 6e5)
    ax5.set_xticks(range(len(values)))
    ax5.set_xticklabels(labels, fontsize=6.5)
    ax5.tick_params(labelsize=7.5)
    ax5.set_ylabel("方框内暗减积分（counts，对数轴）", fontsize=8.5)
    ax5.set_title(
        f"(f) 目标框逐帧取值：S0 均值 {s0:,.0f}、S 均值 {s_value:,.0f}、S/S0={s_value / s0:.2f}",
        fontsize=10.5,
        color=NAVY,
    )
    ax5.axhline(s0, color=FLAT_COLOR, ls="--", lw=0.9)
    ax5.axhline(s_value, color=SHAPE_COLOR, ls="--", lw=0.9)

    fig.suptitle(
        "图 2  离轴 P=32 实测远场证据（0.04 ms，14 帧 + 同曝光暗库，2026-11-28 06:59–07:00 UTC；"
        "暗减 clip(image − dark, 0, None)）",
        fontsize=12.5,
        color=NAVY,
        y=0.965,
    )
    fig.text(
        0.012,
        0.016,
        f"窗与圆心取自采集前冻结阈值与预注册平移：r0={th.r0:.0f} px 圆盘、r1={th.r1:.0f} px 圆盘、"
        f"side={th.side:.1f} px 方框、Δrc=[{delta[0]:.7f}, {delta[1]:.0f}]。\n"
        f"{len(checks)} 项逐帧与聚合重算均与 analysis_offaxis.json 相等（相对容差 1e-6），"
        "任一不符即退出码 1 且不出图；目标框圆心按轮次 c_pass 平移，不跨轮共用。",
        fontsize=8.4,
        color=GRAY,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"写出 {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
