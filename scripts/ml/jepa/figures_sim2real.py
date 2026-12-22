"""Figures for the sim->bench transfer diagnosis (2026-12-21), read from the frozen JSON.

Every number is copied from the three artifacts a run already wrote:

* ``data/debug/jepa/sim2real_20261221/probe.json``  -- latent attention, native
  prediction error, reference distances and measured-frame Spearman agreement;
* ``data/debug/jepa/sim2real_20261221/dm.json``     -- closed-loop
  ``peak_concentration`` per (environment, method), 24 calls, three scenarios;
* ``data/debug/jepa/sim2real_20261221/shapes.json`` -- per-frame measured metrics
  on the reconstructed 80 um target window plus exposure-normalised flux.

Outputs (default ``data/debug/jepa/task_a_figures``):

* ``sim2real_probe.png`` -- the diagnosis in one place: (a) relative residual in
  the 8-D action space, (b) native one-step prediction error, (c) the quoted
  half-panel reference distance, (d) measured-frame Spearman agreement for the
  two random phases;
* ``sim2real_dm.png`` -- closed-loop objective per environment (small-multiple
  with equal y-limits) and the per-method exported gain on a log scale;
* ``sim2real_shapes.png`` -- measured EE / CV / target Pearson per shape
  (seed vs final) and the exposure-normalised shaped/flat flux.

matplotlib only; no run product is recomputed here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "data" / "debug" / "jepa" / "sim2real_20261221"
OUT = REPO / "data" / "debug" / "jepa" / "task_a_figures"

C_ACTION = "#e07b39"
C_ZERO = "#555555"
C_PERM = "#8a8fc0"
C_ID = "#4a9d6c"
C_ENV = {"frozen": "#6f7b8a", "bench262": "#3f7fd1", "bench235": "#1f9e8c"}
C_ARM = {"B1_spgd": "#2f6fb0", "B3_acjepa": "#d9822b", "B4_ablation_no_action": "#7b52a6"}
ARM_LABEL = {
    "B1_spgd": "B1 成对扰动 SPGD",
    "B3_acjepa": "B3 AC-JEPA",
    "B4_ablation_no_action": "B4 去动作 JEPA",
}
ENV_LABEL = {"frozen": "frozen（冻结前向）", "bench262": "bench R=262", "bench235": "bench R=235"}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "#14161a",
            "axes.facecolor": "#1b1e24",
            "savefig.facecolor": "#14161a",
            "text.color": "#dfe3e8",
            "axes.labelcolor": "#c9ced6",
            "axes.edgecolor": "#39404a",
            "xtick.color": "#9aa3ae",
            "ytick.color": "#9aa3ae",
            "axes.grid": True,
            "grid.color": "#2b303a",
            "grid.linewidth": 0.8,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "font.size": 9,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _panel_tag(ax, tag: str) -> None:
    ax.text(-0.16, 1.06, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- probe overview
def fig_probe(probe: dict, out: Path) -> Path:
    native = probe["native"]
    ref = probe["reference"]
    meas = probe["measured"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True)

    # (a) relative residual in the 8-D action space: the action never enters the latent
    ax = axes[0][0]
    res = np.array(probe["relative_residual"], dtype=float)
    res_labels = ["真实动作", "零动作", "置换动作"]
    res_colors = [C_ACTION, C_ZERO, C_PERM]
    bars = ax.bar(np.arange(3), res, 0.55, color=res_colors, edgecolor="none")
    for x0, v, bar in zip(np.arange(3), res, bars):
        ax.text(bar.get_x() + bar.get_width() / 2, min(v + 0.03, 1.02), f"{v:.2%}",
                ha="center", va="bottom", fontsize=9, color="#dfe3e8")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(res_labels, fontsize=9)
    ax.set_ylabel("8 维动作空间相对残差")
    ax.set_title("(a) 动作信息没有进入表征")
    ax.text(0.02, 0.96, "零动作与置换动作的残差已达 96% / 99.99%，\n与真实动作无法区分",
            transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#c9ced6")
    _panel_tag(ax, "a")

    # (b) native one-step prediction error on the three seen probes
    ax = axes[0][1]
    x = np.arange(3)
    bars = [("A6 真实动作", native["action"], C_ACTION), ("A6 零动作", native["zero"], C_ZERO),
            ("A6 置换动作", native["permuted"], C_PERM), ("恒等映射", native["identity"], C_ID)]
    w = 0.2
    for i, (lab, vals, color) in enumerate(bars):
        ax.bar(x + (i - 1.5) * w, np.array(vals, dtype=float), w, color=color, edgecolor="none",
               label=lab)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["探针 1", "探针 2", "探针 3"], fontsize=8)
    ax.set_ylabel("一步预测误差（对数）")
    ax.set_title("(b) 动作条件不改变预测误差")
    ax.set_ylim(1e-13, 3e-6)
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax.text(0.02, 0.05, f"目标潜变量离散度 {probe['native']['target_spread']:.1e}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color="#9aa3ae")
    _panel_tag(ax, "b")

    # (c) half-panel reference distance: A6 arrays have six entries but probes.json
    # names only four, so only the quoted first entry is plotted. No mapping invented.
    ax = axes[1][0]
    envs = ["frozen", "bench262", "bench235"]
    vals = np.array([ref[e]["A6"][0] for e in envs], dtype=float)
    bars = ax.bar(np.arange(3), vals, 0.5, color=[C_ENV[e] for e in envs], edgecolor="none")
    for i, (lab, v, bar) in enumerate(zip([ENV_LABEL[e] for e in envs], vals, bars)):
        text = f"{v:.3f}" if i == 0 else f"{v:.3f}  (×{v / vals[0]:.2f})"
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.18, text,
                ha="center", va="bottom", fontsize=8.5, color="#dfe3e8")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 3e-1)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels([ENV_LABEL[e] for e in envs], fontsize=8)
    ax.set_ylabel("半屏探针参考序列距离（对数）")
    ax.set_title("(c) bench 修正只改算术量级")
    _panel_tag(ax, "c")

    # (d) measured-frame Spearman agreement; the two entries are random phases 0 and 8
    ax = axes[1][1]
    labels = ["native\n（仿真内部）", "frozen", "bench R=262", "bench R=235"]
    sources = ["native", "frozen", "bench262", "bench235"]
    phases = ["0", "8"]
    geo = [Patch(color=C_ENV.get(s, "#8b93a0"), label=l) for s, l in
           zip(["frozen", "bench262", "bench235"], ["frozen", "bench R=262", "bench R=235"])]
    geo.append(Patch(color="#8b93a0", label="native（仿真内部）"))
    for j, n in enumerate(phases):
        vals = np.array([float(meas[n]["spearman"][src]["A6"]) for src in sources], dtype=float)
        xi = np.arange(len(sources)) + (j - 0.5) * 0.34
        colors = [C_ENV.get(s, "#8b93a0") for s in sources]
        hatches = ["", "//"]
        for xv, vv, c in zip(xi, vals, colors):
            ax.bar(float(xv), float(vv), 0.32, color=c, edgecolor="#14161a", hatch=hatches[j],
                   linewidth=0.5)
            ax.text(float(xv), vv + (0.04 if vv >= 0 else -0.06), f"{vv:+.2f}", ha="center",
                    va="bottom" if vv >= 0 else "top", fontsize=7.5, color="#dfe3e8")
    ax.axhline(0, color="#5a626e", lw=1.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(-1.1, 1.1)
    ax.set_ylabel("实测帧排序一致性 Spearman（A6）")
    ax.set_title("(d) 真实帧上得不到排序与动作条件证据")
    ax.legend(handles=geo + [Patch(facecolor="white", edgecolor="#39404a", hatch="//",
                                   label="相位 8（斜纹）")],
              loc="lower left", fontsize=7, ncol=2)
    _panel_tag(ax, "d")

    fig.suptitle("JEPA 冻结权重的仿真→实测迁移诊断（离线，只读冻结权重与已存档帧）",
                 fontsize=12.5, fontweight="bold")
    path = out / "sim2real_probe.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- DM closed loop
def fig_dm(dm: dict, out: Path) -> Path:
    results = dm["results"]
    envs = ["frozen", "bench262", "bench235"]
    arms = ["B1_spgd", "B3_acjepa", "B4_ablation_no_action"]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})

    # per environment: mean start / end objective per method
    for k, env in enumerate(envs):
        ax = axes[k]
        idx = np.arange(len(arms))
        starts = [results[f"{env}/{a}"]["mean_start_objective"] for a in arms]
        ends = [results[f"{env}/{a}"]["mean_end_objective"] for a in arms]
        ax.bar(idx - 0.19, starts, 0.34, color="#39404a", edgecolor="none", label="起始")
        ax.bar(idx + 0.19, ends, 0.34, color=[C_ARM[a] for a in arms], edgecolor="none", label="24 次调用后")
        for i, a in enumerate(arms):
            d = results[f"{env}/{a}"]["mean_delta_objective"]
            ax.text(i + 0.19, ends[i] * 1.03, f"{d:+.1e}", ha="center", va="bottom", fontsize=7,
                    color="#dfe3e8", rotation=90)
        ax.set_xticks(idx)
        ax.set_xticklabels(["B1", "B3", "B4"], fontsize=9)
        ax.set_title(ENV_LABEL[env], fontsize=10)
        ax.set_ylim(0, 0.031)
        if k == 0:
            ax.set_ylabel("峰值集中度 peak_concentration")
            ax.legend(loc="upper right", fontsize=8)
        else:
            ax.set_yticklabels([])

    # exported gain per method per environment (signed)
    ax = axes[3]
    idx = np.arange(len(envs))
    w = 0.26
    for i, a in enumerate(arms):
        vals = [results[f"{env}/{a}"]["mean_delta_objective"] for env in envs]
        ax.bar(idx + (i - 1) * w, vals, w, color=C_ARM[a], edgecolor="none", label=ARM_LABEL[a])
    ax.axhline(0, color="#5a626e", lw=1.0)
    ax.set_xticks(idx)
    ax.set_xticklabels(["frozen", "bench R=262", "bench R=235"], fontsize=9)
    ax.set_ylabel("Δ目标（24 次调用，3 场景均值；正=改善）")
    ax.set_title("(d) 增益在 bench 门控下被压到噪声量级", fontsize=10)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend(loc="upper right", fontsize=7.5)
    ax.text(0.03, 0.03, "frozen 的符号只作诊断，不构成对冻结判据的翻案",
            transform=ax.transAxes, fontsize=7.5, color="#9aa3ae")

    for k, tag in enumerate("abcd"[:4]):
        _panel_tag(axes[k], tag)

    fig.suptitle("DM 无波前闭环：同一固定像差（受照光瞳内 rms 2.61 rad）在三种物理下的 24 次调用轨迹",
                 fontsize=12, fontweight="bold")
    path = out / "sim2real_dm.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- measured shapes
def fig_shapes(shapes: dict, out: Path) -> Path:
    rows = shapes["rows"]
    order = ["square", "triangle", "circle", "star"]
    zh = {"square": "方", "triangle": "三角", "circle": "圆", "star": "星"}
    metrics = [("ee_roi", "EE（80 µm 目标窗内能量）", (0, 1.0), "{:.3f}"),
               ("cv", "CV（窗内变异系数，低为好）", (0, 1.6), "{:.3f}"),
               ("target_pearson", "与目标的相关 (Pearson)", (0, 1.0), "{:.3f}")]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})

    def value(shape, role, key):
        for r in rows:
            if r["shape"] == shape and r["role"] == role:
                return float(r["measured"][key])
        raise KeyError((shape, role, key))

    for k, (key, label, ylim, fmt) in enumerate(metrics):
        ax = axes[k]
        idx = np.arange(len(order))
        w = 0.36
        seed = [value(s, "seed", key) for s in order]
        final = [value(s, "final", key) for s in order]
        ax.bar(idx - w / 2, seed, w, color="#6f7b8a", edgecolor="none", label="seed")
        ax.bar(idx + w / 2, final, w, color="#3f7fd1", edgecolor="none", label="final")
        for i, (a, b) in enumerate(zip(seed, final)):
            ax.text(i - w / 2, a, fmt.format(a), ha="center", va="bottom", fontsize=7, color="#dfe3e8")
            ax.text(i + w / 2, b, fmt.format(b), ha="center", va="bottom", fontsize=7, color="#dfe3e8")
        ax.set_xticks(idx)
        ax.set_xticklabels([zh[s] for s in order], fontsize=10)
        ax.set_ylim(*ylim)
        ax.set_title(label, fontsize=10)
        if k == 0:
            ax.legend(loc="upper right", fontsize=8)
        _panel_tag(ax, "abcd"[k])

    # exposure-normalised flux: shaped at 0.2 ms vs flat at 0.05 ms*4
    ax = axes[3]
    norm = shapes["exposure_normalisation"]
    mean_flux = norm["mean_shaped_over_flat_at_same_exposure"]
    ax.axhline(1.0, color="#5a626e", ls="--", lw=1.0)
    ax.text(3.4, 1.02, "同曝光平场 = 1.0", ha="right", va="bottom", fontsize=8, color="#9aa3ae")
    for i, s in enumerate(order):
        seeds = [r for r in rows if r["shape"] == s and r["role"] == "seed"][0]
        finals = [r for r in rows if r["shape"] == s and r["role"] == "final"][0]
        fs = seeds["exposure"]["shaped_over_flat_at_same_exposure"]
        ff = finals["exposure"]["shaped_over_flat_at_same_exposure"]
        ax.plot([i - 0.16, i + 0.16], [fs, ff], "-", color="#3f7fd1", lw=1.2, alpha=0.9)
        ax.scatter([i - 0.16], [fs], s=34, color="#6f7b8a", zorder=3)
        ax.scatter([i + 0.16], [ff], s=34, color="#3f7fd1", zorder=3)
    ax.axhline(mean_flux, color="#d9822b", lw=1.3)
    ax.text(3.45, mean_flux + 0.03, f"均值 {mean_flux:.3f}", ha="right", va="bottom", fontsize=8,
            color="#d9822b")
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([zh[s] for s in order], fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("整形光量 / 同曝光平场光量")
    ax.set_title("光量限制：整形后反而更少", fontsize=10)
    _panel_tag(ax, "d")

    fig.suptitle("重建 80 µm 目标窗上的实测指标：seed 与 final 几乎重合，说明这一批相位没有带来成形增益",
                 fontsize=11.5, fontweight="bold")
    path = out / "sim2real_shapes.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    _style()
    probe = json.loads((args.src / "probe.json").read_text(encoding="utf-8"))
    dm = json.loads((args.src / "dm.json").read_text(encoding="utf-8"))
    shapes = json.loads((args.src / "shapes.json").read_text(encoding="utf-8"))
    for p in (fig_probe(probe, args.out), fig_dm(dm, args.out), fig_shapes(shapes, args.out)):
        print(p.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
