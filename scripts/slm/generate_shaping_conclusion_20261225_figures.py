"""生成 2026-12-25 整形结论综合报告的汇总图（纯离线，只读既有数值与落盘扫档结果）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common.plot_style import setup_cjk_font

OUT_DIR = ROOT / "report" / "shape_trials" / "shaping_conclusion_20261225" / "figures"
SWEEP_PATH = ROOT / "data" / "debug" / "offaxis_size_20261224" / "offaxis_size_sweep_20261224.json"

TRANSFER_COLOR = "#5b6b8c"
INVERSION_COLOR = "#d9822b"
OPEN_COLOR = "#9aa7bd"
CLOSED_COLOR = "#2f6fb3"
GOOD_COLOR = "#2e8b57"
BAD_COLOR = "#c0392b"


def _style() -> None:
    setup_cjk_font(("SimHei", "DejaVu Sans"), probe_installed=True, fallback="DejaVu Sans")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def fig1_offaxis_600px_machine() -> Path:
    """600 CCD px 离轴实测：迁移终盘与反演的三指标对照（冻结口径）。"""
    shapes = ["十字", "星形"]
    metrics = [
        ("EE_ROI", [0.002420902126, 0.006473675053], [0.002475435722, 0.006479165809], "越大越好"),
        ("核心区CV", [0.2687346426, 0.1297665191], [0.3213496733, 0.1354055138], "越小越好"),
        ("目标Pearson", [0.6320822497, 0.6362266337], [0.6459390020, 0.6333618925], "越大越好"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    x = np.arange(len(shapes))
    width = 0.36
    for ax, (name, transfer, inv, direction) in zip(axes, metrics):
        ax.bar(x - width / 2, transfer, width, label="真实迁移终盘", color=TRANSFER_COLOR)
        ax.bar(x + width / 2, inv, width, label="目标相位反演", color=INVERSION_COLOR)
        for xi, tv, iv in zip(x, transfer, inv):
            ax.text(xi - width / 2, tv, f"{tv:.4g}", ha="center", va="bottom", fontsize=8)
            ax.text(xi + width / 2, iv, f"{iv:.4g}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, shapes)
        ax.set_title(f"{name}（{direction}）")
        ax.margins(y=0.16)
    axes[0].set_ylabel("指标值")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("600CCD px离轴实测：迁移终盘与反演三指标对照（冻结口径，两形状均未联合胜）", y=1.02)
    fig.text(
        0.5,
        -0.06,
        "十字：CV由0.2687升至0.3213；星形：CV与Pearson均变差。暗减与旧逐帧均值口径仅作诊断，不改变冻结判定。",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout()
    path = OUT_DIR / "fig1_offaxis_600px_machine.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig2_dynamic_closed_loop() -> Path:
    """四形状开环到闭环的实测指标对比。"""
    shapes = ["方形", "圆形", "十字", "星形"]
    pearson_open = [0.8048, 0.8035, 0.8347, 0.8380]
    pearson_closed = [0.9189, 0.9405, 0.9383, 0.9535]
    cv_open = [0.6442, 0.6582, 0.5855, 0.5857]
    cv_closed = [0.3329, 0.3030, 0.3015, 0.2590]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    x = np.arange(len(shapes))
    width = 0.36
    ax = axes[0]
    ax.bar(x - width / 2, pearson_open, width, label="开环", color=OPEN_COLOR)
    ax.bar(x + width / 2, pearson_closed, width, label="闭环", color=CLOSED_COLOR)
    for xi, a, b in zip(x, pearson_open, pearson_closed):
        ax.text(xi - width / 2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + width / 2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, shapes)
    ax.set_ylim(0.70, 1.02)
    ax.set_ylabel("目标Pearson")
    ax.set_title("目标相关性提升")
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    ax = axes[1]
    ax.bar(x - width / 2, cv_open, width, label="开环", color=OPEN_COLOR)
    ax.bar(x + width / 2, cv_closed, width, label="闭环", color=CLOSED_COLOR)
    reductions = [(1 - b / a) * 100 for a, b in zip(cv_open, cv_closed)]
    for xi, a, b, r in zip(x, cv_open, cv_closed, reductions):
        ax.text(xi - width / 2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + width / 2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi, max(a, b) + 0.055, f"-{r:.1f}%", ha="center", fontsize=8.5, color=GOOD_COLOR)
    ax.set_xticks(x, shapes)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("核心区CV")
    ax.set_title("核心区CV下降")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("2026-12-23四形状实测：开环到闭环指标变化", y=1.02)
    fig.text(
        0.5,
        -0.05,
        "闭环EE_window为0.842–0.907，核心SNR为90.8–188.1，成形门与均匀度门均通过；模型预测与实测相关系数为0.799–0.834。",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout()
    path = OUT_DIR / "fig2_dynamic_closed_loop.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig3_mechanism_and_size() -> Path:
    """光瞳门控机理诊断与离线尺寸扫档。"""
    rows = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))["rows"]
    configs = [
        ("默认512/128，几何上限214px", "默认 512/128/992", "#2f6fb3"),
        ("ROI640/评估160，几何上限278px", "ROI640/eval160/992", "#d9822b"),
        ("ROI768/评估192，几何上限342px", "ROI768/eval192/992", "#2e8b57"),
        ("ROI384/评估96，几何上限150px", "ROI384/eval96/992", "#8e44ad"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax = axes[0]
    labels = ["冻结前向\n未加光瞳门控", "光瞳门控\nR=262px", "光瞳门控\nR=235px"]
    vals = [74.08, 33.27, 30.04]
    colors = [BAD_COLOR, GOOD_COLOR, GOOD_COLOR]
    ax.bar(labels, vals, color=colors, width=0.58)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.text(1, 40, "-55%", ha="center", fontsize=9, color=GOOD_COLOR)
    ax.text(2, 40, "-59%", ha="center", fontsize=9, color=GOOD_COLOR)
    ax.set_ylabel("泽尼克探针地板残差")
    ax.set_title("光瞳门控是唯一量级性缺陷")
    ax.set_ylim(0, 88)

    ax = axes[1]
    for name, label, color in configs:
        pts = [r for r in rows if r["label"] == label]
        xs = [r["half_px"] for r in pts]
        ys = [r["snr"] for r in pts]
        ax.plot(xs, ys, "-", color=color, linewidth=1.6, marker="o", markersize=6, label=name)
        for r in pts:
            mark = "o" if r["passed"] else "X"
            ax.scatter(r["half_px"], r["snr"], marker=mark, s=48, color=color, zorder=3)
            if not r["passed"]:
                ax.annotate(
                    f"{r['snr']:.2f}",
                    (r["half_px"], r["snr"]),
                    textcoords="offset points",
                    xytext=(4, -12),
                    fontsize=8,
                    color=color,
                )
    ax.axhline(10.0, color=BAD_COLOR, linestyle="--", linewidth=1.2)
    ax.text(48, 10.25, "核心SNR门限=10", color=BAD_COLOR, fontsize=8.5)
    ax.set_xlabel("目标半宽（相机像素）")
    ax.set_ylabel("核心信噪比")
    ax.set_title("离线尺寸扫档：失败来自信噪比而非几何上限")
    ax.set_ylim(6.5, 12.2)
    ax.legend(loc="upper right", frameon=False, fontsize=7.8)
    fig.suptitle("离轴光瞳门控机理与尺寸约束（离线扫档共21行，总耗时11.112s）", y=1.02)
    fig.tight_layout()
    path = OUT_DIR / "fig3_mechanism_and_size.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig4_offline_routes() -> Path:
    """2026-12-25 离线相位生成路线验证集相对强度误差。"""
    names = [
        "单样本物理优化",
        "GS标签（200轮）",
        "两阶段物理驱动+短步微调",
        "混合初值（卷积网络+GS）",
        "随机初值GS（30轮）",
        "两阶段物理驱动（单次前向）",
        "物理嵌入网络（预训练+微调）",
        "端到端直接反演网络",
    ]
    vals = [0.111, 0.177, 0.228, 0.237, 0.236, 0.386, 0.692, 1.000]
    colors = [GOOD_COLOR, "#7f8c8d", GOOD_COLOR, GOOD_COLOR, "#7f8c8d", GOOD_COLOR, BAD_COLOR, BAD_COLOR]
    order = np.argsort(vals)
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    colors = [colors[i] for i in order]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    y = np.arange(len(names))
    ax.barh(y, vals, color=colors, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y, names)
    ax.set_xlabel("验证集相对强度误差（越低越好）")
    ax.set_xlim(0, 1.14)
    ax.set_title("离线相位生成路线对照：端到端直接反演未达到GS标签质量")
    ax.text(
        0.111,
        0.98,
        "端到端网络误差约为两阶段物理驱动路线的2.6倍；全部结论为离线仿真，不与机上迁移基线混比。",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="top",
        fontsize=8.3,
        color="#444444",
    )
    fig.tight_layout()
    path = OUT_DIR / "fig4_offline_routes.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    _style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (fig1_offaxis_600px_machine, fig2_dynamic_closed_loop, fig3_mechanism_and_size, fig4_offline_routes):
        print(fn())


if __name__ == "__main__":
    main()
