"""Analyze the offline disturbance supplements and render their figures.

The script reads only the raw supplement products under ``data/debug/jepa``:

* ``supplement_task_a_disturbances`` -- frozen task-A arms under six conditions;
* ``supplement_task_b_disturbances`` -- frozen task-B arms under six conditions.

It recomputes paired statistics from the per-scenario rows, keeps every
condition's frozen ordering, and writes one analysis bundle plus figures.  No
frozen file is modified and no hardware is contacted.

Outputs:

* ``data/debug/jepa/supplement_disturbance_analysis/analysis.json``
* ``data/debug/jepa/supplement_disturbance_analysis/tables.md``
* ``report/shape_trials/jepa_offline_supplement_20261219/figures/*.png``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

DEFAULT_ROOT = Path("data/debug/jepa")
DEFAULT_REPORT = Path("report/shape_trials/jepa_offline_supplement_20261219")

A_CONDITIONS = (
    "clean",
    "aberration_mild",
    "aberration_strong",
    "exposure_noise",
    "dynamic_screen",
    "unseen_aberration",
)
A_ARMS = ("A4_supervised_unet", "A5_jepa_probe", "A6_jepa_world_model")
A_SHORT = {
    "A4_supervised_unet": "A4",
    "A5_jepa_probe": "A5",
    "A6_jepa_world_model": "A6",
}
A_COND_SHORT = {
    "clean": "clean",
    "aberration_mild": "ab.mild",
    "aberration_strong": "ab.strong",
    "exposure_noise": "exposure",
    "dynamic_screen": "dynamic",
    "unseen_aberration": "unseen",
}
# Figure-only labels: figures published inside the Chinese paper are drawn in
# Chinese; tables.md keeps the English codes so every number stays matchable.
A_COND_CN = {
    "clean": "无扰动",
    "aberration_mild": "静态像差·轻",
    "aberration_strong": "静态像差·强",
    "exposure_noise": "曝光噪声",
    "dynamic_screen": "动态换屏",
    "unseen_aberration": "未见像差",
}
A_ARM_CN = {
    "A4_supervised_unet": "A4监督U-Net",
    "A5_jepa_probe": "A5探针",
    "A6_jepa_world_model": "A6世界模型",
}
B_ARM_CN = {
    "B0_flat": "B0平场",
    "B1_spgd": "B1成对SPGD",
    "B2_random_search": "B2随机搜索",
    "B3_acjepa": "B3 AC-JEPA",
    "B4_ablation_no_action": "B4无动作JEPA",
}
B_ARM_BY_CODE = {a.split("_")[0]: a for a in B_ARM_CN}
A_METRICS = (
    "shape_sum_delta",
    "pib_term",
    "uniformity",
    "correlation",
    "efficiency",
    "diag_zero_order_leak_frac",
)

B_CONDITIONS = (
    "clean",
    "noise_exposure_0p05",
    "noise_exposure_1p0",
    "noise_off",
    "strong_static_1e-10",
    "dynamic_screen",
)
B_ARMS = (
    "B0_flat",
    "B1_spgd",
    "B2_random_search",
    "B3_acjepa",
    "B4_ablation_no_action",
)
B_SHORT = {
    "B0_flat": "B0",
    "B1_spgd": "B1",
    "B2_random_search": "B2",
    "B3_acjepa": "B3",
    "B4_ablation_no_action": "B4",
}
B_COND_SHORT = {
    "clean": "clean",
    "noise_exposure_0p05": "noise 0.05",
    "noise_exposure_1p0": "noise 1.0",
    "noise_off": "noise off",
    "strong_static_1e-10": "strong Cn2",
    "dynamic_screen": "dynamic",
}
B_COND_CN = {
    "clean": "无扰动",
    "noise_exposure_0p05": "曝光噪声0.05",
    "noise_exposure_1p0": "曝光噪声1.0",
    "noise_off": "噪声关闭",
    "strong_static_1e-10": "强湍流Cn2",
    "dynamic_screen": "动态换屏",
}
_CJK_FONTS = ("Microsoft YaHei", "SimHei", "DejaVu Sans")
DARK_STYLE = {
    "font.sans-serif": list(_CJK_FONTS),
    "font.family": "sans-serif",
    # SimHei and friends lack U+2212 (minus sign); axes.unicode_minus renders
    # the ASCII hyphen instead so axis labels never come out as tofu.
    "axes.unicode_minus": False,
    "figure.facecolor": "#111318",
    "axes.facecolor": "#111318",
    "savefig.facecolor": "#111318",
    "axes.edgecolor": "#4a4f5a",
    "axes.labelcolor": "#d8dbe2",
    "axes.grid": True,
    "grid.color": "#2a2e37",
    "grid.linewidth": 0.6,
    "xtick.color": "#aab0bb",
    "ytick.color": "#aab0bb",
    "text.color": "#d8dbe2",
    "legend.facecolor": "#171a20",
    "legend.edgecolor": "#4a4f5a",
    "font.size": 8,
    "axes.titlesize": 9,
}
COLORS = ("#4ea1d3", "#e0a458", "#67b99a", "#c77cbf", "#8d92a3")


def _style() -> None:
    plt.rcParams.update(DARK_STYLE)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload["rows"])
    return list(payload)


def _stat(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"n": 0, "mean": math.nan, "median": math.nan, "std": math.nan}
    return {
        "n": int(finite.size),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
    }


def _paired(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    """Paired stats; positive ``a - b`` means ``a`` is better (higher)."""
    diff = np.asarray([a - b for a, b in pairs], dtype=float)
    finite = diff[np.isfinite(diff)]
    positive = int((finite > 0).sum())
    negative = int((finite < 0).sum())
    ties = int((finite == 0).sum())
    if finite.size and np.any(finite != 0):
        p = float(wilcoxon(finite, zero_method="wilcox", alternative="two-sided").pvalue)
    else:
        p = 1.0
    dz = float(finite.mean() / finite.std(ddof=1)) if finite.size > 1 and finite.std(ddof=1) > 0 else 0.0
    return {
        "n": int(finite.size),
        "median_diff": float(np.median(finite)) if finite.size else math.nan,
        "mean_diff": float(np.mean(finite)) if finite.size else math.nan,
        "positive": positive,
        "negative": negative,
        "ties": ties,
        "p": p,
        "dz": dz,
    }


def _by_key(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {str(row[key]): row for row in rows}


def _holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values for one comparison family."""
    items = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items, start=1):
        running = max(running, min(1.0, (len(items) - rank + 1) * p))
        adjusted[name] = float(running)
    return adjusted


def analyze_task_a(root: Path) -> dict[str, Any]:
    per_combo: dict[str, dict[str, dict[str, Any]]] = {}
    rows_by_combo: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for cond in A_CONDITIONS:
        per_combo[cond] = {}
        for arm in A_ARMS:
            rows = _load_rows(root / cond / arm / "rows.json")
            rows_by_combo[(cond, arm)] = _by_key(rows, "scenario")
            entry: dict[str, Any] = {
                "n": len(rows),
                "metrics": {m: _stat([float(r[m]) for r in rows]) for m in A_METRICS},
                "eval_calls": _stat([float(r["eval_calls"]) for r in rows]),
                "frames_calls": _stat([float(r["frames_calls"]) for r in rows]),
                "solve_wall_s": _stat([float(r["solve_wall_s"]) for r in rows]),
                "trace_steps_total": int(sum(len(r["trace"]) for r in rows)),
            }
            per_combo[cond][arm] = entry

    vs_clean: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for cond in A_CONDITIONS:
        vs_clean[cond] = {}
        for arm in A_ARMS:
            clean = rows_by_combo[("clean", arm)]
            disturbed = rows_by_combo[(cond, arm)]
            keys = sorted(set(clean) & set(disturbed))
            vs_clean[cond][arm] = {
                m: _paired([(float(disturbed[k][m]), float(clean[k][m])) for k in keys])
                for m in A_METRICS
            }

    arm_comparisons: dict[str, dict[str, dict[str, Any]]] = {}
    for cond in A_CONDITIONS:
        arm_comparisons[cond] = {}
        for left, right in (("A6_jepa_world_model", "A4_supervised_unet"),
                            ("A5_jepa_probe", "A4_supervised_unet"),
                            ("A6_jepa_world_model", "A5_jepa_probe")):
            lhs = rows_by_combo[(cond, left)]
            rhs = rows_by_combo[(cond, right)]
            keys = sorted(set(lhs) & set(rhs))
            arm_comparisons[cond][f"{A_SHORT[left]}-{A_SHORT[right]}"] = _paired(
                [(float(lhs[k]["shape_sum_delta"]), float(rhs[k]["shape_sum_delta"])) for k in keys]
            )

    convergence: dict[str, dict[str, dict[str, list[float]]]] = {}
    for cond in A_CONDITIONS:
        convergence[cond] = {}
        for arm in A_ARMS:
            rows = _load_rows(root / cond / arm / "rows.json")
            traces = [r["trace"] for r in rows]
            max_steps = max(len(t) for t in traces)
            steps = list(range(max_steps))
            convergence[cond][arm] = {
                "step": [float(s) for s in steps],
                "median_shape_sum_delta": [
                    float(np.median([t[s]["shape_sum_delta"] for t in traces if s < len(t)]))
                    for s in steps
                ],
                "mean_shape_sum_delta": [
                    float(np.mean([t[s]["shape_sum_delta"] for t in traces if s < len(t)]))
                    for s in steps
                ],
            }

    return {
        "conditions": list(A_CONDITIONS),
        "arms": list(A_ARMS),
        "primary": "shape_sum_delta (higher is better; 0 is the target)",
        "per_combo": per_combo,
        "paired_vs_clean": vs_clean,
        "paired_arm_comparisons": arm_comparisons,
        "holm_arm_comparisons": {
            cond: _holm({name: value["p"] for name, value in comparisons.items()})
            for cond, comparisons in arm_comparisons.items()
        },
        "convergence": convergence,
    }


def analyze_task_b(root: Path) -> dict[str, Any]:
    rows_by_combo: dict[tuple[str, str], list[dict[str, Any]]] = {}
    per_combo: dict[str, dict[str, dict[str, Any]]] = {}
    for cond in B_CONDITIONS:
        per_combo[cond] = {}
        for arm in B_ARMS:
            rows = _load_rows(root / cond / arm / "rows.json")
            rows_by_combo[(cond, arm)] = rows
            entry: dict[str, Any] = {
                "n": len(rows),
                "delta_strehl": _stat([float(r["delta_strehl"]) for r in rows]),
                "strehl": _stat([float(r["strehl"]) for r in rows]),
                "start_strehl": _stat([float(r["start_strehl"]) for r in rows]),
                "objective_gain": _stat([float(r["final_objective"]) - float(r["start_objective"]) for r in rows]),
                "residual_rms_rad": _stat([float(r["residual_rms_rad"]) for r in rows]),
                "calls": _stat([float(r["calls"]) for r in rows]),
                "n_episode_calls": _stat([float(r["n_episode_calls"]) for r in rows]),
                "per_step_latency_ms": _stat([float(r["per_step_latency_ms"]) for r in rows]),
                "solve_wall_s": _stat([float(r["solve_wall_s"]) for r in rows]),
                "strehl_trace_std": _stat([float(r["strehl_trace_std"]) for r in rows]),
                "residual_rms_trace_var": _stat([float(r["residual_rms_trace_var"]) for r in rows]),
                "tracking_error_mean_rad": _stat([float(r["tracking_error_mean_rad"]) for r in rows]),
                "strehl_step_absdiff_mean": _stat([float(r["strehl_step_absdiff_mean"]) for r in rows]),
                "trace_steps": sorted({len(r["trace"]) for r in rows}),
            }
            per_combo[cond][arm] = entry

    vs_flat: dict[str, dict[str, dict[str, Any]]] = {}
    vs_b1: dict[str, dict[str, dict[str, Any]]] = {}
    for cond in B_CONDITIONS:
        vs_flat[cond] = {}
        vs_b1[cond] = {}
        for arm in B_ARMS:
            flat = _by_key(rows_by_combo[(cond, "B0_flat")], "key")
            b1 = _by_key(rows_by_combo[(cond, "B1_spgd")], "key")
            candidate = _by_key(rows_by_combo[(cond, arm)], "key")
            keys = sorted(set(flat) & set(candidate))
            vs_flat[cond][arm] = _paired(
                [(float(candidate[k]["delta_strehl"]), float(flat[k]["delta_strehl"])) for k in keys]
            )
        b1_rows = _by_key(rows_by_combo[(cond, "B1_spgd")], "key")
        for arm in ("B2_random_search", "B3_acjepa", "B4_ablation_no_action"):
            candidate = _by_key(rows_by_combo[(cond, arm)], "key")
            keys = sorted(set(b1_rows) & set(candidate))
            # Positive diff means the other arm beats B1.
            vs_b1[cond][B_SHORT[arm]] = _paired(
                [(float(candidate[k]["delta_strehl"]), float(b1_rows[k]["delta_strehl"])) for k in keys]
            )

    convergence: dict[str, dict[str, dict[str, list[float]]]] = {}
    for cond in B_CONDITIONS:
        convergence[cond] = {}
        for arm in B_ARMS:
            traces = [r["trace"] for r in rows_by_combo[(cond, arm)]]
            max_steps = max(len(t) for t in traces)
            convergence[cond][arm] = {
                "step": [float(s) for s in range(max_steps)],
                "median_strehl": [
                    float(np.median([t[s]["strehl"] for t in traces if s < len(t)]))
                    for s in range(max_steps)
                ],
                "median_residual_rms": [
                    float(np.median([t[s]["residual_rms_rad"] for t in traces if s < len(t)]))
                    for s in range(max_steps)
                ],
            }

    return {
        "conditions": list(B_CONDITIONS),
        "arms": list(B_ARMS),
        "primary": "delta_strehl (higher is better)",
        "per_combo": per_combo,
        "paired_vs_flat": vs_flat,
        "paired_vs_b1": vs_b1,
        "holm_vs_flat": {
            cond: _holm({B_SHORT[arm]: value["p"] for arm, value in comparisons.items()})
            for cond, comparisons in vs_flat.items()
        },
        "holm_vs_b1": {
            cond: _holm({name: value["p"] for name, value in comparisons.items()})
            for cond, comparisons in vs_b1.items()
        },
        "convergence": convergence,
    }


def _fmt(value: float, digits: int = 4) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        return "NA"
    return f"{value:+.{digits}f}"


def _p_fmt(p: float) -> str:
    return f"{p:.2g}"


def write_tables(analysis: dict[str, Any], path: Path) -> None:
    lines = [
        "# 离线扰动补充分析表",
        "",
        "所有统计均由逐场景原始行重算；方向为数值越高越好。",
        "",
        "## 任务A：相对无扰动条件的配对差（shape_sum_delta）",
        "",
        "| 条件 | 臂 | 中位差 | 更优 | p | dz |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cond in A_CONDITIONS:
        for arm in A_ARMS:
            v = analysis["task_a"]["paired_vs_clean"][cond][arm]["shape_sum_delta"]
            lines.append(
                f"| {A_COND_SHORT[cond]} | {A_SHORT[arm]} | {_fmt(v['median_diff'])} | "
                f"{v['positive']}/{v['n']} | {_p_fmt(v['p'])} | {_fmt(v['dz'], 2)} |"
            )
    lines.extend(
        [
            "",
            "## 任务A：条件内学习臂配对差（shape_sum_delta）",
            "",
            "| 条件 | 对比 | 中位差 | 左侧更优 | p | Holm p | dz |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cond in A_CONDITIONS:
        for comparison, v in analysis["task_a"]["paired_arm_comparisons"][cond].items():
            holm = analysis["task_a"]["holm_arm_comparisons"][cond][comparison]
            lines.append(
                f"| {A_COND_SHORT[cond]} | {comparison} | {_fmt(v['median_diff'])} | "
                f"{v['positive']}/{v['n']} | {_p_fmt(v['p'])} | {_p_fmt(holm)} | {_fmt(v['dz'], 2)} |"
            )
    lines.extend(
        [
            "",
            "## 任务B：相对平场的配对差（delta_strehl）",
            "",
            "| 条件 | 臂 | 中位差 | 为正 | p | Holm p | dz |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cond in B_CONDITIONS:
        for arm in B_ARMS:
            v = analysis["task_b"]["paired_vs_flat"][cond][arm]
            holm = analysis["task_b"]["holm_vs_flat"][cond][B_SHORT[arm]]
            lines.append(
                f"| {B_COND_SHORT[cond]} | {B_SHORT[arm]} | {_fmt(v['median_diff'])} | "
                f"{v['positive']}/{v['n']} | {_p_fmt(v['p'])} | {_p_fmt(holm)} | {_fmt(v['dz'], 2)} |"
            )
    lines.extend(
        [
            "",
            "## 任务B：其他臂减B1的配对差（delta_strehl，正值表示其他臂胜）",
            "",
            "| 条件 | 对比 | 中位差 | 其他臂胜 | p | Holm p | dz |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cond in B_CONDITIONS:
        for comparison, v in analysis["task_b"]["paired_vs_b1"][cond].items():
            holm = analysis["task_b"]["holm_vs_b1"][cond][comparison]
            lines.append(
                f"| {B_COND_SHORT[cond]} | {comparison} | {_fmt(v['median_diff'])} | "
                f"{v['positive']}/{v['n']} | {_p_fmt(v['p'])} | {_p_fmt(holm)} | {_fmt(v['dz'], 2)} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def render_task_a_figures(analysis: dict[str, Any], fig_dir: Path) -> None:
    conditions = [A_COND_CN[c] for c in A_CONDITIONS]
    arms = [A_ARM_CN[a] for a in A_ARMS]

    delta = np.asarray([
        [analysis["task_a"]["paired_vs_clean"][c][a]["shape_sum_delta"]["median_diff"] for a in A_ARMS]
        for c in A_CONDITIONS
    ])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    im = ax1.imshow(delta, cmap="RdYlGn", vmin=-0.55, vmax=0.05, aspect="auto")
    ax1.set_xticks(range(3), arms)
    ax1.set_yticks(range(6), conditions)
    ax1.set_title("任务A：各条件相对无扰动的中位 shape_sum_delta")
    for i in range(6):
        for j in range(3):
            ax1.text(j, i, f"{delta[i, j]:+.3f}", ha="center", va="center", color="#111318", fontsize=7)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    clean = np.asarray([
        [analysis["task_a"]["per_combo"][c][a]["metrics"]["shape_sum_delta"]["median"] for a in A_ARMS]
        for c in A_CONDITIONS
    ])
    x = np.arange(6)
    width = 0.25
    for j, arm in enumerate(arms):
        ax2.bar(x + (j - 1) * width, clean[:, j], width, label=arm, color=COLORS[j])
    ax2.axhline(0.0, color="#d8dbe2", lw=0.8, ls="--")
    ax2.set_xticks(x, conditions, rotation=35, ha="right")
    ax2.set_title("任务A：各条件中位主判据绝对值（越高越好）")
    ax2.legend(frameon=True)
    _save(fig, fig_dir / "task_a_robustness.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a_colors = {
        "clean": "#67b99a",
        "aberration_mild": "#9ad5b4",
        "aberration_strong": "#3d7d66",
        "exposure_noise": "#e0a458",
        "dynamic_screen": "#4ea1d3",
        "unseen_aberration": "#c77cbf",
    }
    for j, cond in enumerate(A_CONDITIONS):
        conv = analysis["task_a"]["convergence"][cond]["A6_jepa_world_model"]
        ax1.plot(conv["step"], conv["median_shape_sum_delta"],
                 label=A_COND_CN[cond], color=a_colors[cond], lw=1.3)
    ax1.set_xlabel("远场评价次数（初始观测 + 各次评价 + 末次成帧）")
    ax1.set_ylabel("中位 shape_sum_delta")
    ax1.set_title("任务A：A6闭环轨迹")
    ax1.legend(frameon=True, fontsize=7)

    width = 0.25
    x = np.arange(6)
    for j, arm in enumerate(A_ARMS):
        starts = []
        finals = []
        for cond in A_CONDITIONS:
            conv = analysis["task_a"]["convergence"][cond][arm]
            starts.append(conv["median_shape_sum_delta"][0])
            finals.append(conv["median_shape_sum_delta"][-1])
        ax2.bar(x + (j - 1) * width, np.asarray(finals) - np.asarray(starts), width, label=A_ARM_CN[arm], color=COLORS[j])
    ax2.axhline(0.0, color="#d8dbe2", lw=0.8, ls="--")
    ax2.set_xticks(x, conditions, rotation=35, ha="right")
    ax2.set_title("任务A：整段轨迹的改善量（末值 − 首值）")
    ax2.legend(frameon=True)
    _save(fig, fig_dir / "task_a_closed_loop.png")


def render_task_b_figures(analysis: dict[str, Any], fig_dir: Path) -> None:
    conditions = [B_COND_CN[c] for c in B_CONDITIONS]
    x = np.arange(len(conditions))
    width = 0.16

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for j, arm in enumerate(B_ARMS):
        values = [
            analysis["task_b"]["per_combo"][c][arm]["delta_strehl"]["median"] for c in B_CONDITIONS
        ]
        if max(values) > 0:
            ax1.bar(x + (j - 2) * width, values, width, label=B_ARM_CN[arm], color=COLORS[j])
    ax1.axhline(0.0, color="#d8dbe2", lw=0.8, ls="--")
    ax1.set_xticks(x, conditions, rotation=30, ha="right")
    ax1.set_ylabel("中位 ΔStrehl")
    ax1.set_title("任务B：各条件与各臂的中位增益")
    ax1.legend(frameon=True, fontsize=7, ncol=2)

    diffs = np.asarray([
        [analysis["task_b"]["paired_vs_b1"][c][arm]["median_diff"] for arm in ("B2", "B3", "B4")]
        for c in B_CONDITIONS
    ])
    for j, arm in enumerate(("B2", "B3", "B4")):
        ax2.plot(x, diffs[:, j], marker="o",
                 label=f"{B_ARM_CN[B_ARM_BY_CODE[arm]]} − B1", color=COLORS[j + 1])
    ax2.axhline(0.0, color="#d8dbe2", lw=0.8, ls="--")
    ax2.set_xticks(x, conditions, rotation=30, ha="right")
    ax2.set_ylabel("相对B1的配对中位差（ΔStrehl）")
    ax2.set_title("任务B：相对B1的配对中位差（正值=其他臂更优）")
    ax2.legend(frameon=True, fontsize=7)
    _save(fig, fig_dir / "task_b_disturbance_gain.png")

    selected = ("B1_spgd", "B3_acjepa", "B4_ablation_no_action")
    # 2 rows x 3 columns: the Strehl curves (lhs, with their 12-entry legend) sit
    # in column 0 and the two residual-RMS panels in column 1 -- a 2x2 grid made
    # the legend collide with the titles above it.
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4),
                             gridspec_kw={"width_ratios": [1.35, 0.9, 0.45]})
    fig.subplots_adjust(hspace=0.42, wspace=0.30)
    panel_conditions = (("clean", "noise_exposure_0p05", "strong_static_1e-10"),
                        ("noise_exposure_1p0", "noise_off", "dynamic_screen"))
    # The empty third column hosts the 12-entry legend (one entry per
    # condition-arm pair), keeping it clear of the curve titles.
    axes[1, 2].axis("off")
    for ax, group in zip(axes[:, 0], panel_conditions):
        for j, cond in enumerate(group):
            for k, arm in enumerate(selected):
                conv = analysis["task_b"]["convergence"][cond][arm]
                ax.plot(conv["step"], conv["median_strehl"], color=COLORS[k], ls=["-", "--", ":"][j],
                        label=f"{B_COND_CN[cond]} {B_ARM_CN[arm]}" if ax is axes[0, 0] else None)
        ax.set_title("中位Strehl随步变化（线型区分条件）")
        ax.set_xlabel("步序号（0 = 初始观测）")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 2].legend(handles, labels, frameon=True, fontsize=6, ncol=1,
                      loc="center left", title="条件 × 臂")
    axes[0, 2].axis("off")

    for cond, ax in zip(("clean", "dynamic_screen"), axes[:, 1]):
        for k, arm in enumerate(selected):
            conv = analysis["task_b"]["convergence"][cond][arm]
            ax.plot(conv["step"], conv["median_residual_rms"], color=COLORS[k],
                    label=f"{B_ARM_CN[arm]}")
        ax.set_title(f"中位残差RMS：{B_COND_CN[cond]}")
        ax.set_xlabel("步序号")
        ax.legend(frameon=True, fontsize=7)
    _save(fig, fig_dir / "task_b_closed_loop.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
    x2 = np.arange(len(B_ARMS))
    calls = [np.mean([analysis["task_b"]["per_combo"][c][a]["calls"]["median"] for c in B_CONDITIONS])
             for a in B_ARMS]
    latency = [np.mean([analysis["task_b"]["per_combo"][c][a]["per_step_latency_ms"]["median"] for c in B_CONDITIONS])
               for a in B_ARMS]
    ax1.bar(x2, calls, color=COLORS[:len(B_ARMS)])
    ax1.set_xticks(x2, [B_ARM_CN[a] for a in B_ARMS])
    ax1.set_title("六个条件的平均付费调用次数")
    ax2.bar(x2, latency, color=COLORS[:len(B_ARMS)])
    ax2.set_xticks(x2, [B_ARM_CN[a] for a in B_ARMS])
    ax2.set_title("六个条件的平均单步延迟（ms）")
    _save(fig, fig_dir / "task_b_cost.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    a_root = args.data_root / "supplement_task_a_disturbances"
    b_root = args.data_root / "supplement_task_b_disturbances"
    out_dir = args.data_root / "supplement_disturbance_analysis"
    fig_dir = args.report_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    analysis: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "task_a": str(a_root),
            "task_b": str(b_root),
            "task_a_config_sha256": _sha256(a_root / "config.json"),
            "task_a_summary_sha256": _sha256(a_root / "summary.json"),
            "task_b_config_sha256": _sha256(b_root / "config.json"),
            "task_b_summary_sha256": _sha256(b_root / "summary.json"),
        },
        "task_a": analyze_task_a(a_root),
        "task_b": analyze_task_b(b_root),
    }
    (out_dir / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    write_tables(analysis, out_dir / "tables.md")
    _style()
    render_task_a_figures(analysis, fig_dir)
    render_task_b_figures(analysis, fig_dir)
    print(f"analysis={out_dir / 'analysis.json'}")
    print(f"tables={out_dir / 'tables.md'}")
    print(f"figures={fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
