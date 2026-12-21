"""Analyze the Task B budget-scaling experiment and render its report assets.

Frozen protocol: ``docs/slm/jepa_budget_scaling_protocol_20261221.md``.

Reads ``<root>/<budget>/<arm>/rows.json`` written by
``scripts/ml/jepa/budget_scaling_task_b.py`` and produces:

* ``analysis.json`` -- per-budget arms statistics, paired Wilcoxon tests with
  Holm-Bonferroni families, cross-budget paired tests, convergence curves and
  the pre-registered R1/R2/R3 classification;
* ``tables.md`` -- Markdown tables rendered from ``analysis.json``;
* ``figures/*.png`` -- gain vs budget, paired differences vs budget,
  convergence, per-call efficiency;
* ``raw/<budget>/<arm>/rows.csv`` -- copy of each arm's raw rows.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
HERE = Path(__file__).resolve().parent
for _p in (str(SRC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analyze_supplement_disturbances as sup  # noqa: E402

COLORS = sup.COLORS
_fmt = sup._fmt
_holm = sup._holm
_load_rows = sup._load_rows
_p_fmt = sup._p_fmt
_paired = sup._paired
_save = sup._save
_sha256 = sup._sha256
_stat = sup._stat
_style = sup._style

DEFAULT_ROOT = ROOT / "data" / "debug" / "jepa" / "budget_scaling_task_b"
DEFAULT_REPORT = ROOT / "report" / "shape_trials" / "jepa_budget_scaling_20261221"

BUDGETS = (24, 48, 96)
ARMS = (
    "B0_flat",
    "B1_spgd",
    "B2_random_search",
    "B3_acjepa",
    "B4_ablation_no_action",
)
SHORT = {
    "B0_flat": "B0",
    "B1_spgd": "B1",
    "B2_random_search": "B2",
    "B3_acjepa": "B3",
    "B4_ablation_no_action": "B4",
}
ARM_COLORS = {
    "B0_flat": COLORS[4],
    "B1_spgd": COLORS[0],
    "B2_random_search": COLORS[2],
    "B3_acjepa": COLORS[1],
    "B4_ablation_no_action": COLORS[3],
}
DISTINGUISHABLE_P = 0.05
DISTINGUISHABLE_DZ = 0.3


def _pair_key(row: dict[str, Any]) -> str:
    return f"{int(row['eval_seed'])}:{row['key']}"


def _stat_q(values: list[float]) -> dict[str, float]:
    """Stat block with quartiles so the figures can draw an IQR."""
    base = _stat(values)
    arr = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return {**base, "min": math.nan, "max": math.nan, "q25": math.nan, "q75": math.nan}
    return {
        **base,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
    }


def _curve(rows: list[dict[str, Any]], field: str) -> list[float | None]:
    """Median of ``field`` per trace step index across all episodes."""
    by_step: dict[int, list[float]] = {}
    for r in rows:
        for point in r.get("trace") or []:
            val = point.get(field)
            if val is None:
                continue
            f = float(val)
            if not math.isfinite(f):
                continue
            by_step.setdefault(int(point["step"]), []).append(f)
    if not by_step:
        return []
    n = max(by_step) + 1
    return [
        float(np.median(by_step[i])) if by_step.get(i) else None
        for i in range(n)
    ]


def _repo_relative(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(Path(__file__).resolve().parents[3])
        return str(rel)
    except ValueError:
        return str(path)


def analyze(root: Path) -> dict[str, Any]:
    rows_by: dict[tuple[int, str], list[dict[str, Any]]] = {}
    by_key: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for budget in BUDGETS:
        for arm in ARMS:
            path = root / str(budget) / arm / "rows.json"
            rows = _load_rows(path)
            rows_by[(budget, arm)] = rows
            by_key[(budget, arm)] = {_pair_key(r): r for r in rows}

    per_budget: dict[str, dict[str, Any]] = {}
    for budget in BUDGETS:
        per_budget[str(budget)] = {}
        for arm in ARMS:
            rows = rows_by[(budget, arm)]
            deltas = [float(r["delta_strehl"]) for r in rows]
            per_call = [
                float(r["delta_strehl"]) / max(float(r["calls"]), 1.0) for r in rows
            ]
            entry = {
                "n": len(rows),
                "n_scenarios": len({str(r["key"]) for r in rows}),
                "n_seeds": len({int(r["eval_seed"]) for r in rows}),
                "delta_strehl": {
                    **_stat_q(deltas),
                    "positive": int(sum(1 for d in deltas if d > 0.0)),
                    "positive_fraction": float(sum(1 for d in deltas if d > 0.0) / max(len(deltas), 1)),
                },
                "strehl": _stat_q([float(r["strehl"]) for r in rows]),
                "start_strehl": _stat_q([float(r["start_strehl"]) for r in rows]),
                "objective_gain": _stat_q(
                    [float(r["final_objective"]) - float(r["start_objective"]) for r in rows]
                ),
                "residual_rms_rad": _stat_q([float(r["residual_rms_rad"]) for r in rows]),
                "calls": _stat_q([float(r["calls"]) for r in rows]),
                "n_episode_calls": _stat_q([float(r["n_episode_calls"]) for r in rows]),
                "per_step_latency_ms": _stat_q([float(r["per_step_latency_ms"]) for r in rows]),
                "solve_wall_s": _stat_q([float(r["solve_wall_s"]) for r in rows]),
                "delta_strehl_per_call": _stat_q(per_call),
                "strehl_trace_std": _stat_q([float(r["strehl_trace_std"]) for r in rows]),
                "trace_steps": sorted({int(len(r["trace"])) for r in rows}),
            }
            for th in (0.75, 0.80, 0.82):
                key = f"iters_to_strehl_{th:.2f}"
                hits = [r[key] for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
                entry[f"hit_{th:.2f}"] = {
                    "n_hit": len(hits),
                    "hit_rate": float(len(hits) / max(len(rows), 1)),
                }
            per_budget[str(budget)][arm] = entry

    def paired(budget: int, arm_a: str, arm_b: str) -> dict[str, Any]:
        ka = by_key[(budget, arm_a)]
        kb = by_key[(budget, arm_b)]
        keys = sorted(set(ka) & set(kb))
        if len(keys) != len(ka) or len(keys) != len(kb):
            raise RuntimeError(
                f"pairing mismatch budget={budget} {arm_a}/{arm_b}: "
                f"{len(keys)} vs {len(ka)}/{len(kb)}"
            )
        return _paired(
            [(float(ka[k]["delta_strehl"]), float(kb[k]["delta_strehl"])) for k in keys]
        )

    # Families within each budget, vs flat (B0) and vs SPGD (B1).
    vs_b0: dict[str, dict[str, Any]] = {}
    holm_b0: dict[str, dict[str, float]] = {}
    vs_b1: dict[str, dict[str, Any]] = {}
    holm_b1: dict[str, dict[str, float]] = {}
    secondary_b3_b4: dict[str, dict[str, Any]] = {}
    for budget in BUDGETS:
        b = str(budget)
        vs_b0[b] = {arm: paired(budget, arm, "B0_flat") for arm in ARMS if arm != "B0_flat"}
        holm_b0[b] = _holm({arm: v["p"] for arm, v in vs_b0[b].items()})
        vs_b1[b] = {
            arm: paired(budget, arm, "B1_spgd") for arm in ("B2_random_search", "B3_acjepa", "B4_ablation_no_action")
        }
        holm_b1[b] = _holm({arm: v["p"] for arm, v in vs_b1[b].items()})
        secondary_b3_b4[b] = paired(budget, "B3_acjepa", "B4_ablation_no_action")

    cross_budget: dict[str, dict[str, Any]] = {}
    holm_cross: dict[str, dict[str, float]] = {}
    contrasts = (("48_vs_24", 48, 24), ("96_vs_24", 96, 24), ("96_vs_48", 96, 48))
    for arm in ARMS:
        cross_budget[arm] = {}
        # Same arm at two budgets: pair the hi-budget row against the lo-budget row.
        for name, hi, lo in contrasts:
            khi = by_key[(hi, arm)]
            klo = by_key[(lo, arm)]
            keys = sorted(set(khi) & set(klo))
            if len(keys) != len(khi) or len(keys) != len(klo):
                raise RuntimeError(f"cross-budget pairing mismatch arm={arm} {name}")
            cross_budget[arm][name] = _paired(
                [
                    (float(khi[k]["delta_strehl"]), float(klo[k]["delta_strehl"]))
                    for k in keys
                ]
            )
        holm_cross[arm] = _holm({name: cross_budget[arm][name]["p"] for name, _, _ in contrasts})

    # Stratified robustness: per family / per tier paired differences vs B1.
    def _cell_key(row: dict[str, Any]) -> str:
        return str(row.get("family") or row.get("bucket") or "na")

    strata: dict[str, dict[str, dict[str, Any]]] = {"family": {}, "tier": {}}
    for field, source in (("family", "family"), ("tier", "tier")):
        for budget in BUDGETS:
            b = str(budget)
            strat_name = "family" if field == "family" else "tier"
            for arm in ("B2_random_search", "B3_acjepa", "B4_ablation_no_action"):
                ka = by_key[(budget, arm)]
                kb = by_key[(budget, "B1_spgd")]
                by_group: dict[str, list[tuple[float, float]]] = {}
                for k in sorted(set(ka) & set(kb)):
                    g = str(ka[k].get(source) or "na")
                    by_group.setdefault(g, []).append(
                        (float(ka[k]["delta_strehl"]), float(kb[k]["delta_strehl"]))
                    )
                strata[strat_name].setdefault(b, {}).setdefault(arm, {})
                strata[strat_name][b][arm] = {
                    g: _paired(pairs) for g, pairs in sorted(by_group.items())
                }

    # Convergence curves (median over all episodes at each step index).
    convergence: dict[str, dict[str, dict[str, list[float | None]]]] = {}
    for budget in BUDGETS:
        convergence[str(budget)] = {}
        for arm in ARMS:
            rows = rows_by[(budget, arm)]
            convergence[str(budget)][arm] = {
                "strehl": _curve(rows, "strehl"),
                "objective": _curve(rows, "objective"),
                "residual_rms_rad": _curve(rows, "residual_rms_rad"),
            }

    # Pre-registered classification R1/R2/R3.
    def distinguishable(p: float, dz: float) -> bool:
        return bool(p < DISTINGUISHABLE_P and abs(dz) >= DISTINGUISHABLE_DZ)

    status: dict[str, Any] = {}
    for b in ("24", "48", "96"):
        status[b] = {}
        for arm in ("B3_acjepa", "B4_ablation_no_action"):
            v = vs_b1[b][arm]
            status[b][arm] = {
                "median_diff": v["median_diff"],
                "holm_p": holm_b1[b][arm],
                "dz": v["dz"],
                "distinguishable": distinguishable(holm_b1[b][arm], v["dz"]),
                "direction": "worse" if v["median_diff"] < 0 else "better",
            }
    worse_at_96 = all(
        status["96"][a]["distinguishable"] and status["96"][a]["direction"] == "worse"
        for a in ("B3_acjepa", "B4_ablation_no_action")
    )
    gap_24 = -min(
        vs_b1["24"]["B3_acjepa"]["median_diff"], vs_b1["24"]["B4_ablation_no_action"]["median_diff"]
    )
    gap_96 = -min(
        vs_b1["96"]["B3_acjepa"]["median_diff"], vs_b1["96"]["B4_ablation_no_action"]["median_diff"]
    )
    not_dist_96 = all(
        not status["96"][a]["distinguishable"] for a in ("B3_acjepa", "B4_ablation_no_action")
    )
    if worse_at_96 and gap_96 >= 0.8 * gap_24:
        verdict = "R2"
    elif not_dist_96:
        verdict = "R1"
    else:
        verdict = "R3"
    decision = {
        "rule": {
            "distinguishable": f"Holm p < {DISTINGUISHABLE_P} and |dz| >= {DISTINGUISHABLE_DZ}",
            "R1": "96-call B3/B4 vs B1 not distinguishable",
            "R2": "96-call B3/B4 vs B1 still distinguishable worse and gap >= 80% of the 24-call gap",
            "R3": "mixed",
        },
        "status": status,
        "gap_vs_b1_24": float(gap_24),
        "gap_vs_b1_96": float(gap_96),
        "verdict": verdict,
    }

    return {
        "meta": {
            # Repo-relative when the run lives inside the checkout, so the
            # archived analysis.json does not pin one machine's absolute path.
            "root": _repo_relative(root),
            "budgets": list(BUDGETS),
            "arms": list(ARMS),
            "rows_total": int(sum(len(v) for v in rows_by.values())),
            "hashes": {
                "config": _sha256(root / "config.json") if (root / "config.json").exists() else None,
                "summary": _sha256(root / "summary.json") if (root / "summary.json").exists() else None,
            },
        },
        "per_budget": per_budget,
        "vs_b0": vs_b0,
        "holm_vs_b0": holm_b0,
        "vs_b1": vs_b1,
        "holm_vs_b1": holm_b1,
        "secondary_b3_vs_b4": secondary_b3_b4,
        "cross_budget": cross_budget,
        "holm_cross_budget": holm_cross,
        "convergence": convergence,
        "strata": strata,
        "decision": decision,
    }


def write_tables(analysis: dict[str, Any], path: Path) -> None:
    pb = analysis["per_budget"]
    lines = [
        "# 任务B预算扩展分析表",
        "",
        "统计单元为（场景，评估种子）配对；每个预算档 20 场景 × 5 种子 = 100 个配对。",
        "主指标 `ΔStrehl` 越高越好；`ΔStrehl/调用` 为诊断量，不替代主指标。",
        "",
        "## 各预算档中位 `ΔStrehl`",
        "",
        "| 预算 | B0平场 | B1成对扰动SPGD | B2随机搜索 | B3 AC-JEPA | B4无动作JEPA |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for budget in BUDGETS:
        b = str(budget)
        cells = [f"{pb[b][a]['delta_strehl']['median']:+.4f}" for a in ARMS]
        lines.append(f"| {budget} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 各预算档中位 `ΔStrehl`（正配对占比）",
        "",
        "| 预算 | B1 | B2 | B3 | B4 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for budget in BUDGETS:
        b = str(budget)
        cells = [
            f"{pb[b][a]['delta_strehl']['positive']}/{pb[b][a]['n']}" for a in ARMS[1:]
        ]
        lines.append(f"| {budget} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 预算档内：相对平场的配对检验",
        "",
        "| 预算 | 臂 | 中位差 | 非零配对 | 为正 | p | Holm p | dz |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for budget in BUDGETS:
        b = str(budget)
        for arm in ARMS[1:]:
            v = analysis["vs_b0"][b][arm]
            h = analysis["holm_vs_b0"][b][arm]
            n_nonzero = v["positive"] + v["negative"]
            lines.append(
                f"| {budget} | {SHORT[arm]} | {_fmt(v['median_diff'])} | {n_nonzero}/{v['n']} | "
                f"{v['positive']}/{v['n']} | {_p_fmt(v['p'])} | {_p_fmt(h)} | {_fmt(v['dz'], 2)} |"
            )
    lines += [
        "",
        "## 预算档内：相对 B1 的配对检验",
        "",
        "| 预算 | 臂 | 中位差 | 非零配对 | 为正 | p | Holm p | dz |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for budget in BUDGETS:
        b = str(budget)
        for arm in ("B2_random_search", "B3_acjepa", "B4_ablation_no_action"):
            v = analysis["vs_b1"][b][arm]
            h = analysis["holm_vs_b1"][b][arm]
            n_nonzero = v["positive"] + v["negative"]
            lines.append(
                f"| {budget} | {SHORT[arm]} | {_fmt(v['median_diff'])} | {n_nonzero}/{v['n']} | "
                f"{v['positive']}/{v['n']} | {_p_fmt(v['p'])} | {_p_fmt(h)} | {_fmt(v['dz'], 2)} |"
            )
    lines += [
        "",
        "## 动作条件诊断（次级，未纳入 Holm 族）：B3 − B4",
        "",
        "| 预算 | 中位差 | 为正 | p | dz |",
        "|---:|---:|---:|---:|---:|",
    ]
    for budget in BUDGETS:
        v = analysis["secondary_b3_vs_b4"][str(budget)]
        lines.append(
            f"| {budget} | {_fmt(v['median_diff'])} | {v['positive']}/{v['n']} | "
            f"{_p_fmt(v['p'])} | {_fmt(v['dz'], 2)} |"
        )
    lines += [
        "",
        "## 同一臂跨预算配对检验",
        "",
        "| 臂 | 对比 | 中位差 | 非零配对 | 为正 | p | Holm p | dz |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for name, _, _ in (("48_vs_24", 48, 24), ("96_vs_24", 96, 24), ("96_vs_48", 96, 48)):
            v = analysis["cross_budget"][arm][name]
            h = analysis["holm_cross_budget"][arm][name]
            n_nonzero = v["positive"] + v["negative"]
            lines.append(
                f"| {SHORT[arm]} | {name} | {_fmt(v['median_diff'])} | {n_nonzero}/{v['n']} | "
                f"{v['positive']}/{v['n']} | {_p_fmt(v['p'])} | {_p_fmt(h)} | {_fmt(v['dz'], 2)} |"
            )
    lines += [
        "",
        "## 调用与效率",
        "",
        "| 预算 | 臂 | 调用中位 | 调用范围 | `ΔStrehl/调用` 中位 | 单步延迟中位 ms |",
        "|---:|---|---:|---|---:|---:|",
    ]
    for budget in BUDGETS:
        b = str(budget)
        for arm in ARMS:
            e = pb[b][arm]
            c = e["calls"]
            lines.append(
                f"| {budget} | {SHORT[arm]} | {c['median']:g} | "
                f"{c['min']:g}–{c['max']:g} | "
                f"{e['delta_strehl_per_call']['median']:+.5f} | {e['per_step_latency_ms']['median']:.2f} |"
            )
    lines += [
        "",
        "## 预设判定",
        "",
        f"- 判定规则：可分辨差异 = Holm p < {DISTINGUISHABLE_P} 且 |dz| >= {DISTINGUISHABLE_DZ}。",
        f"- B3/B4 相对 B1 的中位差距（24 次）：{analysis['decision']['gap_vs_b1_24']:.4f}；"
        f"（96 次）：{analysis['decision']['gap_vs_b1_96']:.4f}。",
        f"- 预设判定结果：**{analysis['decision']['verdict']}**。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def render_figures(analysis: dict[str, Any], fig_dir: Path) -> None:
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    budgets = list(BUDGETS)
    pb = analysis["per_budget"]

    # 1. Median delta_strehl vs budget with IQR.
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(budgets))
    for arm in ARMS:
        med = [pb[str(b)][arm]["delta_strehl"]["median"] for b in budgets]
        lo = [
            pb[str(b)][arm]["delta_strehl"]["median"] - pb[str(b)][arm]["delta_strehl"]["q25"]
            for b in budgets
        ]
        hi = [
            pb[str(b)][arm]["delta_strehl"]["q75"] - pb[str(b)][arm]["delta_strehl"]["median"]
            for b in budgets
        ]
        ax.errorbar(
            x + (ARMS.index(arm) - 2) * 0.04,
            med,
            yerr=[lo, hi],
            marker="o",
            capsize=2.5,
            lw=1.4,
            color=ARM_COLORS[arm],
            label=SHORT[arm],
        )
    ax.set_xticks(x, [str(b) for b in budgets])
    ax.set_xlabel("黑箱调用预算")
    ax.set_ylabel("中位 ΔStrehl（误差棒为 IQR）")
    ax.set_title("各臂中位 ΔStrehl 随预算变化（任务B，clean 条件）")
    ax.legend(ncol=5, fontsize=7, loc="upper left")
    _save(fig, fig_dir / "budget_gain.png")

    # 2. Paired median difference vs budget.
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    contrasts = (
        ("B3_acjepa", "B1_spgd", "B3 − B1", COLORS[1]),
        ("B4_ablation_no_action", "B1_spgd", "B4 − B1", COLORS[3]),
        ("B2_random_search", "B1_spgd", "B2 − B1", COLORS[2]),
        ("B3_acjepa", "B4_ablation_no_action", "B3 − B4（次级）", COLORS[0]),
    )
    for arm_a, arm_b, label, color in contrasts:
        med = []
        for b in budgets:
            if arm_a == "B3_acjepa" and arm_b == "B4_ablation_no_action":
                v = analysis["secondary_b3_vs_b4"][str(b)]
            else:
                v = analysis["vs_b1"][str(b)][arm_a]
            med.append(v["median_diff"])
        ax.plot(x, med, marker="o", lw=1.4, color=color, label=label)
    ax.axhline(0.0, color="#6b7280", lw=0.8)
    ax.set_xticks(x, [str(b) for b in budgets])
    ax.set_xlabel("黑箱调用预算")
    ax.set_ylabel("配对中位差（ΔStrehl）")
    ax.set_title("相对 B1 的配对中位差随预算变化")
    ax.legend(fontsize=7, loc="best")
    _save(fig, fig_dir / "budget_paired_diffs.png")

    # 3. Convergence curves.
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    ax = axes[0]
    for arm in ARMS[1:]:
        curve = analysis["convergence"]["96"][arm]["strehl"]
        xs = [i for i, v in enumerate(curve) if v is not None]
        ys = [curve[i] for i in xs]
        ax.plot(xs, ys, lw=1.3, color=ARM_COLORS[arm], label=SHORT[arm])
    ax.set_title("96 次预算：逐步中位 Strehl")
    ax.set_xlabel("闭环步序号")
    ax.set_ylabel("中位 Strehl")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    for arm, ls in (("B1_spgd", "--"), ("B3_acjepa", ":")):
        for b in budgets:
            curve = analysis["convergence"][str(b)][arm]["strehl"]
            xs = [i for i, v in enumerate(curve) if v is not None]
            ys = [curve[i] for i in xs]
            if arm == "B1_spgd":
                ax.plot(xs, ys, lw=1.2, ls=ls, color=ARM_COLORS[arm], label=f"B1 {b}" if b == 96 else None)
            else:
                ax.plot(xs, ys, lw=1.2, ls=ls, color=ARM_COLORS[arm], label=f"B3 {b}" if b == 96 else None)
    ax.plot([], [], color=ARM_COLORS["B1_spgd"], lw=1.2, ls="--", label="B1 48")
    ax.plot([], [], color=ARM_COLORS["B1_spgd"], lw=1.2, ls=":", label="B1 24")
    ax.plot([], [], color=ARM_COLORS["B3_acjepa"], lw=1.2, ls="--", label="B3 48")
    ax.plot([], [], color=ARM_COLORS["B3_acjepa"], lw=1.2, ls=":", label="B3 24")
    ax.set_title("B1 与 B3：24/48/96 次调用预算下的逐步收敛")
    ax.set_xlabel("闭环步序号")
    ax.legend(fontsize=6, loc="lower right", ncol=2)
    _save(fig, fig_dir / "budget_convergence.png")

    # 4. Per-call efficiency.
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for arm in ARMS[1:]:
        vals = [pb[str(b)][arm]["delta_strehl_per_call"]["median"] for b in budgets]
        ax.plot(x, vals, marker="o", lw=1.4, color=ARM_COLORS[arm], label=SHORT[arm])
    ax.set_xticks(x, [str(b) for b in budgets])
    ax.set_xlabel("黑箱调用预算")
    ax.set_ylabel("中位 ΔStrehl / 调用")
    ax.set_title("每调用增益随预算变化（诊断量）")
    ax.legend(fontsize=7, loc="best")
    _save(fig, fig_dir / "budget_efficiency.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_REPORT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    analysis = analyze(root)
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    write_tables(analysis, out / "tables.md")
    render_figures(analysis, out / "figures")

    # Copy raw rows CSV per budget/arm for archival.
    raw_dir = out / "raw"
    for budget in BUDGETS:
        for arm in ARMS:
            src = root / str(budget) / arm / "rows.csv"
            if src.exists():
                dst = raw_dir / str(budget) / arm / "rows.csv"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
    (out / ".gitignore").write_text("!raw/**/*.csv\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "out": str(out),
                "verdict": analysis["decision"]["verdict"],
                "rows_total": analysis["meta"]["rows_total"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
