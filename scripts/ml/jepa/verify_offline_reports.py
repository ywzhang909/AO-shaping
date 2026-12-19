"""Independent verification artefacts for the frozen JEPA offline reports.

This script is report-layer only: it reads the already frozen row products under
``data/debug/jepa``, recomputes the headline statistics with the same pairings
as ``scripts/ml/jepa/compare_arms.py``, and writes a JSON evidence file plus
figures into ``report/shape_trials/jepa_offline_verification_20261219``.

Nothing here changes data generation, arms, metrics, thresholds or the frozen
protocol, so no experiment needs to be rerun.  The physics figures call the
existing frozen twins (``TaskAEnv`` / ``TaskBEnv``) in read-only evaluation mode
and never touch a physical device.

Example::

    .venv/Scripts/python.exe scripts/ml/jepa/verify_offline_reports.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from ml.jepa.bench.task_a import TaskAConfig, TaskAEnv
from ml.jepa.bench.task_b import TaskBEnv

ROOT = Path("data/debug/jepa")
OUT = Path("report/shape_trials/jepa_offline_verification_20261219")
A_LEARN = (
    "A4_supervised_unet",
    "A5_jepa_probe",
    "A6_jepa_world_model",
    "A6_ablate_ema",
    "A6_ablate_action",
    "A6_ablate_physical_prior",
)
B_ARMS = (
    "B0_flat",
    "B1_spgd",
    "B2_random_search",
    "B3_acjepa",
    "B4_ablation_no_action",
)
A_FIGURES = ("headline_arms.png", "paired_vs_baseline.png", "per_family.png")
A_METRICS = ("shape_sum_delta", "pib_term", "uniformity", "correlation", "efficiency")


def _paired(x: list[float], y: list[float]) -> dict[str, float | int]:
    """Per-pair difference x-y: median, mean, wins, two-sided Wilcoxon p, dz."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    p = float(wilcoxon(diff, alternative="two-sided").pvalue)
    dz = float(diff.mean() / (diff.std(ddof=1) + 1e-30))
    return {
        "median": float(np.median(diff)),
        "mean": float(diff.mean()),
        "wins": int((diff > 0).sum()),
        "n": int(len(diff)),
        "p_two_sided": p,
        "cohens_dz": dz,
    }


def load_task_a(root: Path) -> tuple[dict[str, dict[int, dict[str, float]]], dict[str, Any]]:
    """Return per-scenario, per-arm A metrics (five seeds averaged per scenario)."""
    baseline_file = root / "task_a_baseline_frozen" / "baseline_metrics.json"
    payload = json.loads(baseline_file.read_text(encoding="utf-8"))
    arms: dict[str, dict[int, dict[str, float]]] = {}
    for arm in ("A0_flat_x", "A2_spgd_20", "A3_teacher300"):
        arms[arm] = {
            int(r["scenario"]): {k: float(r[k]) for k in A_METRICS}
            for r in payload["arms"][arm]["rows"]
        }
    for arm in A_LEARN:
        by_scenario: dict[int, list[dict[str, Any]]] = {}
        for seed in range(5):
            data = json.loads((root / f"task_a_arms_seed{seed}_full" / arm / "rows.json").read_text(encoding="utf-8"))
            for row in data["rows"]:
                by_scenario.setdefault(int(row["scenario"]), []).append(row)
        arms[arm] = {
            index: {k: float(np.mean([r[k] for r in rows])) for k in A_METRICS}
            for index, rows in by_scenario.items()
        }
    return arms, payload


def load_task_b(root: Path, prefix: str) -> dict[str, list[dict[str, Any]]]:
    arms: dict[str, list[dict[str, Any]]] = {}
    for arm in B_ARMS:
        rows: list[dict[str, Any]] = []
        for seed in range(5):
            path = root / f"task_b_seed{seed}_{prefix}" / arm / "rows.json"
            rows.extend(json.loads(path.read_text(encoding="utf-8")))
        arms[arm] = rows
    return arms


def metric_a(arms: dict[str, dict[int, dict[str, float]]]) -> dict[str, Any]:
    keys = sorted(arms["A0_flat_x"])
    per_arm = {
        arm: {
            "median": float(np.median([arms[arm][k]["shape_sum_delta"] for k in keys])),
            "mean": float(np.mean([arms[arm][k]["shape_sum_delta"] for k in keys])),
        }
        for arm in arms
    }
    comparisons: dict[str, Any] = {}
    for arm in A_LEARN:
        for ref in ("A0_flat_x", "A2_spgd_20", "A3_teacher300"):
            comparisons[f"{arm} vs {ref}"] = _paired(
                [arms[arm][k]["shape_sum_delta"] for k in keys],
                [arms[ref][k]["shape_sum_delta"] for k in keys],
            )
    for arm in ("A6_ablate_ema", "A6_ablate_action", "A6_ablate_physical_prior"):
        comparisons[f"{arm} vs A6_jepa_world_model"] = _paired(
            [arms[arm][k]["shape_sum_delta"] for k in keys],
            [arms["A6_jepa_world_model"][k]["shape_sum_delta"] for k in keys],
        )
    return {"n_scenarios": len(keys), "per_arm": per_arm, "comparisons": comparisons}


def metric_b(arms: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    by_arm: dict[str, dict[int | tuple[int, int], dict[str, Any]]] = {}
    for arm, rows in arms.items():
        for seed in range(5):
            for row in rows[seed * 20 : (seed + 1) * 20]:
                row = dict(row)
                row["_seed"] = seed
                by_arm.setdefault(arm, {})[(int(row["scenario"]), seed)] = row
    summary: dict[str, Any] = {}
    for arm, rows in arms.items():
        ds = np.asarray([r["delta_strehl"] for r in rows], dtype=np.float64)
        dg = np.asarray([r["final_objective"] - r["start_objective"] for r in rows], dtype=np.float64)
        summary[arm] = {
            "n": len(rows),
            "median_delta_strehl": float(np.median(ds)),
            "delta_strehl_positive": int((ds > 0).sum()),
            "mean_strehl": float(np.mean([r["strehl"] for r in rows])),
            "median_objective_gain": float(np.median(dg)),
            "objective_gain_strict_positive": int((dg > 0).sum()),
            "objective_gain_non_negative": int((dg >= 0).sum()),
            "mean_calls": float(np.mean([r["calls"] for r in rows])),
        }
    comparisons: dict[str, Any] = {}
    if "B0_flat" in by_arm:
        for arm in B_ARMS[1:]:
            if arm in by_arm:
                comparisons[f"{arm} vs B0_flat"] = _paired(
                    [by_arm[arm][k]["delta_strehl"] for k in by_arm[arm]],
                    [by_arm["B0_flat"][k]["delta_strehl"] for k in by_arm[arm]],
                )
        if "B1_spgd" in by_arm:
            for arm in B_ARMS[2:]:
                if arm in by_arm:
                    comparisons[f"B1_spgd vs {arm}"] = _paired(
                        [by_arm["B1_spgd"][k]["delta_strehl"] for k in by_arm[arm]],
                        [by_arm[arm][k]["delta_strehl"] for k in by_arm[arm]],
                    )
    return {"per_arm": summary, "comparisons": comparisons}


def task_a_summary_figure(metrics: dict[str, Any], figures: Path) -> None:
    """Medians and flat-vs-teacher paired differences for the reported arms."""
    per_arm = metrics["per_arm"]
    order = (
        "A0_flat_x",
        "A4_supervised_unet",
        "A5_jepa_probe",
        "A6_jepa_world_model",
        "A6_ablate_ema",
        "A6_ablate_action",
        "A6_ablate_physical_prior",
        "A2_spgd_20",
        "A3_teacher300",
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    values = [per_arm[arm]["median"] for arm in order]
    axes[0].bar(range(len(order)), values, color="#4c78a8")
    axes[0].set_xticks(range(len(order)), [a.replace("A", "A") for a in order], rotation=45, ha="right")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylabel("median shape_sum_delta (higher is better; 0 = target)")
    axes[0].set_title("Task A: arm medians on 36 frozen scenarios")
    axes[0].grid(axis="y", alpha=0.3)

    pairs = (
        "A4_supervised_unet vs A0_flat_x",
        "A5_jepa_probe vs A0_flat_x",
        "A6_jepa_world_model vs A0_flat_x",
        "A6_ablate_physical_prior vs A0_flat_x",
        "A4_supervised_unet vs A3_teacher300",
        "A6_jepa_world_model vs A3_teacher300",
    )
    diffs = [metrics["comparisons"][p]["median"] for p in pairs]
    axes[1].bar(range(len(pairs)), diffs, color="#e45756")
    axes[1].set_xticks(range(len(pairs)), [p.replace(" vs ", "\nvs ") for p in pairs], rotation=20, ha="right")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_ylabel("paired median difference (higher is better)")
    axes[1].set_title("Task A: learning arms vs flat / teacher")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "task_a_verification_summary.png", dpi=140)
    plt.close(fig)


def task_b_summary_figure(metrics: dict[str, Any], figures: Path) -> None:
    """Task B per-arm ΔStrehl and objective gain, with strict tie accounting."""
    per_arm = metrics["per_arm"]
    order = ("B0_flat", "B1_spgd", "B2_random_search", "B3_acjepa", "B4_ablation_no_action")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ds = [per_arm[a]["median_delta_strehl"] for a in order]
    axes[0].bar(range(len(order)), ds, color="#54a24b")
    axes[0].set_xticks(range(len(order)), order, rotation=20, ha="right")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylabel("median ΔStrehl")
    axes[0].set_title("Task B: 100 paired test episodes")
    axes[0].grid(axis="y", alpha=0.3)
    gains = [per_arm[a]["median_objective_gain"] for a in order]
    axes[1].bar(range(len(order)), gains, color="#f58518")
    axes[1].set_xticks(range(len(order)), order, rotation=20, ha="right")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_ylabel("median objective gain")
    axes[1].set_title("Task B: objective gain (96 strict + 2 ties for B1)")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "task_b_verification_summary.png", dpi=140)
    plt.close(fig)


def task_a_typical(root: Path, out_dir: Path) -> None:
    """Target / teacher phase / teacher far field / flat far field from train labels."""
    label_path = root / "task_a_data" / "labels_seed0.npz"
    env = TaskAEnv(replace(TaskAConfig(), seed=0), device="cpu")
    rows = [s for s in env.scenarios if s.split == "train"]
    positions = {s.index: i for i, s in enumerate(rows)}
    selected = [next(s for s in rows if s.family == family) for family in ("square", "ring", "triangle")]
    flat = env.frames(np.zeros((len(selected), 128, 128), dtype=np.float32)).detach().cpu().numpy()[:, 0]
    with np.load(label_path, mmap_mode="r") as labels:
        fig, axes = plt.subplots(3, 4, figsize=(12, 8))
        for row, (scenario, flat_frame) in enumerate(zip(selected, flat)):
            pos = positions[scenario.index]
            images = (scenario.target, labels["phases"][pos], labels["intensities"][pos], flat_frame)
            titles = ("target mask", "teacher phase (rad)", "teacher far field", "flat far field")
            for col, (image, title) in enumerate(zip(images, titles)):
                axis = axes[row, col]
                if col == 1:
                    axis.imshow(image, cmap="RdBu_r", vmin=-np.pi, vmax=np.pi)
                elif col in (2, 3):
                    axis.imshow(image / max(float(image.sum()), 1e-12))
                else:
                    axis.imshow(image)
                axis.set_title(f"{scenario.family}: {title}" if row == 0 else title)
                axis.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / "task_a_typical_spot_phase.png", dpi=140)
        plt.close(fig)


def task_b_typical(root: Path, out_dir: Path) -> None:
    """One frozen test episode: target, disturbed far field, injected phase."""
    table = json.loads((root / "task_b_data" / "splits.json").read_text(encoding="utf-8"))
    env = TaskBEnv(device="cpu", splits=table)
    scenario = next(s for s in env.scenarios if s.split == "test")
    observation = env.reset(scenario, episode=0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for axis, image, title in zip(
        axes,
        (env.target, observation.frame[0], env.truth()),
        ("target PIB region", "disturbed far field (0 V)", "injected phase (rad, truth)"),
    ):
        axis.imshow(image, cmap="RdBu_r" if "phase" in title else "inferno")
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"frozen test scenario {scenario.key} ({scenario.tier})")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "task_b_typical_spot_phase.png", dpi=140)
    plt.close(fig)


def task_b_convergence(arms: dict[str, list[dict[str, Any]]], out_dir: Path) -> dict[str, Any]:
    """Cumulative Strehl>=0.75 hit fraction versus paid black-box calls."""
    budget = np.arange(1, 26)
    hits: dict[str, Any] = {}
    fig, axis = plt.subplots(figsize=(7, 4.6))
    for arm, rows in arms.items():
        first = np.asarray([r.get("iters_to_strehl_0.75") for r in rows], dtype=object)
        reached = np.asarray([v if v is not None else np.inf for v in first], dtype=np.float64)
        curve = [float((reached <= step).mean()) for step in budget]
        hits[arm] = {"reached": int(np.isfinite(reached).sum()), "curve": curve}
        if arm != "B0_flat":
            axis.plot(budget, curve, marker="o", markersize=3, label=arm)
    axis.set_xlabel("budgeted black-box calls")
    axis.set_ylabel("fraction of pairs with Strehl >= 0.75")
    axis.set_ylim(0, 0.25)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "task_b_convergence.png", dpi=140)
    plt.close(fig)
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT), help="frozen JEPA product root")
    parser.add_argument("--out", default=str(OUT), help="verification report asset directory")
    args = parser.parse_args()
    root, out_dir = Path(args.root), Path(args.out)
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    arms_a, _ = load_task_a(root)
    arms_b = load_task_b(root, "rerun")
    arms_b_early = load_task_b(root, "full")
    evidence: dict[str, Any] = {
        "source_root": str(root),
        "task_a": metric_a(arms_a),
        "task_b": metric_b(arms_b),
        "task_b_early_coordinate_descent": {
            arm: metric_b({arm: arms_b_early[arm]})["per_arm"][arm]
            for arm in ("B1_spgd",)
        },
    }
    evidence["task_b"]["convergence_strehl_0.75"] = task_b_convergence(arms_b, out_dir)
    task_a_summary_figure(evidence["task_a"], figures)
    task_b_summary_figure(evidence["task_b"], figures)
    for name in A_FIGURES:
        source = root / "task_a_figures" / name
        if source.exists():
            shutil.copy2(source, figures / f"task_a_{name}")
    task_a_typical(root, out_dir)
    task_b_typical(root, out_dir)
    (out_dir / "verification_metrics.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"verification evidence written to {out_dir}")


if __name__ == "__main__":
    main()
