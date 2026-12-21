"""Render the Task-A supplement far-field sequence of the A6 closed loop.

Why only A6
-----------
The frozen Task-A supplement stores scalar rows and a per-call trace, no phases
and no images, so nothing can be replayed literally.  What the trace does record
is how many far-field evaluations each arm spent: A4 (supervised U-Net) and A5
(I-JEPA probe) call ``env.frames`` once per scenario -- a single shot, no
sequence -- while A6 (action-conditioned world model) runs a closed loop whose
``shape_sum_delta`` / ``objective`` are logged per step.  A sequence therefore
exists only for A6.

This script re-runs the frozen supplement along the same path for A6 (frozen
config, frozen weights, per-scenario ``reset_scenario`` + ``arm.solve`` with the
archived arm seed) and hooks the environment's trace recorder so that every
frame A6 actually evaluates is kept with its exact phase.  Each step is then
compared with the archived trace (``shape_sum_delta``, ``objective``, atol
1e-6) and a mismatch aborts, so the drawn sequence is the archived one.

Every number in the figure text comes from the archived trace or the recomputed
frame; nothing is hand-written.

Usage
-----
    $env:PYTHONPATH='src'
    .venv\\Scripts\\python.exe scripts/ml/jepa/figures_supplement_task_a_loop.py \\
        --out report/shape_trials/jepa_offline_supplement_20261219/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
HERE = Path(__file__).resolve().parent
for _p in (str(SRC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

from supplement_task_a_disturbances import (  # noqa: E402
    CONDITIONS,
    DEFAULT_CONFIG,
    DEFAULT_OUT,
    DEFAULT_WEIGHTS_MANIFEST,
    DisturbedTaskAEnv,
    load_frozen_setup,
)
from jepa_weight_store import load_arm  # noqa: E402

ARM = "A6_jepa_world_model"
ATOL = 1e-6
SHOWN = (
    ("clean", "无扰动"),
    ("aberration_mild", "静态像差·轻度"),
    ("aberration_strong", "静态像差·强"),
    ("exposure_noise", "曝光噪声"),
    ("dynamic_screen", "动态换屏"),
    ("unseen_aberration", "未见像差"),
)
N_PANELS = 6


def _archived(condition: str) -> dict[int, dict[str, Any]]:
    doc = json.loads((DEFAULT_OUT / condition / ARM / "rows.json").read_text(encoding="utf-8"))
    return {int(r["scenario"]): r for r in doc["rows"]}


def _pick_scenario(rows: dict[int, dict[str, Any]]) -> int:
    """Archive-selected: the scenario whose final ``shape_sum_delta`` is largest."""
    return max(rows, key=lambda k: float(rows[k]["shape_sum_delta"]))


def _capture(env: DisturbedTaskAEnv, arm: Any, scenario: Any, row: dict[str, Any]) -> list[dict[str, Any]]:
    """Run ``arm.solve`` and keep (frame, phase, archived score) of every logged step."""
    frames: list[np.ndarray] = []
    orig = env._record

    def hook(p, out, *, call_index, stage, meta, forward_wall_s):
        frames.append(np.asarray(out.detach().float().cpu().numpy()[0, 0]))
        orig(p, out, call_index=call_index, stage=stage, meta=meta,
             forward_wall_s=forward_wall_s)

    env._record = hook  # type: ignore[method-assign]
    try:
        arm.solve(scenario, env, seed=int(scenario.index))
    finally:
        env._record = orig  # type: ignore[method-assign]
    trace = env.trace_entries()
    ref = row["trace"]
    if len(frames) != len(trace) or len(trace) != len(ref):
        raise RuntimeError(
            f"{scenario.key}: frames={len(frames)} trace={len(trace)} archived={len(ref)}"
        )
    steps: list[dict[str, Any]] = []
    for frame, got, want in zip(frames, trace, ref):
        for key in ("shape_sum_delta", "objective"):
            if abs(float(got[key]) - float(want[key])) > ATOL:
                raise RuntimeError(
                    f"{scenario.key} step {got['step']}: {key}={got[key]} != archived {want[key]}"
                )
        steps.append({
            "frame": frame,
            "delta": float(want["shape_sum_delta"]),
            "objective": float(want["objective"]),
            "call_index": int(want["call_index"]),
            "exposure_ms": float(want["exposure_ms"]),
        })
    return steps


def _draw(panels: list[dict[str, Any]], out: Path) -> Path:
    fig, axes = plt.subplots(len(panels), N_PANELS, figsize=(2.45 * N_PANELS, 2.0 * len(panels)))
    axes = np.atleast_2d(axes)
    for r, panel in enumerate(panels):
        steps = panel["steps"]
        vmax = max(float(s["frame"].max()) for s in steps) * 1.15
        # Evenly spaced in time, with the arm's own best step pinned so the
        # adopted accept is always visible; never the same step twice.
        idx = list(np.unique(np.linspace(0, len(steps) - 1, N_PANELS).round().astype(int)))
        best = int(panel["best"])
        if best not in idx:
            near = int(np.argmin([abs(int(i) - best) for i in idx]))
            idx[near] = best
        idx = sorted(set(int(i) for i in idx))
        for c in range(N_PANELS):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c >= len(idx):
                ax.axis("off")
                continue
            s = steps[int(idx[c])]
            img = s["frame"]
            # One colour scale per row: with a per-frame vmax the +50x brighter
            # exposure-noise frames wash out the very difference they should show.
            ax.imshow(img, cmap="inferno", vmin=0.0, vmax=vmax)
            mark = " \u2605" if int(idx[c]) == int(panel["best"]) else ""
            ax.set_title(
                f"第{int(idx[c]) + 1}步{mark}\n\u0394目标函数 {s['objective']:+.4f}",
                fontsize=8,
            )
            if c == 0:
                ax.set_ylabel(panel["label"], fontsize=9)
    fig.suptitle(
        "任务A·A6动作条件化世界模型闭环：各次评价所得远场光斑"
        "（冻结配置、权重与划分重跑；逐步与存档一致，atol 1e-6；\u2605为采纳的最优步）",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6)
    path = out / "task_a_a6_loop_sequence.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(
        ROOT / "report" / "shape_trials" / "jepa_offline_supplement_20261219" / "figures"))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--weights-manifest", default=str(DEFAULT_WEIGHTS_MANIFEST))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} {message}", level="INFO")

    frozen = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else frozen.get("seed", 0))
    task_cfg, arms_cfg, frozen_meta, weights = load_frozen_setup(
        Path(args.config), Path(args.weights_manifest), seed=seed, device=args.device
    )
    env = DisturbedTaskAEnv(task_cfg, device=args.device, seed=seed)
    if env.split_sha256() != frozen_meta["frozen_split_sha256"]:
        raise RuntimeError("split_sha256 drift: not the archived split")
    env.set_condition("clean")  # scenes are built before any condition is used
    by_index = {int(s.index): s for s in env.select("test")}
    arm = load_arm(Path(weights[ARM]["path"]), arms_cfg, env)

    panels: list[dict[str, Any]] = []
    for condition, label in SHOWN:
        rows = _archived(condition)
        key = _pick_scenario(rows)
        scenario = by_index[key]
        env.set_condition(condition)
        env.reset_scenario(scenario, arm_name=ARM)
        steps = _capture(env, arm, scenario, rows[key])
        logger.info(
            "{}/{}: scenario {} ({}), {} steps, delta {:+.4f} -> {:+.4f}",
            condition, ARM, key, scenario.family, len(steps),
            steps[0]["delta"], steps[-1]["delta"],
        )
        best = int(np.argmax([s["delta"] for s in steps]))
        panels.append({"condition": condition, "label": f"{label}\n场景 {key}",
                       "steps": steps, "best": best})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = _draw(panels, out).resolve()
    try:
        shown = written.relative_to(ROOT.resolve())
    except ValueError:
        shown = written
    logger.info("wrote {}", shown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
