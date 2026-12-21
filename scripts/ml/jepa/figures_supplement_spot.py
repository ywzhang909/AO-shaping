"""Render Task-B supplement spot/phase figures from a recomputed frozen run.

Why a recomputation
-------------------
The frozen supplement stores only scalar rows (``rows.json`` / ``traces.json``),
no phases and no far fields, so a literal replay of a stored arm trajectory is
impossible.  This script therefore re-runs the frozen supplement along its own
ordered path -- one env per condition, every arm in ``ARM_ORDER``, every test
scenario in ``env.select("test")`` order -- and, for one selected scenario per
arm, captures the far-field frame after that arm's final command.

The episode counter is what keys each scenario's screen, and it advances once
per fresh episode, so the arm order matters: re-running a single arm in
isolation would land on a different screen than the archived run.  Walking the
ordered prefix is what makes the recomputed Strehl comparable, and it is
checked: the recomputed start/final Strehl of every traversed episode is
compared with the archived ``rows.json`` (atol 1e-9), and a mismatch aborts the
figure instead of drawing a different result.

No number in the figure text is hand-written: titles carry the recomputed
Strehl and the archived Delta-Strehl read from ``rows.json``.

Usage
-----
    $env:PYTHONPATH='src'
    .venv\\Scripts\\python.exe scripts/ml/jepa/figures_supplement_spot.py \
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

from supplement_task_b_disturbances import (  # noqa: E402
    ARM_ORDER,
    DEFAULT_OUT,
    EXPECTED_SPLIT_SHA,
    FROZEN_CONFIG,
    MANIFEST_PATH,
    SPLITS_PATH,
    _filter_dataclass_fields,
    _sha256_file,
    build_arm,
    build_env,
)
from ml.jepa.bench.arms_b import ArmsBConfig  # noqa: E402
from ml.jepa.bench.baselines_b import BaselinesBConfig  # noqa: E402

ATOL = 1e-9
# One drawn scenario per arm: the arm's own strongest clean scenario (largest
# archived Delta-Strehl) so each panel shows the arm at its best.
SELECT = {
    "clean": {
        "B0_flat": "disc_dynamic_000",
        "B1_spgd": "ring_static_000",
        "B2_random_search": "ring_static_004",
        "B3_acjepa": "disc_dynamic_003",
        "B4_ablation_no_action": "disc_dynamic_006",
    },
}
LABEL = {
    "B0_flat": "B0 flat",
    "B1_spgd": "B1 SPGD",
    "B2_random_search": "B2 random search",
    "B3_acjepa": "B3 AC-JEPA",
    "B4_ablation_no_action": "B4 no-action ablation",
}


def _archived(condition: str) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        arm: {r["key"]: r for r in json.loads(
            (DEFAULT_OUT / condition / arm / "rows.json").read_text(encoding="utf-8"))}
        for arm in ARM_ORDER
    }


def _load_frozen() -> tuple[ArmsBConfig, BaselinesBConfig, dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    weights: dict[str, dict[str, Any]] = {}
    for w in manifest.get("weights", []):
        if w.get("arm") not in ("B3_acjepa", "B4_ablation_no_action"):
            continue
        p = ROOT / str(w["path"])
        actual = _sha256_file(p)
        if actual != w["sha256"]:
            raise RuntimeError(f"weight sha mismatch for {w['arm']}")
        if w.get("split_sha256") != EXPECTED_SPLIT_SHA:
            raise RuntimeError(f"weight {w['arm']} split sha mismatch")
        weights[str(w["arm"])] = {
            "name": str(w["arm"]),
            "abs_path": str(p),
            "relative_path": str(p.relative_to(ROOT)),
            "sha256": actual,
            "manifest_sha256": w["sha256"],
            "manifest_split_sha256": w["split_sha256"],
            "bytes": int(w["bytes"]),
        }
    arms_cfg = ArmsBConfig(
        **_filter_dataclass_fields(ArmsBConfig, {**frozen["arms_config"], "device": "cuda"})
    )
    baseline_cfg = BaselinesBConfig(
        **_filter_dataclass_fields(BaselinesBConfig, frozen["baselines_config"])
    )
    return arms_cfg, baseline_cfg, frozen["env_config"], splits, weights


def _walk_condition(
    condition: str,
    *, arms_cfg: ArmsBConfig, baseline_cfg: BaselinesBConfig,
    env_config: dict[str, Any], splits: dict[str, Any], weights: dict[str, Any],
    archived: dict[str, dict[str, dict[str, Any]]], want: dict[str, str],
) -> list[dict[str, Any]]:
    """Re-run the condition in canonical order, capturing the wanted episodes."""
    env = build_env(condition, env_config, device="cuda", splits=splits, seed=0)
    if env.split_sha256() != EXPECTED_SPLIT_SHA:
        raise RuntimeError("split sha mismatch: not the archived split")
    scenarios = env.select("test")
    is_dynamic = hasattr(env, "set_screen_cursor")
    captured: dict[str, dict[str, Any]] = {}

    for arm_name in ARM_ORDER:
        if arm_name in ("B3_acjepa", "B4_ablation_no_action"):
            from jepa_weight_store import load_arm
            arm = load_arm(Path(weights[arm_name]["abs_path"]), arms_cfg, env)
        else:
            arm = build_arm(
                arm_name, baseline_cfg=baseline_cfg, arms_cfg=arms_cfg,
                weight_arms=weights, env=env,
            )
        arm.prepare(env, seed=0)
        for scenario in scenarios:
            result = arm.solve(scenario, env, seed=0 * 100003 + int(scenario.index))
            episode = int(env.episode)
            start_obs = result.history[0]

            env.reset(scenario, episode=episode)
            if is_dynamic:
                env.set_screen_cursor(0)
            start_strehl = float(env.score()["strehl"])
            last = result.history[-1]
            if is_dynamic:
                env.set_screen_cursor(int(last.step))
            final_volts = np.asarray(result.volts, dtype=np.float64)
            env.set_volts(final_volts)
            if not np.allclose(env.volts, final_volts, atol=1e-6):
                raise RuntimeError(f"{condition}/{arm_name}/{scenario.key}: clipped command")
            score = env.score()

            row = archived[arm_name][scenario.key]
            got = (start_strehl, float(score["strehl"]), float(start_obs.objective))
            want3 = (
                float(row["start_strehl"]), float(row["strehl"]), float(row["start_objective"]),
            )
            if max(abs(a - b) for a, b in zip(got, want3)) > ATOL:
                raise RuntimeError(
                    f"{condition}/{arm_name}/{scenario.key}: recomputed {got} != archived {want3}"
                )
            if want.get(arm_name) != scenario.key:
                continue

            frame = np.asarray(env.frames(noise=True), dtype=np.float64)
            if frame.ndim == 3:
                frame = frame[0]
            captured[arm_name] = {
                "frame": frame,
                "truth": np.asarray(env.truth(), dtype=np.float64),
                "key": scenario.key,
                "arm": arm_name,
                "start_strehl": got[0],
                "strehl": got[1],
                "delta": float(row["delta_strehl"]),
                "rms": float(row["residual_rms_rad"]),
            }
            logger.info(
                "captured {}/{}: Strehl {:.4f} -> {:.4f} (archived match)",
                condition, arm_name, got[0], got[1],
            )
    return [captured[a] for a in ARM_ORDER if a in captured]


def _draw(condition: str, runs: list[dict[str, Any]], out: Path) -> Path:
    fig, axes = plt.subplots(2, len(runs), figsize=(3.1 * len(runs), 6.9))
    for col, r in enumerate(runs):
        top, bot = axes[0, col], axes[1, col]
        top.imshow(r["frame"], cmap="inferno")
        top.set_title(
            f"{LABEL[r['arm']]}\nStrehl {r['start_strehl']:.3f} \u2192 {r['strehl']:.3f}"
            f"  (\u0394Strehl {r['delta']:+.4f})",
            fontsize=9,
        )
        if col == 0:
            top.set_ylabel("frozen far field (noisy frame)")
        top.set_xticks([])
        top.set_yticks([])
        bot.imshow(r["truth"], cmap="RdBu_r", vmin=-np.pi, vmax=np.pi)
        bot.set_xlabel(f"RMS {r['rms']:.3f} rad \u00b7 {r['key']}", fontsize=8)
        if col == 0:
            bot.set_ylabel("injected phase (rad)")
        bot.set_xticks([])
        bot.set_yticks([])
    fig.suptitle(
        f"Task B \u00b7 condition: {condition} \u00b7 frozen 64\u00d764 detector window "
        "\u00b7 every panel re-verified against archived rows (atol 1e-9)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.4)
    path = out / f"task_b_supplement_spot_{condition}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(
        ROOT / "report" / "shape_trials" / "jepa_offline_supplement_20261219" / "figures"
    ))
    args = parser.parse_args(argv)
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} {message}", level="INFO")

    arms_cfg, baseline_cfg, env_config, splits, weights = _load_frozen()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for condition, want in SELECT.items():
        runs = _walk_condition(
            condition, arms_cfg=arms_cfg, baseline_cfg=baseline_cfg,
            env_config=env_config, splits=splits, weights=weights,
            archived=_archived(condition), want=want,
        )
        if len(runs) != len(want):
            raise RuntimeError(f"{condition}: captured {len(runs)} of {len(want)} panels")
        written = _draw(condition, runs, out).resolve()
        try:
            shown = written.relative_to(ROOT.resolve())
        except ValueError:
            shown = written
        logger.info("wrote {}", shown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
