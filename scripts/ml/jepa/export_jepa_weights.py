"""Retrain the frozen JEPA arms once and export their missing weights.

The frozen 2026-12-18 runs kept only rows and summaries.  This script reruns the
frozen configuration and seed, writes the resulting modules to
``report/shape_trials/jepa_offline_supplement_20261219/weights/`` and verifies
that a fresh object rebuilt from the file reproduces the in-memory decisions.
It does not change the frozen protocol, split, metrics or budgets.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from ml.jepa.bench.arms_a import ArmsAConfig, build_arm
from ml.jepa.bench.arms_b import ArmsBConfig
from ml.jepa.bench.baselines_b import BaselinesBConfig
from ml.jepa.bench.common import DEFAULT_ROOT, resolve_device, sha256_of
from ml.jepa.bench.runner_a import ArmRunner as ArmRunnerA
from ml.jepa.bench.runner_b import ArmRunner as ArmRunnerB
from ml.jepa.bench.task_a import TaskAConfig, TaskAEnv
from ml.jepa.bench.task_b import TaskBConfig, TaskBEnv
from jepa_weight_store import load_arm, save_arm

A_ARMS = ("A4_supervised_unet", "A5_jepa_probe", "A6_jepa_world_model")
B_ARMS = ("B3_acjepa", "B4_ablation_no_action")


def _task_a_env(seed: int, manifest: dict[str, Any], device: str) -> tuple[TaskAEnv, ArmsAConfig]:
    cfg = TaskAConfig(**{**manifest["task_config"], "seed": int(seed)})
    env = TaskAEnv(cfg, device=device)
    arms_cfg = ArmsAConfig(
        **{**manifest["arms_config"], "seed": int(seed), "device": device}
    )
    return env, arms_cfg


def _task_b_env(
    seed: int, manifest: dict[str, Any], device: str, splits: dict[str, Any]
) -> tuple[TaskBEnv, ArmsBConfig, BaselinesBConfig]:
    cfg = TaskBConfig(**{**manifest["env_config"], "seed": int(seed)})
    env = TaskBEnv(cfg, device=device, splits=splits)
    arms_cfg = ArmsBConfig(**{**manifest["arms_config"], "device": device})
    base_cfg = BaselinesBConfig(**manifest["baselines_config"])
    return env, arms_cfg, base_cfg


def _verify_a(arm: Any, rebuilt: Any, env: TaskAEnv, seed: int) -> dict[str, Any]:
    rows = env.select("test", limit=2)
    out: list[dict[str, float]] = []
    for scenario in rows:
        left = arm.solve(scenario, env, seed=seed * 100003 + scenario.index)
        right = rebuilt.solve(scenario, env, seed=seed * 100003 + scenario.index)
        out.append(
            {
                "phase_max_abs": float(np.max(np.abs(left.phase - right.phase))),
                "frame_max_abs": float(np.max(np.abs(left.frame - right.frame))),
            }
        )
    return {
        "n": len(out),
        "max_phase_delta": max(r["phase_max_abs"] for r in out),
        "max_frame_delta": max(r["frame_max_abs"] for r in out),
    }


def _verify_b(arm: Any, rebuilt: Any, env: TaskBEnv, seed: int) -> dict[str, Any]:
    rows = env.select("test", limit=2)
    out: list[dict[str, float]] = []
    for scenario in rows:
        left = arm.solve(scenario, env, seed=seed * 100003 + scenario.index)
        # ``solve`` opens a fresh episode on each call.  Rewind the counter so the
        # rebuilt arm sees the *same* disturbance realization as the source arm.
        episode = int(env.episode)
        env._resets = episode - 1
        right = rebuilt.solve(scenario, env, seed=seed * 100003 + scenario.index)
        out.append(
            {
                "volts_max_abs": float(np.max(np.abs(left.volts - right.volts))),
                "objective_max_abs": float(
                    abs(float(left.info.get("best_objective", 0.0)) - float(right.info.get("best_objective", 0.0)))
                ),
            }
        )
    return {
        "n": len(out),
        "max_volts_delta": max(r["volts_max_abs"] for r in out),
        "max_objective_delta": max(r["objective_max_abs"] for r in out),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--a-seed", type=int, default=0, help="frozen task A run seed")
    ap.add_argument("--b-seed", type=int, default=0, help="frozen task B run seed")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("report/shape_trials/jepa_offline_supplement_20261219/weights"),
    )
    ap.add_argument("--only", choices=["a", "b", "all"], default="all")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "purpose": "frozen-weight export and reload verification",
        "seed": int(args.seed),
        "device": device,
        "weights": [],
        "verifications": {},
    }

    if args.only in ("a", "all"):
        run = DEFAULT_ROOT / f"task_a_arms_seed{args.a_seed}_full"
        src = json.loads((run / "config.json").read_text(encoding="utf-8"))
        env, cfg = _task_a_env(args.a_seed, src, device)
        for name in A_ARMS:
            started = time.perf_counter()
            arm = build_arm(name, cfg)
            arm.prepare(env, seed=int(args.seed))
            path = out / f"{name}_seed{args.seed}.bin"
            manifest["weights"].append(save_arm(arm, cfg, env, path, seed=args.seed))
            rebuilt = load_arm(path, cfg, env)
            manifest["verifications"][name] = _verify_a(arm, rebuilt, env, int(args.seed))
            logger.info(
                "{}: exported in {:.1f}s, reload delta {:.3g}",
                name,
                time.perf_counter() - started,
                manifest["verifications"][name]["max_frame_delta"],
            )
            del arm, rebuilt
            if device == "cuda":
                torch.cuda.empty_cache()

    if args.only in ("b", "all"):
        run = DEFAULT_ROOT / f"task_b_seed{args.b_seed}_rerun"
        src = json.loads((run / "config.json").read_text(encoding="utf-8"))
        splits = json.loads((DEFAULT_ROOT / "task_b_data" / "splits.json").read_text(encoding="utf-8"))
        env, cfg, _ = _task_b_env(args.b_seed, src, device, splits)
        from ml.jepa.bench.arms_b import AcJepaArm, NoActionAblationArm

        pool = {"B3_acjepa": AcJepaArm, "B4_ablation_no_action": NoActionAblationArm}
        for name in B_ARMS:
            started = time.perf_counter()
            arm = pool[name](cfg)
            arm.prepare(env, seed=int(args.seed))
            path = out / f"{name}_seed{args.seed}.bin"
            manifest["weights"].append(save_arm(arm, cfg, env, path, seed=args.seed))
            rebuilt = load_arm(path, cfg, env)
            manifest["verifications"][name] = _verify_b(arm, rebuilt, env, int(args.seed))
            logger.info(
                "{}: exported in {:.1f}s, reload volts delta {:.3g}",
                name,
                time.perf_counter() - started,
                manifest["verifications"][name]["max_volts_delta"],
            )
            del arm, rebuilt
            if device == "cuda":
                torch.cuda.empty_cache()

    manifest_path = out / f"manifest_seed{args.seed}.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        merged_weights = {w["arm"]: w for w in old.get("weights", [])}
        for w in manifest["weights"]:
            merged_weights[w["arm"]] = w
        manifest["weights"] = [merged_weights[k] for k in sorted(merged_weights)]
        merged_ver = dict(old.get("verifications", {}))
        merged_ver.update(manifest["verifications"])
        manifest["verifications"] = merged_ver
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest["verifications"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
