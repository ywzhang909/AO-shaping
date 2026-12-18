"""Offline data generation for the frozen JEPA experiment (task A).

Writes two kinds of assets under ``data/debug/jepa/task_a_data/``:

* ``splits.json`` -- the frozen scenario table for every seed, including the
  ``split_of`` cell assignment, the actual (possibly grown) target geometry and
  the ``split_sha256`` each arm run must carry in its record;
* ``labels_seed<K>.npz`` -- the teacher phase / intensity labels for the
  train/val scenarios of seed ``K``.

The teacher itself is :class:`ml.sim2f.Teacher` with ``TeacherConfig(iters=300)``;
this script only orchestrates calls to it.  The optimiser is deterministic
(Adam, no sampling), so evaluating the *same* target in two processes produces
the same label, which lets the label generation be split across workers without
changing any label.  The reported per-label cost is therefore the serial
equivalent; the wall clock is the parallel one.

The detector-noise seed is part of the pairing key, so the scenarios, not the
labels, carry the observation noise.  ``task_a.TaskAEnv.observe`` is the single
observation contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ml.jepa.bench.common import DEFAULT_ROOT, resolve_device, sha256_of, write_json
from ml.jepa.bench.task_a import TaskAEnv, TaskAConfig, split_of
from ml.sim2f.config import Sim2fConfig, TeacherConfig
from ml.sim2f.optics import Sim2f
from ml.sim2f.teacher import Teacher

DEFAULT_DATA_DIR = DEFAULT_ROOT / "task_a_data"


def build_env(seed: int, device: str) -> TaskAEnv:
    return TaskAEnv(replace(TaskAConfig(), seed=seed), device=device)


def _scenario_row(scenario) -> dict:
    return {
        "index": int(scenario.index),
        "family": scenario.family,
        "size_tier": scenario.size_tier,
        "split": scenario.split,
        "kind": scenario.kind,
        "geometry": {k: float(v) for k, v in scenario.geometry.items()},
        "phase_seed": int(scenario.phase_seed),
    }


def _splits_payload(env: TaskAEnv) -> dict:
    cfg = env.cfg
    cells = [
        {
            "family": family,
            "size_tier": tier,
            "split": split_of(family_index, size_index),
        }
        for family_index, family in enumerate(cfg.families)
        for size_index, tier in enumerate(cfg.size_tiers)
    ]
    return {
        "config": {
            "seed": cfg.seed,
            "n_train": cfg.n_train,
            "n_val": cfg.n_val,
            "n_test": cfg.n_test,
            "families": list(cfg.families),
            "size_tiers": list(cfg.size_tiers),
            "aberration": cfg.aberration,
            "grid": cfg.grid,
            "ccd_px": cfg.ccd_px,
            "exposure_ms": cfg.exposure_ms,
            "teacher_iters": cfg.teacher_iters,
            "teacher_ee_weight": cfg.teacher_ee_weight,
        },
        "counts": env.counts(),
        "split_sha256": env.split_sha256(),
        "cells": cells,
        "scenarios": [_scenario_row(s) for s in env.scenarios],
    }


# --------------------------------------------------------------------------- #
# teacher worker pool
# --------------------------------------------------------------------------- #
_WORKER: dict = {}


def _init_worker(device: str, iters: int, w_ee: float) -> None:
    sim = Sim2f(
        Sim2fConfig(grid=128, ccd_px=256, exposure_ms=0.0),
        device=device,
        dtype=torch.float32,
    )
    _WORKER["sim"] = sim
    _WORKER["teacher"] = Teacher(sim, TeacherConfig(iters=iters, w_ee=w_ee))


def _label_one(job: tuple[int, np.ndarray, np.ndarray]) -> dict:
    index, target, support = job
    result = _WORKER["teacher"].optimise(target, support=support)
    phase = np.asarray(result.phase, dtype=np.float32)
    mask = _WORKER["sim"].pupil_mask.detach().cpu().numpy()[0, 0] > 0
    return {
        "index": int(index),
        "phase": phase,
        "intensity": np.asarray(result.intensity, dtype=np.float32),
        "rms_rad": float(np.sqrt(np.mean(phase[mask] ** 2))),
        "wall_s": float(result.wall_s),
    }


def generate_labels(
    env: TaskAEnv,
    *,
    seed: int,
    workers: int,
    device: str,
    out_dir: Path,
) -> dict:
    """Generate teacher labels for one seed (parallel across labels)."""
    cfg = env.cfg
    rows = [s for s in env.scenarios if s.split in ("train", "val")]
    jobs = [(s.index, s.target, s.support) for s in rows]

    results: list[dict] = []
    started = time.perf_counter()
    if workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(device, int(cfg.teacher_iters), float(cfg.teacher_ee_weight)),
        ) as pool:
            done = 0
            for item in pool.imap_unordered(_label_one, jobs, chunksize=1):
                done += 1
                if done % 200 == 0 or done == len(jobs):
                    print(
                        f"  seed {seed} labels {done}/{len(jobs)} "
                        f"elapsed={time.perf_counter() - started:.0f}s",
                        flush=True,
                    )
                results.append(item)
    else:
        _init_worker(device, int(cfg.teacher_iters), float(cfg.teacher_ee_weight))
        for job in jobs:
            results.append(_label_one(job))
    wall = time.perf_counter() - started

    positions = {s.index: i for i, s in enumerate(rows)}
    items = sorted(results, key=lambda r: r["index"])
    assert len(items) == len(rows), f"label count mismatch seed {seed}"
    phases = np.stack([items[positions[s.index]]["phase"] for s in rows])
    intensities = np.stack([items[positions[s.index]]["intensity"] for s in rows])
    rms = np.asarray([items[positions[s.index]]["rms_rad"] for s in rows], np.float32)
    serial_wall = sum(items[positions[s.index]]["wall_s"] for s in rows)

    path = out_dir / f"labels_seed{seed}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        phases=phases,
        intensities=intensities,
        rms_rad=rms,
        wall_s=np.float64(serial_wall),
        iters=int(cfg.teacher_iters),
        sha256=np.array(env.split_sha256()),
    )
    tmp.replace(path)
    return {
        "labels_npz": str(path),
        "sha256": sha256_of(path),
        "n_labels": int(phases.shape[0]),
        "serial_wall_s": float(serial_wall),
        "parallel_wall_s": float(wall),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict = {}
    for seed in args.seeds:
        env = build_env(seed, device)
        entry = _splits_payload(env)
        label_path = out_dir / f"labels_seed{seed}.npz"
        if label_path.exists() and not args.force:
            with np.load(label_path) as data:
                # ``np.savez`` wrote a 0-d ``<U64`` array for a one-string list,
                # but an older run stored shape ``(1,)``; neither form is
                # guaranteed, so ravel before reading the single element.
                if str(np.ravel(data["sha256"])[0]) == env.split_sha256():
                    entry["labels_sha256"] = sha256_of(label_path)
                    entry["n_labels"] = int(data["phases"].shape[0])
                    entry["labels_parallel_wall_s"] = None
                    print(f"seed {seed}: labels cache hit", flush=True)
                    payload[str(seed)] = entry
                    continue
        print(f"seed {seed}: generating labels for {entry['counts']}", flush=True)
        entry.update(
            generate_labels(env, seed=seed, workers=args.workers, device=device, out_dir=out_dir)
        )
        payload[str(seed)] = entry

    splits_path = out_dir / "splits.json"
    table = {seed: entry for seed, entry in payload.items()}
    table_sha = hashlib.sha256(
        json.dumps(table, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    payload["splits_json"] = str(splits_path)
    payload["table_sha256"] = table_sha
    write_json(splits_path, payload)
    print(f"wrote {splits_path} table_sha256={table_sha}")


if __name__ == "__main__":
    main()
