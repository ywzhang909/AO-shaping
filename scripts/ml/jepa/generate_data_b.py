"""Offline data generation for the frozen JEPA experiment (task B, DM control).

Writes one asset under ``data/debug/jepa/task_b_data/``:

* ``splits.json`` -- the frozen scenario table of every seed, including the
  ``split_of`` cell assignment, the per-scenario seeds and the ``split_sha256``
  every arm run must carry in its record;
* ``generation.log`` -- one line per step with counts and wall time, so a run
  can be reproduced and its cost quoted.

Task B needs no teacher: its supervision is the *simulator itself*, and every
arm generates its own rollouts at run time from ``env.step``.  What must be
frozen and shared is therefore only the scenario list -- the disturbance draws,
the detector seeds and the (family, tier) -> split assignment.  ``runs.json``
records the sha256 of each file, and ``generate_data_b.py --check`` verifies the
table on disk is the one this script would regenerate.

Rerunning with the same ``--seed`` reproduces the table byte-for-byte, because
``TaskBEnv._build_scenarios`` draws from ``default_rng([seed, index, 7919])``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ml.jepa.bench.common import DEFAULT_ROOT, sha256_of, write_json
from ml.jepa.bench.task_b import RMS_SEED_RAD, TaskBConfig, TaskBEnv

DEFAULT_DATA_DIR = DEFAULT_ROOT / "task_b_data"
SPLITS_NAME = "splits.json"

#: ``TaskBEnv`` imports the simulator drivers, which log every registration to
#: stderr; a generation script's own output is the JSON record, so silence the
#: logger here and let ``run_task_b.py`` do the talking when it needs to.
import loguru

loguru.logger.remove()


def build_env(seed: int, device: str = "cpu", *, n_train: int = 30, n_test: int = 10) -> TaskBEnv:
    """The frozen table's environment.

    ``n_train``/``n_test`` are **per (family, tier) cell**, so the table is
    ``4 * n_train`` train and ``4 * n_test`` test scenarios.  The frozen protocol
    (§4.1/§5) asks for a 2 x 2 family x tier grid covering static and dynamic
    aberration; the deployable default fills it at 120 train / 40 test so that a
    paired per-sample comparison (protocol §6) has real sample count behind it
    instead of 18/6, which a 2-step SPGD arm could not even move measurably.
    """
    cfg = replace(TaskBConfig(), seed=int(seed), n_train=int(n_train), n_test=int(n_test))
    return TaskBEnv(cfg, device=device)


def _scenario_row(scenario: Any) -> dict[str, Any]:
    return {
        "key": scenario.key,
        "index": int(scenario.index),
        "family": scenario.family,
        "tier": scenario.tier,
        "split": scenario.split,
        "phase_seed": int(scenario.phase_seed),
        "detector_seed": int(scenario.detector_seed),
        "zernike_rad": np.asarray(scenario.zernike_rad, dtype=float).tolist(),
    }


def _splits_payload(env: TaskBEnv) -> dict[str, Any]:
    table = env.table()
    table["data_dir"] = str(DEFAULT_DATA_DIR)
    table["rms_seed_rad"] = float(RMS_SEED_RAD)
    table["counts"] = env.counts()
    table["scenarios"] = [_scenario_row(s) for s in env.scenarios]
    return table


def generate(
    seed: int, out_dir: Path, *, device: str = "cpu", n_train: int = 30, n_test: int = 10
) -> dict[str, Any]:
    """Build the frozen table for ``seed`` and write it with its sha256 record."""
    start = time.perf_counter()
    env = build_env(seed, device=device, n_train=n_train, n_test=n_test)
    payload = _splits_payload(env)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_path = out_dir / SPLITS_NAME
    write_json(splits_path, payload)
    elapsed = time.perf_counter() - start

    record = {
        "seed": int(seed),
        "files": {SPLITS_NAME: sha256_of(splits_path)},
        "split_sha256": env.split_sha256(),
        "counts": env.counts(),
        "scenarios": len(env.scenarios),
        "wall_s": round(float(elapsed), 4),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    write_json(out_dir / "runs.json", record)
    with open(out_dir / "generation.log", "a", encoding="utf-8") as log:
        log.write(
            "seed=%d scenarios=%d train=%d test=%d split_sha256=%s wall_s=%.3f files=%s\n"
            % (
                record["seed"],
                record["scenarios"],
                record["counts"].get("train", 0),
                record["counts"].get("test", 0),
                record["split_sha256"],
                elapsed,
                json.dumps(record["files"], sort_keys=True),
            )
        )
    return record


def check(seed: int, out_dir: Path, *, n_train: int = 30, n_test: int = 10) -> bool:
    """True when the table on disk is exactly what ``generate`` would write."""
    env = build_env(seed, n_train=n_train, n_test=n_test)
    expected = json.loads(json.dumps(_splits_payload(env)))
    path = Path(out_dir) / SPLITS_NAME
    if not path.exists():
        print(f"missing: {path}", file=sys.stderr)
        return False
    actual = json.loads(path.read_text(encoding="utf-8"))
    if actual == expected:
        print(f"ok: {path} matches the frozen table (split_sha256={env.split_sha256()})")
        return True
    print(f"drift: {path} differs from the regenerated table", file=sys.stderr)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="scenario seed (frozen per run)")
    parser.add_argument("--device", default="cpu", help="unused for generation; kept for symmetry")
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA_DIR, help="output directory")
    parser.add_argument(
        "--n-train", type=int, default=30, help="scenarios per (family, tier) train cell (x4 cells)"
    )
    parser.add_argument(
        "--n-test", type=int, default=10, help="scenarios per (family, tier) test cell (x4 cells)"
    )
    parser.add_argument("--check", action="store_true", help="verify the table on disk instead")
    args = parser.parse_args(argv)
    if args.check:
        return 0 if check(args.seed, args.out, n_train=args.n_train, n_test=args.n_test) else 1
    record = generate(
        args.seed, args.out, device=args.device, n_train=args.n_train, n_test=args.n_test
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
