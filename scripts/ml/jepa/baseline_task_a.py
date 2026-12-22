"""Re-scored baseline table for the frozen protocol (task A).

Everything is scored by ``ml.jepa.bench.eval.task_a_row`` -- the frozen
``ml.zernike.metrics`` path -- so this script cannot invent a metric.  It exists
because the protocol's headline metric had to be settled before the freeze, and
that decision needs evidence: see
``report/beam-shaping/logs/daily/jepa_task_a_baseline_note_20261217.md``.

Arms here are the ones that need no learned parameters:
flat, GS at several iteration counts, SPGD in a Zernike subspace, and the
teacher itself (the ``A3`` upper reference).  Each row is written with the
scenario id and the same ``split_sha256`` the runner records, so later arm
results can be paired sample-by-sample.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ml.jepa.bench.baselines_a import FlatArm, GerchbergSaxtonArm, GsConfig, SpgdArm, SpgdConfig
from ml.jepa.bench.common import write_json
from ml.jepa.bench.eval import task_a_row
from ml.jepa.bench.runner_a import ArmRunner, split_digest, summarise
from ml.jepa.bench.task_a import TaskAEnv, TaskAConfig
from ml.sim2f.config import TeacherConfig
from ml.sim2f.teacher import Teacher


def teacher_arm_rows(env: TaskAEnv, rows, iters: int) -> dict:
    teacher = Teacher(env.sim, TeacherConfig(iters=iters))
    records = []
    for s in rows:
        res = teacher.optimise(s.target, support=s.support)
        phase = np.asarray(res.phase, np.float32)
        frame = env.frames(phase)[0, 0].numpy()
        row = task_a_row(frame, s)
        records.append(
            {
                "scenario": s.index,
                "family": s.family,
                "size_tier": s.size_tier,
                "split": s.split,
                "phase_rms_rad": float(np.sqrt(np.mean(phase**2))),
                **row,
                "teacher_l1": float(res.l1),
                "teacher_ee": float(res.ee),
                "teacher_iters": int(iters),
            }
        )
    return {
        "arm": f"A3_teacher{iters}",
        "split": "test",
        "seed": 0,
        "split_sha256": split_digest(rows),
        "n": len(records),
        "rows": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--subset",
        type=int,
        default=0,
        help="scenarios per family/size group; 0 keeps the frozen TaskAConfig "
        "(n_train=150, n_val=24, n_test=3) so the baseline shares the exact "
        "scenario ids of the learning arms and can be paired sample-by-sample",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher-iters", type=int, default=300)
    ap.add_argument("--gs", type=int, nargs="+", default=[5, 20, 60])
    ap.add_argument("--out", type=Path, default=Path("data/debug/jepa/task_a_baseline"))
    args = ap.parse_args()

    if args.subset:
        cfg = TaskAConfig(seed=args.seed, n_train=20, n_test=args.subset, n_val=0)
    else:
        cfg = TaskAConfig(seed=args.seed)
    env = TaskAEnv(cfg, device="cpu")
    rows = env.select("test")
    run = ArmRunner(env)

    out = {}
    arms = [FlatArm()] + [GerchbergSaxtonArm(GsConfig(iterations=k)) for k in args.gs]
    arms += [SpgdArm(SpgdConfig(steps=20))]
    for arm in arms:
        res = run.run(arm, split="test", seed=args.seed)
        label = f"{arm.name}_{getattr(getattr(arm, 'cfg', None), 'iterations', getattr(getattr(arm, 'cfg', None), 'steps', 'x'))}"
        res["arm"] = label
        out[label] = {"summary": summarise(res["rows"]), **res}
        m = out[label]["summary"]
        print(
            f"{label:14s} n={res['n']:3d} wall {res['wall_s']:6.1f}s "
            f"pib {m['pib_term']['mean']:.4f} uni {m['uniformity']['mean']:.4f} "
            f"shape {m['shape_sum']['mean']:.4f} tgt {m['target_shape_sum']['mean']:.4f}"
        )

    res = teacher_arm_rows(env, rows, args.teacher_iters)
    out[res["arm"]] = {"summary": summarise(res["rows"]), **res}
    m = out[res["arm"]]["summary"]
    print(
        f"{res['arm']:14s} n={res['n']:3d} "
        f"pib {m['pib_term']['mean']:.4f} uni {m['uniformity']['mean']:.4f} "
        f"shape {m['shape_sum']['mean']:.4f} tgt {m['target_shape_sum']['mean']:.4f}"
    )

    payload = {
        "protocol": "report/beam-shaping/logs/daily/jepa_offline_protocol_20261217.md",
        "note": "report/beam-shaping/logs/daily/jepa_task_a_baseline_note_20261217.md",
        "task_a_config": asdict(cfg),
        "device": str(env.device),
        "torch": torch.__version__,
        "scenarios": [
            {
                "index": s.index,
                "family": s.family,
                "size_tier": s.size_tier,
                "split": s.split,
                "kind": s.kind,
                "phase_seed": s.phase_seed,
            }
            for s in rows
        ],
        "arms": out,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "baseline_metrics.json", payload)
    print(f"wrote {args.out / 'baseline_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
