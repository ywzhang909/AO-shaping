"""CPU proxy for what one 300-iteration teacher label costs on the shared GPU."""

from __future__ import annotations

import argparse
import time

import torch

from ml.jepa.bench.task_a import TaskAConfig, TaskAEnv
from ml.sim2f.config import TeacherConfig
from ml.sim2f.teacher import Teacher


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    cfg = TaskAConfig(seed=0, n_train=20, n_test=max(args.n, 2), n_val=0, teacher_iters=args.iters)
    env = TaskAEnv(cfg, device=device)
    teacher = Teacher(env.sim, TeacherConfig(iters=args.iters))
    rows = env.select("test")[: args.n]
    started = time.perf_counter()
    for s in rows:
        teacher.optimise(s.target, support=s.support)
    wall = time.perf_counter() - started
    per = wall / max(len(rows), 1)
    print(
        f"device={env.sim.device} iters={args.iters} n={len(rows)} "
        f"wall={wall:.2f}s per_label={per:.3f}s -> 1800 labels = {per * 1800 / 60:.1f} min"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
