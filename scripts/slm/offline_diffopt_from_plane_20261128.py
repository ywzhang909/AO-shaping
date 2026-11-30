"""从**平面相位**起跑可微整形，检验 200 次迭代能否追平闭环达到的模型侧质量。

只做纯离线模型优化（不碰相机、不下发 SLM）。对每个形状依次记录：

1. 起点：全零相位（平面）的模型侧 cv / ee_roi / target_pearson；
2. 对照：该 run 里 GS 初相（``<shape>_seed`` 的 ``model_phase``）的模型侧指标；
3. 从平面相位连续 ``--iters`` 步可微优化（与 validate.py 同参：Adam、lr、RMS cap、
   同一 ``ShapeObjective`` 权重），逐步记录模型 loss 与预测远场的 cv / ee_roi /
   target_pearson、相位 RMS 与单步耗时；
4. 汇总：首次达到闭环最终模型 cv 的迭代序号，以及 10 / 20 / 50 / 100 / 200 步时的指标。

用法::

    python scripts/slm/offline_diffopt_from_plane_20261128.py --run <pilot 运行目录> --iters 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    DifferentiableUniformityOptimizer,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics

from analyze_pilot_run_20261128 import (
    build_forward,
    load_run,
    objective_for,
    predict_frame,
)

CHECKPOINTS = (1, 5, 10, 20, 50, 100, 150, 200)


def phase_metrics(forward: Any, objective: Any, phase: np.ndarray) -> dict[str, float]:
    pred = predict_frame(forward, phase)
    metrics = image_metrics(pred, objective)
    return {k: float(metrics[k]) for k in ("cv", "ee_roi", "target_pearson")}


def run_shape(
    forward: Any,
    config: dict[str, Any],
    shape: str,
    seed_capture_phase: np.ndarray | None,
    iters: int,
    lr: float,
    cap: float,
    start_kind: str = "plane",
    accept_every: int = 0,
) -> dict[str, Any]:
    objective = objective_for(config, shape)
    grid = int(forward.params.grid_size)
    plane = np.zeros((grid, grid), dtype=np.float32)
    if start_kind == "gs":
        if seed_capture_phase is None:
            raise ValueError(f"{shape}: 没有 {shape}_seed 采集，无法从 GS 初相起跑")
        seed_phase = np.asarray(seed_capture_phase, dtype=np.float32)
    elif start_kind == "plane":
        seed_phase = plane
    else:
        raise ValueError(f"未知起点 {start_kind!r}（plane / gs）")

    start_metrics = phase_metrics(forward, objective, seed_phase)
    gs_seed = (
        None
        if seed_capture_phase is None
        else phase_metrics(forward, objective, seed_capture_phase)
    )

    optimizer = DifferentiableUniformityOptimizer(
        forward,
        objective,
        seed_phase,
        lr=lr,
        step_rms_cap=cap,
        device=getattr(forward, "device", None),
        n_candidates=1,
    )

    steps: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for k in range(1, iters + 1):
        step_start = time.perf_counter()
        phase = np.asarray(optimizer.update(), dtype=np.float32)
        elapsed = time.perf_counter() - step_start
        metrics = phase_metrics(forward, objective, phase)
        record = optimizer.loss_history[-1] if optimizer.loss_history else {}
        steps.append(
            {
                "iteration": k,
                "model_loss": float(record.get("loss", np.nan)) if record else None,
                "cv": metrics["cv"],
                "ee_roi": metrics["ee_roi"],
                "target_pearson": metrics["target_pearson"],
                "phase_rms": float(
                    np.sqrt(np.mean(np.asarray(phase, dtype=np.float64) ** 2))
                ),
                "step_seconds": float(elapsed),
            }
        )
        # 每个 accept 把当前 delta 记入 accepted，cap 只限制「自上次 accept 起」的增量
        # （见 _project_increment）；不 accept 则整段相位被 0.2 rad 卡死，等于不许离开起点。
        if accept_every and k % accept_every == 0:
            optimizer.accept()
    total = time.perf_counter() - t0

    return {
        "shape": shape,
        "iters": iters,
        "lr": lr,
        "step_rms_cap": cap,
        "start": start_kind,
        "accept_every": accept_every,
        "start_metrics": start_metrics,
        "gs_seed_metrics": gs_seed,
        "steps": steps,
        "total_seconds": float(total),
        "median_step_seconds": float(np.median([s["step_seconds"] for s in steps]))
        if steps
        else None,
    }


def reference_cv(analysis: dict[str, Any], shape: str) -> float | None:
    """闭环本 run 达到的模型侧最好 cv（逐迭代轨迹里的最小值）。"""
    values = [
        r["model_cv"] for r in analysis.get("iterations", []) if r["shape"] == shape
    ]
    return min(values) if values else None


def summarize(
    result: dict[str, Any], refs: dict[str, float | None], measured: dict[str, Any]
) -> None:
    print(
        f"\n{'shape':10s} {'plane cv':>9s} {'gs cv':>8s} {'ref cv':>8s} "
        f"{'first<=ref':>11s} {'cv@200':>8s} {'ee@200':>8s} {'pear@200':>9s} {'meas cv':>8s}"
    )
    for block in result["shapes"]:
        shape = block["shape"]
        steps = block["steps"]
        ref = refs.get(shape)
        first = None
        if ref is not None:
            for step in steps:
                if step["cv"] <= ref:
                    first = step["iteration"]
                    break
        tail = steps[-1]
        gs = block.get("gs_seed_metrics") or {}
        meas = measured.get(shape, {})
        print(
            f"{shape:10s} {block['start_metrics']['cv']:9.3f} "
            f"{gs.get('cv', float('nan')):8.3f} {(ref if ref is not None else float('nan')):8.3f} "
            f"{('—' if first is None else str(first)):>11s} {tail['cv']:8.3f} "
            f"{tail['ee_roi']:8.3f} {tail['target_pearson']:9.3f} "
            f"{meas.get('cv', float('nan')):8.3f}"
        )

    print("\n模型侧指标检查点（iteration: cv / ee / pearson）")
    for block in result["shapes"]:
        pts = {s["iteration"]: s for s in block["steps"]}
        cells = []
        for k in CHECKPOINTS:
            if k in pts:
                s = pts[k]
                cells.append(
                    f"{k}:{s['cv']:.3f}/{s['ee_roi']:.3f}/{s['target_pearson']:.3f}"
                )
        print(f"  {block['shape']:10s} " + "  ".join(cells))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run", type=Path, required=True, help="pilot 运行目录（取初相与实测对照）"
    )
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.30)
    parser.add_argument("--cap", type=float, default=0.20)
    parser.add_argument("--shapes", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--start",
        choices=("plane", "gs"),
        default="plane",
        help="起点：plane=全零相位（默认），gs=该 run 的 GS 初相",
    )
    parser.add_argument(
        "--accept-every",
        type=int,
        default=0,
        help="每 N 步 accept 一次（0=从不）；cap 只限制自上次 accept 起的增量",
    )
    args = parser.parse_args(argv)

    data = load_run(args.run)
    config = data["config"]
    forward = build_forward(config, args.device)
    analysis_path = args.run / "offline_analysis.json"
    analysis = (
        json.loads(analysis_path.read_text(encoding="utf-8"))
        if analysis_path.is_file()
        else {}
    )
    shapes = args.shapes or [s for s in config["shapes"]]

    measured: dict[str, dict[str, Any]] = {}
    for entry in data["manifest"]:
        shape, stage = entry["label"].split("_")[0], entry["label"].split("_")[1]
        if entry.get("metrics"):
            measured.setdefault(shape, {})[stage] = entry["metrics"]

    result: dict[str, Any] = {
        "run": str(args.run),
        "checkpoint": config["checkpoint"],
        "checkpoint_sha256": config.get("checkpoint_sha256"),
        "iters": args.iters,
        "lr": args.lr,
        "step_rms_cap": args.cap,
        "start": args.start,
        "accept_every": args.accept_every,
        "shapes": [],
    }
    refs: dict[str, float | None] = {}
    for shape in shapes:
        capture = data["captures"].get(f"{shape}_seed")
        seed_phase = None if capture is None else capture["model_phase"]
        block = run_shape(
            forward,
            config,
            shape,
            seed_phase,
            args.iters,
            args.lr,
            args.cap,
            start_kind=args.start,
            accept_every=args.accept_every,
        )
        refs[shape] = reference_cv(analysis, shape)
        block["reference_model_cv"] = refs[shape]
        block["measured_final"] = (measured.get(shape) or {}).get("final")
        result["shapes"].append(block)

    out = args.out or (args.run / "diffopt_from_plane.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summarize(result, refs, {k: v.get("final", {}) for k, v in measured.items()})
    print(f"\n写出：{out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
