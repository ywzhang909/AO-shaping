"""闭环「两把尺子」偏移离线复核（2026-11-28）。

目的：离线核实 A1（`refine_phase` 目标改均值归一化 + 减偏置）是否让**模型侧损失**
与**实测侧验收分数**真正同尺，并量化两者在本次会话数据上的系统偏移。

三件事，全部只读 `data/debug/**` 已落盘文件，不碰硬件：

1. **帧域事实**：`sample_0014..0020` 每帧的最大值、中位数、零像素占比、窗口均值、
   `measured_frame_bias`、`measured_score`（与生产 `_measure` 同式）。
2. **模型域偏置**：6 个 `promoted_*` 检查点的 `forward_bias`，及其占同一预测场均值
   的比例、裁剪比例。
3. **两把尺子的偏移**：同一相位（各轮的起点相位）分别用「模型场 + 模型偏置」与
   「实测帧」打分，给出 `Δ = 模型侧 - 实测侧` 及其跨检查点跨度。A1 之后两者公式同形，
   `Δ` 因此只反映 forward 的场误差，不反映口径差异。
4. **不变量断言**：单轮 `refine_phase` 的 `predicted_score` 必须等于
   `score_from_metrics(compare_to_target(predict(phase), target, bias=forward_bias))`。

用法::

    python scripts/slm/closed_loop_ruler_gap_20261128.py            # 全量
    python scripts/slm/closed_loop_ruler_gap_20261128.py --no-refine  # 跳过第 4 项（省 ~1 min）
    python scripts/slm/closed_loop_ruler_gap_20261128.py --self-test  # 纯不变量，不读数据
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
)
from ao_shaping.gui.slm.closed_loop_shaping import (
    analysis_grid,
    compare_to_target,
    forward_bias,
    measured_frame_bias,
    refine_phase,
    sample_on_grid,
    score_from_metrics,
    target_field,
)

SCHEMA = "closed_loop_ruler_gap/v1"
SESSION_RUN = ROOT / "data/debug/closed_loop_timing_20261128_fix_validation"
SESSION = SESSION_RUN / "session"
SEED_CHECKPOINT = (
    ROOT / "data/debug/slm_transfer/ab_session_20261124/refit_forward/frozen_parameters.json"
)
CENTRE_XY = (1228.0, 1107.0)
SPAN = 4
HALF_WIDTH = 2.0
HALF_HEIGHT = 2.0
EXPOSURE_MS = 0.05
DEFAULT_OUT = ROOT / "report/shape_trials/closed_loop_ruler_gap_20261128/ruler_gap.json"

XY = analysis_grid(CENTRE_XY, SPAN)
TARGET = target_field(XY, centre_xy=CENTRE_XY, half_width=HALF_WIDTH, half_height=HALF_HEIGHT)

# 轮次 ↔ 落盘文件：sample_00NN = round NN-13；r01 的检查点是种子。
ROUNDS = (
    # (round_index, phase_id, sample, checkpoint_dir_or_None, init_sample)
    (1, "r01", "sample_0014", None, "sample_0014"),
    (2, "r02", "sample_0015", "promoted_0015", "sample_0014"),
    (3, "r03", "sample_0016", "promoted_0016", "sample_0015"),
    (4, "r04", "sample_0017", "promoted_0017", "sample_0015"),
    (5, "r05", "sample_0018", "promoted_0018", "sample_0015"),
    (6, "r06", "sample_0019", "promoted_0019", "sample_0015"),
    (7, "r07", "sample_0020", "promoted_0020", "sample_0015"),
)


# ---------------------------------------------------------------- 基础工具


def git_head() -> str:
    """仓库 HEAD；取不到时返回 ``"unknown"``（不抛，脚本仍可离线复现）。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def load_forward(checkpoint: str | None) -> FrozenDefocusForward:
    """按检查点名加载冻结 forward；``None`` 表示种子检查点。"""
    if checkpoint is None:
        params = load_frozen_parameters(SEED_CHECKPOINT)
    else:
        params = load_frozen_parameters(SESSION / checkpoint)
    return FrozenDefocusForward(params, XY, device="cpu")


def phase_of(sample: str) -> np.ndarray:
    with np.load(SESSION / f"{sample}.npz") as data:
        return np.asarray(data["model_phase"], dtype=np.float64)


def frame_of(sample: str) -> np.ndarray:
    with np.load(SESSION / f"{sample}.npz") as data:
        return np.asarray(data["raw_frames"][0], dtype=np.float64)


def predicted_field(forward: FrozenDefocusForward, phase: np.ndarray) -> np.ndarray:
    """``forward.predict`` 的 5×5 场（counts/ms，去掉前导维度）。"""
    import torch

    with torch.no_grad():
        out = forward.predict(
            torch.as_tensor(np.asarray(phase, np.float32)), exposure_ms=EXPOSURE_MS
        )
    field = np.asarray(out.detach(), dtype=np.float64)
    while field.ndim > 2:
        field = field[0]
    if field.shape != XY.shape[:2]:
        raise ValueError(f"predicted field {field.shape} != analysis grid {XY.shape[:2]}")
    return field


def score_of(field: np.ndarray, *, bias: float = 0.0) -> float:
    """验收口径分数（与生产 ``_measure`` 同式）。"""
    return float(score_from_metrics(compare_to_target(field, TARGET, bias=bias)))


# ---------------------------------------------------------------- 四段


def frame_facts() -> list[dict[str, Any]]:
    """第 1 段：实测帧的暗电平与同尺分数。"""
    rows: list[dict[str, Any]] = []
    for round_index, phase_id, sample, checkpoint, _init in ROUNDS:
        frame = frame_of(sample)
        window = sample_on_grid(frame, XY)
        frame_bias = measured_frame_bias(frame)
        forward = load_forward(checkpoint)
        rows.append(
            {
                "round_index": round_index,
                "phase_id": phase_id,
                "sample": sample,
                "frame_max": float(frame.max()),
                "frame_median": float(np.median(frame)),
                "zero_fraction": float((frame == 0.0).mean()),
                "window_mean_counts": float(window.mean()),
                "measured_frame_bias": float(frame_bias),
                "measured_score": score_of(window, bias=frame_bias),
                "forward_bias_rate": float(forward_bias(forward, EXPOSURE_MS)),
            }
        )
    return rows


def model_bias_facts() -> list[dict[str, Any]]:
    """第 2 段：模型侧偏置在同一预测场里占多大比例。"""
    rows: list[dict[str, Any]] = []
    for round_index, phase_id, _sample, checkpoint, init_sample in ROUNDS:
        forward = load_forward(checkpoint)
        bias = float(forward_bias(forward, EXPOSURE_MS))
        field = predicted_field(forward, phase_of(init_sample))
        rows.append(
            {
                "round_index": round_index,
                "phase_id": phase_id,
                "checkpoint": checkpoint or "seed",
                "init_sample": init_sample,
                "forward_bias_rate": bias,
                "forward_bias_frame_counts": bias * EXPOSURE_MS,
                "pred_field_mean": float(field.mean()),
                "pred_field_sum": float(field.sum()),
                "bias_over_field_mean": float(bias / field.mean()),
                "pred_below_bias_fraction": float((field < bias).mean()),
                "score_bias_zero": score_of(field),
                "score_bias_model": score_of(field, bias=bias),
            }
        )
    return rows


def ruler_gap(frame_rows: list[dict[str, Any]], model_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """第 3 段：同一相位、同一目标，模型场 vs 实测帧的分数偏移。"""
    by_round_frame = {row["round_index"]: row for row in frame_rows}
    by_round_model = {row["round_index"]: row for row in model_rows}
    rows: list[dict[str, Any]] = []
    for round_index, phase_id, _sample, checkpoint, init_sample in ROUNDS:
        # 该轮的起点相位在「上一轮」的实测帧里被采到过一次；用那一帧做实测侧。
        measured_round = 1 if round_index <= 2 else 2
        model_score = by_round_model[round_index]["score_bias_model"]
        meas_score = by_round_frame[measured_round]["measured_score"]
        rows.append(
            {
                "round_index": round_index,
                "phase_id": phase_id,
                "checkpoint": checkpoint or "seed",
                "init_sample": init_sample,
                "measured_on_round": by_round_frame[measured_round]["phase_id"],
                "model_score_of_init": model_score,
                "measured_score_of_same_phase": meas_score,
                "delta_model_minus_measured": model_score - meas_score,
            }
        )
    deltas = np.asarray([row["delta_model_minus_measured"] for row in rows], dtype=np.float64)
    return {
        "rows": rows,
        "delta_mean": float(deltas.mean()),
        "delta_sd": float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0,
        "delta_min": float(deltas.min()),
        "delta_max": float(deltas.max()),
        "delta_spread": float(deltas.max() - deltas.min()),
        "note": (
            "同一相位、同一目标、同一打分函数；Δ 只反映 forward 预测场与实测帧的差，"
            "不含口径差异（A1 之后两侧公式同形）。实测侧那一帧是上一轮采到的同相位帧。"
        ),
    }


def _consistency_row(
    round_index: int,
    phase_id: str,
    checkpoint: str | None,
    init_sample: str,
    *,
    tolerance: float,
) -> dict[str, Any]:
    """单轮：``predicted_score`` 必须等于同一相位的验收分数。"""
    forward = load_forward(checkpoint)
    bias = float(forward_bias(forward, EXPOSURE_MS))
    init = phase_of(init_sample)
    proposal = refine_phase(
        forward,
        TARGET,
        init,
        iterations=60,
        lr=0.02,
        max_step_rad=0.35,
        phase_rms_cap=1.2,
        exposure_ms=EXPOSURE_MS,
        device="cpu",
    )
    candidate = np.asarray(proposal.phase, dtype=np.float64)
    field = predicted_field(forward, candidate)
    acceptance = score_of(field, bias=bias)
    step = candidate - init
    diff = abs(float(proposal.predicted_score) - acceptance)
    return {
        "round_index": round_index,
        "phase_id": phase_id,
        "checkpoint": checkpoint or "seed",
        "init_sample": init_sample,
        "proposal_predicted_score": float(proposal.predicted_score),
        "acceptance_score_of_same_field": acceptance,
        "abs_diff": diff,
        "tolerance": tolerance,
        "passed": diff <= tolerance,
        "step_rms": float(np.sqrt((step * step).mean())),
        "step_max": float(np.abs(step).max()),
        "rms_rad": float(proposal.rms_rad),
        "iterations": int(proposal.iterations),
    }


def consistency_check() -> dict[str, Any]:
    """第 4 段：r02–r07 六轮各自重跑 60 步，``predicted_score`` 与验收分数必须同值。"""
    tolerance = 1e-5
    rows = [
        _consistency_row(round_index, phase_id, checkpoint, init_sample, tolerance=tolerance)
        for round_index, phase_id, _sample, checkpoint, init_sample in ROUNDS[1:]
    ]
    diffs = [row["abs_diff"] for row in rows]
    return {
        "tolerance": tolerance,
        "max_abs_diff": float(max(diffs)),
        "all_passed": all(row["passed"] for row in rows),
        "passed": all(row["passed"] for row in rows),
        "rows": rows,
    }


# ---------------------------------------------------------------- 输出


def print_tables(result: dict[str, Any]) -> None:
    print("\n== 第 1 段：实测帧（帧域，counts）==")
    header = f"{'round':>5} {'sample':<13}{'max':>5}{'median':>7}{'zero':>6}{'win_mean':>10}{'bias':>7}{'score':>8}{'fb_rate':>9}"
    print(header)
    for row in result["frames"]:
        print(
            f"{row['round_index']:>5} {row['sample']:<13}{row['frame_max']:>5.0f}"
            f"{row['frame_median']:>7.0f}{row['zero_fraction']:>6.3f}"
            f"{row['window_mean_counts']:>10.2f}{row['measured_frame_bias']:>7.2f}"
            f"{row['measured_score']:>8.4f}{row['forward_bias_rate']:>9.2f}"
        )

    print("\n== 第 2 段：模型侧偏置（模型域，counts/ms）==")
    print(
        f"{'round':>5} {'checkpoint':<14}{'bias':>9}{'bias_fc':>8}{'field_mean':>11}"
        f"{'bias/mean':>10}{'clip':>6}{'score(b=0)':>11}{'score(b)':>9}"
    )
    for row in result["model"]:
        print(
            f"{row['round_index']:>5} {row['checkpoint']:<14}{row['forward_bias_rate']:>9.2f}"
            f"{row['forward_bias_frame_counts']:>8.2f}{row['pred_field_mean']:>11.2f}"
            f"{row['bias_over_field_mean']:>10.3f}{row['pred_below_bias_fraction']:>6.3f}"
            f"{row['score_bias_zero']:>11.4f}{row['score_bias_model']:>9.4f}"
        )

    gap = result["ruler_gap"]
    print("\n== 第 3 段：两把尺子的偏移（模型场分 - 实测帧分）==")
    print(f"{'round':>5} {'checkpoint':<14}{'model':>8}{'measured':>10}{'delta':>8}")
    for row in gap["rows"]:
        print(
            f"{row['round_index']:>5} {row['checkpoint']:<14}{row['model_score_of_init']:>8.4f}"
            f"{row['measured_score_of_same_phase']:>10.4f}{row['delta_model_minus_measured']:>+8.4f}"
        )
    print(
        f"  delta mean {gap['delta_mean']:+.4f} sd {gap['delta_sd']:.4f} "
        f"min {gap['delta_min']:+.4f} max {gap['delta_max']:+.4f} spread {gap['delta_spread']:.4f}"
    )

    check = result.get("consistency")
    if check:
        print("\n== 第 4 段：predicted_score 与验收分数的一致性（r02–r07 各实跑 60 步）==")
        print(
            f"{'round':>5} {'checkpoint':<14}{'predicted':>11}{'acceptance':>12}"
            f"{'|diff|':>10}{'step_rms':>10}{'step_max':>10}  pass"
        )
        for row in check["rows"]:
            print(
                f"{row['phase_id']:>5} {row['checkpoint']:<14}"
                f"{row['proposal_predicted_score']:>11.6f}"
                f"{row['acceptance_score_of_same_field']:>12.6f}"
                f"{row['abs_diff']:>10.2e}{row['step_rms']:>10.4f}"
                f"{row['step_max']:>10.4f}  {row['passed']}"
            )
        print(f"  max |diff| {check['max_abs_diff']:.2e}  tolerance {check['tolerance']:.0e}")


def self_test() -> int:
    """纯不变量：不读会话数据。"""
    failures: list[str] = []
    if TARGET.shape != (5, 5):
        failures.append(f"target shape {TARGET.shape} != (5, 5)")
    if abs(float(TARGET.sum()) - 9.0) > 1e-9:
        failures.append(f"target sum {TARGET.sum()} != 9")
    if score_of(TARGET) > 1e-9:
        failures.append(f"self score {score_of(TARGET)} != 0")
    scaled = TARGET * 7.0
    if abs(score_of(scaled) - score_of(TARGET)) > 1e-9:
        failures.append("acceptance score is not scale invariant")
    smooth = np.linspace(1.0, 3.0, TARGET.size).reshape(TARGET.shape)
    if abs(score_of(smooth * 5.0) - score_of(smooth)) > 1e-9:
        failures.append("acceptance score is not scale invariant on a smooth field")
    if not np.isfinite(score_of(smooth, bias=0.5)):
        failures.append("biased score on a smooth field is not finite")
    try:
        score_of(TARGET, bias=1.0)
    except ValueError:
        pass
    else:
        failures.append("clipping every signal pixel must raise ValueError")
    if failures:
        for item in failures:
            print("FAIL:", item)
        return 1
    print(
        "self-test ok: target shape/sum, self score 0, scale invariance, "
        "smooth-field bias finite, all-clipped field raises"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=8, help="torch CPU 线程数")
    parser.add_argument("--no-refine", action="store_true", help="跳过第 4 段（省约 1 min）")
    parser.add_argument("--self-test", action="store_true", help="只跑纯不变量")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    import torch

    torch.set_num_threads(max(1, int(args.threads)))

    src = (ROOT / "src/ao_shaping/gui/slm/closed_loop_shaping.py").read_bytes()
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "git_head": git_head(),
        "closed_loop_module_sha256": hashlib.sha256(src).hexdigest(),
        "grid": {"centre_xy": list(CENTRE_XY), "span": SPAN, "target_sum": float(TARGET.sum())},
        "hyper": {
            "exposure_ms": EXPOSURE_MS,
            "iterations": 60,
            "lr": 0.02,
            "max_step_rad": 0.35,
            "phase_rms_cap": 1.2,
        },
        "frames": frame_facts(),
        "model": model_bias_facts(),
    }
    result["ruler_gap"] = ruler_gap(result["frames"], result["model"])
    if not args.no_refine:
        result["consistency"] = consistency_check()

    print_tables(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\nJSON  {args.out.relative_to(ROOT)}")

    check = result.get("consistency")
    if check and not check["passed"]:
        print("FAIL: 第 4 段不变量不成立（predicted_score 与验收分数不同值）")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
