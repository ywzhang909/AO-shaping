"""动态反馈物理闭环研究：纯可微开环 vs 固定 4 次反馈(CITL) vs 候选回路。

被测对象是本项目 WS-OPMPC 的纯仿真台架 ``SimulatedWSOPMPCBench`` 与其内置
``OffAxisPhysicalShaper``。指向漂移按物理等效方式注入台架真相通道：在光瞳上叠加
线性倾斜相位（用 shaper 自身的 CCD→光瞳雅可比换算），使目标图案在 CCD 上整体平移
而形状与比例不变。台架源码不做任何修改，只做子类化扩展；全程不访问 SLM/CCD/激光。

三个方案共享同一初始相位、同一随机种子、同一反馈次数、同一固定坐标评价：

* ``open_loop_diff``       —— 纯可微开环：一次解析 Wirtinger 求解，之后不再更新；
* ``fixed4_citl``          —— 固定 4 次反馈：CITL 乘性负反馈重求解，不处理漂移；
* ``candidate_feedback``   —— 候选回路：CITL 之后按 ``dynamic_feedback.estimate`` 得到的
  测量相对预测平移，叠加低维物理倾斜做对齐修正。

每轮都记录固定 ROI 坐标下的全部判据与漂移估计，证据写入
``data/debug/feedback_study_20261230/physics.json``。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from scipy.ndimage import shift

from ao_shaping.algorithm.signal_processing.dynamic_feedback import (
    MAX_MISMATCH,
    MAX_SHIFT_PX,
    Motion,
    estimate,
)
from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import OffAxisPhysicalShaper
from ao_shaping.tools.slm.ws_opmpc.bench import SimulatedWSOPMPCBench
from ao_shaping.utils.image.offaxis_roi import DynamicShapingMetrics, TargetSpec
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CALIBRATION = (
    ROOT / "data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json"
)
DEFAULT_OUT = ROOT / "data/debug/feedback_study_20261230/physics.json"

#: 项目现有的 7 个目标形状及其半宽/半高（沿用既有闭环脚本口径）
SHAPE_HALF_PX: dict[str, tuple[float, float]] = {
    "square": (75.0, 75.0),
    "circle": (55.0, 55.0),
    "cross": (75.0, 45.0),
    "star": (70.0, 70.0),
    "ring": (60.0, 60.0),
    "dual_spot": (78.0, 20.0),
    "triangle": (65.0, 56.0),
}

ARMS: tuple[str, ...] = ("open_loop_diff", "fixed4_citl", "candidate_feedback")

#: 漂移方向单位向量（右下为正）；幅值由 ``--drifts`` 给出
DRIFT_DIRECTION = (0.8, 0.6)

SOLVE_STEPS = 24
REFINE_STEPS = 12
LR = 0.35
MIN_LR_RATIO = 0.18
ADAM_BETA1, ADAM_BETA2 = 0.85, 0.98
CITL_GAIN = 0.58
CITL_SMOOTH_SIGMA = 3.0
#: 漂移估计死区：小于该幅值不动，避免追逐估计偏差
DEADBAND_PX = 0.5
#: ``estimate`` 的 valid 门限是 ‖(dx,dy)‖ ≤ 5 px；无效时按限幅方向修正
FALLBACK_MAX_PX = 2.0


class DriftBench(SimulatedWSOPMPCBench):
    """把指向漂移注入真相通道的仿真台架（不修改台架源码，不访问真实设备）。"""

    def __init__(
        self,
        calibration: Stage1Calibration,
        *,
        drift_px: tuple[float, float] = (0.0, 0.0),
        **kwargs: Any,
    ) -> None:
        super().__init__(calibration, **kwargs)
        self.drift_px = np.asarray(drift_px, dtype=np.float64)
        shaper = self._shaper
        zeros = torch.zeros(
            (shaper.ctrl_grid, shaper.ctrl_grid), dtype=torch.float32, device=shaper.device
        )
        self._drift_tilt = shaper.shift_phase_analytically(
            zeros, (float(self.drift_px[0]), float(self.drift_px[1]))
        )

    @torch.no_grad()
    def _extract_ctrl_phase(self, gray_u16: np.ndarray) -> torch.Tensor:
        ctrl = super()._extract_ctrl_phase(gray_u16)
        return (ctrl + self._drift_tilt) * self._shaper.mask_t


def _excess(frame: np.ndarray, border: int = 32) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float64)
    b = min(border, arr.shape[0] // 6, arr.shape[1] // 6)
    ring = np.concatenate(
        [arr[:b, :].ravel(), arr[-b:, :].ravel(), arr[:, :b].ravel(), arr[:, -b:].ravel()]
    )
    return np.clip(arr - float(np.median(ring)), 0.0, None)


def _centroid_px(frame: np.ndarray) -> tuple[float, float]:
    ex = _excess(frame)
    total = float(ex.sum())
    if total <= 0.0:
        return (math.nan, math.nan)
    yy, xx = np.mgrid[0 : ex.shape[0], 0 : ex.shape[1]]
    return (float((ex * xx).sum() / total), float((ex * yy).sum() / total))


@torch.no_grad()
def _predict_roi(shaper: OffAxisPhysicalShaper, phase: torch.Tensor, shape: tuple[int, int]) -> np.ndarray:
    """模型侧预测 ROI 帧（与台架渲染同一上采样口径，仅缺噪声与漂移）。"""
    i128 = shaper.forward_roi_128(phase)
    up = F.interpolate(i128[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]
    return np.ascontiguousarray(up.cpu().numpy(), dtype=np.float64)


def _align_frame_px(frame: np.ndarray, dx_px: float, dy_px: float) -> np.ndarray:
    """按估计位移把实测帧平移回标称坐标，用于并列的诊断口径。

    该口径不改变冻结门禁的判定，只用于观察去除整体平移后的成形质量。
    """
    aligned = shift(frame.astype(np.float32), (-dy_px, -dx_px), order=1, mode="nearest")
    return np.clip(np.rint(aligned), 0, np.iinfo(np.uint16).max).astype(np.uint16)


def _round_metrics(metrics: DynamicShapingMetrics) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in asdict(metrics).items():
        out[key] = int(value) if isinstance(value, int) else round(float(value), 4)
    out["composite_score"] = round(float(metrics.composite_score()), 4)
    return out


def _passes_gate(metrics: dict[str, Any]) -> bool:
    """冻结五项门禁（与 DynamicShapingMetrics.passes_gate 同口径）。"""
    return (
        int(metrics["saturated_px"]) == 0
        and float(metrics["target_pearson_roi"]) >= 0.75
        and float(metrics["core_cv_bgsub"]) <= 0.35
        and float(metrics["ee_window"]) >= 0.35
        and float(metrics["roi_snr"]) >= 10.0
    )


def _round_motion(motion: Motion) -> dict[str, Any]:
    return {
        "dx": round(float(motion.dx), 3),
        "dy": round(float(motion.dy), 3),
        "norm": round(float(math.hypot(motion.dx, motion.dy)), 3),
        "gain": round(float(motion.gain), 4),
        "mismatch": round(float(motion.mismatch), 4),
        "valid": bool(motion.valid),
    }


def _run_case(
    calibration: Stage1Calibration,
    *,
    arm: str,
    spec: TargetSpec,
    drift_px: tuple[float, float],
    seed: int,
    rounds: int,
    device: str | None,
) -> dict[str, Any]:
    """单条 (形状, 漂移, 方案) 用例；各方案共享同一种子与同一初值。"""
    bench = DriftBench(calibration, drift_px=drift_px, device=device, seed=seed)
    shaper = bench._shaper
    roi_h, roi_w = int(calibration.roi_size[1]), int(calibration.roi_size[0])
    ctx = shaper.prepare_target_context(spec, roi_h, roi_w)
    zeros = torch.zeros((shaper.ctrl_grid, shaper.ctrl_grid), dtype=torch.float32, device=shaper.device)

    t_solve = time.perf_counter()
    phase_model, _ = shaper.optimize_phase(
        ctx.target_t,
        ctx.core_f_t,
        shaper.smooth_quadratic_init(spec),
        steps=SOLVE_STEPS,
        lr=LR,
        min_lr_ratio=MIN_LR_RATIO,
        beta1=ADAM_BETA1,
        beta2=ADAM_BETA2,
        core_128_cached=(ctx.core_128_f_t, ctx.core_128_count_t),
    )
    solve_ms = 1000.0 * (time.perf_counter() - t_solve)

    eff = ctx.target_t.clone()
    acc_tilt = zeros.clone()
    records: list[dict[str, Any]] = []

    for rnd in range(rounds):
        if arm == "candidate_feedback":
            phase_push = (phase_model + acc_tilt) * shaper.mask_t
        else:
            phase_push = phase_model
        gray, _ = shaper.compose_panel_gray(phase_push)
        gray = np.array(gray, dtype=np.uint16, copy=True)
        frame = bench.push_and_grab(gray, settle_s=0.0, discard_frames=0, n_avg=1)
        metrics, excess, _ = shaper.evaluate_roi_gpu(frame, ctx, need_preview=False)
        # 估计参考是"未叠加对齐倾斜"的模型预测：测得量即光斑相对标称目标的错位
        pred = _predict_roi(shaper, phase_model, frame.shape)
        motion = estimate(pred, frame.astype(np.float64))
        aligned_metrics, _, _ = shaper.evaluate_roi_gpu(
            _align_frame_px(frame, float(motion.dx), float(motion.dy)),
            ctx,
            need_preview=False,
        )
        cx, cy = _centroid_px(frame)

        rec: dict[str, Any] = {
            "round": rnd,
            "metrics": _round_metrics(metrics),
            "aligned_metrics": _round_metrics(aligned_metrics),
            "motion": _round_motion(motion),
            "centroid_xy_px": [round(cx, 3), round(cy, 3)],
            "applied_px": [0.0, 0.0],
            "used_fallback": False,
            "saturated_px": int(metrics.saturated_px),
        }
        last = rnd == rounds - 1

        if arm == "candidate_feedback" and not last:
            dx, dy = float(motion.dx), float(motion.dy)
            mag = float(math.hypot(dx, dy))
            if math.isfinite(mag) and mag >= DEADBAND_PX:
                scale = 1.0 if motion.valid else min(1.0, FALLBACK_MAX_PX / max(mag, 1e-9))
                step = (-dx * scale, -dy * scale)
                acc_tilt = acc_tilt + shaper.shift_phase_analytically(
                    zeros, (float(step[0]), float(step[1]))
                )
                rec["applied_px"] = [round(float(step[0]), 3), round(float(step[1]), 3)]
                rec["used_fallback"] = not motion.valid

        records.append(rec)
        if last or arm == "open_loop_diff":
            continue

        eff = shaper.update_effective_target_citl_gpu(
            eff, ctx, excess, gain=CITL_GAIN, smooth_sigma=CITL_SMOOTH_SIGMA
        )
        phase_model, _ = shaper.optimize_phase(
            eff,
            ctx.core_f_t,
            phase_model,
            steps=REFINE_STEPS,
            lr=LR,
            min_lr_ratio=MIN_LR_RATIO,
            beta1=ADAM_BETA1,
            beta2=ADAM_BETA2,
            core_128_cached=(ctx.core_128_f_t, ctx.core_128_count_t),
        )

    final = records[-1]
    best = max(records, key=lambda rec: rec["metrics"]["composite_score"])
    return {
        "arm": arm,
        "shape": spec.shape,
        "spec": {
            "half_w_px": spec.half_w_px,
            "half_h_px": spec.half_h_px,
            "offset_x_px": spec.offset_x_px,
            "offset_y_px": spec.offset_y_px,
        },
        "drift_px": [round(float(drift_px[0]), 3), round(float(drift_px[1]), 3)],
        "drift_norm_px": round(float(math.hypot(*drift_px)), 3),
        "rounds": records,
        "final": final["metrics"],
        "best_round": int(best["round"]),
        "best": best["metrics"],
        "final_aligned": final["aligned_metrics"],
        "final_motion": final["motion"],
        "initial_motion": records[0]["motion"],
        "solve_ms": round(solve_ms, 2),
        "device": str(shaper.device),
        "seed": seed,
    }


def _summarise(runs: list[dict[str, Any]], drifts: list[float]) -> dict[str, Any]:
    """按 (漂移, 方案) 聚合，并对拍漂移注入是否等于设定值。"""
    index = {(r["shape"], r["drift_norm_px"], r["arm"]): r for r in runs}
    shapes = sorted({r["shape"] for r in runs})

    injection: list[dict[str, Any]] = []
    for shape in shapes:
        ref = index.get((shape, 0.0, "open_loop_diff"))
        if ref is None:
            continue
        for drift in drifts:
            if drift == 0.0:
                continue
            case = index.get((shape, round(drift, 3), "open_loop_diff"))
            if case is None:
                continue
            c0 = ref["rounds"][0]["centroid_xy_px"]
            c1 = case["rounds"][0]["centroid_xy_px"]
            injection.append(
                {
                    "shape": shape,
                    "drift_norm_px": round(drift, 3),
                    "requested_px": case["drift_px"],
                    "centroid_shift_px": [round(c1[0] - c0[0], 3), round(c1[1] - c0[1], 3)],
                    "estimate_px": [case["rounds"][0]["motion"]["dx"], case["rounds"][0]["motion"]["dy"]],
                }
            )

    aggregate: list[dict[str, Any]] = []
    for drift in drifts:
        for arm in ARMS:
            rows = [index[(s, round(drift, 3), arm)] for s in shapes if (s, round(drift, 3), arm) in index]
            if not rows:
                continue
            aggregate.append(
                {
                    "drift_norm_px": round(drift, 3),
                    "arm": arm,
                    "n_shapes": len(rows),
                    "mean_final_pearson": round(
                        float(np.mean([r["final"]["target_pearson_roi"] for r in rows])), 4
                    ),
                    "mean_final_cv": round(float(np.mean([r["final"]["core_cv_bgsub"] for r in rows])), 4),
                    "mean_final_ee": round(float(np.mean([r["final"]["ee_window"] for r in rows])), 4),
                    "mean_best_pearson": round(
                        float(np.mean([r["best"]["target_pearson_roi"] for r in rows])), 4
                    ),
                    "mean_best_cv": round(float(np.mean([r["best"]["core_cv_bgsub"] for r in rows])), 4),
                    "mean_final_aligned_pearson": round(
                        float(np.mean([r["final_aligned"]["target_pearson_roi"] for r in rows])), 4
                    ),
                    "mean_final_aligned_cv": round(
                        float(np.mean([r["final_aligned"]["core_cv_bgsub"] for r in rows])), 4
                    ),
                    "mean_final_aligned_ee": round(
                        float(np.mean([r["final_aligned"]["ee_window"] for r in rows])), 4
                    ),
                    "n_gate_pass": int(sum(1 for r in rows if _passes_gate(r["final"]))),
                    "n_gate_pass_aligned": int(sum(1 for r in rows if _passes_gate(r["final_aligned"]))),
                    "mean_residual_drift_px": round(
                        float(
                            np.mean(
                                [
                                    math.hypot(r["final_motion"]["dx"], r["final_motion"]["dy"])
                                    for r in rows
                                ]
                            )
                        ),
                        3,
                    ),
                    "n_estimate_valid": int(sum(1 for r in rows if r["final_motion"]["valid"])),
                }
            )
    return {"aggregate": aggregate, "drift_injection_check": injection}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="动态反馈物理闭环：开环/固定4反馈/候选回路对比（纯仿真）")
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION, help="Stage1 标定 record.json")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="结果 JSON 路径")
    ap.add_argument("--shapes", default=",".join(SHAPE_HALF_PX), help="形状列表（逗号分隔）")
    ap.add_argument("--drifts", default="0,5,9", help="漂移幅值列表（px，沿 0.8/0.6 方向）")
    ap.add_argument("--rounds", type=int, default=5, help="总测量轮数（反馈次数 = rounds-1）")
    ap.add_argument("--device", default=None, help="torch 设备，缺省自动")
    ap.add_argument("--seed", type=int, default=20261230, help="台架随机种子（各方案相同）")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    calibration_path = Path(args.calibration)
    if not calibration_path.exists():
        raise FileNotFoundError(f"标定 record 不存在: {calibration_path}")
    calibration = Stage1Calibration.from_record_file(calibration_path)

    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]
    unknown = [s for s in shapes if s not in SHAPE_HALF_PX]
    if unknown:
        raise ValueError(f"未知形状: {unknown}")
    drifts = [float(x) for x in args.drifts.split(",") if x.strip()]
    if int(args.rounds) < 2:
        raise ValueError("--rounds 至少为 2（1 次测量 + 1 次反馈）")

    payload: dict[str, Any] = {
        "study": "dynamic_feedback_physics",
        "note": "纯仿真台架（SimulatedWSOPMPCBench + OffAxisPhysicalShaper），未访问任何真实设备",
        "evaluation_frame": "固定 ROI 坐标（目标中心不随漂移平移），逐轮记录",
        "drift_model": {
            "channel": "truth-side pupil tilt injected in DriftBench._extract_ctrl_phase",
            "direction_unit": list(DRIFT_DIRECTION),
            "magnitudes_px": drifts,
        },
        "arms": list(ARMS),
        "config": {
            "shapes": shapes,
            "shape_half_px": {s: list(SHAPE_HALF_PX[s]) for s in shapes},
            "rounds": int(args.rounds),
            "feedback_updates": int(args.rounds) - 1,
            "solve_steps": SOLVE_STEPS,
            "refine_steps": REFINE_STEPS,
            "lr": LR,
            "min_lr_ratio": MIN_LR_RATIO,
            "adam_betas": [ADAM_BETA1, ADAM_BETA2],
            "citl_gain": CITL_GAIN,
            "citl_smooth_sigma": CITL_SMOOTH_SIGMA,
            "deadband_px": DEADBAND_PX,
            "fallback_max_px": FALLBACK_MAX_PX,
            "estimate_gates": {
                "max_shift_px": MAX_SHIFT_PX,
                "max_mismatch": MAX_MISMATCH,
            },
            "seed": int(args.seed),
            "calibration_record": str(calibration_path),
            "roi_size": list(calibration.roi_size),
            "roi_center": list(calibration.roi_center),
        },
        "torch": torch.__version__,
        "numpy": np.__version__,
        "runs": [],
    }

    started = time.perf_counter()
    for shape in shapes:
        half_w, half_h = SHAPE_HALF_PX[shape]
        spec = TargetSpec(shape=shape, half_w_px=half_w, half_h_px=half_h)
        for drift in drifts:
            drift_px = (drift * DRIFT_DIRECTION[0], drift * DRIFT_DIRECTION[1])
            for arm in ARMS:
                t0 = time.perf_counter()
                row = _run_case(
                    calibration,
                    arm=arm,
                    spec=spec,
                    drift_px=drift_px,
                    seed=int(args.seed),
                    rounds=int(args.rounds),
                    device=args.device,
                )
                payload["runs"].append(row)
                logger.info(
                    "{} drift={:.1f}px {} -> pearson={:.3f} cv={:.3f} ee={:.3f} 估漂={:.2f}px ({:.1f}s)",
                    shape,
                    drift,
                    arm,
                    row["final"]["target_pearson_roi"],
                    row["final"]["core_cv_bgsub"],
                    row["final"]["ee_window"],
                    math.hypot(row["final_motion"]["dx"], row["final_motion"]["dy"]),
                    time.perf_counter() - t0,
                )

    payload["summary"] = _summarise(payload["runs"], drifts)
    payload["elapsed_s"] = round(time.perf_counter() - started, 2)
    payload["reproduction"] = (
        ".\\.venv\\Scripts\\python.exe scripts\\slm\\dynamic_feedback_physics.py "
        f"--calibration \"{calibration_path}\" --rounds {int(args.rounds)} "
        f"--shapes {','.join(shapes)} --drifts {','.join(f'{d:g}' for d in drifts)}"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    logger.info("写入 {}（{} 条用例，{} 段汇总）", out, len(payload["runs"]), len(payload["summary"]["aggregate"]))
    for row in payload["summary"]["aggregate"]:
        logger.info(
            "汇总 drift={:.0f}px {}: pearson={:.3f} cv={:.3f} ee={:.3f} 门通过={}/{} | 对齐诊断 pearson={:.3f} cv={:.3f} ee={:.3f} 门通过={}/{} | 残余={:.2f}px 有效={}/{}",
            row["drift_norm_px"],
            row["arm"],
            row["mean_final_pearson"],
            row["mean_final_cv"],
            row["mean_final_ee"],
            row["n_gate_pass"],
            row["n_shapes"],
            row["mean_final_aligned_pearson"],
            row["mean_final_aligned_cv"],
            row["mean_final_aligned_ee"],
            row["n_gate_pass_aligned"],
            row["n_shapes"],
            row["mean_residual_drift_px"],
            row["n_estimate_valid"],
            row["n_shapes"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
