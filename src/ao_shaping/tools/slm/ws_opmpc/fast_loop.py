"""无相位缓存的限时离轴闭环。台架生命周期由调用方管理。"""

from __future__ import annotations

import math
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from threading import Thread
from time import perf_counter, time_ns
from typing import Any

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.tools.slm.ws_opmpc.bench import (
    SimulatedWSOPMPCBench,
    validate_bench_geometry,
)
from ao_shaping.tools.slm.ws_opmpc.session import (
    WSOPMPCConfig,
)
from ao_shaping.utils.image.offaxis_roi import (
    TargetSpec,
    evaluate_mask_support,
    mask_bbox_spec,
    validate_target_geometry,
)
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration


@dataclass
class LoopResult:
    status: str = "failed_quality"
    total_ms: float = 0.0
    context_ms: float = 0.0
    init_ms: float = 0.0
    rounds: list[dict[str, Any]] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    panels: list[np.ndarray] = field(default_factory=list)


def check_target(target: TargetSpec | np.ndarray, cal: Stage1Calibration) -> TargetSpec:
    """内置形状及任意掩膜均检查安全边距与零级隔离。"""
    if isinstance(target, TargetSpec):
        spec = target
    else:
        if target.shape != cal.roi_size[::-1]:
            raise ValueError("目标与标定 ROI 尺寸不一致")
        spec = mask_bbox_spec(target)
    validate_target_geometry(
        spec, cal.roi_size, zero_xy_ccd=cal.zero_xy_ccd, roi_center_xy=cal.roi_center
    )
    return spec


# 仿真预留值（秒），不用于真机排程。仿真台架没有真实丢帧或相机传输。
_READOUT_S = 0.015
_EVALUATION_S = 0.035
_RELEASE_S = 0.010


def _capture(
    bench: SimulatedWSOPMPCBench,
    gray: np.ndarray,
    cfg: WSOPMPCConfig,
    future: Future,
    cutoff: float,
    release: dict[str, Any],
) -> None:
    """单次模拟写入和读出。超时后由同一工作线程收尾，不再提交下一轮。"""
    if not future.set_running_or_notify_cancel():
        return
    try:
        if perf_counter() >= cutoff:
            raise TimeoutError("写入前已超时")
        seq = bench.push_count
        previous = bench._last_frame
        exposure = bench.exposure_ms
        start = perf_counter()
        try:
            frame = bench.push_and_grab(
                gray, settle_s=cfg.settle_s, discard_frames=cfg.discard_frames, n_avg=1
            )
            done = perf_counter()
            actual = bench.current_gray()
            linked = (
                bench.push_count == seq + 1
                and frame is bench._last_frame
                and frame is not previous
                and np.array_equal(actual, gray)
                and exposure == bench.exposure_ms
                and 0 < exposure < math.inf
                and done - start >= cfg.settle_s
            )
            info = dict(
                frame_sequence=bench.push_count,
                exposure_ms=exposure,
                capture_start_s=start,
                capture_end_s=done,
                linked=linked,
                written_sha256=sha256(actual).hexdigest()
                if actual is not None
                else None,
                frame_sha256=sha256(frame).hexdigest(),
            )
        finally:
            release["start_s"] = perf_counter()
            try:
                bench.release_camera()
                release["ok"] = True
            except Exception as exc:
                release.update(ok=False, error=repr(exc))
            finally:
                release["end_s"] = perf_counter()
        info["release_end_s"] = release["end_s"]
        future.set_result((frame, info))
    except Exception as exc:
        future.set_exception(exc)


def run_target(
    shaper: OffAxisPhysicalShaper,
    bench: SimulatedWSOPMPCBench,
    target: TargetSpec | np.ndarray,
    *,
    baseline: bool = False,
    initialization: str | None = None,
    refinement: str = "overlap",
    deadline_s: float = 1.0,
) -> LoopResult:
    """从目标接收到反馈修正复测。阻塞采集无法抢占，迟到帧只作诊断。"""
    started = perf_counter()
    received_ns = time_ns()
    if not math.isfinite(deadline_s) or deadline_s <= 0:
        raise ValueError("时限必须为有限正数")
    end = started + deadline_s
    cfg = WSOPMPCConfig(
        adaptive_settle=False, enable_shape_cache=False, auto_tune_exposure=False
    )
    if not isinstance(bench, SimulatedWSOPMPCBench):
        raise PermissionError("限时求解只允许仿真台架，真机未放行")
    if not bench._opened or getattr(bench, "_capture_pending", False):
        raise RuntimeError("仿真台架未打开或前一次采集仍未释放")
    if initialization is None:
        initialization = "default" if baseline else "quadratic"
    if initialization not in ("default", "quadratic") or refinement not in (
        "serial",
        "overlap",
    ):
        raise ValueError("未知初始化或精校策略")
    from ao_shaping.tools.slm.ws_opmpc.fast_geometry import validate_geometry

    validate_geometry(shaper.calibration, bench)
    result = LoopResult()
    evidence = result.evidence
    evidence.update(
        mode="simulation",
        hardware_accepted=False,
        started_s=started,
        received_unix_ns=received_ns,
        deadline_s=deadline_s,
        initialization=initialization,
        refinement=refinement,
        sequence_source="simulated_push_count",
        worker_pending=False,
    )
    if isinstance(target, np.ndarray):
        target = target.copy()
    if perf_counter() >= end:
        result.status = "failed_timeout"
        result.total_ms = (perf_counter() - started) * 1000
        return result
    validate_bench_geometry(bench, shaper)
    if bench.roi_size != shaper.calibration.roi_size:
        raise ValueError("台架与求解器 ROI 不一致")
    spec = check_target(target, shaper.calibration)
    ctx = (
        shaper.prepare_target_context(target, shaper.roi_h, shaper.roi_w)
        if isinstance(target, TargetSpec)
        else shaper.prepare_mask_context(target)
    )
    evidence.update(target_version=ctx.target_version, support=ctx.support_evidence)
    effective = ctx.target_t.clone()
    result.context_ms = (perf_counter() - started) * 1000
    t = perf_counter()
    phase = (
        shaper.smooth_quadratic_init(spec)
        if initialization == "default"
        else shaper.mask_quadratic_init(ctx.target_np)
    )
    if shaper.device.type == "cuda":
        torch.cuda.synchronize(shaper.device)
    result.init_ms = (perf_counter() - t) * 1000
    excess = None
    reserve = (
        bench._simulated_slm_write_s
        + cfg.settle_s
        + (cfg.discard_frames + 1) * bench.exposure_ms / 1000
        + _READOUT_S
        + _EVALUATION_S
        + _RELEASE_S
    )
    evidence.update(
        reserved_s=reserve,
        simulated_discard=False,
        discard_frames=cfg.discard_frames,
        write_s=bench._simulated_slm_write_s,
        readout_s=_READOUT_S,
        evaluation_s=_EVALUATION_S,
        release_s=_RELEASE_S,
    )
    worker = None
    stage = "solve"
    try:
        for index in range(cfg.max_rounds_per_target):
            stage = "solve"
            start = perf_counter()
            if start + reserve > end:
                result.status = "failed_timeout"
                break
            row: dict[str, Any] = {"index": index, "feedback": index > 0}
            row.update(gate=False, target_version=ctx.target_version, start_s=start)
            result.rounds.append(row)
            if excess is not None and refinement == "serial":
                shaper.refine_bench_model_online(phase, excess)
            row["model_before_ms"] = (perf_counter() - start) * 1000
            citl_start = perf_counter()
            if excess is not None:
                effective = shaper.update_effective_target_citl_gpu(
                    effective,
                    ctx,
                    excess,
                    gain=cfg.feedback_gain,
                    smooth_sigma=cfg.smooth_sigma_px,
                )
            t = perf_counter()
            row["citl_ms"] = (t - citl_start) * 1000
            steps = cfg.refine_steps if index else cfg.init_steps
            lr = cfg.refine_lr if index else cfg.init_lr
            candidate, _ = shaper.optimize_phase(
                effective,
                ctx.core_f_t,
                phase,
                steps=steps,
                lr=lr,
                min_lr_ratio=cfg.min_lr_ratio,
                beta1=cfg.adam_beta1,
                beta2=cfg.adam_beta2,
                core_128_cached=(ctx.core_128_f_t, ctx.core_128_count_t),
            )
            row.update(steps=steps, lr=lr, solve_ms=(perf_counter() - t) * 1000)
            t = perf_counter()
            gray, _ = shaper.compose_panel_gray(candidate)
            settle = cfg.settle_s
            row.update(compose_ms=(perf_counter() - t) * 1000, settle_s=settle)
            t = perf_counter()
            if t + reserve > end:
                result.status = "failed_timeout"
                row["wall_ms"] = (t - start) * 1000
                break
            stage = "capture"
            gray = np.ascontiguousarray(gray).copy()
            row["phase_sha256"] = sha256(gray).hexdigest()
            if index and row["phase_sha256"] == result.rounds[-2]["phase_sha256"]:
                result.status = "failed_unchanged_phase"
                break
            if perf_counter() + reserve > end:
                result.status = "failed_timeout"
                break
            result.panels.append(gray)
            future = Future()
            row["release"] = {}
            worker = Thread(
                target=_capture,
                args=(bench, gray, cfg, future, end - reserve, row["release"]),
                daemon=True,
            )
            bench._capture_pending = True
            worker.start()
            if excess is not None and refinement == "overlap":
                shaper.refine_bench_model_online(phase, excess)
            row["model_overlap_ms"] = (
                (perf_counter() - t) * 1000
                if index and refinement == "overlap"
                else 0.0
            )
            frame, info = future.result(
                timeout=max(0, end - perf_counter() - _RELEASE_S)
            )
            row.update(info, push_grab_overlap_ms=(perf_counter() - t) * 1000)
            result.frames.append(frame.copy())
            if not row["release"]["ok"]:
                result.status = "failed_release"
                break
            if not info["linked"] or info["written_sha256"] != row["phase_sha256"]:
                result.status = "failed_stale_frame"
                break
            if perf_counter() > end:
                result.status = "failed_timeout"
                break
            stage = "evaluation"
            t = perf_counter()
            metrics, excess, _ = shaper.evaluate_roi_gpu(frame, ctx, need_preview=False)
            gate = metrics.passes_gate(cfg.target_pearson_gate, cfg.target_cv_gate)
            support = (
                evaluate_mask_support(target, frame, geometry=ctx.mask_geometry)
                if isinstance(target, np.ndarray)
                else {"ok": True}
            )
            now = perf_counter()
            row.update(
                eval_ms=(now - t) * 1000,
                elapsed_ms=(now - started) * 1000,
                metrics=asdict(metrics),
                quality_gate=gate,
                support=support,
                gate=bool(gate and support["ok"] and now <= end),
                wall_ms=(now - start) * 1000,
            )
            phase = candidate
            if metrics.saturated_px:
                result.status = "failed_saturation"
                break
            if now > end:
                result.status = "failed_timeout"
                break
            if index and row["gate"]:
                result.status = "passed"
                break
    except TimeoutError as exc:
        result.status = "failed_timeout"
        evidence.update(error=repr(exc), stage=stage)
    except Exception as exc:
        result.status = "failed_" + stage
        evidence.update(error=repr(exc), stage=stage)
    finally:
        if worker is not None and worker.ident is not None:
            worker.join(timeout=_RELEASE_S)
            bench._capture_pending = worker.is_alive()
            evidence["worker_pending"] = bench._capture_pending
            if not worker.is_alive():
                evidence["worker_joined_s"] = perf_counter()
            if future.done() and not future.cancelled() and future.exception() is None:
                late_frame, details = future.result(timeout=0)
                if (
                    "frame_sequence" not in row
                    and row.get("phase_sha256") == details["written_sha256"]
                ):
                    row.update(details, late=True, gate=False)
                    result.frames.append(late_frame.copy())
                evidence["release_after_deadline_ms"] = max(
                    0, (details["release_end_s"] - end) * 1000
                )
        finished = perf_counter()
        result.total_ms = (finished - started) * 1000
        evidence.update(deadline_exceeded=finished > end, finished_s=finished)
        if finished > end and result.status in ("passed", "failed_quality"):
            result.status = "failed_timeout"
        if result.rounds:
            result.rounds[-1]["status"] = result.status
    return result
