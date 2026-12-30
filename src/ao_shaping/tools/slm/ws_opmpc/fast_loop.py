"""无相位缓存的限时离轴闭环。台架生命周期由调用方管理。"""

from __future__ import annotations

import math
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from threading import Event, Thread
from time import perf_counter, time_ns
from typing import Any

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import (
    TargetContext,
    prepare_target_context_from_masks,
)
from ao_shaping.tools.slm.ws_opmpc.bench import (
    SimulatedWSOPMPCBench,
    validate_bench_geometry,
)
from ao_shaping.tools.slm.ws_opmpc.session import (
    WSOPMPCConfig,
)
from ao_shaping.utils.image.offaxis_roi import (
    TARGET_CHANGE_IDENTICAL,
    TARGET_CHANGE_SIZE,
    TARGET_CHANGE_TRANSLATION,
    TargetSpec,
    evaluate_mask_support,
    mask_bbox_spec,
    validate_target_geometry,
)
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration
from ao_shaping.tools.slm.ws_opmpc.session_state import shift_eff_target_2d


@dataclass
class LoopResult:
    status: str = "failed_quality"
    total_ms: float = 0.0
    first_frame_ms: float | None = None
    first_gate_pass_ms: float | None = None
    confirmed_pass_ms: float | None = None
    writes: int = 0
    feedbacks: int = 0
    context_ms: float = 0.0
    init_ms: float = 0.0
    rounds: list[dict[str, Any]] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    panels: list[np.ndarray] = field(default_factory=list)


@dataclass
class PhaseSolutionCache:
    """跨目标复用的相位、核心上下文与有效目标。"""

    spec: TargetSpec
    phase: torch.Tensor
    ctx: Any
    effective_target: torch.Tensor
    metrics: Any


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


def shift_target_np(target_np: np.ndarray, dx_px: float, dy_px: float) -> np.ndarray:
    """以零边界平移 CPU 目标，供纯位移缓存复用。"""
    ix = int(round(dx_px))
    iy = int(round(dy_px))
    if ix == 0 and iy == 0:
        return target_np.copy()
    shifted = np.roll(target_np, shift=(iy, ix), axis=(0, 1))
    if iy > 0:
        shifted[:iy, :] = 0.0
    elif iy < 0:
        shifted[iy:, :] = 0.0
    if ix > 0:
        shifted[:, :ix] = 0.0
    elif ix < 0:
        shifted[:, ix:] = 0.0
    return shifted


def _retarget_cached_context(
    cache: PhaseSolutionCache,
    spec: TargetSpec,
    *,
    translate_dx_px: float,
    translate_dy_px: float,
) -> TargetContext:
    """平移复用缓存上下文：保留反向传播结构，更新目标、版本与平移量。"""
    effective = shift_eff_target_2d(cache.effective_target, translate_dx_px, translate_dy_px)
    zero_translation = math.isclose(translate_dx_px, 0.0, abs_tol=0.25) and math.isclose(
        translate_dy_px, 0.0, abs_tol=0.25
    )
    translated_target_np = (
        cache.ctx.target_np.copy() if zero_translation else shift_target_np(
            cache.ctx.target_np, translate_dx_px, translate_dy_px
        )
    )
    translated_core_np = (
        cache.ctx.core_np.copy() if zero_translation else shift_target_np(
            cache.ctx.core_np, translate_dx_px, translate_dy_px
        )
    )
    version = sha256(f"{spec.geometry_fingerprint}|{spec.offset_x_px}|{spec.offset_y_px}".encode()).hexdigest()
    ctx = prepare_target_context_from_masks(
        translated_target_np,
        translated_core_np,
        device=cache.effective_target.device,
        eval_h=cache.ctx.target_preview.shape[0],
        eval_w=cache.ctx.target_preview.shape[1],
    )
    ctx.target_t = effective
    ctx.target_preview = cache.ctx.target_preview
    ctx.spec = spec
    ctx.target_version = version
    ctx.support_evidence = cache.ctx.support_evidence
    ctx.mask_geometry = cache.ctx.mask_geometry
    return ctx


# 仿真预留值（秒），不用于真机排程。仿真台架没有真实丢帧或相机传输。
_READOUT_S = 0.015
_EVALUATION_S = 0.035
_RELEASE_S = 0.010
#: 协作式取消的分片等待粒度与超时后等待工作线程收尾的上限（秒）。
_CANCEL_SLICE_S = 0.002
_CANCEL_JOIN_S = 0.050

#: 逐轮变化的分辨下限，沿用冻结判据里"质量等价"的容差（Pearson ≥ -0.02、CV ≤ +0.02）：
#: 小于该量的逐轮变化与判据分辨率同阶，不能作为"仍在改善"的证据。
_CONVERGENCE_RESOLUTION = 0.02
#: Pearson 距门限的余量；贴门附近仍算有余量，继续精校与复测。
_PEARSON_GATE_MARGIN = 0.05
#: CV 余量比例：CV 仍高于"门限 × 该比例"时视为有余量。
_CV_HEADROOM_FRACTION = 0.5


class CaptureCancelled(RuntimeError):
    """仿真采集在模拟等待中被协作式取消：没有产生可用于判定的帧。"""


class CancellableSimulatedBench(SimulatedWSOPMPCBench):
    """仿真台架的可取消变体：把模拟写入与稳定等待换成可中断的分片等待。

    只改变等待方式，帧生成、曝光、配准序号与释放语义与父类一致；取消只终止
    "尚未拿到帧"的采集，已出图的帧不受影响。
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cancel_event = Event()

    @property
    def cancel_event(self) -> Event:
        return self._cancel_event

    def request_cancel(self) -> Event:
        self._cancel_event.set()
        return self._cancel_event

    def clear_cancel(self) -> None:
        self._cancel_event.clear()

    def _wait_cancellable(self, seconds: float) -> None:
        deadline = perf_counter() + max(0.0, float(seconds))
        while True:
            remaining = deadline - perf_counter()
            if remaining <= 0.0:
                return
            if self._cancel_event.wait(min(remaining, _CANCEL_SLICE_S)):
                raise CaptureCancelled("仿真采集在模拟等待中被取消")

    def push_phase(self, gray_u16: np.ndarray) -> float:
        """与父类同语义的下发，只把模拟写入等待改为可取消。"""
        self.push_count += 1
        self._pending_gray = gray_u16.copy()
        self._last_gray = self._pending_gray.copy()
        if self._simulated_slm_write_s > 0.0:
            self._wait_cancellable(self._simulated_slm_write_s)
        return perf_counter()

    def grab_after_settle(
        self,
        t_display_done: float,
        *,
        settle_s: float,
        discard_frames: int,
        n_avg: int = 1,
    ) -> np.ndarray:
        """与父类同语义的稳定等待加出图，只把等待改为可取消。"""
        _ = (discard_frames, n_avg)
        remaining = (float(t_display_done) + float(settle_s)) - perf_counter()
        if remaining > 0.0:
            self._wait_cancellable(remaining)
        if self._pending_gray is None:
            raise RuntimeError("仿真台架没有待出图的相位")
        return self._render_frame(self._pending_gray)


def _convergence(
    metrics: Any,
    prev: Any,
    *,
    gate: bool,
    support_ok: bool,
    pearson_gate: float,
    cv_gate: float,
) -> dict[str, bool]:
    """过了绝对门之后还值不值得继续精校：只看指标本身，与目标形状无关。

    冻结的绝对门（``passes_gate``）不变，本函数只回答"是否已收敛到可以停"：
    逐轮改善量与剩余余量都低于分辨下限才算收敛。停在"刚跨门"会浪费明显
    仍有的改善空间，正是 ``dual_spot`` 早期停机的成因。
    """
    improving = False
    if prev is not None:
        delta_cv = float(prev.core_cv_bgsub) - float(metrics.core_cv_bgsub)
        delta_pearson = float(metrics.target_pearson_roi) - float(prev.target_pearson_roi)
        improving = bool(
            delta_cv > _CONVERGENCE_RESOLUTION or delta_pearson > _CONVERGENCE_RESOLUTION
        )
    pearson_room = float(metrics.target_pearson_roi) < float(pearson_gate) + _PEARSON_GATE_MARGIN
    cv_room = float(metrics.core_cv_bgsub) > _CV_HEADROOM_FRACTION * float(cv_gate)
    headroom = bool(pearson_room or cv_room)
    return {
        "improving": improving,
        "headroom": headroom,
        "pearson_room": bool(pearson_room),
        "cv_room": bool(cv_room),
        "converged": bool(gate and support_ok and not improving and not headroom),
    }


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
    cancel = getattr(bench, "cancel_event", None)
    try:
        if cancel is not None and cancel.is_set():
            raise CaptureCancelled("采集开始前已请求取消")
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
    residual_feedback: bool = False,
    initialization: str | None = None,
    refinement: str = "overlap",
    deadline_s: float = 1.0,
    cache: PhaseSolutionCache | None = None,
) -> LoopResult:
    """从目标接收到反馈修正复测。阻塞采集无法抢占，迟到帧只作诊断。"""
    started = perf_counter()
    received_ns = time_ns()
    if not math.isfinite(deadline_s) or deadline_s <= 0:
        raise ValueError("时限必须为有限正数")
    end = started + deadline_s
    # 交互会话默认 max_rounds_per_target=0 表示不限轮数（按达标暂停）；
    # 限时闭环必须显式给出轮数上限，沿用历史默认 8 轮。
    cfg = WSOPMPCConfig(
        adaptive_settle=False,
        enable_shape_cache=False,
        auto_tune_exposure=False,
        max_rounds_per_target=8,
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
        residual_feedback=residual_feedback,
        refinement=refinement,
        refinement_semantics=(
            "lag0_adaptive_with_prefetch" if refinement == "overlap" else "lag0_serial"
        ),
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
    if cache is not None and isinstance(target, TargetSpec):
        kind = spec.changes_from(cache.spec)
        dx = float(spec.offset_x_px) - float(cache.spec.offset_x_px)
        dy = float(spec.offset_y_px) - float(cache.spec.offset_y_px)
        if kind == TARGET_CHANGE_IDENTICAL:
            ctx = cache.ctx
            effective = cache.effective_target.clone()
            phase = cache.phase.clone()
            result.init_ms = 0.0
        elif kind == TARGET_CHANGE_TRANSLATION:
            ctx = _retarget_cached_context(cache, spec, translate_dx_px=dx, translate_dy_px=dy)
            effective = ctx.target_t.clone()
            phase = shaper.shift_phase_analytically(cache.phase, (dx, dy))
            result.init_ms = 0.0
        elif kind == TARGET_CHANGE_SIZE:
            ctx = shaper.prepare_target_context(spec, shaper.roi_h, shaper.roi_w)
            effective = ctx.target_t.clone()
            phase = shaper.shift_phase_analytically(cache.phase, (dx, dy))
        else:
            ctx = shaper.prepare_target_context(spec, shaper.roi_h, shaper.roi_w)
            effective = ctx.target_t.clone()
            phase = shaper.smooth_quadratic_init(spec)
        evidence["target_change"] = kind
    else:
        ctx = (
            shaper.prepare_target_context(target, shaper.roi_h, shaper.roi_w)
            if isinstance(target, TargetSpec)
            else shaper.prepare_mask_context(target)
        )
        effective = ctx.target_t.clone()
        result.init_ms = 0.0
    evidence.update(target_version=ctx.target_version, support=ctx.support_evidence)
    result.context_ms = (perf_counter() - started) * 1000
    t = perf_counter()
    if cache is None or not isinstance(target, TargetSpec):
        phase = (
            shaper.smooth_quadratic_init(spec)
            if initialization == "default"
            else shaper.mask_quadratic_init(ctx.target_np)
        )
    if cache is None or not isinstance(target, TargetSpec):
        result.init_ms = (perf_counter() - t) * 1000
    # 核心仅有约3×3个采样点时，首帧残差需要更多迭代。计数在上下文准备时随批量同步取回。
    core_128_cnt = ctx.core_128_count
    if core_128_cnt is None:
        core_128_cnt = float(ctx.core_128_count_t.item())
    small_core = residual_feedback and core_128_cnt <= 3 * 3
    excess = None
    prefetched: torch.Tensor | None = None
    prev_phase_sha256: str | None = None
    prev_metrics = None
    cache_hit = cache is not None and isinstance(target, TargetSpec)
    cache_kind = evidence.get("target_change")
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
    passed_index: int | None = None
    last_round_s = 0.0
    try:
        for index in range(cfg.max_rounds_per_target):
            stage = "solve"
            start = perf_counter()
            cancel_reset = getattr(bench, "clear_cancel", None)
            if cancel_reset is not None:
                cancel_reset()
            # 保住通过的前提：最新一次实测仍然过门。历史某轮过门而末轮已退化
            # （见 test_first_hit_is_not_feedback_success）绝不许报 passed。
            # 差分闭环必须有反馈实测。冷启动录图耗时不能作为放弃首次反馈的依据。
            holdable = (
                passed_index is not None
                and bool(result.rounds[-1]["gate"])
                and (not residual_feedback or index > 1)
            )
            if start + reserve > end:
                if holdable:
                    result.status = "passed"
                    result.rounds[-1]["stop_reason"] = "budget_exhausted_after_pass"
                else:
                    result.status = "failed_timeout"
                break
            # 过了门之后继续精校要求下一轮仍能装进预算：用上一轮实际耗时估算，
            # 否则会用一个注定超时的轮次换掉已经达成的通过。
            if holdable and start + reserve + last_round_s > end:
                result.status = "passed"
                result.rounds[-1]["stop_reason"] = "budget_exhausted_after_pass"
                break
            row: dict[str, Any] = {"index": index, "feedback": index > 0}
            row.update(gate=False, target_version=ctx.target_version, start_s=start)
            result.rounds.append(row)
            # P0：精校必须在求解之前拿本轮可用的最新实测帧（上一轮帧）完成。
            # 把精校排到采集窗口里做只能让它在下一轮才生效，等于用陈旧模型求解。
            model_version_before = int(shaper._bench_model_version)
            if excess is not None:
                accepted, gain = shaper.refine_bench_model_online(
                    phase, excess, base_pred=prefetched
                )
                row.update(
                    refine_accepted=bool(accepted),
                    refine_corr_gain=float(gain),
                    refine_base_corr=float(shaper._last_refine_base_corr),
                    refine_skipped=bool(shaper._last_refine_skipped),
                    refine_prefetch_hit=prefetched is not None,
                    refine_input_round=index - 1,
                    refine_input_phase_sha256=prev_phase_sha256,
                )
            else:
                row.update(
                    refine_accepted=False, refine_corr_gain=0.0,
                    refine_base_corr=None, refine_skipped=False,
                    refine_prefetch_hit=False, refine_input_round=None,
                    refine_input_phase_sha256=None,
                )
            prefetched = None
            row["model_before_ms"] = (perf_counter() - start) * 1000
            row["model_version_before_solve"] = model_version_before
            row["model_version"] = int(shaper._bench_model_version)
            citl_start = perf_counter()
            if excess is not None and not residual_feedback:
                effective = shaper.update_effective_target_citl_gpu(
                    effective,
                    ctx,
                    excess,
                    gain=cfg.feedback_gain,
                    smooth_sigma=cfg.smooth_sigma_px,
                )
            t = perf_counter()
            row["citl_ms"] = (t - citl_start) * 1000
            if cache_hit and index == 0 and cache_kind != TARGET_CHANGE_SIZE:
                steps = 0
                lr = 0.0
            else:
                steps = cfg.refine_steps if index else cfg.init_steps
                lr = cfg.refine_lr if index else cfg.init_lr
            if residual_feedback and excess is not None:
                lr = cfg.residual_lr
                steps = max(steps, cfg.residual_steps)
                if small_core and index == 1:
                    steps = max(steps, cfg.small_core_residual_steps)
                candidate = shaper.solve_feedback_residual(ctx, phase, excess, steps=steps, lr=lr)
                row["solver"] = "measured_residual"
            else:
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
            # CUDA 图录制不能与仿真采集线程的 GPU 渲染并发；预取仍与采集重叠。
            if index == 0 and residual_feedback and refinement == "overlap" and cfg.max_rounds_per_target > 1:
                shaper.prepare_feedback_graphs(max(cfg.refine_steps, cfg.residual_steps))
            gray = np.ascontiguousarray(gray).copy()
            row["phase_sha256"] = sha256(gray).hexdigest()
            result.writes += 1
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
            # 采集窗口内 GPU 空闲：顺手预取本轮所推相位的模型预测，
            # 下一轮精校用它当起点，省掉一次注定重复的正向计算。
            # 预取失败不影响主流程（下一轮退回自算）。
            prefetch_t = perf_counter()
            if refinement == "overlap" and index + 1 < cfg.max_rounds_per_target:
                try:
                    prefetched = shaper.forward_roi_128(candidate.detach())
                except Exception:
                    prefetched = None
            row["model_overlap_ms"] = (perf_counter() - prefetch_t) * 1000
            try:
                frame, info = future.result(
                    timeout=max(0.0, end - perf_counter() - _RELEASE_S)
                )
            except TimeoutError:
                result.status = "failed_timeout"
                stage = "capture"
                cancel_event = getattr(bench, "cancel_event", None)
                evidence.update(
                    timeout_stage="capture",
                    cancel_supported=cancel_event is not None,
                )
                row["capture_cancelled"] = True
                if cancel_event is not None:
                    cancel_event.set()
                    evidence["cancel_requested_s"] = perf_counter()
                    worker.join(timeout=_CANCEL_JOIN_S)
                    released = not worker.is_alive()
                    evidence.update(
                        cancel_joined=released,
                        cancel_join_limit_s=_CANCEL_JOIN_S,
                        capture_pending=not released,
                    )
                    bench._capture_pending = not released
                    exc = future.exception() if future.done() else None
                    evidence["cancel_terminal"] = (
                        type(exc).__name__ if exc is not None else "no_frame"
                    )
                else:
                    # 不可取消：只做有界隔离，不声称采集已释放，台架标记为待隔离。
                    evidence.update(cancel_joined=False, capture_pending=True)
                    bench._capture_pending = True
                break
            row.update(info, push_grab_overlap_ms=(perf_counter() - t) * 1000)
            result.frames.append(frame.copy())
            if result.first_frame_ms is None:
                result.first_frame_ms = (perf_counter() - start) * 1000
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
            delta_cv = (
                float(prev_metrics.core_cv_bgsub - metrics.core_cv_bgsub) if prev_metrics is not None else None
            )
            delta_pearson = (
                float(metrics.target_pearson_roi - prev_metrics.target_pearson_roi)
                if prev_metrics is not None
                else None
            )
            # 掩膜实测覆盖下限是独立新增门：原 ``support["ok"]`` 判据不动，
            # 两者都过才算该轮支持域成立。
            support_ok = bool(support.get("ok", False)) and (
                support.get("field_ok") is not False
            )
            verdict = _convergence(
                metrics,
                prev_metrics,
                gate=bool(gate),
                support_ok=support_ok,
                pearson_gate=cfg.target_pearson_gate,
                cv_gate=cfg.target_cv_gate,
            )
            row.update(
                eval_ms=(now - t) * 1000,
                elapsed_ms=(now - started) * 1000,
                metrics=asdict(metrics),
                quality_gate=gate,
                support=support,
                support_ok=support_ok,
                gate=bool(gate and support_ok and now <= end),
                wall_ms=(now - start) * 1000,
                delta_cv=delta_cv,
                delta_pearson=delta_pearson,
                **verdict,
            )
            if index:
                reference = result.rounds[0]["metrics"]["core_cv_bgsub"]
                gain_cv = (reference - metrics.core_cv_bgsub) / reference if reference > 0 else None
                row["open_cv_gain"] = gain_cv
                if row["gate"] and "first_feedback_gain_ok" not in evidence:
                    evidence["first_feedback_gain_ok"] = gain_cv is not None and gain_cv >= 0.15
            phase = candidate
            prev_metrics = metrics
            prev_phase_sha256 = row["phase_sha256"]
            last_round_s = (perf_counter() - start)
            if row["gate"] and passed_index is None:
                passed_index = index
                row["first_pass"] = True
                result.first_gate_pass_ms = (perf_counter() - start) * 1000
            row["feedback"] = True
            result.feedbacks += 1
            if metrics.saturated_px:
                result.status = "failed_saturation"
                break
            if now > end:
                result.status = "failed_timeout"
                break
            # P1：绝对门通过只是"可以停"的必要条件，还要看是否已经收敛；
            # 刚跨门但仍在明显改善或仍留有可观余量时继续精校与复测。
            if index and row["gate"] and verdict["converged"]:
                result.status = "passed"
                row["stop_reason"] = "gate_and_converged"
                if result.confirmed_pass_ms is None:
                    result.confirmed_pass_ms = (perf_counter() - start) * 1000
                break
            if index and row["gate"]:
                row["stop_reason"] = "continue_improving"
                evidence.setdefault("continued_after_gate", []).append(
                    dict(index=index, **{
                        key: verdict[key]
                        for key in ("improving", "headroom", "pearson_room", "cv_room")
                    })
                )
        if result.status == "failed_quality" and passed_index is not None:
            if result.rounds[-1]["gate"]:
                result.status = "passed"
                result.rounds[-1]["stop_reason"] = "rounds_exhausted_after_pass"
            else:
                # 首次命中后又退化：仍以最新实测为准，判失败。
                result.rounds[-1]["stop_reason"] = "degraded_after_pass"
                evidence["pass_lost"] = True
        if residual_feedback and result.status == "passed" and not evidence.get("first_feedback_gain_ok"):
            result.status = "failed_quality"
            evidence["failure"] = "首次过门反馈缺失或相对开环CV改善不足15%"
        evidence["passed_round"] = passed_index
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
