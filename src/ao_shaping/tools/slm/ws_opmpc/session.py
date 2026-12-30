"""WS-OPMPC 无界面高速并行动态闭环会话控制器（供 CLI、脚本与 GUI 共用）。

组合 ``OffAxisPhysicalShaper`` 与 ``WSOPMPCBenchProtocol``，提供线程安全的动态目标热切换、跨形状相位缓存、
硬件-计算并行流水线、空窗 7 维在线残差辨识与事件唤醒 Hold 监测。
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import TargetContext
from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import OffAxisPhysicalShaper
from ao_shaping.tools.slm.ws_opmpc.bench import WSOPMPCBenchProtocol, validate_bench_geometry
from ao_shaping.tools.slm.ws_opmpc.recording import WSOPMPCRecorder
from ao_shaping.tools.slm.ws_opmpc.session_state import (
    CachedShapeSolution,
    DynamicShapingEvent,
    shift_eff_target_2d,
)
from ao_shaping.utils.image.offaxis_roi import (
    FULL_SCALE,
    SHAPE_LABELS,
    TARGET_CHANGE_IDENTICAL,
    TARGET_CHANGE_SIZE,
    TARGET_CHANGE_TRANSLATION,
    DynamicShapingMetrics,
    TargetSpec,
    roi_border_bg_stats,
    validate_target_geometry,
)
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

__all__ = [
    "DynamicShapingEvent",
    "WSOPMPCConfig",
    "WSOPMPCSession",
    "compute_adaptive_settle_s",
]


@dataclass(frozen=True)
class WSOPMPCConfig:
    """动态闭环运行超参（融合 Stage 3 实测采样口径、余弦退火 LR、并行流水线与在线精校）。"""

    settle_s: float = 0.12
    min_settle_s: float = 0.10
    adaptive_settle: bool = True
    discard_frames: int = 1
    converge_n_avg: int = 1
    hold_n_avg: int = 2
    init_steps: int = 24
    refine_steps: int = 12
    init_lr: float = 0.35
    refine_lr: float = 0.26
    min_lr_ratio: float = 0.18
    adam_beta1: float = 0.85
    adam_beta2: float = 0.98
    feedback_gain: float = 0.58
    smooth_sigma_px: float = 3.0
    target_pearson_gate: float = 0.75
    target_cv_gate: float = 0.35
    hold_poll_interval_s: float = 0.50
    hold_pearson_tol: float = 0.03
    hold_cv_tol: float = 0.04
    max_rounds_per_target: int = 0
    auto_tune_exposure: bool = True
    use_cuda_graph: bool = True
    enable_shape_cache: bool = True
    online_model_refine: bool = True
    pipeline_hardware: bool = True
    save_frames: bool = False
    save_dir: str = ""
    roi_size: tuple[int, int] | None = None
    eval_size: tuple[int, int] | None = None
    ctrl_grid: int = 256
    fft_size: int = 512
    patch_size: int | None = None
    psf_sigma_px: float = 1.5
    max_iterations: int = 0
    keep_phase_on_stop: bool = True
    pause_on_gate: bool = False
    residual_lr: float = 0.05
    residual_steps: int = 36
    small_core_residual_steps: int = 96


def compute_adaptive_settle_s(
    prev_phase: torch.Tensor | None,
    new_phase: torch.Tensor,
    mask: torch.Tensor,
    cfg: WSOPMPCConfig,
    *,
    is_target_switch: bool,
) -> float:
    """按光瞳内相位有效增量微调等待时间，始终受限于安全下界 ``min_settle_s``。"""
    if not cfg.adaptive_settle or is_target_switch or prev_phase is None or cfg.settle_s <= cfg.min_settle_s:
        return float(cfg.settle_s)
    diff = torch.abs(torch.remainder(new_phase - prev_phase + math.pi, 2.0 * math.pi) - math.pi)
    delta_rms = float(torch.sqrt((diff.square() * mask).sum() / mask.sum().clamp_min(1.0)).item())
    ratio = min(1.0, max(0.0, delta_rms / 0.45))
    return float(cfg.min_settle_s + ratio * (cfg.settle_s - cfg.min_settle_s))


class WSOPMPCSession:
    """线程安全的高速并行动态闭环会话（支持随时切形、移位、缩放、暂停与保持纠偏）。"""

    def __init__(
        self,
        calibration: Stage1Calibration,
        bench: WSOPMPCBenchProtocol,
        config: WSOPMPCConfig,
        initial_target: TargetSpec,
        on_event: Callable[[DynamicShapingEvent], None] | None = None,
        *,
        device: str | None = None,
    ) -> None:
        if config.roi_size is not None:
            calibration = calibration.with_roi(config.roi_size)
        self.calibration = calibration
        self.bench = bench
        self.config = config
        self._on_event = on_event
        self.shaper = OffAxisPhysicalShaper(
            calibration,
            ctrl_grid=config.ctrl_grid,
            fft_size=config.fft_size,
            device=device,
            use_cuda_graph=config.use_cuda_graph,
            eval_size=config.eval_size,
            patch_slm_px=config.patch_size,
            psf_sigma_px=config.psf_sigma_px,
        )
        self._roi_size = (int(self.shaper.roi_w), int(self.shaper.roi_h))
        self._validate_target(initial_target)

        self._lock = threading.Lock()
        self._desired_target = initial_target
        self._target_version = 1
        self._realign_requested = False
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._pause_ack_event = threading.Event()
        self._bench_opened = False
        self._wakeup_event = threading.Event()
        self._shape_cache: OrderedDict[str, CachedShapeSolution] = OrderedDict()

    def _validate_target(self, target: TargetSpec) -> None:
        validate_target_geometry(
            target,
            self._roi_size,
            zero_xy_ccd=self.calibration.zero_xy_ccd,
            roi_center_xy=self.calibration.roi_center,
        )

    def save_current_phase(self, path: str | Path) -> Path:
        """导出最近一次下发到 SLM 的灰度相位为 CSV（可由 Santec.load_gray_from_csv 回读）。"""
        return self.bench.save_current_phase(path)

    def set_target(self, target: TargetSpec) -> None:
        """在闭环运行期间随时更新目标形状/位置/尺寸（立即唤醒 Hold 等待，零延迟响应）。"""
        self._validate_target(target)
        with self._lock:
            if target != self._desired_target:
                self._desired_target = target
                self._target_version += 1
                self._wakeup_event.set()

    def request_realign(self) -> None:
        """请求重新对齐纯载波 +1 焦点并重新自动定档无饱和曝光。"""
        with self._lock:
            self._realign_requested = True
            self._wakeup_event.set()

    def pause(self, timeout_s: float = 5.0) -> bool:
        """请求暂停并等待工作线程释放相机确认；bench 未打开时立即返回 True。"""
        if self._pause_ack_event.is_set():
            return True
        self._pause_event.clear()
        self._wakeup_event.set()
        if not self._bench_opened:
            return True
        return self._pause_ack_event.wait(timeout=timeout_s)

    def resume(self, *, pearson_gate: float | None = None, cv_gate: float | None = None) -> None:
        if pearson_gate is not None or cv_gate is not None:
            if pearson_gate is None or cv_gate is None or not self._pause_ack_event.is_set():
                raise ValueError("请在暂停确认后同时设置P和CV门限")
            self.config = replace(self.config, target_pearson_gate=pearson_gate, target_cv_gate=cv_gate)
        self._pause_ack_event.clear()
        self._pause_event.set()
        self._wakeup_event.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()
        self._wakeup_event.set()

    def _emit(self, ev: DynamicShapingEvent) -> None:
        if self._on_event is not None:
            self._on_event(ev)

    def _emit_status(self, state: str, round_idx: int, target: TargetSpec, message: str) -> None:
        self._emit(
            DynamicShapingEvent(
                kind="status", state=state, round_index=round_idx, target=target, message=message
            )
        )

    def _meets_training_gates(self, metrics: DynamicShapingMetrics) -> bool:
        return (
            metrics.target_pearson_roi >= self.config.target_pearson_gate
            and metrics.core_cv_bgsub <= self.config.target_cv_gate
        )

    def _gate_record(self) -> dict[str, float]:
        return {
            "target_pearson_gate": self.config.target_pearson_gate,
            "target_cv_gate": self.config.target_cv_gate,
        }

    def _enter_pause(self, round_idx: int, reached: bool = False) -> None:
        """暂停点：释放相机（SLM 与台架锁保持），确认后等待恢复，恢复时重获相机。"""
        with self._lock:
            cur_spec = self._desired_target
        if self._bench_opened:
            release = getattr(self.bench, "release_camera", None)
            if callable(release):
                release()
        self._pause_ack_event.set()
        self._emit_status(
            "paused", round_idx, cur_spec,
            ("P和CV已达标，" if reached else "") + "已暂停：相机已释放，SLM 保持当前相位",
        )
        while not self._pause_event.is_set() and not self._stop_event.is_set():
            self._wakeup_event.wait(timeout=0.05)
            self._wakeup_event.clear()
        if not self._stop_event.is_set():
            reacquire = getattr(self.bench, "reacquire_camera", None)
            if self._bench_opened and callable(reacquire):
                reacquire()
            self._pause_ack_event.clear()
            self._emit_status("converging", round_idx, cur_spec, "已恢复闭环：相机已重新获取")

    def _grab_current_avg(self, n_avg: int) -> np.ndarray:
        grab_fn = self.bench.grab_current
        if n_avg <= 1:
            return grab_fn()
        try:
            return grab_fn(n_avg=n_avg)  # type: ignore[call-arg]
        except TypeError:
            frames = [np.asarray(grab_fn(), dtype=np.float32) for _ in range(n_avg)]
            return np.clip(np.round(np.mean(frames, axis=0)), 0, FULL_SCALE).astype(np.uint16)

    def _align_carrier_spot(self) -> tuple[float, float]:
        zero_ctrl = torch.zeros(
            (self.shaper.ctrl_grid, self.shaper.ctrl_grid),
            dtype=torch.float32,
            device=self.shaper.device,
        )
        carrier_gray, _ = self.shaper.compose_panel_gray(zero_ctrl)
        self.bench.set_exposure_ms(0.040)
        fr = self.bench.push_and_grab(carrier_gray, settle_s=0.14, discard_frames=1, n_avg=2)
        bg, _ = roi_border_bg_stats(fr)
        ex = np.maximum(fr.astype(np.float64) - bg, 0.0)
        py, px = np.unravel_index(int(np.argmax(ex)), ex.shape)
        x0, x1 = max(0, px - 25), min(ex.shape[1], px + 26)
        y0, y1 = max(0, py - 25), min(ex.shape[0], py + 26)
        sub = ex[y0:y1, x0:x1]
        m_sub = sub >= 0.25 * float(sub.max())
        ys, xs = np.mgrid[y0:y1, x0:x1]
        cx = float((xs[m_sub] * sub[m_sub]).sum() / max(float(sub[m_sub].sum()), 1e-9))
        cy = float((ys[m_sub] * sub[m_sub]).sum() / max(float(sub[m_sub].sum()), 1e-9))
        rw, rh = self.bench.roi_size
        dx, dy = cx - rw / 2.0, cy - rh / 2.0
        self.shaper.set_spot_shift(dx, dy)
        self.shaper.reset_online_bench_model()
        self._shape_cache.clear()
        # 对准会重建采样网格并清空图。仅在精校启用且实际支持 CUDA Graph 时准备。
        if self.config.online_model_refine and self.shaper.use_cuda_graph:
            prepare = getattr(self.shaper, "prepare_feedback_graphs", None)
            if prepare is not None:
                prepare(self.config.refine_steps)
        return dx, dy

    def _cache_shape_solution(
        self,
        spec: TargetSpec,
        phase_t: torch.Tensor,
        eff_target_t: torch.Tensor,
        metrics: DynamicShapingMetrics,
        cur_ctx: TargetContext | None = None,
    ) -> None:
        if not self.config.enable_shape_cache:
            return
        self._shape_cache[spec.geometry_fingerprint] = CachedShapeSolution(
            spec=spec,
            phase_t=phase_t.detach().clone(),
            eff_target_t=eff_target_t.detach().clone(),
            metrics=metrics,
            core_ctx=cur_ctx.clone() if cur_ctx is not None else None,
        )
        self._shape_cache.move_to_end(spec.geometry_fingerprint)
        while len(self._shape_cache) > 16:
            self._shape_cache.popitem(last=False)

    def run(self) -> dict[str, Any]:
        """运行整场高速并行动态闭环直至 ``stop()`` 被调用；始终保证台架干净关闭。"""
        save_pool: ThreadPoolExecutor | None = None
        save_root: Path | None = None
        save_futures: deque[Future[Any]] = deque()
        recorder: WSOPMPCRecorder | None = None
        if self.config.save_frames:
            stamp = datetime.now(UTC).strftime("ws_opmpc_%Y%m%dT%H%M%SZ")
            base = Path(self.config.save_dir) if self.config.save_dir else Path("data/debug/ws_opmpc")
            save_root = base / stamp
            save_root.mkdir(parents=True, exist_ok=True)
            save_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ws-io")

        supports_split_hw = (
            self.config.pipeline_hardware
            and callable(getattr(self.bench, "push_phase", None))
            and callable(getattr(self.bench, "grab_after_settle", None))
        )
        slm_pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ws-slm") if supports_split_hw else None
        )

        def _async_save(name: str, arr: np.ndarray) -> None:
            if save_pool is not None and recorder is not None:
                while save_futures and (save_futures[0].done() or len(save_futures) >= 4):
                    save_futures.popleft().result()
                save_futures.append(save_pool.submit(recorder.archive.save_frame, name, arr.copy()))

        def _push_with_overlap(
            gray_u16: np.ndarray,
            *,
            settle_s: float,
            discard_frames: int,
            n_avg: int,
            overlap_work: Callable[[], None] | None = None,
        ) -> np.ndarray:
            if slm_pool is not None:
                push_fut = slm_pool.submit(self.bench.push_phase, gray_u16)  # type: ignore[attr-defined]
                if overlap_work is not None:
                    overlap_work()
                t_disp = float(push_fut.result())
                return self.bench.grab_after_settle(  # type: ignore[attr-defined]
                    t_disp,
                    settle_s=settle_s,
                    discard_frames=discard_frames,
                    n_avg=n_avg,
                )
            if overlap_work is not None:
                overlap_work()
            return self.bench.push_and_grab(
                gray_u16,
                settle_s=settle_s,
                discard_frames=discard_frames,
                n_avg=n_avg,
            )

        round_idx = 0
        # 交互训练没有轮数上限，完整归档由 recorder 负责。
        history_summary: deque[dict[str, Any]] = deque(maxlen=1024 if self.config.pause_on_gate else None)
        try:
            with self._lock:
                cur_spec = self._desired_target
            self._emit_status("connecting", 0, cur_spec, "正在打开台架并配置 +1 级硬件 ROI…")
            self.bench.open()
            self._bench_opened = True
            roi_w, roi_h = self.bench.roi_size
            validate_bench_geometry(self.bench, self.shaper)
            if (int(roi_w), int(roi_h)) != self._roi_size:
                raise ValueError(
                    f"台架实际 ROI {roi_w}x{roi_h} 与会话配置 ROI "
                    f"{self._roi_size[0]}x{self._roi_size[1]} 不一致"
                )

            center = getattr(self.bench, "roi_center", self.calibration.roi_center)
            self.calibration = self.calibration.with_roi(self._roi_size, roi_center=center)
            self.shaper.calibration = self.calibration
            self._validate_target(cur_spec)
            if save_root is not None:
                recorder = WSOPMPCRecorder(save_root, self.calibration, self.config)
            dx, dy = self._align_carrier_spot()
            self._emit_status("calibrating", 0, cur_spec, f"+1 级焦点对准完成: 残差 ({dx:+.2f}, {dy:+.2f}) px")

            best_phase: torch.Tensor | None = None
            best_gray: np.ndarray | None = None
            best_metrics: DynamicShapingMetrics | None = None
            cur_phase: torch.Tensor | None = None
            cur_ctx: TargetContext | None = None
            cur_eff_target_t: torch.Tensor | None = None
            last_excess_t: torch.Tensor | None = None
            pending_refine_pair: tuple[torch.Tensor, torch.Tensor] | None = None
            target_round = 0
            gain = self.config.feedback_gain
            no_improve = 0
            in_hold = False
            exposure_tuned = False
            active_ver = -1
            stop_reason = ""

            while not self._stop_event.is_set():
                with self._lock:
                    reached = (in_hold and self.config.pause_on_gate and active_ver == self._target_version
                               and not self._realign_requested)
                    if reached:
                        self._pause_event.clear()
                if not self._pause_event.is_set():
                    self._enter_pause(round_idx, reached)
                    if self.config.pause_on_gate:
                        in_hold = False
                    continue

                with self._lock:
                    desired_spec = self._desired_target
                    desired_ver = self._target_version
                    need_realign = self._realign_requested
                    self._realign_requested = False
                    self._wakeup_event.clear()

                if self.config.max_iterations > 0 and round_idx >= self.config.max_iterations:
                    stop_reason = f"达到最大迭代次数 {self.config.max_iterations}"
                    break

                if need_realign:
                    dx, dy = self._align_carrier_spot()
                    exposure_tuned = False
                    active_ver = -1
                    pending_refine_pair = None
                    self._emit_status(
                        "calibrating", round_idx, desired_spec,
                        f"已重新对准焦点 ({dx:+.2f}, {dy:+.2f}) px 并准备重定曝光",
                    )

                # ---------- 分支 A: 目标切换或首次启动 ----------
                if desired_ver != active_ver or cur_phase is None or cur_ctx is None or cur_eff_target_t is None:
                    t_step0 = time.perf_counter()
                    cur_spec = desired_spec
                    cached = self._shape_cache.get(cur_spec.geometry_fingerprint) if self.config.enable_shape_cache else None
                    cache_hit = False
                    change_kind = cur_spec.changes_from(cached.spec) if cached is not None else None
                    if change_kind == TARGET_CHANGE_IDENTICAL:
                        p_init = cached.phase_t.clone()
                        cur_eff_target_t = cached.eff_target_t.clone()
                        cur_ctx = cached.core_ctx.clone() if cached.core_ctx is not None else None
                        steps_use = 0
                        lr_use = 0.0
                        cache_hit = True
                    elif change_kind == TARGET_CHANGE_TRANSLATION:
                        d_ox = cur_spec.offset_x_px - cached.spec.offset_x_px
                        d_oy = cur_spec.offset_y_px - cached.spec.offset_y_px
                        p_init = self.shaper.shift_phase_analytically(cached.phase_t, (d_ox, d_oy))
                        cur_eff_target_t = shift_eff_target_2d(cached.eff_target_t, d_ox, d_oy)
                        cur_ctx = cached.core_ctx.clone() if cached.core_ctx is not None else None
                        steps_use = 0
                        lr_use = 0.0
                        cache_hit = True
                    elif change_kind == TARGET_CHANGE_SIZE:
                        d_ox = cur_spec.offset_x_px - cached.spec.offset_x_px
                        d_oy = cur_spec.offset_y_px - cached.spec.offset_y_px
                        p_init = self.shaper.shift_phase_analytically(cached.phase_t, (d_ox, d_oy))
                        cur_ctx = self.shaper.prepare_target_context(cur_spec, roi_h, roi_w)
                        cur_eff_target_t = cur_ctx.target_t.clone()
                        steps_use = self.config.refine_steps
                        lr_use = self.config.refine_lr
                        cache_hit = True
                    else:
                        p_init = self.shaper.smooth_quadratic_init(cur_spec)
                        cur_ctx = self.shaper.prepare_target_context(cur_spec, roi_h, roi_w)
                        cur_eff_target_t = cur_ctx.target_t.clone()
                        steps_use = self.config.init_steps
                        lr_use = self.config.init_lr

                    cur_phase, solve_ms = self.shaper.optimize_phase(
                        cur_eff_target_t,
                        cur_ctx.core_f_t,
                        p_init,
                        steps=steps_use,
                        lr=lr_use,
                        min_lr_ratio=self.config.min_lr_ratio,
                        beta1=self.config.adam_beta1,
                        beta2=self.config.adam_beta2,
                        core_128_cached=(cur_ctx.core_128_f_t, cur_ctx.core_128_count_t),
                    )
                    gray_u16, compose_ms = self.shaper.compose_panel_gray(cur_phase)

                    if self.config.auto_tune_exposure and not exposure_tuned:
                        tune_and_grab = getattr(self.bench, "tune_exposure_and_grab", None)
                        if callable(tune_and_grab):
                            _, fr = tune_and_grab(
                                gray_u16,
                                settle_s=self.config.settle_s,
                                discard_frames=self.config.discard_frames,
                            )
                        else:
                            self.bench.tune_exposure(gray_u16)
                            fr = self.bench.push_and_grab(
                                gray_u16,
                                settle_s=self.config.settle_s,
                                discard_frames=self.config.discard_frames,
                                n_avg=self.config.converge_n_avg,
                            )
                        exposure_tuned = True
                    else:
                        overlap_pair = pending_refine_pair if self.config.online_model_refine else None
                        pending_refine_pair = None

                        def _bg_refine_switch(pair: tuple[torch.Tensor, torch.Tensor] | None = overlap_pair) -> None:
                            if pair is not None:
                                self.shaper.refine_bench_model_online(pair[0], pair[1])

                        fr = _push_with_overlap(
                            gray_u16,
                            settle_s=self.config.settle_s,
                            discard_frames=self.config.discard_frames,
                            n_avg=self.config.converge_n_avg,
                            overlap_work=_bg_refine_switch if overlap_pair is not None else None,
                        )

                    m, excess_t, meas_prev = self.shaper.evaluate_roi_gpu(fr, cur_ctx, need_preview=True)
                    if m.saturated_px > 0 and self.config.auto_tune_exposure:
                        self.bench.set_exposure_ms(max(0.020, self.bench.exposure_ms * 0.65))
                        fr = self._grab_current_avg(self.config.converge_n_avg)
                        m, excess_t, meas_prev = self.shaper.evaluate_roi_gpu(fr, cur_ctx, need_preview=True)

                    best_phase = cur_phase.clone()
                    best_gray = gray_u16.copy()
                    best_metrics = m
                    last_excess_t = excess_t
                    if m.saturated_px == 0:
                        pending_refine_pair = (cur_phase.clone(), excess_t)
                    active_ver = desired_ver
                    target_round = 1
                    round_idx += 1
                    gain = self.config.feedback_gain
                    no_improve = 0
                    in_hold = (
                        self._meets_training_gates(m) if self.config.pause_on_gate
                        else m.passes_gate(self.config.target_pearson_gate, self.config.target_cv_gate)
                    )
                    if in_hold:
                        self._cache_shape_solution(cur_spec, best_phase, cur_eff_target_t, best_metrics, cur_ctx)
                    wall_ms = 1000.0 * (time.perf_counter() - t_step0)
                    _async_save(f"r{round_idx:04d}_{cur_spec.shape}_init.npy", fr)
                    if recorder is not None:
                        recorder.record(round_idx, cur_spec, m, cur_phase, suffix="init", wall_ms=wall_ms,
                            solve_ms=solve_ms, compose_ms=compose_ms, exposure_ms=self.bench.exposure_ms, gain=gain,
                            extra=self._gate_record())

                    self._emit(
                        DynamicShapingEvent(
                            kind="target_switched",
                            state="holding" if in_hold else "converging",
                            round_index=round_idx,
                            target=cur_spec,
                            metrics=m,
                            wall_ms=wall_ms,
                            solve_ms=solve_ms,
                            compose_ms=compose_ms,
                            exposure_ms=self.bench.exposure_ms,
                            target_change=change_kind,
                            message=(
                                f"切至 {SHAPE_LABELS.get(cur_spec.shape, cur_spec.shape)}"
                                f"{'[缓存热启]' if cache_hit else ''} "
                                f"({cur_spec.offset_x_px:+.0f},{cur_spec.offset_y_px:+.0f}px): "
                                f"P={m.target_pearson_roi:.3f}, CV={m.core_cv_bgsub:.3f}, {wall_ms:.0f}ms"
                            ),
                            target_preview=cur_ctx.target_preview,
                            measured_preview=meas_prev,
                            phase_preview=self.shaper.phase_preview_128(cur_phase),
                        )
                    )
                    history_summary.append({"round": round_idx, "shape": cur_spec.shape, **asdict(m)})
                    continue

                # ---------- 分支 B: 已达标保持监测态 ----------
                if in_hold and best_metrics is not None and best_gray is not None:
                    if 0 < self.config.max_rounds_per_target <= target_round:
                        stop_reason = f"单目标达到上限轮数 {self.config.max_rounds_per_target}"
                        break

                    if self.config.online_model_refine and pending_refine_pair is not None:
                        self.shaper.refine_bench_model_online(pending_refine_pair[0], pending_refine_pair[1])
                        pending_refine_pair = None

                    woken = self._wakeup_event.wait(timeout=self.config.hold_poll_interval_s)
                    if self._stop_event.is_set():
                        break
                    if woken:
                        with self._lock:
                            if self._target_version != active_ver or self._realign_requested:
                                continue
                    fr_h = self._grab_current_avg(self.config.hold_n_avg)
                    m_h, excess_h, prev_h = self.shaper.evaluate_roi_gpu(fr_h, cur_ctx, need_preview=True)
                    drifted = (
                        m_h.target_pearson_roi < best_metrics.target_pearson_roi - self.config.hold_pearson_tol
                        or m_h.core_cv_bgsub > best_metrics.core_cv_bgsub + self.config.hold_cv_tol
                        or not m_h.passes_gate(self.config.target_pearson_gate, self.config.target_cv_gate)
                    )
                    round_idx += 1
                    if drifted:
                        in_hold = False
                        target_round = 1
                        last_excess_t = excess_h
                        gain = max(0.30, self.config.feedback_gain * 0.7)
                        msg = f"检测到漂移 (P={m_h.target_pearson_roi:.3f}, CV={m_h.core_cv_bgsub:.3f})，触发自动闭环纠偏"
                    else:
                        target_round += 1
                        msg = f"保持监测: P={m_h.target_pearson_roi:.3f}, CV={m_h.core_cv_bgsub:.3f}"
                    self._emit(
                        DynamicShapingEvent(
                            kind="hold",
                            state="converging" if drifted else "holding",
                            round_index=round_idx,
                            target=cur_spec,
                            metrics=m_h,
                            exposure_ms=self.bench.exposure_ms,
                            message=msg,
                            measured_preview=prev_h,
                            phase_preview=self.shaper.phase_preview_128(cur_phase),
                        )
                    )
                    continue

                # ---------- 分支 C: 活跃 CITL-IFTA 并行负反馈收敛轮 ----------
                assert last_excess_t is not None and best_metrics is not None
                t_r0 = time.perf_counter()
                cur_eff_target_t = self.shaper.update_effective_target_citl_gpu(
                    cur_eff_target_t,
                    cur_ctx,
                    last_excess_t,
                    gain=gain,
                    smooth_sigma=self.config.smooth_sigma_px,
                )
                p_cand, solve_ms = self.shaper.optimize_phase(
                    cur_eff_target_t,
                    cur_ctx.core_f_t,
                    cur_phase,
                    steps=self.config.refine_steps,
                    lr=self.config.refine_lr,
                    min_lr_ratio=self.config.min_lr_ratio,
                    beta1=self.config.adam_beta1,
                    beta2=self.config.adam_beta2,
                    core_128_cached=(cur_ctx.core_128_f_t, cur_ctx.core_128_count_t),
                )
                g_cand, compose_ms = self.shaper.compose_panel_gray(p_cand)
                eff_settle = compute_adaptive_settle_s(
                    cur_phase, p_cand, self.shaper.mask_t, self.config, is_target_switch=False
                )

                overlap_pair = pending_refine_pair if self.config.online_model_refine else None
                pending_refine_pair = None
                cand_phase_preview: list[np.ndarray] = []

                def _bg_round_work(
                    pair: tuple[torch.Tensor, torch.Tensor] | None = overlap_pair,
                    phase_ref: torch.Tensor = p_cand,
                    preview_out: list[np.ndarray] = cand_phase_preview,
                ) -> None:
                    preview_out.append(self.shaper.phase_preview_128(phase_ref))
                    if pair is not None:
                        self.shaper.refine_bench_model_online(pair[0], pair[1])

                fr_cand = _push_with_overlap(
                    g_cand,
                    settle_s=eff_settle,
                    discard_frames=self.config.discard_frames,
                    n_avg=self.config.converge_n_avg,
                    overlap_work=_bg_round_work,
                )
                m_cand, excess_cand, meas_prev_cand = self.shaper.evaluate_roi_gpu(
                    fr_cand, cur_ctx, need_preview=True
                )
                if m_cand.saturated_px > 0 and self.config.auto_tune_exposure:
                    self.bench.set_exposure_ms(max(0.020, self.bench.exposure_ms * 0.70))
                    fr_cand = self._grab_current_avg(self.config.converge_n_avg)
                    m_cand, excess_cand, meas_prev_cand = self.shaper.evaluate_roi_gpu(
                        fr_cand, cur_ctx, need_preview=True
                    )

                improved = m_cand.saturated_px == 0 and m_cand.composite_score() > best_metrics.composite_score()
                if improved:
                    best_phase = p_cand.clone()
                    best_gray = g_cand.copy()
                    best_metrics = m_cand
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= 2:
                        gain = max(0.20, gain * 0.65)

                cur_phase = p_cand
                last_excess_t = excess_cand
                if m_cand.saturated_px == 0:
                    pending_refine_pair = (p_cand.clone(), excess_cand)
                round_idx += 1
                target_round += 1
                wall_ms = 1000.0 * (time.perf_counter() - t_r0)
                _async_save(f"r{round_idx:04d}_{cur_spec.shape}.npy", fr_cand)
                if recorder is not None:
                    recorder.record(round_idx, cur_spec, m_cand, p_cand, wall_ms=wall_ms,
                        solve_ms=solve_ms, compose_ms=compose_ms, exposure_ms=self.bench.exposure_ms, gain=gain,
                        extra=self._gate_record())

                if self.config.pause_on_gate:
                    in_hold = self._meets_training_gates(m_cand)
                    if in_hold:
                        self._cache_shape_solution(cur_spec, cur_phase, cur_eff_target_t, m_cand, cur_ctx)
                elif best_metrics.passes_gate(
                    self.config.target_pearson_gate, self.config.target_cv_gate
                ) or 0 < self.config.max_rounds_per_target <= target_round:
                    if not improved and best_gray is not None and best_phase is not None:
                        fr_cand = _push_with_overlap(
                            best_gray,
                            settle_s=self.config.settle_s,
                            discard_frames=self.config.discard_frames,
                            n_avg=self.config.converge_n_avg,
                        )
                        cur_phase = best_phase.clone()
                        m_cand, last_excess_t, meas_prev_cand = self.shaper.evaluate_roi_gpu(
                            fr_cand, cur_ctx, need_preview=True
                        )
                        best_metrics = m_cand
                        cand_phase_preview = [self.shaper.phase_preview_128(cur_phase)]
                    if best_phase is not None:
                        self._cache_shape_solution(cur_spec, best_phase, cur_eff_target_t, best_metrics, cur_ctx)
                    in_hold = True

                self._emit(
                    DynamicShapingEvent(
                        kind="round",
                        state="holding" if in_hold else "converging",
                        round_index=round_idx,
                        target=cur_spec,
                        metrics=m_cand,
                        wall_ms=wall_ms,
                        solve_ms=solve_ms,
                        compose_ms=compose_ms,
                        exposure_ms=self.bench.exposure_ms,
                        message=(
                            f"第 {round_idx} 轮 ({'达标' if in_hold else ('改善' if improved else '微调')}): "
                            f"P={m_cand.target_pearson_roi:.3f}, CV={m_cand.core_cv_bgsub:.3f}, "
                            f"求解{solve_ms:.0f}ms/合成{compose_ms:.0f}ms/总{wall_ms:.0f}ms"
                        ),
                        measured_preview=meas_prev_cand,
                        phase_preview=(
                            cand_phase_preview[0] if cand_phase_preview else self.shaper.phase_preview_128(cur_phase)
                        ),
                    )
                )
                history_summary.append({"round": round_idx, "shape": cur_spec.shape, **asdict(m_cand)})

            self._emit(
                DynamicShapingEvent(
                    kind="stopped",
                    state="stopped",
                    round_index=round_idx,
                    target=cur_spec,
                    metrics=best_metrics,
                    message=(
                        f"动态闭环已停止（共 {round_idx} 轮"
                        f"{'，' + stop_reason if stop_reason else ''}），正在释放设备并保持 SLM 相位…"
                    ),
                )
            )
            return {"state": "stopped", "rounds": round_idx, "history": list(history_summary)}

        except Exception as exc:  # policy: 线程顶层统一转成 fault 事件并确保 finally 释放设备
            logger.exception("WS-OPMPC 动态闭环异常")
            with self._lock:
                cur_t = self._desired_target
            self._emit(
                DynamicShapingEvent(
                    kind="fault",
                    state="fault",
                    round_index=round_idx,
                    target=cur_t,
                    message=f"运行故障: {exc}",
                )
            )
            return {"state": "fault", "rounds": round_idx, "error": repr(exc), "history": list(history_summary)}
        finally:
            self._bench_opened = False
            if slm_pool is not None:
                slm_pool.shutdown(wait=True)
            try:
                self.bench.close(keep_phase=self.config.keep_phase_on_stop)
            except Exception as exc:  # policy: 关闭失败仅记日志，不覆盖原异常
                logger.error("关闭 WS-OPMPC 台架失败: {}", exc)
            if save_pool is not None:
                for fut in save_futures:
                    try:
                        fut.result(timeout=5.0)
                    except Exception as exc:  # policy: 异步落盘失败不阻断清理
                        logger.warning("异步写盘任务异常: {}", exc)
                save_pool.shutdown(wait=True)
