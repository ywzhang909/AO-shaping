"""采集 + 推理工作线程（不依赖 Qt）。

界面只通过两类对象消费结果：

- :meth:`TrackerWorker.latest`：**单槽**最新帧结果，新帧覆盖旧帧，界面永远只处理最新一帧；
  从而保证「有界的新鲜帧」，不会因为界面刷新慢而堆积无界队列。
- :meth:`TrackerWorker.status`：状态快照（连接中 / 建背景 / 运行 / 错误 / 已断开）。

线程职责：打开相机 → 采集预卷帧并冻结中值背景 → 逐帧检测与跟踪。断开、出错、关闭时
释放相机句柄、清空最新结果并递增 ``generation``，界面据 ``generation`` 丢弃过期数据。
来源、分辨率或曝光发生变化时自动重建冻结背景（旧背景不跨来源/几何/曝光复用）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import queue
import threading
import time
from typing import Callable

import numpy as np
from loguru import logger

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    BackgroundAccumulator,
    DetectionConfig,
    DetectorPipeline,
    FrameAnalysis,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.recorder import RecorderStatus, SceneRecorder
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    FrameSource,
    open_source,
)

#: 曝光相对变化超过该比例即判定「曝光变了」，需要重建冻结背景。
EXPOSURE_CHANGE_REL_TOL = 0.05


def _set_source_exposure(source: FrameSource, exposure_ms: float) -> bool:
    """若来源支持运行时改曝光则下发（仿真来源用；真实相机没有此契约）。"""
    setter = getattr(source, "set_exposure_ms", None)
    if not callable(setter):
        return False
    try:
        setter(exposure_ms)
    except Exception as exc:  # 宽捕获：下发失败不该中断采集线程
        logger.warning("下发曝光失败: {}", exc)
        return False
    return True


@dataclass(frozen=True)
class MonitorFrame:
    """一帧可显示结果：源帧 + 判定 + 现场指标。"""

    frame: np.ndarray
    analysis: FrameAnalysis
    fps: float
    exposure_ms: float | None
    generation: int
    sequence: int


@dataclass(frozen=True)
class MonitorStatus:
    """工作线程状态快照（不可变，界面可安全跨线程读取）。"""

    state: str = "disconnected"  # disconnected | connecting | background | running | error
    message: str = "未连接"
    source: str = ""
    background_frames: int = 0
    background_target: int = DEFAULT_CONFIG.bg_frames
    exposure_ms: float | None = None
    fps: float = 0.0
    frames_processed: int = 0
    generation: int = 0

    @property
    def running(self) -> bool:
        return self.state == "running"

    @property
    def background_progress(self) -> float:
        if self.background_target <= 0:
            return 1.0
        return min(1.0, self.background_frames / float(self.background_target))


class TrackerWorker:
    """相机采集 + 检测推理后台线程（可注入假来源做离屏测试）。"""

    def __init__(
        self,
        config: DetectionConfig = DEFAULT_CONFIG,
        *,
        source_factory: Callable[[CameraSourceSpec], FrameSource] = open_source,
        recorder: SceneRecorder | None = None,
        frame_index_offset: int = 0,
        source_fps: float | None = None,
    ) -> None:
        config.validate()
        self._config = config
        self._source_factory = source_factory
        self._recorder = recorder if recorder is not None else SceneRecorder()
        # 回放可保留素材绝对帧号与时间基；现场采集继续用读帧频率。
        self._recording_enabled = self._recorder.status().enabled
        self._frame_index_offset = frame_index_offset
        self._source_fps = source_fps
        self._lock = threading.Lock()
        self._latest: MonitorFrame | None = None
        self._status = MonitorStatus(background_target=config.bg_frames)
        self._generation = 0
        self._commands: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source: FrameSource | None = None
        # 运行中改曝光的待生效值：(请求值, 是否已生效)。只在采集线程下发到来源，
        # 下一帧即按新曝光读数判定「是否重建背景」。
        self._pending_exposure: tuple[float, bool] | None = None

    # ------------------------------------------------------------------ API
    @property
    def config(self) -> DetectionConfig:
        return self._config

    def connect(self, spec: CameraSourceSpec) -> None:
        """请求连接（幂等）：后台线程负责打开设备与建立冻结背景。"""
        self._ensure_thread()
        self._put(("connect", spec))

    def disconnect(self) -> None:
        """请求断开；线程关闭相机、清空最新结果并递增 generation。"""
        self._put(("disconnect", None))

    def rebuild_background(self, bg_frames: int | None = None) -> None:
        """请求重建冻结背景（可顺带调整预卷帧数）。"""
        self._put(("rebuild", bg_frames))

    def set_exposure_ms(self, exposure_ms: float) -> None:
        """运行时设置曝光（ms）。

        仿真来源把它当成整幅亮度增益下发；来源不支持时（真实相机）不改动设备。
        线程安全：请求先记下，由采集线程在下一帧下发，因此不会每帧重复重建背景。
        """
        value = float(exposure_ms)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"曝光必须是正数: {exposure_ms!r}")
        self._pending_exposure = (value, False)

    def configure_recording(
        self, enabled: bool, pre_roll_s: float = 1.5, post_roll_s: float = 3.0
    ) -> None:
        """更新后台录像参数；编码与落盘不在界面或采集线程执行。"""
        self._recorder.configure(pre_roll_s=pre_roll_s, post_roll_s=post_roll_s)
        self._recording_enabled = enabled
        self._recorder.set_enabled(enabled)

    def recording_status(self) -> RecorderStatus:
        return self._recorder.status()

    def latest(self) -> MonitorFrame | None:
        with self._lock:
            return self._latest

    def status(self) -> MonitorStatus:
        with self._lock:
            return self._status

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def shutdown(self, timeout: float = 8.0) -> None:
        """停止线程并释放相机（进程退出 / 窗口关闭时调用）。"""
        self._stop.set()
        self._put(("disconnect", None), drop_if_full=True)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                # 采集线程被阻塞（如相机 read 挂起）：直接从本线程关闭句柄并清屏，
                # 保证释放相机与递增 generation，不依赖被阻塞线程处理 disconnect。
                logger.warning("采集线程未在 {} s 内退出，强制关闭相机", timeout)
                self._force_close_source()
                thread.join(timeout=timeout)
                if thread.is_alive():
                    logger.warning("采集线程仍未退出（读挂起且句柄已尽力释放）")
        self._thread = None
        self._recorder.close(timeout=timeout)

    def _force_close_source(self) -> None:
        source = self._source
        if source is not None:
            self._close_source(source)
            self._source = None
            self._clear_latest()

    # -------------------------------------------------------------- internals
    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="mosquito-tracker", daemon=True
        )
        self._thread.start()

    def _put(self, command: tuple[str, object], *, drop_if_full: bool = False) -> None:
        try:
            self._commands.put_nowait(command)
        except queue.Full:
            if self._stop.is_set():
                return
            try:
                self._commands.get_nowait()
                self._commands.put_nowait(command)
            except queue.Empty:  # 竞态下最简处理
                if not drop_if_full:
                    logger.debug("命令队列竞态，丢弃命令 {}", command[0])

    def _set_status(self, **changes: object) -> MonitorStatus:
        with self._lock:
            self._status = replace(self._status, generation=self._generation, **changes)
            return self._status

    def _publish(self, item: MonitorFrame) -> None:
        with self._lock:
            self._latest = item
        self._record_frame(item)

    def _record_frame(self, item: MonitorFrame) -> None:
        if self._recording_enabled:
            if not self._recorder.status().enabled:
                self._recorder.set_enabled(True)
            self._recorder.feed(item)

    def _clear_latest(self) -> None:
        # 来源/曝光/背景改变均结束旧录像会话，避免重用 track_id 抑制新触发。
        self._recorder.close()
        with self._lock:
            self._latest = None
            self._generation += 1
            self._status = replace(self._status, generation=self._generation)

    def _run(self) -> None:
        source: FrameSource | None = None
        pipeline = DetectorPipeline(self._config)
        bg_target = self._config.bg_frames
        # 预分配 (N,H,W) uint8 栈，逐帧直接写入；不再保留 frame.copy() 列表 + 二次堆叠。
        bg_acc: BackgroundAccumulator | None = None
        frame_index = 0
        source_frame_index = self._frame_index_offset
        sequence = 0
        background_exposure: float | None = None
        background_shape: tuple[int, int] | None = None
        read_times: list[float] = []

        try:
            while not self._stop.is_set():
                # 供 shutdown 强制关闭使用：记录当前句柄，读挂起时也能释放。
                self._source = source
                command = self._next_command(timeout=0.05 if source is not None else 0.2)
                if command is not None:
                    name, payload = command
                    if name == "connect":
                        if source is not None:
                            self._close_source(source)
                            source = None
                        self._clear_latest()
                        pipeline = DetectorPipeline(self._config)
                        bg_target = self._config.bg_frames
                        bg_acc = None
                        frame_index = 0
                        source_frame_index = self._frame_index_offset
                        read_times = []
                        spec = payload
                        assert isinstance(spec, CameraSourceSpec)
                        self._set_status(
                            state="connecting",
                            message=f"正在打开 {spec.describe()}",
                            source=spec.describe(),
                            background_frames=0,
                            background_target=bg_target,
                            exposure_ms=None,
                            fps=0.0,
                            frames_processed=0,
                        )
                        try:
                            source = self._source_factory(spec)
                            source.open()
                        except Exception as exc:  # 宽捕获：任何打开失败都上报界面
                            source = None
                            logger.exception("相机打开失败: {}", spec.describe())
                            self._set_status(
                                state="error",
                                message=f"相机打开失败: {exc}",
                            )
                            continue
                        background_exposure = source.exposure_ms()
                        # 连接前设置的曝光在此生效（仿真来源的亮度增益）；来源不支持
                        # 运行时改曝光（真实相机）则丢弃，不在每帧重试。
                        pending = self._pending_exposure
                        if pending is not None:
                            if _set_source_exposure(source, pending[0]):
                                background_exposure = source.exposure_ms()
                            self._pending_exposure = None
                        background_shape = None
                        self._set_status(
                            state="background",
                            message="采集预卷帧建立冻结背景",
                            background_frames=0,
                            background_target=bg_target,
                            exposure_ms=background_exposure,
                        )
                    elif name == "disconnect":
                        if source is not None:
                            self._close_source(source)
                            source = None
                        self._clear_latest()
                        self._set_status(
                            state="disconnected",
                            message="已断开",
                            background_frames=0,
                            fps=0.0,
                        )
                    elif name == "rebuild":
                        # 手动重建：立即清屏并递增 generation，避免重建期间 UI 显示旧目标。
                        self._clear_latest()
                        bg_target = int(payload) if payload is not None else bg_target
                        self._config = with_bg_frames(self._config, bg_target)
                        pipeline = DetectorPipeline(self._config)
                        bg_acc = None
                        frame_index = 0
                        if source is not None:
                            background_exposure = source.exposure_ms()
                            background_shape = None
                            self._set_status(
                                state="background",
                                message="重建冻结背景",
                                background_frames=0,
                                background_target=bg_target,
                            )
                        continue

                if source is None:
                    continue

                # 运行中改曝光：下一帧即生效；置位保证同一次请求只下发一次。
                pending = self._pending_exposure
                if pending is not None:
                    value, applied = pending
                    if not applied:
                        _set_source_exposure(source, value)
                        self._pending_exposure = (value, True)
                    else:
                        self._pending_exposure = None

                try:
                    frame = source.read()
                except Exception as exc:  # 宽捕获：采集中断即视为连接失败
                    logger.exception("相机取帧失败")
                    self._close_source(source)
                    source = None
                    self._clear_latest()
                    self._set_status(state="error", message=f"相机取帧失败: {exc}")
                    continue
                if frame is None:
                    time.sleep(0.005)
                    continue
                source_frame_index += 1
                frame = np.ascontiguousarray(frame)
                if frame.dtype != np.uint8 or frame.ndim != 2:
                    logger.warning(
                        "来源返回非 uint8 灰度帧: dtype={} shape={}（已跳过）",
                        frame.dtype,
                        frame.shape,
                    )
                    continue

                read_times.append(time.perf_counter())
                read_times = read_times[-60:]
                fps = 0.0
                if len(read_times) >= 2:
                    span = read_times[-1] - read_times[0]
                    fps = (len(read_times) - 1) / span if span > 0 else 0.0
                exposure_now = source.exposure_ms()
                if pipeline.background is not None and _exposure_changed(
                    background_exposure, exposure_now
                ):
                    logger.info(
                        "曝光变化 {} -> {} ms，重建冻结背景",
                        background_exposure,
                        exposure_now,
                    )
                    # 曝光变化自动重建：清屏并递增 generation，旧目标/旧 Δ 不再显示。
                    self._clear_latest()
                    pipeline = DetectorPipeline(self._config)
                    bg_acc = None
                    frame_index = 0
                    background_exposure = exposure_now
                    background_shape = None
                    self._set_status(
                        state="background",
                        message=f"曝光变化至 {exposure_now} ms，重建冻结背景",
                        background_frames=0,
                    )
                if (
                    pipeline.background is not None
                    and background_shape is not None
                    and frame.shape != background_shape
                ):
                    logger.info("帧尺寸变化 {} -> {}，重建冻结背景", background_shape, frame.shape)
                    # 尺寸变化自动重建：清屏并递增 generation，旧目标/旧 Δ 不再显示。
                    self._clear_latest()
                    pipeline = DetectorPipeline(self._config)
                    bg_acc = None
                    frame_index = 0
                    background_exposure = exposure_now
                    background_shape = None
                    self._set_status(
                        state="background",
                        message="画面尺寸变化，重建冻结背景",
                        background_frames=0,
                    )

                if pipeline.background is None:
                    if bg_acc is None or bg_acc.shape != frame.shape:
                        bg_acc = BackgroundAccumulator(frame.shape, bg_target)
                    bg_acc.add(frame)  # 拷入预分配栈，source 帧缓冲可被复用
                    self._set_status(
                        state="background",
                        background_frames=bg_acc.count,
                        background_target=bg_target,
                        exposure_ms=exposure_now,
                    )
                    # 建背景期间保留录像预卷；没有确认观测，绝不会触发。
                    self._record_frame(MonitorFrame(
                        frame=frame,
                        analysis=FrameAnalysis(
                            frame_index=source_frame_index,
                            valid=False, invalid_reason="正在建立背景", detections=(),
                            confirmed=(), target=None,
                            center=((frame.shape[1] - 1) / 2, (frame.shape[0] - 1) / 2),
                            delta=None,
                        ),
                        fps=self._source_fps if self._source_fps is not None else fps,
                        exposure_ms=exposure_now, generation=self.generation(),
                        sequence=sequence,
                    ))
                    if bg_acc.count < bg_target:
                        continue
                    n_built = bg_acc.count
                    try:
                        pipeline.adopt_background(bg_acc.build(self._config))
                    except Exception as exc:  # 宽捕获：背景失败必须显式上报
                        logger.exception("冻结背景生成失败")
                        self._set_status(state="error", message=f"冻结背景失败: {exc}")
                        bg_acc = None  # 重新采集，避免满栈反复失败
                        continue
                    bg_acc = None  # 释放 N×H×W 栈；背景只保留派生图
                    background_shape = frame.shape
                    background_exposure = exposure_now
                    frame_index = 0
                    self._set_status(
                        state="running",
                        message="运行中",
                        background_frames=n_built,
                        exposure_ms=exposure_now,
                    )
                    continue

                frame_index += 1
                try:
                    analysis = pipeline.analyze(frame, source_frame_index)
                except Exception as exc:  # 宽捕获：单帧错误不应杀掉线程
                    logger.exception("单帧推理失败（帧 {}）", frame_index)
                    self._set_status(state="error", message=f"单帧推理失败: {exc}")
                    continue
                sequence += 1
                with self._lock:
                    generation = self._generation
                self._publish(
                    MonitorFrame(
                        frame=frame,
                        analysis=analysis,
                        fps=self._source_fps if self._source_fps is not None else fps,
                        exposure_ms=exposure_now,
                        generation=generation,
                        sequence=sequence,
                    )
                )
                self._set_status(
                    state="running",
                    message="运行中" if analysis.valid else analysis.invalid_reason,
                    fps=fps,
                    frames_processed=frame_index,
                    exposure_ms=exposure_now,
                    background_frames=bg_target,
                )
        finally:
            if source is not None:
                self._close_source(source)
            self._clear_latest()
            self._set_status(state="disconnected", message="采集线程已停止", fps=0.0)
            logger.info("采集线程退出")

    def _next_command(self, timeout: float) -> tuple[str, object] | None:
        try:
            return self._commands.get(timeout=timeout)
        except queue.Empty:
            return None

    @staticmethod
    def _close_source(source: FrameSource) -> None:
        try:
            source.close()
        except Exception as exc:  # 宽捕获：关闭失败只记录
            logger.warning("关闭相机失败: {}", exc)


def _exposure_changed(before: float | None, now: float | None) -> bool:
    if before is None or now is None:
        return False
    scale = max(abs(before), abs(now), 1e-6)
    return abs(now - before) / scale > EXPOSURE_CHANGE_REL_TOL


__all__ = [
    "MonitorFrame",
    "MonitorStatus",
    "TrackerWorker",
]
