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
from typing import Any, Callable, Sequence

import numpy as np
from loguru import logger

from ao_shaping.gui.mosquito_tracker.channels import (
    ChannelWeightConfig,
    effective_source_weights,
    load_channel_config,
    weight_config_label,
)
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

#: 状态里的 fps 读数最多每 0.5 s 更新一次；帧本身仍逐帧处理。
FPS_STATUS_INTERVAL_S = 0.5

#: 已连接来源时命令队列用非阻塞轮询：相机 read() 本身已按真实帧率给循环计时，
#: 每帧再阻塞等命令会把吞吐压到 1/timeout（50 ms → 20 fps），直接损害快速抖动
#: 小目标的采样密度。未连接时用 0.2 s 阻塞等 connect/shutdown，避免空转。
COMMAND_POLL_DISCONNECTED_S = 0.2


def fps_from_read_times(read_times: Sequence[float]) -> float:
    """由最近若干帧的真实读帧时刻计算 fps（首尾间隔法），不足两帧返回 0。

    纯函数便于离线锁定；0 表示「尚未测到」，界面据此显示 ``--`` 而不是假的 0 fps。
    """
    if len(read_times) < 2:
        return 0.0
    span = read_times[-1] - read_times[0]
    return (len(read_times) - 1) / span if span > 0 else 0.0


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
    # 累计观测条数（确认目标的观测行），与 sidecar 的 obs 行数同口径。
    # 注意区别于单帧 det=len(analysis.detections)：那是瞬时候选框数。
    observations: int = 0
    confirmed_targets: int = 0
    # 累计有候选的帧数（detections 非空）与有确认目标的帧数（当帧确认观测
    # 非空）；按发布的分析帧计，不含建立冻结背景的帧，随帧序号重建清零。
    detected_frames: int = 0
    confirmed_frames: int = 0
    # 帧间速度门控拒绝的配对数（太快/太慢），以及持续静止判定拒绝与结束轨迹数。
    # 均为累计值，重建背景/改参数后清零。
    gate_rejections: int = 0
    static_rejections: int = 0
    static_track_ends: int = 0
    # 通道加权回显：实际生效权重标签（原始灰度/百分比权重/回退原因）。
    channel_label: str = "原始灰度"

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
        channel_config: ChannelWeightConfig | None = None,
    ) -> None:
        config.validate()
        self._config = config
        self._source_factory = source_factory
        self._recorder = recorder if recorder is not None else SceneRecorder()
        # 回放可保留素材绝对帧号与时间基；现场采集继续用读帧频率。
        self._recording_enabled = self._recorder.status().enabled
        self._frame_index_offset = frame_index_offset
        self._source_fps = source_fps
        # 状态里的 fps 读数做低频推送：帧仍逐帧处理，界面读数每 0.5 s 才变一次。
        self._published_fps = 0.0
        self._fps_publish_time = 0.0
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
        # 通道加权配置：显式注入优先，否则装载持久化的手动/自动配置。
        # 连接后由采集线程下发到来源。
        self._channel_config: ChannelWeightConfig = (
            channel_config if channel_config is not None else load_channel_config()
        )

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

    def configure_detection(self, **changes: Any) -> None:
        """运行时更新检测/门控参数：后台校验后重建流水线与冻结背景。

        界面改速度门限或静止判定后调用；``fps`` 口径由每帧实时帧率换算，
        ``static_frames`` 仅在帧率未知时作为回退。参数非法时当场抛错，不打断采集。
        """
        cfg = replace(self._config, **changes)
        cfg.validate()
        self._config = cfg
        self._put(("configure_detection", cfg))

    def set_exposure_ms(self, exposure_ms: float) -> None:
        """运行时设置曝光（ms）。

        仿真来源把它当成整幅亮度增益下发；来源不支持时（真实相机）不改动设备。
        线程安全：请求先记下，由采集线程在下一帧下发，因此不会每帧重复重建背景。
        """
        value = float(exposure_ms)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"曝光必须是正数: {exposure_ms!r}")
        self._pending_exposure = (value, False)

    def configure_channel_weights(
        self,
        config: ChannelWeightConfig | None = None,
        *,
        mode: str | None = None,
        weights: tuple[float, float, float] | None = None,
    ) -> None:
        """运行时更新通道加权配置；切换模式/权重后重建冻结背景。

        ``manual`` 权重由 ``channels`` 归一化校验，非法权重当场抛错（保持原灰度
        的措辞见 `normalize_channel_weights` 契约）；``auto`` 由来源采样后自动选择。
        """
        if config is None:
            current = self._channel_config
            config = ChannelWeightConfig(
                mode=mode if mode is not None else current.mode,
                weights=weights if weights is not None else current.weights,
            )
        config.normalized_mode()
        if config.normalized_mode() == "manual" and config.normalized_weights() is None:
            raise ValueError(
                f"非法通道权重: {config.weights!r}（需三个非负有限数，且不全为零）"
            )
        self._channel_config = config
        self._put(("channel_config", config))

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

    def _publish_fps(self, fps: float) -> float:
        """低频发布真实帧率；0（未测到）立即清零，连通/断开也走这里。"""
        value = float(fps)
        if value <= 0.0 or not math.isfinite(value):
            self._published_fps = 0.0
            self._fps_publish_time = 0.0
            return 0.0
        now = time.perf_counter()
        if (
            self._published_fps <= 0.0
            or now - self._fps_publish_time >= FPS_STATUS_INTERVAL_S
        ):
            self._published_fps = value
            self._fps_publish_time = now
        return self._published_fps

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
        obs_total = 0
        seen_track_ids: set[int] = set()
        detected_total = 0
        confirmed_total = 0
        source_frame_index = self._frame_index_offset
        sequence = 0
        background_exposure: float | None = None
        background_shape: tuple[int, int] | None = None
        read_times: list[float] = []
        channel_rev = 0

        try:
            while not self._stop.is_set():
                # 供 shutdown 强制关闭使用：记录当前句柄，读挂起时也能释放。
                self._source = source
                command = self._next_command(
                    timeout=0.0 if source is not None else COMMAND_POLL_DISCONNECTED_S
                )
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
                        self._publish_fps(0.0)
                        obs_total = 0
                        seen_track_ids = set()
                        detected_total = 0
                        confirmed_total = 0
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
                            observations=0,
                            confirmed_targets=0,
                            detected_frames=0,
                            confirmed_frames=0,
                            gate_rejections=0,
                            static_rejections=0,
                            static_track_ends=0,
                        )
                        try:
                            source = self._source_factory(spec)
                            source.open()
                        except Exception as exc:  # 宽捕获：任何打开失败都上报界面
                            source = None
                            self._publish_fps(0.0)
                            logger.exception("相机打开失败: {}", spec.describe())
                            self._set_status(
                                state="error",
                                message=f"相机打开失败: {exc}",
                                fps=0.0,
                            )
                            continue
                        # 连接后立即把当前通道配置下发到来源（含自动采样启动）。
                        if source is not None:
                            self._push_channel_config(source)
                            channel_rev = self._source_channel_revision(source)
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
                            channel_label=self._channel_label(source),
                        )
                    elif name == "disconnect":
                        if source is not None:
                            self._close_source(source)
                            source = None
                        self._clear_latest()
                        self._publish_fps(0.0)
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
                        obs_total = 0
                        seen_track_ids = set()
                        detected_total = 0
                        confirmed_total = 0
                        if source is not None:
                            background_exposure = source.exposure_ms()
                            background_shape = None
                            self._set_status(
                                state="background",
                                message="重建冻结背景",
                                background_frames=0,
                                background_target=bg_target,
                                observations=0,
                                confirmed_targets=0,
                                detected_frames=0,
                                confirmed_frames=0,
                            )
                        continue
                    elif name == "configure_detection":
                        # 参数改动：整条流水线换掉，重置跟踪并重建背景；来源不必重开。
                        assert isinstance(payload, DetectionConfig)
                        self._clear_latest()
                        self._config = payload
                        pipeline = DetectorPipeline(payload)
                        bg_target = payload.bg_frames
                        bg_acc = None
                        frame_index = 0
                        obs_total = 0
                        seen_track_ids = set()
                        detected_total = 0
                        confirmed_total = 0
                        background_shape = None
                        background_exposure = (
                            source.exposure_ms() if source is not None else None
                        )
                        read_times = []
                        self._publish_fps(0.0)
                        if source is not None:
                            self._set_status(
                                state="background",
                                message="检测参数已更新，重建冻结背景",
                                background_frames=0,
                                background_target=bg_target,
                                exposure_ms=background_exposure,
                                observations=0,
                                confirmed_targets=0,
                                detected_frames=0,
                                confirmed_frames=0,
                                gate_rejections=0,
                                static_rejections=0,
                                static_track_ends=0,
                            )
                        else:
                            self._set_status(
                                state="disconnected",
                                message="检测参数已更新，请重新连接",
                                background_target=bg_target,
                                gate_rejections=0,
                                static_rejections=0,
                                static_track_ends=0,
                            )
                        continue
                    elif name == "channel_config":
                        # 通道配置变更：下发来源并重建冻结背景（来源不必重开）。
                        assert isinstance(payload, ChannelWeightConfig)
                        if source is not None:
                            self._push_channel_config(source)
                            channel_rev = self._source_channel_revision(source)
                            self._clear_latest()
                            pipeline = DetectorPipeline(self._config)
                            bg_acc = None
                            frame_index = 0
                            obs_total = 0
                            seen_track_ids = set()
                            detected_total = 0
                            confirmed_total = 0
                            background_shape = None
                            background_exposure = source.exposure_ms()
                            read_times = []
                            self._publish_fps(0.0)
                            self._set_status(
                                state="background",
                                message="通道配置已更新，重建冻结背景",
                                background_frames=0,
                                background_target=bg_target,
                                exposure_ms=background_exposure,
                                observations=0,
                                confirmed_targets=0,
                                detected_frames=0,
                                confirmed_frames=0,
                                gate_rejections=0,
                                static_rejections=0,
                                static_track_ends=0,
                            )
                        else:
                            self._set_status(
                                state="disconnected",
                                message="通道配置已更新，请重新连接",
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
                fps = fps_from_read_times(read_times)
                status_fps = self._publish_fps(fps)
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

                # 通道权重自动解析完成（来源内部 revision 递增）：背景用旧权重建成，
                # 必须重建，否则冻结背景与当前加权口径不一致。建背景期间同样清空
                # 已累积的旧权重预卷帧。
                rev = self._source_channel_revision(source)
                if rev != channel_rev:
                    channel_rev = rev
                    logger.info("通道权重已更新，重建冻结背景")
                    self._clear_latest()
                    pipeline = DetectorPipeline(self._config)
                    bg_acc = None
                    frame_index = 0
                    background_exposure = exposure_now
                    background_shape = None
                    self._set_status(
                        state="background",
                        message="通道权重已更新，重建冻结背景",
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
                        self._publish_fps(0.0)
                        self._set_status(
                            state="error",
                            message=f"冻结背景失败: {exc}",
                            fps=0.0,
                        )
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
                    analysis = pipeline.analyze(frame, source_frame_index, fps=fps)
                except Exception as exc:  # 宽捕获：单帧错误不应杀掉线程
                    logger.exception("单帧推理失败（帧 {}）", frame_index)
                    self._publish_fps(0.0)
                    self._set_status(
                        state="error", message=f"单帧推理失败: {exc}", fps=0.0
                    )
                    continue
                sequence += 1
                if pipeline.exposure_recovery_ready:
                    # 画面曝光跳变后已连续稳定到阈值：丢弃旧背景与跟踪状态，
                    # 用当前稳定画面重建冻结背景，然后继续识别。
                    logger.info("曝光突变后画面已稳定，自动重建冻结背景")
                    self._clear_latest()
                    pipeline = DetectorPipeline(self._config)
                    bg_acc = None
                    frame_index = 0
                    obs_total = 0
                    seen_track_ids = set()
                    detected_total = 0
                    confirmed_total = 0
                    background_shape = None
                    background_exposure = exposure_now
                    self._set_status(
                        state="background",
                        message="曝光突变后画面已稳定，重建冻结背景",
                        background_frames=0,
                        background_target=bg_target,
                        exposure_ms=exposure_now,
                        observations=0,
                        confirmed_targets=0,
                        detected_frames=0,
                        confirmed_frames=0,
                        gate_rejections=0,
                        static_rejections=0,
                        static_track_ends=0,
                    )
                    continue
                with self._lock:
                    generation = self._generation
                # 本帧真实发生的观测（与 sidecar obs 行同口径）。
                current_obs = analysis.current_confirmations
                obs_total += len(current_obs)
                if analysis.valid and analysis.detections:
                    detected_total += 1
                if current_obs:
                    confirmed_total += 1
                for obs in current_obs:
                    seen_track_ids.add(int(obs.track_id))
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
                    fps=status_fps,
                    frames_processed=frame_index,
                    exposure_ms=exposure_now,
                    background_frames=bg_target,
                    observations=obs_total,
                    confirmed_targets=len(seen_track_ids),
                    detected_frames=detected_total,
                    confirmed_frames=confirmed_total,
                    gate_rejections=pipeline.gate_rejections,
                    static_rejections=pipeline.static_rejections,
                    static_track_ends=pipeline.static_track_ends,
                    channel_label=self._channel_label(source),
                )
        finally:
            self._publish_fps(0.0)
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

    def _push_channel_config(self, source: FrameSource) -> None:
        """把当前通道配置下发到来源；来源不支持时按夹具视为已生效。"""
        setter = getattr(source, "set_channel_config", None)
        if callable(setter):
            try:
                setter(self._channel_config)
            except Exception as exc:  # 宽捕获：下发失败不中断采集
                logger.warning("下发通道配置失败: {}", exc)
            return
        logger.debug("来源不支持通道配置，保持原灰度")

    @staticmethod
    def _source_channel_revision(source: FrameSource) -> int:
        """读来源通道版本号；支持属性（``@property``）或方法两种形态。"""
        getter = getattr(source, "channel_revision", None)
        if getter is None:
            return 0
        try:
            if callable(getter):
                return int(getter())
            return int(getter)  # 属性形态：直接取值
        except Exception:  # 宽捕获：读不到就当没变
            return 0

    def _channel_label(self, source: FrameSource | None) -> str:
        """当前生效通道标签：优先来源实测，来源不支持时按请求配置推断。"""
        status = getattr(source, "channel_status", None)
        if callable(status):
            try:
                label = status().get("label")
                if label:
                    return str(label)
            except Exception:  # 宽捕获：回显失败退回配置推断
                pass
        return self._channel_label_from_config(self._channel_config)

    @staticmethod
    def _channel_label_from_config(config: ChannelWeightConfig) -> str:
        """按请求配置推断回显（夹具来源没有实测时的口径）。"""
        weights, reason, _pending = effective_source_weights(config)
        if weights is not None:
            return weight_config_label(weights)
        if reason:
            return f"原始灰度({reason})"
        return "原始灰度"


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
