"""采集 + 推理工作线程（不依赖 Qt）。

界面只通过两类对象消费结果：

- :meth:`TrackerWorker.latest`：**单槽**最新识别结果，新帧覆盖旧帧；
- :meth:`TrackerWorker.take_preview`：最近一幅已有识别结果的画面（识别与画面解耦，
  画面不等识别；画面与结果按帧序号同帧配对）；保留窗口有界，不会因为界面刷新慢
  而堆积无界队列。
- :meth:`TrackerWorker.status`：状态快照（连接中 / 建背景 / 运行 / 错误 / 已断开）。

线程职责：打开相机 → 采集预卷帧并冻结中值背景 → 逐帧检测与跟踪。断开、出错、关闭时
释放相机句柄、清空最新结果并递增 ``generation``，界面据 ``generation`` 丢弃过期数据。
来源、分辨率或通道权重发生变化时自动重建冻结背景（旧背景不跨来源/几何/通道复用）；
画面平均亮度突变后由检测流水线进入恢复期，稳定后通知重建冻结背景。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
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
from ao_shaping.gui.mosquito_tracker.darkframe import (
    DARK_DEFAULT_FRAMES,
    DEFAULT_DARK_EXPOSURES_MS,
)
from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    Background,
    BackgroundAccumulator,
    DetectionConfig,
    DetectorPipeline,
    DynamicBackgroundWindow,
    FrameAnalysis,
    build_mode_background,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.preroll_calibration import (
    CALIBRATION_STEP_DARK,
    CALIBRATION_STEP_PREROLL,
    CalibrationProgress,
    CalibrationResult,
    PrerollCalibration,
    PrerollRequest,
)
from ao_shaping.gui.mosquito_tracker.preview_channel import PreviewSlot, shrink
from ao_shaping.gui.mosquito_tracker.recorder import RecorderStatus, SceneRecorder
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    FrameSource,
    open_source,
)

#: 状态里的 fps 读数最多每 0.5 s 更新一次；帧本身仍逐帧处理。
FPS_STATUS_INTERVAL_S = 0.5

#: 已连接来源时命令队列用非阻塞轮询：相机 read() 本身已按真实帧率给循环计时，
#: 每帧再阻塞等命令会把吞吐压到 1/timeout（50 ms → 20 fps），直接损害快速抖动
#: 小目标的采样密度。未连接时用 0.2 s 阻塞等 connect/shutdown，避免空转。
COMMAND_POLL_DISCONNECTED_S = 0.2

#: 送给界面的原生帧最多保留的像素宽度；超过则等比降采样后再发布。
#: 预览只为看清画面，检测与录像仍用原生帧（录像不受影响）。
PREVIEW_MAX_WIDTH = 1280



def fps_from_read_times(read_times: Sequence[float]) -> float:
    """由最近若干帧的真实读帧时刻计算 fps（首尾间隔法），不足两帧返回 0。

    纯函数便于离线锁定；0 表示「尚未测到」，界面据此显示 ``--`` 而不是假的 0 fps。
    """
    if len(read_times) < 2:
        return 0.0
    span = read_times[-1] - read_times[0]
    return (len(read_times) - 1) / span if span > 0 else 0.0


def _set_source_exposure(source: FrameSource, exposure_ms: float) -> float | None:
    """把曝光下发给来源，返回来源报告的**生效值**；来源不支持时返回 ``None``。

    真实相机来源带 ``set_exposure_ms``（委托到驱动 ``set_exposure_ms``，MiiCam 走
    Stop→put_ExpoTime→重启拉流的快速通道），返回值是设备侧钳制 / 量化后的真值；
    仿真来源把它当亮度增益（其 ``set_exposure_ms`` 无返回值 ⇒ 回读其 ``exposure_ms()``）。
    """
    setter = getattr(source, "set_exposure_ms", None)
    if not callable(setter):
        return None
    try:
        applied = setter(exposure_ms)
    except Exception as exc:  # 宽捕获：下发失败不该中断采集线程
        logger.warning("下发曝光失败: {}", exc)
        return None
    value: float | None
    if applied is None:
        reader = getattr(source, "exposure_ms", None)
        value = None
        if callable(reader):
            try:
                readback = reader()
                value = None if readback is None else float(readback)
            except Exception as exc:  # 宽捕获：回读失败按「不知生效值」
                logger.debug("曝光下发后回读失败: {}", exc)
    else:
        value = float(applied)
    logger.info("曝光下发：请求 {} ms → 生效 {} ms", exposure_ms, value)
    return value


@dataclass(frozen=True)
class MonitorFrame:
    """一帧可显示结果：源帧 + 判定 + 现场指标。"""

    frame: np.ndarray
    analysis: FrameAnalysis
    fps: float
    exposure_ms: float | None
    generation: int
    sequence: int
    #: 识别坐标所在空间（送入 ``analyze`` 的帧的 ``(高, 宽)``）。预览画面可能被
    #: 等比缩小以降低显示开销，而识别仍在全分辨率帧上做；显示层据此把分析坐标
    #: 折算回画面像素，避免框位放大/偏移。
    analysis_shape: tuple[int, int] | None = None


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
    # 动态背景观测：当前窗口已填充的确认干净帧数、窗口容量（0=关闭）、
    # 已采纳的动态众数背景更新次数。重建/改参数/关闭动态背景后归零。
    dynamic_bg_frames: int = 0
    dynamic_bg_target: int = 0
    dynamic_bg_updates: int = 0
    # 实际建立/采纳背景的次数（初始预卷、手动重建、尺寸/通道变化重建、
    # 曝光稳定自动重建与动态更新均计入），区别于界面显示代次 generation。
    background_builds: int = 0
    # 曝光跳变稳定后因动态建立背景关闭而未自动重建：提示可手动重建。
    background_rebuild_suggested: bool = False
    # 预卷标定进度快照（idle 表示未在标定；界面直接读 step/step_index/step_count/
    # frame_index/frame_total 渲染「第几步、第 i/total 帧」）。
    calibration: CalibrationProgress = field(default_factory=CalibrationProgress)

    @property
    def running(self) -> bool:
        return self.state == "running"

    @property
    def background_progress(self) -> float:
        if self.background_target <= 0:
            return 1.0
        return min(1.0, self.background_frames / float(self.background_target))


class _BackgroundBuildJob:
    """后台构建背景（静态预卷与动态众数共用）：构建耗时移出采集线程。

    采集线程把构建函数（:class:`BackgroundAccumulator` 构建或动态窗口快照的
    众数构建）交给本任务后继续取帧并投递预览；每轮轮询 ``done``，完成后由
    采集线程取回 :attr:`background` 并 ``adopt``。构建异常原样保存在
    :attr:`error`，由采集线程走既有「冻结背景失败」上报。
    """

    def __init__(
        self,
        build: Callable[[], Background],
        *,
        shape: tuple[int, int],
        frames_used: int,
        accumulator: BackgroundAccumulator | None = None,
        window: DynamicBackgroundWindow | None = None,
        generation: int = 0,
    ) -> None:
        self._build = build
        self.acc = accumulator
        self.window = window
        self.generation = int(generation)
        self.shape = shape
        self.frames_used = frames_used
        self.background: Background | None = None
        self.error: BaseException | None = None
        self.done = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="mosquito-bg-build", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            self.background = self._build()
        except BaseException as exc:  # 交给采集线程显式上报，不在后台线程吞掉
            self.error = exc
        finally:
            self.done.set()


def _dynamic_build_is_current(
    pipeline: DetectorPipeline, job: _BackgroundBuildJob
) -> bool:
    """动态背景后台构建结果是否仍属于当前窗口。

    窗口清空（重建/改参数/关闭动态背景）会递增 generation 或替换实例；
    任一不同即判定过期，调用方丢弃结果而不替换背景。
    """
    window_now = pipeline.dynamic_window
    return (
        pipeline.config.dynamic_background
        and window_now is not None
        and window_now is job.window
        and window_now.generation == job.generation
    )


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
        # 是否随帧附带「处理后」判定掩膜（界面显示模式非「原始」时打开）。
        # 只控制诊断图的算与不算，不影响判定链路。
        self._diagnostic_processed = False
        self._commands: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source: FrameSource | None = None
        # 运行中改曝光的待生效值：(请求值, 是否已生效)。只在采集线程下发到来源，
        # 下一帧即按新曝光读数生效。
        self._pending_exposure: tuple[float, bool] | None = None
        #: 最近一次改曝光的结果：``(请求值, 生效值, 错误信息)``，供界面回显「请求 vs 真值」。
        #: 生效值为 ``None`` 表示来源不支持或下发失败（错误信息非空时说明原因）。
        self._exposure_result: tuple[float, float | None, str | None] | None = None
        # 预卷标定状态机（只在采集线程推进；界面线程只投递 PrerollRequest 命令）。
        # 进度快照写进 MonitorStatus.calibration；收尾结果供界面异步读取。
        self._preroll: PrerollCalibration | None = None
        self._preroll_progress = CalibrationProgress()
        self._preroll_result: CalibrationResult | None = None
        # 通道加权配置：显式注入优先，否则装载持久化的手动/自动配置。
        # 连接后由采集线程下发到来源。
        self._channel_config: ChannelWeightConfig = (
            channel_config if channel_config is not None else load_channel_config()
        )
        # 预览/识别解耦（配对式投递）：
        # - ``_preview_slot`` 保留最近若干帧画面与同序号识别结果，界面取帧时只交付
        #   已配对的那一帧（画面与其框同源），未算出结果的新画面留在槽里等结果，
        #   保留窗口有界；画面在取帧后立即投递，不等识别；
        # - ``_publish_lock`` 串行化「发布识别结果」与「把识别结果挂到最新画面上」。
        self._preview_slot = PreviewSlot()
        self._publish_lock = threading.Lock()
        #: 预览帧最多保留的像素宽度；``None`` 表示不降采样。
        self.preview_max_width: int | None = PREVIEW_MAX_WIDTH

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

    def set_diagnostic_processed(self, enabled: bool) -> None:
        """打开/关闭随帧附带的「处理后」判定掩膜（界面显示模式切换时调用）。"""
        self._diagnostic_processed = bool(enabled)
        self._put(("diagnostic_processed", bool(enabled)))

    def set_exposure_ms(self, exposure_ms: float) -> None:
        """运行时设置曝光（ms）。

        仿真来源把它当成整幅亮度增益下发；来源不支持时（真实相机）不改动设备。
        线程安全：请求先记下，由采集线程在下一帧下发，因此不会每帧重复重建背景。
        """
        value = float(exposure_ms)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"曝光必须是正数: {exposure_ms!r}")
        self._pending_exposure = (value, False)

    def last_exposure_result(self) -> tuple[float, float | None, str | None] | None:
        """最近一次改曝光的结果 ``(请求值, 生效值, 错误信息)``。

        生效值来自设备回读（真实相机）或来源回读（仿真），**不是**请求值；
        ``None`` 表示来源不支持运行时改曝光或下发抛错，错误信息给出原因。
        界面据此回显「请求 = 设备真值」，不静默截断。
        """
        with self._lock:
            return self._exposure_result

    def request_preroll_calibration(
        self,
        *,
        bg_frames: int | None = None,
        do_dark: bool = False,
        dark_exposures_ms: Sequence[float] = DEFAULT_DARK_EXPOSURES_MS,
        dark_frames_per_level: int = DARK_DEFAULT_FRAMES,
        dark_chunk_frames: int = 2,
    ) -> None:
        """请求一次预卷标定（界面只投递请求，由采集线程逐帧推进状态机）。

        默认在当前工作曝光下「预卷冻结背景」；``do_dark=True`` 时镜头盖住后
        再接「多曝光暗场 → 恢复工作曝光」。采集线程每一步都不阻塞预览投递：
        预卷每帧攒一帧背景、暗场按 ``dark_chunk_frames`` 短步读取。
        参数非法当场抛 ``ValueError``；相机未连接时抛 ``RuntimeError``。
        """
        request = PrerollRequest(
            bg_frames=None if bg_frames is None else int(bg_frames),
            do_dark=bool(do_dark),
            dark_exposures_ms=tuple(float(x) for x in dark_exposures_ms),
            dark_frames_per_level=int(dark_frames_per_level),
            dark_chunk_frames=int(dark_chunk_frames),
        )
        request.validate()
        if self._source is None and self._thread is None:
            raise RuntimeError("相机未连接，无法预卷标定")
        self._put(("preroll", request), drop_if_full=True)

    def preroll_progress(self) -> CalibrationProgress:
        """当前预卷标定进度快照（不可变，线程安全读取；空闲时为 idle）。"""
        with self._lock:
            return self._preroll_progress

    def last_preroll_result(self) -> CalibrationResult | None:
        """最近一次**已完成**预卷标定的结果；进行中或从未完成时返回 ``None``。"""
        with self._lock:
            return self._preroll_result

    def _record_exposure_result(
        self, source: FrameSource, requested: float, applied: float | None
    ) -> None:
        """记录一次曝光下发结果（采集线程内调用，界面异步读）。"""
        error: str | None = None
        if applied is None:
            setter = getattr(source, "set_exposure_ms", None)
            error = (
                f"{type(source).__name__} 不支持运行时改曝光"
                if not callable(setter)
                else "曝光下发失败（详见日志）"
            )
        with self._lock:
            self._exposure_result = (float(requested), applied, error)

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
        """最近一次发布的识别结果（单槽覆盖；保留给录像/统计与测试读取）。

        界面显示请用 :meth:`take_preview`：它只交付已配好同帧结果的画面，
        保留窗口有界，不会累积投递积压。
        """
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

    def _put(
        self, command: tuple[str, object], *, drop_if_full: bool = False
    ) -> None:
        try:
            self._commands.put_nowait(command)
        except queue.Full:
            if self._stop.is_set():
                return
            if command[0] == "diagnostic_processed":
                # 状态位已由发送方直接写入，丢掉的旧命令不会让链路停在错误状态。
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

    def _on_preroll_progress(self, progress: CalibrationProgress) -> None:
        """状态机进度回调（采集线程内同步调用）：写进度快照与收尾结果。"""
        result = self._preroll.result() if self._preroll is not None else None
        with self._lock:
            self._preroll_progress = progress
            if result is not None:
                self._preroll_result = result
            self._status = replace(
                self._status,
                generation=self._generation,
                calibration=progress,
            )

    def _abort_preroll(self, message: str) -> None:
        """中止进行中的预卷标定（断开 / 换源 / 读帧失败 / 关闭）。"""
        preroll = self._preroll
        if preroll is not None and preroll.active:
            preroll.abort(message)

    def _clear_preroll_state(self) -> None:
        """清空预卷标定进度与结果（连接 / 断开时调用，避免旧结果串台）。"""
        with self._lock:
            self._preroll = None
            self._preroll_progress = CalibrationProgress()
            self._preroll_result = None
            self._status = replace(
                self._status,
                generation=self._generation,
                calibration=self._preroll_progress,
            )

    def _set_status(self, **changes: object) -> MonitorStatus:
        with self._lock:
            self._status = replace(self._status, generation=self._generation, **changes)
            return self._status

    @staticmethod
    def _dynamic_status(pipeline: DetectorPipeline) -> dict[str, int]:
        """从流水线取动态背景观测字段（关闭时容量/帧数/更新数均为 0）。"""
        cfg = pipeline.config
        if not cfg.dynamic_background:
            return {
                "dynamic_bg_frames": 0,
                "dynamic_bg_target": 0,
                "dynamic_bg_updates": 0,
            }
        window = pipeline.dynamic_window
        return {
            "dynamic_bg_frames": 0 if window is None else window.count,
            "dynamic_bg_target": cfg.dynamic_bg_frames,
            "dynamic_bg_updates": pipeline.dynamic_bg_updates,
        }

    def _publish(self, item: MonitorFrame) -> None:
        # 识别结果只进录像/统计；画面通道由 ``_publish_preview`` 独立投递，
        # 这里不再覆盖它（否则识别慢于采集时画面会被拉回旧帧）。
        with self._publish_lock:
            self._latest = item
            self._record_frame(item)


    def _record_frame(self, item: MonitorFrame) -> None:
        if self._recording_enabled:
            if not self._recorder.status().enabled:
                self._recorder.set_enabled(True)
            self._recorder.feed(item)

    def _clear_latest(self) -> None:
        # 来源/背景/尺寸变化均结束旧录像会话，避免重用 track_id 抑制新触发。
        self._recorder.close()
        with self._lock:
            self._latest = None
            self._generation += 1
            self._status = replace(
                self._status,
                generation=self._generation,
                dynamic_bg_frames=0,
                dynamic_bg_target=0,
                dynamic_bg_updates=0,
            )
        self._reset_channels()

    def _reset_channels(self) -> None:
        """清空两条投递通道：旧 generation 的预览帧与待识别帧都不再有效。"""
        self._preview_slot.clear()

    # -------------------------------------------------------------- 预览通道
    def _publish_preview(
        self,
        frame: np.ndarray,
        *,
        exposure_ms: float | None,
        fps: float,
        sequence: int,
    ) -> None:
        """把一帧「只用于显示」的画面写入预览通道（超限丢最旧，不排队）。

        采集线程取到帧后**立即**调用，不等识别；帧按 ``preview_max_width`` 等比
        缩小（只影响显示，不改变识别口径）。此处的 ``sequence`` 与识别结果登记
        的帧序号同一个空间，界面据此把画面与同一帧的框配对。
        """
        shown = shrink(frame, self.preview_max_width)
        item = MonitorFrame(
            frame=shown,
            analysis=FrameAnalysis(
                frame_index=sequence,
                valid=False,
                invalid_reason="仅预览，未做识别",
                detections=(),
                confirmed=(),
                target=None,
                center=((frame.shape[1] - 1) / 2, (frame.shape[0] - 1) / 2),
                delta=None,
                processed=None,
            ),
            fps=fps,
            exposure_ms=exposure_ms,
            generation=self.generation(),
            sequence=sequence,
            analysis_shape=frame.shape,
        )
        self._preview_slot.put(item, sequence)

    def _publish_analysis(self, sequence: int, analysis: FrameAnalysis) -> None:
        """登记某帧的识别结果，供界面把同一帧的画面配上框。"""
        self._preview_slot.put_analysis(sequence, analysis)
        self._attach_analysis(sequence, analysis)

    def _attach_analysis(self, sequence: int, analysis: FrameAnalysis) -> None:
        """把识别结果挂到最新投递帧上（仅当它正是这一帧）。"""
        with self._publish_lock:
            latest = self._latest
            if latest is not None and latest.sequence == sequence:
                self._latest = replace(latest, analysis=analysis)

    def take_preview(self) -> MonitorFrame | None:
        """取走「最近一幅已有识别结果的画面」；界面定时器每拍调用一次。

        返回的画面始终带着它自己那一帧的识别结果，未算出结果的新画面留在通道里
        等结果，因此画面可能比采集前沿滞后 1 到数帧（不超过保留窗口），但绝不会
        把旧框叠到新画面上。返回 ``None`` 表示本拍没有可交付的配对画面（界面保持
        上一幅）。只有当前阶段根本不做识别时（启动、建背景、暗场标定），才交付
        画面本身并保持占位文案。
        """
        payload, analysis = self._preview_slot.take()
        if payload is None:
            return None
        if analysis is not None:
            return replace(payload, analysis=analysis)
        return payload

    def refresh_from_acquisition(self) -> tuple[MonitorStatus, MonitorFrame | None]:
        """界面每拍调用：一次拿到状态与「最近一幅已配对的画面」。"""
        return brief_status(self.status()), self.take_preview()

    def preview_pending(self) -> int:
        """预览通道待交付的画面数（0 到保留窗口长度），供积压证据读。"""
        return self._preview_slot.pending()

    def backlog_stats(self) -> dict[str, int]:
        """积压读数：预览通道待交付画面数、画面被丢弃次数、识别结果持有情况。

        ``preview_pending`` 不会超过预览保留窗口；``preview_overwritten`` 是界面
        未及时取走而被丢弃的画面数（少画几帧，不是延迟）。识别结果与画面按帧序号
        同帧配对，取走的画面必定带着它自己那一帧的结果。
        """
        return {
            "preview_pending": self.preview_pending(),
            "preview_overwritten": self._preview_slot.overwrites,
            "latest_held": 0 if self.latest() is None else 1,
        }

    def _run(self) -> None:
        source: FrameSource | None = None
        pipeline = DetectorPipeline(self._config)
        dyn_build = None
        bg_target = self._config.bg_frames
        # 预分配 (N,H,W) uint8 栈，逐帧直接写入；不再保留 frame.copy() 列表 + 二次堆叠。
        bg_acc: BackgroundAccumulator | None = None
        # 预卷标定专用：冻结背景在后台线程构建期间保持预览流畅。
        bg_build: _BackgroundBuildJob | None = None
        background_builds = 0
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
                        self._abort_preroll("相机重新连接，预卷标定中止")
                        self._clear_preroll_state()
                        if source is not None:
                            self._close_source(source)
                            source = None
                        self._clear_latest()
                        pipeline = DetectorPipeline(self._config)
                        dyn_build = None
                        bg_build = None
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
                            background_builds=background_builds,
                            background_rebuild_suggested=False,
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
                        # 连接前设置的曝光在此生效（仿真亮度增益 / 真实相机驱动下发）；
                        # 来源没有该契约就记一次失败原因，不在每帧重试。
                        pending = self._pending_exposure
                        if pending is not None:
                            applied = _set_source_exposure(source, pending[0])
                            self._record_exposure_result(source, pending[0], applied)
                            if applied is not None:
                                background_exposure = applied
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
                        self._abort_preroll("相机已断开，预卷标定中止")
                        self._clear_preroll_state()
                        if source is not None:
                            self._close_source(source)
                            source = None
                        self._clear_latest()
                        dyn_build = None
                        bg_build = None
                        self._publish_fps(0.0)
                        self._set_status(
                            state="disconnected",
                            message="已断开",
                            background_frames=0,
                            fps=0.0,
                            background_builds=background_builds,
                            background_rebuild_suggested=False,
                        )
                    elif name == "rebuild":
                        # 手动重建：立即清屏并递增 generation，避免重建期间 UI 显示旧目标。
                        if self._preroll is not None and self._preroll.active:
                            self._abort_preroll("手动重建背景，预卷标定中止")
                        self._clear_latest()
                        bg_target = int(payload) if payload is not None else bg_target
                        self._config = with_bg_frames(self._config, bg_target)
                        pipeline = DetectorPipeline(self._config)
                        dyn_build = None
                        bg_build = None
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
                                background_builds=background_builds,
                                background_rebuild_suggested=False,
                            )
                        continue
                    elif name == "preroll":
                        assert isinstance(payload, PrerollRequest)
                        request = payload
                        if source is None:
                            self._set_status(message="预卷标定需要已连接相机")
                            continue
                        if self._preroll is not None and self._preroll.active:
                            self._set_status(message="预卷标定已在进行中")
                            continue
                        if request.bg_frames is not None:
                            bg_target = int(request.bg_frames)
                            self._config = with_bg_frames(self._config, bg_target)
                        calibration = PrerollCalibration(
                            bg_frames=bg_target,
                            do_dark=request.do_dark,
                            dark_exposures_ms=request.dark_exposures_ms,
                            dark_frames_per_level=request.dark_frames_per_level,
                            dark_chunk_frames=request.dark_chunk_frames,
                            on_progress=self._on_preroll_progress,
                        )
                        with self._lock:
                            self._preroll = calibration
                            self._preroll_result = None
                        self._clear_latest()
                        pipeline = DetectorPipeline(self._config)
                        dyn_build = None
                        bg_build = None
                        bg_acc = None
                        frame_index = 0
                        obs_total = 0
                        seen_track_ids = set()
                        detected_total = 0
                        confirmed_total = 0
                        background_shape = None
                        background_exposure = source.exposure_ms()
                        calibration.start(exposure_ms=background_exposure)
                        self._set_status(
                            state="background",
                            message="预卷标定：预卷背景建立中",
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
                            background_builds=background_builds,
                            background_rebuild_suggested=False,
                        )
                        continue
                    elif name == "diagnostic_processed":
                        # 只切换诊断图的算与不算：不重建背景、不重置跟踪。
                        self._diagnostic_processed = bool(payload)
                        continue
                    elif name == "configure_detection":
                        # 参数改动：保留兼容背景并重算派生量，重置跟踪/恢复状态；
                        # 只有背景尚未建立时才清空预卷重新建立一次。来源不必重开。
                        assert isinstance(payload, DetectionConfig)
                        self._clear_latest()
                        self._config = payload
                        bg_target = payload.bg_frames
                        dyn_build = None
                        bg_build = None
                        frame_index = 0
                        obs_total = 0
                        seen_track_ids = set()
                        detected_total = 0
                        confirmed_total = 0
                        read_times = []
                        self._publish_fps(0.0)
                        pipeline.apply_config(payload)
                        if pipeline.background is not None:
                            background_shape = pipeline.background.image.shape
                            background_exposure = (
                                source.exposure_ms() if source is not None else None
                            )
                            if source is not None:
                                self._set_status(
                                    state="running",
                                    message="检测参数已应用，背景已保留",
                                    background_frames=bg_target,
                                    background_target=bg_target,
                                    exposure_ms=background_exposure,
                                    observations=0,
                                    confirmed_targets=0,
                                    detected_frames=0,
                                    confirmed_frames=0,
                                    gate_rejections=0,
                                    static_rejections=0,
                                    static_track_ends=0,
                                    background_builds=background_builds,
                                    background_rebuild_suggested=(
                                        pipeline.exposure_rebuild_suggested
                                    ),
                                    **self._dynamic_status(pipeline),
                                )
                            else:
                                self._set_status(
                                    state="disconnected",
                                    message="检测参数已更新，请重新连接",
                                    background_target=bg_target,
                                    gate_rejections=0,
                                    static_rejections=0,
                                    static_track_ends=0,
                                    background_builds=background_builds,
                                    background_rebuild_suggested=False,
                                    **self._dynamic_status(pipeline),
                                )
                            continue
                        bg_build = None
                        bg_acc = None
                        background_shape = None
                        background_exposure = (
                            source.exposure_ms() if source is not None else None
                        )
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
                                background_builds=background_builds,
                                background_rebuild_suggested=False,
                                **self._dynamic_status(pipeline),
                            )
                        else:
                            self._set_status(
                                state="disconnected",
                                message="检测参数已更新，请重新连接",
                                background_target=bg_target,
                                gate_rejections=0,
                                static_rejections=0,
                                static_track_ends=0,
                                background_builds=background_builds,
                                background_rebuild_suggested=False,
                                **self._dynamic_status(pipeline),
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
                            dyn_build = None
                            bg_build = None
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
                                background_builds=background_builds,
                                background_rebuild_suggested=False,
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
                    value, applied_flag = pending
                    if not applied_flag:
                        applied = _set_source_exposure(source, value)
                        self._record_exposure_result(source, value, applied)
                        # 只有在来源真的收到请求时才置「已生效」；被拒则保留待发状态，
                        # 以便来源重连（断开再连）后同一请求仍能落地，而不是静默丢弃。
                        self._pending_exposure = (
                            (value, True) if applied is not None else (value, False)
                        )
                    else:
                        self._pending_exposure = None

                try:
                    frame = source.read()
                except Exception as exc:  # 宽捕获：采集中断即视为连接失败
                    logger.exception("相机取帧失败")
                    self._abort_preroll(f"相机取帧失败，预卷标定中止: {exc}")
                    self._close_source(source)
                    source = None
                    self._clear_latest()
                    self._set_status(state="error", message=f"相机取帧失败: {exc}")
                    continue
                if frame is None:
                    time.sleep(0.002)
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
                if (
                    self._preroll is not None
                    and self._preroll.step == CALIBRATION_STEP_DARK
                ):
                    # 多曝光暗场：每帧推进一个短步（最多读 chunk 帧），跳过
                    # 曝光变化/尺寸/通道重建与识别；预览照常投递。
                    self._preroll.advance_dark(source)
                    exposure_now = source.exposure_ms()
                    self._publish_preview(
                        frame,
                        exposure_ms=exposure_now,
                        fps=self._source_fps if self._source_fps is not None else fps,
                        sequence=source_frame_index,
                    )
                    continue
                if (
                    pipeline.background is not None
                    and background_shape is not None
                    and frame.shape != background_shape
                ):
                    logger.info("帧尺寸变化 {} -> {}，重建冻结背景", background_shape, frame.shape)
                    # 尺寸变化自动重建：清屏并递增 generation，旧目标/旧 Δ 不再显示。
                    self._clear_latest()
                    pipeline = DetectorPipeline(self._config)
                    dyn_build = None
                    bg_build = None
                    bg_acc = None
                    frame_index = 0
                    background_exposure = exposure_now
                    background_shape = None
                    self._set_status(
                        state="background",
                        message="画面尺寸变化，重建冻结背景",
                        background_frames=0,
                        background_builds=background_builds,
                        background_rebuild_suggested=False,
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
                    dyn_build = None
                    bg_build = None
                    bg_acc = None
                    frame_index = 0
                    background_exposure = exposure_now
                    background_shape = None
                    self._set_status(
                        state="background",
                        message="通道权重已更新，重建冻结背景",
                        background_frames=0,
                        background_builds=background_builds,
                        background_rebuild_suggested=False,
                    )

                # 画面直通：本帧先写进预览通道（超限丢最旧），识别再慢也不拖累显示。
                shown = frame
                self._publish_preview(
                    shown,
                    exposure_ms=exposure_now,
                    fps=self._source_fps if self._source_fps is not None else fps,
                    sequence=source_frame_index,
                )

                if pipeline.background is None:
                    if bg_build is not None and bg_build.acc is not bg_acc:
                        bg_build = None  # 累积器已因重建/尺寸或通道变化作废，丢弃旧任务
                    if bg_build is not None:
                        if not bg_build.done.is_set():
                            # 预卷冻结背景在后台构建：本帧只推预览（上方已发布）。
                            self._set_status(
                                state="background",
                                message="预卷背景生成中",
                                background_frames=bg_build.frames_used,
                                background_target=bg_target,
                                exposure_ms=exposure_now,
                            )
                            # 节拍让出：避免在没有检测/建背景负载时空转取陈旧帧，
                            # 既保持预览连续，也把 GIL 留给后台构建线程。
                            time.sleep(0.05)
                            continue
                        background = bg_build.background
                        error = bg_build.error
                        built_shape = bg_build.shape
                        n_built = bg_build.frames_used
                        bg_build = None
                        bg_acc = None  # 释放 N×H×W 栈；背景只保留派生图
                        if error is not None:
                            logger.error("冻结背景生成失败: {!r}", error)
                            self._publish_fps(0.0)
                            self._set_status(
                                state="error",
                                message=f"冻结背景失败: {error}",
                                fps=0.0,
                            )
                            continue
                        try:
                            assert background is not None
                            pipeline.adopt_background(background)
                        except Exception as exc:  # 宽捕获：背景失败必须显式上报
                            logger.exception("冻结背景生成失败")
                            self._publish_fps(0.0)
                            self._set_status(
                                state="error",
                                message=f"冻结背景失败: {exc}",
                                fps=0.0,
                            )
                            continue
                        background_builds += 1
                        background_shape = built_shape
                        background_exposure = exposure_now
                        frame_index = 0
                        if (
                            self._preroll is not None
                            and self._preroll.step == CALIBRATION_STEP_PREROLL
                        ):
                            self._preroll.notify_preroll_done(
                                n_built, exposure_ms=exposure_now
                            )
                        self._set_status(
                            state="running",
                            message="运行中",
                            background_frames=n_built,
                            exposure_ms=exposure_now,
                            background_builds=background_builds,
                            background_rebuild_suggested=False,
                        )
                        continue
                    if bg_acc is None or bg_acc.shape != frame.shape:
                        bg_acc = BackgroundAccumulator(frame.shape, bg_target)
                    bg_acc.add(frame)  # 拷入预分配栈，source 帧缓冲可被复用
                    if (
                        self._preroll is not None
                        and self._preroll.step == CALIBRATION_STEP_PREROLL
                    ):
                        self._preroll.report_preroll_progress(bg_acc.count)
                    self._set_status(
                        state="background",
                        background_frames=bg_acc.count,
                        background_target=bg_target,
                        exposure_ms=exposure_now,
                        background_builds=background_builds,
                        background_rebuild_suggested=False,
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
                        analysis_shape=frame.shape,
                    ))
                    if bg_acc.count < bg_target:
                        continue
                    n_built = bg_acc.count
                    if (
                        self._preroll is not None
                        and self._preroll.step == CALIBRATION_STEP_PREROLL
                    ):
                        # 预卷标定：冻结背景构建移到后台线程，采集线程继续推预览。
                        bg_build = _BackgroundBuildJob(
                            lambda acc=bg_acc, cfg=self._config: acc.build(cfg),
                            shape=bg_acc.shape,
                            frames_used=bg_acc.count,
                            accumulator=bg_acc,
                        )
                        bg_build.start()
                        self._set_status(
                            state="background",
                            message="预卷背景生成中",
                            background_frames=n_built,
                            background_target=bg_target,
                            exposure_ms=exposure_now,
                            background_builds=background_builds,
                            background_rebuild_suggested=False,
                        )
                        continue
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
                    background_builds += 1
                    bg_acc = None  # 释放 N×H×W 栈；背景只保留派生图
                    background_shape = frame.shape
                    background_exposure = exposure_now
                    frame_index = 0
                    if (
                        self._preroll is not None
                        and self._preroll.step == CALIBRATION_STEP_PREROLL
                    ):
                        self._preroll.notify_preroll_done(n_built, exposure_ms=exposure_now)
                    self._set_status(
                        state="running",
                        message="运行中",
                        background_frames=n_built,
                        exposure_ms=exposure_now,
                        background_builds=background_builds,
                        background_rebuild_suggested=False,
                    )
                    continue

                # 识别：每取到一帧就识别这一帧（与改动前逐帧一致）。识别慢只会
                # 拖慢取帧节拍，画面已在上一步投递，不受影响。
                frame_index += 1
                try:
                    analysis = pipeline.analyze(
                        shown,
                        source_frame_index,
                        fps=fps,
                        want_processed=self._diagnostic_processed,
                    )
                except Exception as exc:  # 宽捕获：单帧错误不应杀掉线程
                    logger.exception("单帧推理失败（帧 {}）", frame_index)
                    self._publish_fps(0.0)
                    self._set_status(
                        state="error", message=f"单帧推理失败: {exc}", fps=0.0
                    )
                    continue
                sequence += 1
                if pipeline.exposure_recovery_ready and self._config.dynamic_background:
                    # 画面曝光跳变后已连续稳定到阈值：丢弃旧背景与跟踪状态，
                    # 用当前稳定画面重建冻结背景，然后继续识别。
                    # 动态建立背景关闭时 pipeline 不会置位该标志，此处再按当前
                    # 配置拦截一次，避免切换开关的竞态把冻结背景换掉。
                    logger.info("曝光突变后画面已稳定，自动重建冻结背景")
                    self._clear_latest()
                    pipeline = DetectorPipeline(self._config)
                    dyn_build = None
                    bg_build = None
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
                        background_builds=background_builds,
                        background_rebuild_suggested=False,
                    )
                    continue
                # 动态背景：确认干净帧入窗由 pipeline.analyze 内部完成；此处
                # 轮询后台众数构建、丢弃过期结果，并在窗口再次周转满 N 帧时
                # 启动下一次后台构建（采集线程只拷贝快照，不做排序）。
                if dyn_build is not None:
                    if not _dynamic_build_is_current(pipeline, dyn_build):
                        dyn_build = None  # 窗口已清空/重建/关闭，丢弃在途结果
                    elif dyn_build.done.is_set():
                        background = dyn_build.background
                        error = dyn_build.error
                        n_built = dyn_build.frames_used
                        dyn_build = None
                        if error is not None:
                            logger.error("动态背景生成失败: {!r}", error)
                            self._publish_fps(0.0)
                            self._set_status(
                                state="error",
                                message=f"动态背景生成失败: {error}",
                                fps=0.0,
                            )
                            continue
                        try:
                            assert background is not None
                            pipeline.adopt_dynamic_background(background)
                        except Exception as exc:
                            logger.exception("动态背景生成失败")
                            self._publish_fps(0.0)
                            self._set_status(
                                state="error",
                                message=f"动态背景生成失败: {exc}",
                                fps=0.0,
                            )
                            continue
                        background_builds += 1
                        logger.info(
                            "动态众数背景生效: n={} {}，累计更新 {} 次",
                            n_built,
                            background.image.shape,
                            pipeline.dynamic_bg_updates,
                        )
                if dyn_build is None and self._config.dynamic_background:
                    window_now = pipeline.dynamic_window
                    if window_now is not None:
                        request = window_now.begin_build()
                        if request is not None:
                            snapshot, window_generation = request
                            cfg_for_dynamic = self._config
                            dyn_build = _BackgroundBuildJob(
                                lambda snap=snapshot, cfg=cfg_for_dynamic: (
                                    build_mode_background(snap, cfg)
                                ),
                                shape=window_now.shape,
                                frames_used=int(snapshot.shape[-1]),
                                window=window_now,
                                generation=window_generation,
                            )
                            dyn_build.start()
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
                self._publish_analysis(source_frame_index, analysis)
                self._publish(
                    MonitorFrame(
                        frame=shown,
                        analysis=analysis,
                        fps=self._source_fps if self._source_fps is not None else fps,
                        exposure_ms=exposure_now,
                        generation=generation,
                        sequence=sequence,
                        analysis_shape=shown.shape,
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
                    background_builds=background_builds,
                    background_rebuild_suggested=pipeline.exposure_rebuild_suggested,
                    **self._dynamic_status(pipeline),
                )
        finally:
            self._abort_preroll("采集线程停止，预卷标定中止")
            self._publish_fps(0.0)
            if source is not None:
                self._close_source(source)
            self._clear_latest()
            self._set_status(
                state="disconnected",
                message="采集线程已停止",
                fps=0.0,
                background_builds=background_builds,
                background_rebuild_suggested=False,
            )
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


def brief_status(status: MonitorStatus) -> MonitorStatus:
    """预览共用状态：只保留几项文本读数，避免每次刷新都为整份计数写一遍界面。

    界面每 33 ms 读一次这个对象做字符串渲染；把它压到「变了才要重画」的字段，
    换来的只是绘制调用变少，不影响任何统计口径（完整状态仍由 ``status()`` 提供）。
    """
    return MonitorStatus(
        state=status.state,
        message=status.message,
        source=status.source,
        fps=status.fps,
        exposure_ms=status.exposure_ms,
        generation=status.generation,
        background_builds=status.background_builds,
        background_rebuild_suggested=status.background_rebuild_suggested,
        dynamic_bg_frames=status.dynamic_bg_frames,
        dynamic_bg_target=status.dynamic_bg_target,
        dynamic_bg_updates=status.dynamic_bg_updates,
    )


__all__ = [
    "MonitorFrame",
    "MonitorStatus",
    "TrackerWorker",
]
