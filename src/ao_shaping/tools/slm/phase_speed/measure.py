"""相位变化速度测量的**硬件后端** (Santec SLM + 相机注册表).

分层
----
:mod:`~ao_shaping.tools.slm.phase_speed.core` 是纯算法层 (0 级指标 + 阶跃时序
解算), 本模块只负责"把图案写上面板、把远场帧取回来", 以及实验纪律: 内存模式
槽位轮换、raw uint16 平场 (严禁 ``create_phase_from_array``)、相机满量程饱和
检查、设备参数落盘.

测量序列
--------
1. 写图案 A (gray-a), 用 :class:`~ao_shaping.drivers.slm.santec.SlotRotator`
   轮换到一个**新**内存槽, ``wait_time_s=settle_s`` 让像素翻转;
2. 采集 ``baseline_window`` 帧基线;
3. 写图案 B (gray-b) 到**另一个**新槽, ``wait_time_s=0`` 立即开始采集;
4. 逐帧 ``get_numpy_image(1, skip_first=False)`` 采集: 默认固定 ``n_frames``
   帧, 给定 ``capture_window_s`` 时改为按墙钟时长采集 (``n_frames`` 退化为
   帧数硬上限, 实际帧数由真实帧率决定 —— ROI 提帧率后窗口不会提前截断);
   用 ``time.perf_counter()`` 记录每帧墙钟时间戳;
5. 每帧取 :func:`~ao_shaping.tools.slm.phase_speed.core.far_field_metric`,
   把 "基线帧 + 阶跃后帧" 拼成一条 trace 交给 :func:`analyze_step`;
   报告的响应时间/稳定时间**减去基线帧前缀**, 使 ``t=0`` 恰好是阶跃帧.

   ``--reference-mode annulus`` 时, 分析的 trace 是 ``signal/reference``
   (0 级窗口和 / 0 级窗**外**环形区均值), 用比值消掉面板刷新造成的乘性共模
   闪烁; 参考通道无效 (``reference<=0`` 或非有限) 时自动回落信号通道.

⚠️ ``Santec.display_data(wait_time_s=...)`` **内部已经 sleep**; 本模块不再额外
``time.sleep`` (避免双重等待). 槽位轮换只用 ``SlotRotator.next_slot()``.

⚠️ 帧率限制: 测的是 SLM+CCD 组合响应, fps 受相机采集速率约束, 不是孤立的
SLM 上升时间. 这一点写进 JSON 的 ``caveats`` 与终端摘要.

⚠️ 真开设备前必须先拿台面跨进程互斥锁 (``DeviceLock``): SLM 的 USB 句柄独占,
第二个进程 open 会被驱动拒绝, 现象却像"设备没插".

可选同步采集 (默认全关, 不触碰既有连续采集行为)
------------------------------------------------
``--trigger-output`` 只打开 SLM Trigger OUT (退出时关); ``--camera-trigger``
选 software 时每帧前发一次软件触发, 选 line0/2/3 时只等待外部硬件沿 (依靠驱动
有界等待), 退出时恢复连续采集. ``--exposure-ms`` 在采集前经相机驱动统一入口写入
并记录**设备回读生效值**; 曝光/触发相位**由用户按 SLM 刷新周期选择**, 本工具不
假设整数刷新周期自动对齐. 请求参数写 ``<tag>_plan.json`` (``--plan-only`` 只写
它即退出), 实际触发状态与曝光回读写 ``<tag>_result.json``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from loguru import logger

from ao_shaping.drivers.ccd.common import (
    create_camera,
    full_scale,
    is_saturated,
    set_camera_exposure_ms,
)
from ao_shaping.drivers.slm.factory import require_drive_board_entry
from ao_shaping.drivers.slm.santec import SlotRotator
from ao_shaping.utils.slm.panel_geometry import flat_gray

from .core import (
    PhaseStepResult,
    analyze_step,
    combine_ratio_trace,
    dual_far_field_metric,
    far_field_metric,
)

if TYPE_CHECKING:
    from ao_shaping.drivers.ccd.base import BaseCamera
    from ao_shaping.drivers.slm.santec import Santec

    from .__main__ import SpeedConfig

__all__ = [
    "CAMERA_TRIGGER_SOURCES",
    "SpeedMeasurementResult",
    "build_plan_payload",
    "run_speed_measurement",
    "write_pattern",
    "write_plan",
]


#: 相机触发源 (软件 / 外部硬件线). 默认 None = 触发采集关闭.
CAMERA_TRIGGER_SOURCES = ("line0", "line2", "line3", "software")
#: 未显式给 ``--exposure-ms`` 时, 构造相机仍沿用历史默认曝光 (保持既有行为).
_DEFAULT_CONSTRUCTION_EXPOSURE_MS = 5.0
#: 槽位轮换范围 (与 Santec 驱动常量一致).
_SLOT_MIN, _SLOT_MAX = 2, 125
#: raw 灰度编码上限 (10-bit, 0..1023; 写 1024 会回绕成 0, 实测固化).
_MAX_GRAY = 1023
#: 饱和预警阈值 (占满量程比例).
_SAT_FRACTION = 0.95
#: 台面跨进程互斥锁的等待上限 (s).
_LOCK_TIMEOUT_S = 1800.0


@contextmanager
def _bench_lock_context(
    *, lock_factory: Callable[[], Any] | None, injected: bool
) -> Iterator[Any]:
    """真开设备前拿台面跨进程互斥锁; 注入设备工厂时 (离线/测试) 不占锁."""
    if lock_factory is None and injected:
        yield None
        return

    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    make_lock = lock_factory or (lambda: DeviceLock.default())
    lock = make_lock()
    if not lock.acquire(timeout=_LOCK_TIMEOUT_S):
        raise RuntimeError(
            f"台面设备被其它进程占用 (holder={lock.holder()}), "
            f"锁文件 {lock.path}; 等它释放后再重试"
        )
    logger.info("phase_speed: 已获得台面互斥锁 {}", lock.path)
    try:
        yield lock
    finally:
        lock.release()
        logger.info("phase_speed: 已释放台面互斥锁")


def build_plan_payload(
    config: "SpeedConfig", *, status: str = "planned"
) -> dict[str, Any]:
    """把 CLI 参数与触发开关落成 plan (纯函数, 不接触任何设备).

    ``--exposure-ms`` 仅表示"由调用方显式指定曝光": 工具不会假设整数刷新周期
    自动对齐, 具体曝光/触发相位关系须由用户按 SLM 刷新周期选择。外部触发源
    (line0/2/3) 依赖外部硬件沿, 本工具只等待有界取帧, 不主动发软件触发。
    """
    source = getattr(config, "camera_trigger", None)
    reference_mode = str(getattr(config, "reference_mode", "none") or "none")
    return {
        "instrument": "SLM phase-change speed (SLM+CCD combined response)",
        "status": status,
        "config": {
            "out_dir": str(config.out_dir),
            "slm_number": config.slm_number,
            "wavelength_nm": config.wavelength_nm,
            "cam_type": config.cam_type,
            "cam_id": config.cam_id,
            "exposure_ms": config.exposure_ms,
            "trigger_output": bool(getattr(config, "trigger_output", False)),
            "camera_trigger": source,
            "gray_a": config.gray_a,
            "gray_b": config.gray_b,
            "pattern": config.pattern,
            "period_px": config.period_px,
            "n_frames": config.n_frames,
            "capture_window_s": config.capture_window_s,
            "baseline_window": config.baseline_window,
            "settle_s": config.settle_s,
            "save_frames": bool(getattr(config, "save_frames", False)),
            "reference_mode": str(getattr(config, "reference_mode", "none") or "none"),
            "reference_inner_px": int(getattr(config, "reference_inner_px", 0)),
            "reference_outer_px": int(getattr(config, "reference_outer_px", 0)),
            "reference_background": (
                "raw_annulus_mean" if reference_mode == "annulus" else "none"
            ),
            "tag": str(getattr(config, "tag", "phase_speed") or "phase_speed"),
        },
        "trigger": {
            "slm_trigger_output_requested": bool(
                getattr(config, "trigger_output", False)
            ),
            "camera_trigger_mode_requested": source is not None,
            "camera_trigger_source": source,
            "camera_trigger_activation": "rising" if source is not None else None,
            "software_trigger_per_frame": source == "software",
            "exposure_set_requested": config.exposure_ms is not None,
        },
        "notes": [
            "曝光与触发相位由用户按 SLM 刷新周期选择; 工具不假设整数刷新周期自动对齐.",
            "外部触发源 (line0/line2/line3) 由外部硬件沿驱动, 工具不主动发 software "
            "trigger, 只依靠驱动的有界等待取帧 (trigger_frame_timeout_s).",
            "触发相关开关默认全关; 原始帧仅 save_frames=True 时保存.",
            "annulus 参考取环形区原始灰度均值 (不扣逐帧中位数): 12-bit 近背景环"
            "在 A/B 态之间 1 计数的中位数漂移会让扣背景后的参考翻负, 使比值失效.",
        ],
    }


def write_plan(plan: dict[str, Any], out_dir: Path) -> Path:
    """把 plan 写到 ``out_dir/<tag>_plan.json`` (plan-only 与真采集共用)."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    tag = str(plan["config"].get("tag") or "phase_speed")
    path = directory / f"{tag}_plan.json"
    _save_json(path, plan)
    return path


@contextmanager
def _slm_trigger_output_context(slm: Any, enabled: bool) -> Iterator[bool]:
    """采集前打开 SLM Trigger OUT; 无论成功失败都在退出时关掉."""
    if not enabled:
        yield False
        return
    slm.set_trigger_output(True)
    logger.info("phase_speed: 已打开 SLM trigger output")
    try:
        yield True
    finally:
        slm.set_trigger_output(False)
        logger.info("phase_speed: 已关闭 SLM trigger output")


@contextmanager
def _camera_trigger_context(cam: Any, source: str | None) -> Iterator[bool]:
    """开启相机触发采集; 退出 (含异常) 时恢复连续采集."""
    if source is None:
        yield False
        return
    cam.set_trigger_mode(True)
    try:
        cam.set_trigger_source(source)
        cam.set_trigger_activation(rising=True)
        logger.info("phase_speed: 相机触发已开启 (source={})", source)
        yield True
    finally:
        cam.set_trigger_mode(False)
        logger.info("phase_speed: 相机触发已关闭, 恢复连续采集")


def _trigger_before_frame(cam: Any, source: str | None) -> None:
    """每帧前发一次触发; 外部硬件源不主动发软件触发."""
    if source == "software":
        cam.trigger_software()


def _set_exposure_effective_ms(cam: Any, requested_ms: float) -> float | None:
    """设置曝光并返回设备回读; 无写入口的测试替身不报错, 只回读现值.

    真相机 (大恒/MiiCam) 走 :func:`set_camera_exposure_ms` 统一入口, 返回的是
    设备实际生效值 (钳制+量化后), 不是请求值.
    """
    can_write = callable(getattr(cam, "reset_exposure_time", None)) or any(
        hasattr(cam, attr) for attr in ("exposure_time_ms", "exposure_time")
    )
    if can_write:
        return set_camera_exposure_ms(cam, requested_ms)
    logger.warning(
        "相机 {} 无曝光写入口, --exposure-ms={} 未生效; 仅记录当前回读",
        type(cam).__name__,
        requested_ms,
    )
    return _call_exposure(cam)


class SpeedMeasurementResult:
    """一次测量的全部产物 (供 CLI 与测试读取).

    ``baseline_frames`` / ``step_frames`` 仅 ``save_frames=True`` 时非空;
    原始帧列表由采集会话带回, 供设备释放后延迟落盘 ``<tag>_frames.npz``,
    使 npz 压缩不再占用硬件窗口.
    """

    def __init__(
        self,
        result: PhaseStepResult,
        payload: dict[str, Any],
        out_dir: Path,
        *,
        baseline_frames: list[np.ndarray] | None = None,
        step_frames: list[np.ndarray] | None = None,
    ) -> None:
        self.result = result
        self.payload = payload
        self.out_dir = out_dir
        self.baseline_frames = list(baseline_frames or [])
        self.step_frames = list(step_frames or [])

    @property
    def fps_measured(self) -> float:
        return float(self.payload["fps_measured"])

    @property
    def fps_requested(self) -> float:
        return float(self.payload["fps_requested"])


class _SessionOutcome:
    """采集会话的产物 (不落盘, 交由设备释放后统一写盘).

    ``_run_session`` 只做采集与分析, 把全部落盘数据打包带回;
    ``run_speed_measurement`` 在 ``ExitStack`` 退出 (硬件已释放) 后再写
    json/plot/npz/print, 使 npz 压缩不再占用实验时间.
    """

    def __init__(
        self,
        result: PhaseStepResult,
        payload: dict[str, Any],
        baseline_frames: list[np.ndarray],
        step_frames: list[np.ndarray],
        n_baseline: int,
        fps_measured: float,
        fps_requested: float,
        analyze_channel: str,
        panel_shape: tuple[int, int],
    ) -> None:
        self.result = result
        self.payload = payload
        self.baseline_frames = baseline_frames
        self.step_frames = step_frames
        self.n_baseline = n_baseline
        self.fps_measured = fps_measured
        self.fps_requested = fps_requested
        self.analyze_channel = analyze_channel
        self.panel_shape = panel_shape


def build_pattern(
    pattern: str,
    shape: tuple[int, int],
    gray: int,
    period_px: float,
) -> np.ndarray:
    """生成 raw uint16 灰度图案 (绝不走弧度→灰度转换).

    Args:
        pattern: ``"flat"`` 平场, 或 ``"blaze"`` 闪耀光栅 (深度 = ``gray`` 码).
        shape: ``(height, width)`` 面板尺寸.
        gray: 灰度值 / blaze 深度码 (0..1023).
        period_px: blaze 的光栅周期 (像素); flat 时忽略.

    Returns:
        np.ndarray: ``(height, width)`` uint16 raw 灰度图.
    """
    gray = int(np.clip(int(gray), 0, _MAX_GRAY))
    if pattern == "flat":
        return flat_gray(shape, gray_value=gray)
    if pattern == "blaze":
        height, width = int(shape[0]), int(shape[1])
        period = max(2.0, float(period_px))
        # 一个周期内第 j 个像元取 gray*j/P (j=1..P), 斜坡整步长 gray/P.
        ramp = ((np.arange(width, dtype=np.float64) % period) + 1.0) / period
        phase = np.broadcast_to(ramp, (height, width))
        return np.mod(np.rint(phase * gray), _MAX_GRAY + 1).astype(np.uint16)
    raise ValueError(f"unknown pattern {pattern!r}; expected 'flat' or 'blaze'")


def write_pattern(
    slm: "Santec",
    rotator: SlotRotator,
    pattern: np.ndarray,
    wait_s: float,
) -> int:
    """把 raw 灰度图案写到**新**内存槽并显示.

    ``Santec.display_data(wait_time_s=...)`` 内部已 sleep, 这里不再额外等待.
    """
    slot = rotator.next_slot()
    slm.display_data(pattern, memory_number=slot, wait_time_s=wait_s)
    logger.info("写入槽 {} 图案 min={} max={}", slot, int(pattern.min()), int(pattern.max()))
    return slot


def _open_slm(config: "SpeedConfig") -> "Santec":
    from ao_shaping.drivers.slm.santec import Santec

    return Santec(
        slm_number=config.slm_number,
        wavelength=config.wavelength_nm,
        video_mode=0,  # 内存模式, 严禁 DVI
    )


def _open_camera(config: "SpeedConfig") -> "BaseCamera":
    # 未显式给 --exposure-ms 时仍按历史默认曝光构造相机 (保持既有行为).
    exposure_ms = (
        config.exposure_ms
        if config.exposure_ms is not None
        else _DEFAULT_CONSTRUCTION_EXPOSURE_MS
    )
    return create_camera(
        config.cam_type,
        config.cam_id,
        exposure_time_ms=exposure_ms,
    )


def run_speed_measurement(
    config: "SpeedConfig",
    *,
    slm_factory: Callable[["SpeedConfig"], Any] | None = None,
    camera_factory: Callable[["SpeedConfig"], Any] | None = None,
    lock_factory: Callable[[], Any] | None = None,
) -> SpeedMeasurementResult:
    """执行相位阶跃速度测量并落盘.

    Args:
        config: CLI 参数对象.
        slm_factory: 返回 SLM 上下文管理器的工厂 (默认打开真实 Santec; 测试注入).
        camera_factory: 返回相机上下文管理器的工厂 (默认走相机注册表; 测试注入).
        lock_factory: 台面互斥锁工厂 (默认 ``DeviceLock.default()``; 测试注入).
            只有注入它才会在注入设备工厂的同时仍去拿锁.

    Returns:
        SpeedMeasurementResult: 含分析结果与完整元数据.
    """
    injected_devices = slm_factory is not None or camera_factory is not None
    slm_factory = slm_factory or _open_slm
    camera_factory = camera_factory or _open_camera

    # plan 在任何设备调用之前落盘: plan-only 与真采集共用同一份参数真源.
    plan = build_plan_payload(config)
    write_plan(plan, config.out_dir)

    with ExitStack() as stack:
        # SLM 的 USB 句柄独占: 真开设备前必须先拿台面跨进程锁, 否则第二个
        # 进程 open 会被驱动拒绝 (表现得像"设备没插")。
        stack.enter_context(
            _bench_lock_context(lock_factory=lock_factory, injected=injected_devices)
        )
        slm = stack.enter_context(slm_factory(config))
        cam = stack.enter_context(camera_factory(config))

        # 位深必须在 ROI 之前切换: 大恒 set_bit_depth 会停流改 PixelFormat 再复流,
        # 且位深决定满量程 (8bit=255 / 12bit=4095), 之后的判据都依赖它。
        if config.bit_depth is not None:
            effective_bits = cam.set_bit_depth(int(config.bit_depth))
            logger.info(
                "已切换位深: 请求 {} bit → 设备回读生效 {} bit",
                config.bit_depth, effective_bits,
            )

        # 设置 ROI: 只读 0 级光斑区域, 大幅缩短 GigE 读出时间
        if config.roi_center is not None and config.roi_size is not None:
            actual_size, actual_center = cam.reset_window(
                center=config.roi_center,
                size=config.roi_size,
            )
            logger.info(
                "已设 ROI: 请求 center={} size={} → 生效 center={} size={}",
                config.roi_center, config.roi_size, actual_center, actual_size,
            )

        # 曝光必须在开触发前设好: 改曝光后的丢帧不变量由驱动消费, 触发模式下
        # 再改曝光会等待下一次触发, 且触发相位应与 SLM 刷新周期由用户对齐.
        exposure_set_requested = config.exposure_ms is not None
        if exposure_set_requested:
            exposure_effective_ms = _set_exposure_effective_ms(
                cam, float(config.exposure_ms)
            )
            logger.info(
                "已设曝光: 请求 {} ms → 设备回读生效 {} ms",
                config.exposure_ms,
                exposure_effective_ms,
            )
        else:
            exposure_effective_ms = _call_exposure(cam)

        runtime: dict[str, Any] = {
            "exposure_set_requested": exposure_set_requested,
            "exposure_effective_ms": exposure_effective_ms,
        }
        # 先开 SLM Trigger OUT, 再开相机触发; 退出时逆序恢复 (相机先关, SLM 后关).
        with _slm_trigger_output_context(
            slm, bool(config.trigger_output)
        ) as slm_trigger_active, _camera_trigger_context(
            cam, config.camera_trigger
        ) as camera_trigger_active:
            runtime["slm_trigger_output_active"] = slm_trigger_active
            runtime["camera_trigger_active"] = camera_trigger_active
            outcome = _run_session(config, slm, cam, plan=plan, runtime=runtime)

    # 设备窗口已释放 (ExitStack 退出): 所有落盘在硬件关闭后进行,
    # npz 压缩不再占用实验时间.
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = str(getattr(config, "tag", "phase_speed") or "phase_speed")
    _save_json(out_dir / f"{tag}_result.json", outcome.payload)
    _save_plot(
        out_dir / f"{tag}_trace.png",
        outcome.result,
        outcome.n_baseline,
        outcome.fps_measured,
    )
    if getattr(config, "save_frames", False):
        h, w = outcome.panel_shape
        np.savez_compressed(
            out_dir / f"{tag}_frames.npz",
            baseline=(
                np.stack(outcome.baseline_frames)
                if outcome.baseline_frames
                else np.empty((0, h, w))
            ),
            step=(
                np.stack(outcome.step_frames)
                if outcome.step_frames
                else np.empty((0, h, w))
            ),
        )
    _print_summary(
        outcome.result,
        outcome.fps_requested,
        outcome.fps_measured,
        out_dir,
        outcome.analyze_channel,
    )
    return SpeedMeasurementResult(
        outcome.result,
        outcome.payload,
        out_dir,
        baseline_frames=outcome.baseline_frames,
        step_frames=outcome.step_frames,
    )


def _run_session(
    config: "SpeedConfig",
    slm: Any,
    cam: Any,
    *,
    plan: dict[str, Any] | None = None,
    runtime: dict[str, Any] | None = None,
) -> _SessionOutcome:
    """已打开设备后的测量会话 (设备生命周期由 :func:`run_speed_measurement` 管理).

    只做采集与分析, 返回携带全部落盘数据的 :class:`_SessionOutcome`;
    json/plot/npz/print 由调用方在设备释放后统一写入, 使 npz 压缩不占用硬件窗口.

    ``runtime`` 携带采集前实际设置的曝光回读与触发使能状态; 缺省时按未开启处理,
    保持旧调用方式可用.
    """
    plan = plan or build_plan_payload(config)
    runtime = runtime or {}
    reference_mode = str(getattr(config, "reference_mode", "none") or "none")
    if reference_mode not in ("none", "annulus"):
        raise ValueError(
            f"reference_mode must be 'none' or 'annulus', got {reference_mode!r}"
        )
    # 采集准入: 驱动板必须应答 (测试替身/仿真面板无该方法 ⇒ no-op).
    drive_board = require_drive_board_entry(slm)

    w, h = int(slm.Panel_Res[0]), int(slm.Panel_Res[1])
    shape = (h, w)
    n_baseline = max(1, int(config.baseline_window))
    n_frames = max(2, int(config.n_frames))

    rotator = SlotRotator(slm, _SLOT_MIN, _SLOT_MAX)
    pattern_a = build_pattern(config.pattern, shape, config.gray_a, config.period_px)
    pattern_b = build_pattern(config.pattern, shape, config.gray_b, config.period_px)

    # 1) 写 A + 稳定 + 采基线.
    slot_a = write_pattern(slm, rotator, pattern_a, config.settle_s)
    save_frames = bool(getattr(config, "save_frames", False))
    baseline_metrics: list[float] = []
    baseline_dual_signals: list[float] = []
    baseline_references: list[float] = []
    baseline_frames: list[np.ndarray] = []
    for _ in range(n_baseline):
        _trigger_before_frame(cam, config.camera_trigger)
        frame = np.asarray(cam.get_numpy_image(1, skip_first=False))
        if save_frames:
            baseline_frames.append(frame.copy())
        baseline_metrics.append(
            far_field_metric(
                frame,
                metric=config.metric,
                window_radius=config.window_radius,
                zero_center=config.zero_center,
            )
        )
        if reference_mode == "annulus":
            dual_signal, dual_reference = dual_far_field_metric(
                frame,
                zero_center=config.zero_center,
                window_radius=config.window_radius,
                reference_inner_px=int(getattr(config, "reference_inner_px", 0)),
                reference_outer_px=int(getattr(config, "reference_outer_px", 0)),
                reference_subtract_background=False,
            )
            baseline_dual_signals.append(dual_signal)
            baseline_references.append(dual_reference)

    # 2) 写 B (不等额外稳定) + 立即逐帧采集并记录时间戳.
    # capture_window_s 给定时按墙钟时长采集: n_frames 仅作帧数硬上限, 实际
    # 帧数由真实帧率决定 (ROI 提帧率后窗口内帧数膨胀, 稳定过程不被窗口截断).
    slot_b = write_pattern(slm, rotator, pattern_b, 0.0)
    step_metrics: list[float] = []
    step_dual_signals: list[float] = []
    step_references: list[float] = []
    step_frames: list[np.ndarray] = []
    timestamps: list[float] = []
    saturated_step: list[int] = []
    last_step_frame: np.ndarray | None = None
    n_captured = 0
    window_s = (
        float(config.capture_window_s) if config.capture_window_s is not None else 0.0
    )
    deadline = time.perf_counter() + window_s if window_s > 0.0 else None
    while n_captured < n_frames:
        if deadline is not None and time.perf_counter() >= deadline:
            logger.info(
                "采集窗口 {:.1f}s 已满: 实采 {} 帧 (帧数硬上限 {} 帧)",
                window_s,
                n_captured,
                n_frames,
            )
            break
        _trigger_before_frame(cam, config.camera_trigger)
        t0 = time.perf_counter()
        frame = np.asarray(cam.get_numpy_image(1, skip_first=False))
        t1 = time.perf_counter()
        if save_frames:
            step_frames.append(frame.copy())
        # 饱和检查逐帧内联: 不依赖原始帧列表, 与 save_frames 解耦.
        if is_saturated(frame, cam):
            saturated_step.append(n_captured)
        last_step_frame = frame
        n_captured += 1
        step_metrics.append(
            far_field_metric(
                frame,
                metric=config.metric,
                window_radius=config.window_radius,
                zero_center=config.zero_center,
            )
        )
        if reference_mode == "annulus":
            dual_signal, dual_reference = dual_far_field_metric(
                frame,
                zero_center=config.zero_center,
                window_radius=config.window_radius,
                reference_inner_px=int(getattr(config, "reference_inner_px", 0)),
                reference_outer_px=int(getattr(config, "reference_outer_px", 0)),
                reference_subtract_background=False,
            )
            step_dual_signals.append(dual_signal)
            step_references.append(dual_reference)
        timestamps.append((t0 + t1) / 2.0)

    # 3) 帧率: 实测取阶跃段相邻帧间隔中位数; 请求值按曝光给乐观上界.
    intervals_ms = np.diff(timestamps) * 1000.0
    if intervals_ms.size and np.median(intervals_ms) > 0.0:
        fps_measured = 1000.0 / float(np.median(intervals_ms))
    else:
        fps_measured = 0.0
    exposure_for_fps = runtime.get("exposure_effective_ms")
    if exposure_for_fps is None:
        exposure_for_fps = (
            config.exposure_ms
            if config.exposure_ms is not None
            else _DEFAULT_CONSTRUCTION_EXPOSURE_MS
        )
    fps_requested = (
        1000.0 / float(exposure_for_fps) if float(exposure_for_fps) > 0 else 0.0
    )

    # 4) 阶跃时序解算: 基线帧 + 阶跃后帧拼成一条 trace, before 落在基线帧上.
    # 时间戳分辨率不足导致 fps 为 0 时, 退回请求帧率, 保证 analyze_step 可算.
    fps_for_analysis = fps_measured if fps_measured > 0.0 else fps_requested
    if fps_for_analysis <= 0.0:
        fps_for_analysis = 1.0
    signal_trace = baseline_metrics + step_metrics
    reference_trace: list[float] | None = None
    ratio_trace: list[float] | None = None
    dual_signal_trace: list[float] | None = None
    result_note_fallback: str | None = None
    analyze_channel = "signal"
    analyze_trace = signal_trace
    if reference_mode == "annulus":
        reference_trace = baseline_references + step_references
        dual_signal_trace = baseline_dual_signals + step_dual_signals
        candidate = combine_ratio_trace(dual_signal_trace, reference_trace)
        if all(np.isfinite(v) for v in candidate):
            ratio_trace = candidate
            analyze_trace = candidate
            analyze_channel = "ratio"
        else:
            result_note_fallback = (
                "参考通道存在无效样本 (reference<=0 或非有限), 已回落信号通道; "
                "ratio_trace 记为 null."
            )
    result = analyze_step(
        analyze_trace,
        fps=fps_for_analysis,
        settle_fraction=config.settle_fraction,
        baseline_window=n_baseline,
        settle_window=max(1, int(config.settle_window)),
        response_fraction=config.response_fraction,
        dwell_frames=max(1, int(config.dwell_frames)),
        slope_window=max(1, int(config.slope_window)),
        slope_stable_windows=max(1, int(config.slope_stable_windows)),
        slope_threshold_frac=float(config.slope_threshold_frac),
    )
    if reference_mode == "annulus":
        result.notes.append(
            "annulus 参考为环形区原始灰度均值 (不扣逐帧中位数), 保留乘性共模闪烁."
        )
    if result_note_fallback:
        result.notes.append(result_note_fallback)

    # 5) 把 t=0 对齐到阶跃帧 (减去基线前缀时长).
    if fps_measured > 0.0:
        offset_ms = n_baseline * (1000.0 / fps_measured)
        if result.t_response_ms is not None:
            result.t_response_ms = max(0.0, result.t_response_ms - offset_ms)
        if result.t_settle_ms is not None:
            result.t_settle_ms = max(0.0, result.t_settle_ms - offset_ms)
        if result.t_settle_dwell_ms is not None:
            result.t_settle_dwell_ms = max(0.0, result.t_settle_dwell_ms - offset_ms)
        if result.t_settle_slope_ms is not None:
            result.t_settle_slope_ms = max(0.0, result.t_settle_slope_ms - offset_ms)
    result.notes.append(
        "measure.py 已把响应时间/稳定时间/驻留稳定时间/斜率稳定时间减去基线前缀时长 "
        "(t=0 = 写入图案 B 后的首帧)."
    )

    # 6) 饱和检查 (相机感知满量程, 避免 uint16 容器被当成 16-bit).
    # 饱和已在逐帧采集时内联判定; full_scale 取最后一帧 (未保存帧时也可用).
    # 空采集 (窗口在首帧前到期) 时无帧可用, 退到相机生效位深推算.
    if last_step_frame is not None:
        full_scale_value = full_scale(last_step_frame, cam)
    else:
        cam_full_scale = getattr(cam, "_full_scale", None)
        full_scale_value = float(cam_full_scale()) if callable(cam_full_scale) else 255.0
        logger.warning("采集窗口无有效帧, 满量程按相机位深推算为 {}", full_scale_value)
    if saturated_step:
        result.notes.append(
            f"检测到 {len(saturated_step)} 帧接近/达到满量程 "
            f"(前几帧索引 {saturated_step[:5]}); "
            "0 级峰值被削顶会低估响应幅度, 请降低曝光重测."
        )

    exposure_effective = runtime.get("exposure_effective_ms")
    if exposure_effective is None:
        exposure_effective = _call_exposure(cam)
    source = config.camera_trigger
    trigger_state = {
        "slm_trigger_output_requested": bool(config.trigger_output),
        "slm_trigger_output_active": bool(runtime.get("slm_trigger_output_active", False)),
        "camera_trigger_mode_requested": source is not None,
        "camera_trigger_active": bool(runtime.get("camera_trigger_active", False)),
        "camera_trigger_source": source,
        "camera_trigger_activation": "rising" if source is not None else None,
        "software_trigger_per_frame": source == "software",
        "exposure_set_requested": bool(runtime.get("exposure_set_requested", False)),
    }
    payload: dict[str, Any] = {
        "instrument": "SLM phase-change speed (SLM+CCD combined response)",
        "status": "completed",
        "config": {
            "out_dir": str(config.out_dir),
            "slm_number": config.slm_number,
            "wavelength_nm": config.wavelength_nm,
            "cam_type": config.cam_type,
            "cam_id": config.cam_id,
            "exposure_ms": config.exposure_ms,
            "trigger_output": bool(config.trigger_output),
            "camera_trigger": source,
            "gray_a": config.gray_a,
            "gray_b": config.gray_b,
            "pattern": config.pattern,
            "period_px": config.period_px,
            "n_frames": n_frames,
            "n_frames_captured": n_captured,
            "capture_window_s": config.capture_window_s,
            "n_baseline": n_baseline,
            "settle_s": config.settle_s,
            "baseline_window": n_baseline,
            "settle_window": int(config.settle_window),
            "settle_fraction": config.settle_fraction,
            "response_fraction": config.response_fraction,
            "roi_center": config.roi_center,
            "roi_size": config.roi_size,
            "metric": config.metric,
            "window_radius": int(config.window_radius),
            "reference_mode": reference_mode,
            "reference_inner_px": int(getattr(config, "reference_inner_px", 0)),
            "reference_outer_px": int(getattr(config, "reference_outer_px", 0)),
            "zero_center": config.zero_center,
            "dwell_frames": max(1, int(config.dwell_frames)),
        },
        "trigger": trigger_state,
        "device": {
            "panel_shape": list(shape),
            "slot_a": slot_a,
            "slot_b": slot_b,
            "drive_board": drive_board,
            "exposure_effective_ms": exposure_effective,
            "full_scale": full_scale_value,
            "bit_depth": config.bit_depth,
            "effective_bits": (
                8 if full_scale_value == 255 else
                12 if full_scale_value == 4095 else
                16 if full_scale_value == 65535 else None
            ),
        },
        "fps_requested": fps_requested,
        "fps_measured": fps_measured,
        "frame_intervals_ms": [float(v) for v in intervals_ms],
        "timestamps_unix_s": [float(v) for v in timestamps],
        "analyze_channel": analyze_channel,
        "signal_trace": signal_trace,
        "dual_signal_trace": dual_signal_trace if reference_mode == "annulus" else None,
        "reference_trace": reference_trace,
        "ratio_trace": ratio_trace,
        "trace": result.trace,
        "step_metric_before": result.step_metric_before,
        "step_metric_after": result.step_metric_after,
        "t_response_ms": result.t_response_ms,
        "t_settle_ms": result.t_settle_ms,
        "t_settle_dwell_ms": result.t_settle_dwell_ms,
        "t_settle_slope_ms": result.t_settle_slope_ms,
        "frames_to_settle": result.frames_to_settle,
        "saturated_frames": saturated_step,
        "notes": result.notes,
        "caveats": [
            "本工具测量的是 SLM+CCD 组合系统的响应, 不是孤立的 SLM 上升时间.",
            "时间分辨率受相机帧率限制: 单帧间隔约 "
            f"{(1000.0 / fps_measured if fps_measured > 0 else float('nan')):.3f} ms "
            "(实测), 任何快于该间隔的响应都无法分辨.",
            "请求帧率 1000/exposure_ms 仅按曝光估算的乐观上界, 未计读出与传输时间.",
        ],
    }

    return _SessionOutcome(
        result=result,
        payload=payload,
        baseline_frames=baseline_frames,
        step_frames=step_frames,
        n_baseline=n_baseline,
        fps_measured=fps_measured,
        fps_requested=fps_requested,
        analyze_channel=analyze_channel,
        panel_shape=shape,
    )


def _call_exposure(cam: Any) -> float | None:
    getter = getattr(cam, "get_exposure_time_ms", None)
    if getter is None:
        return None
    try:
        return float(getter())
    except Exception as exc:  # pragma: no cover - 后端差异的防御
        logger.warning("读取生效曝光失败: {}", exc)
        return None


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("结果已保存: {}", path)


def _save_plot(path: Path, result: PhaseStepResult, n_baseline: int, fps: float) -> None:
    """保存指标-时间曲线 PNG (matplotlib Agg, 无界面)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib 视为可选依赖
        logger.warning("matplotlib 不可用, 跳过 PNG 绘制")
        return

    if fps <= 0.0:
        return
    dt = 1000.0 / fps
    times = [idx * dt - n_baseline * dt for idx in range(len(result.trace))]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(times, result.trace, marker="o", ms=3, label="0-order metric")
    ax.axvline(0.0, color="gray", ls="--", label="phase step (t=0)")
    if result.t_response_ms is not None:
        ax.axvline(result.t_response_ms, color="tab:orange", label="response")
    if result.t_settle_ms is not None:
        ax.axvline(result.t_settle_ms, color="tab:green", label="settle")
    ax.set_xlabel("time relative to phase step (ms)")
    ax.set_ylabel("0-order peak - background (ADU)")
    ax.set_title("SLM phase-step response (SLM+CCD combined)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("曲线已保存: {}", path)


def _print_summary(
    result: PhaseStepResult,
    fps_requested: float,
    fps_measured: float,
    out_dir: Path,
    analyze_channel: str = "signal",
) -> None:
    import click

    click.echo("=== SLM 相位变化速度测量 ===")
    click.echo(f"分析通道: {analyze_channel} (ratio=信号/参考 消共模闪烁)")
    click.echo(f"请求帧率(按曝光估算上界): {fps_requested:.2f} fps")
    frame_ms = 1000.0 / fps_measured if fps_measured > 0 else float("nan")
    click.echo(f"实测帧率: {fps_measured:.2f} fps (单帧 {frame_ms:.2f} ms)")
    click.echo(f"阶跃前电平: {result.step_metric_before:.3f}  ->  阶跃后电平: {result.step_metric_after:.3f}")
    click.echo(f"响应时间 (90%): {result.t_response_ms}")
    click.echo(f"稳定时间 (±10%): {result.t_settle_ms}  (帧数={result.frames_to_settle})")
    click.echo("⚠️  测量受相机帧率限制, 反映的是 SLM+CCD 组合系统响应, 不是孤立 SLM 上升时间.")
    click.echo(f"产物目录: {out_dir.resolve()}")
    for note in result.notes:
        click.echo(f"  - {note}")
