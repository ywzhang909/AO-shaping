"""相机层：BaseCamera 相机 rig 与无硬件模拟相机。

本模块移植自 ``DualSpotFSM/python/src/dual_spot_fsm/camera.py``，按 AO-Shaping
的驱动契约改写（**无 Qt、无 gxipy SDK**）：

* 原工程的 ``Camera`` 直接封装大恒 gxipy ``Camera``（含 SDK 初始化 / 枚举 /
  参数配置顺序）。本移植把它改为管理 ``N = 1..2`` 台
  :class:`ao_shaping.drivers.ccd.base.BaseCamera` 的 **rig**：相机实例由调用方
  传入，或经 :func:`ao_shaping.drivers.ccd.common.create_camera` 按类型构造；
  每次软件触发对每台相机各取一帧，组号由 rig **单调递增**分配。
* 原工程的 Qt 信号 ``frameReady`` 改为普通回调 ``on_frame``。
* 原工程用独立采集线程把帧推给 Qt 事件循环；本移植在软件触发时同步取帧
  （一触发一帧），因此不需要采集线程，也不需要 ``QTimer``。
* 原工程的 ``SimulatedCamera`` 重写为 :class:`SimulatedCamera`，实现
  :class:`BaseCamera` 的**全部**抽象方法：在黑色画面上合成一个可移动的亮斑，
  供整条采集 / 处理 / 控制链路离线验证。

组号语义与 ``acquisitionworker.cpp`` 一致：每次触发把组号压入待处理队列，
收到一帧就弹出最早的组号，因此 A/B 的帧组号与触发顺序严格对应。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.drivers.ccd.base import BaseCamera, CameraError
from ao_shaping.tools.dual_spot_fsm.types import CameraFrame, Window

#: rig 支持的相机数量上限（A/B 两台）。
MAX_CAMERAS = 2


class Camera:
    """对应原工程 ``camera.h`` 的 ``Camera``：管理 1~2 台 ``BaseCamera`` 的 rig。

    参数:
        index: rig 序号（保留原工程签名；仅用于日志与默认描述）。
        cameras: 已构造的 ``BaseCamera`` 实例序列（1~2 台）。
        on_frame: 每取到一帧就调用的回调（替代原 Qt ``frameReady`` 信号）。
        camera_type: 未传 ``cameras`` 时，交给
            :func:`ao_shaping.drivers.ccd.common.create_camera` 的相机类型名。
        cam_ids: 未传 ``cameras`` 时每台相机的 ``cam_id``（默认 ``0, 1``）。
        camera_count: 未传 ``cameras`` / ``cam_ids`` 时构造的相机台数（1~2）。
        camera_kwargs: 透传给 ``create_camera`` 的后端参数。
    """

    def __init__(
        self,
        index: int = 0,
        cameras: Sequence[BaseCamera] | None = None,
        *,
        on_frame: Callable[[CameraFrame], None] | None = None,
        camera_type: str | None = None,
        cam_ids: Sequence[int | str] | None = None,
        camera_count: int = MAX_CAMERAS,
        **camera_kwargs: Any,
    ) -> None:
        self._index = int(index)
        self._on_frame = on_frame
        self._width = 0
        self._height = 0
        self._open = False
        self._running = False
        self._pending: deque[int] = deque()
        self._pending_lock = threading.Lock()
        #: 保护 ``_open`` / ``_running`` / ``_epoch`` 的生命周期锁。
        self._lifecycle_lock = threading.RLock()
        #: 设备 IO 锁：曝光 / 开窗读写、触发取帧与 close 逐台串行化。驱动不保证
        #: 设备句柄可并发访问（回读曝光与 close 撞车会抛 SDK 异常或崩溃）。
        #: 加锁顺序：任何路径都**不**在持生命周期锁时等待 IO 锁（close 先释放
        #: 生命周期锁再取 IO 锁），因此触发持 IO 锁时再取生命周期锁不会死锁。
        self._io_lock = threading.Lock()
        #: 生命周期代号：每次 start / stop / close 递增。触发在其快照与每台
        #: 相机取帧之间核对它，从而在关闭竞态下安全地放弃取帧。
        self._epoch = 0
        self._rate_lock = threading.Lock()
        self._rate_start = time.monotonic()
        self._rate_count = 0
        self._trigger_fps = 0.0
        self._group = 0
        self._frame_count = 0

        if cameras is not None:
            self._cameras: list[BaseCamera] = list(cameras)
        elif camera_type is not None:
            # 惰性导入：注册表本身不加载 SDK，只有该类型被请求时才会失败。
            from ao_shaping.drivers.ccd.common import create_camera

            ids = list(cam_ids) if cam_ids is not None else list(range(camera_count))
            if len(ids) > 1 and str(ids[0]) == str(ids[1]):
                raise CameraError(
                    f"A/B 相机 cam_id 重复，拒绝打开：{ids[0]!r}"
                )
            self._cameras = [
                create_camera(camera_type, cam_id=cam_id, **camera_kwargs)
                for cam_id in ids
            ]
        else:
            raise CameraError("Camera rig 需要 cameras 或 camera_type")

        if not 1 <= len(self._cameras) <= MAX_CAMERAS:
            raise CameraError(
                f"Camera rig 仅支持 1~{MAX_CAMERAS} 台相机，收到 {len(self._cameras)} 台"
            )
        #: 每台相机最近一次配置 / 设置的曝光请求（微秒），用于配对超时预算。
        self._exposure_us: list[float] = [1000.0] * len(self._cameras)
        #: 每台相机最近一次**设备回读**的曝光（毫秒）；``None`` 表示尚未读到或
        #: 回读失败，此时预算回退到 :attr:`_exposure_us`（不伪装设备真值）。
        self._device_exposure_ms: list[float | None] = [None] * len(self._cameras)

        self._description = self._build_description()
        logger.debug(
            "Camera rig #{} 构造完成: {} 台相机 ({})",
            self._index,
            len(self._cameras),
            self._description,
        )

    # ---- 只读属性 -----------------------------------------------------
    @property
    def index(self) -> int:
        """rig 序号（原工程中的相机索引）。"""
        return self._index

    @property
    def group(self) -> int:
        """最近一次软件触发的组号（单调递增，初值 0）。"""
        return self._group

    @property
    def camera_count(self) -> int:
        """rig 管理的相机台数（1 或 2）。"""
        return len(self._cameras)

    @property
    def cameras(self) -> list[BaseCamera]:
        """底层 ``BaseCamera`` 列表（顺序即 A/B 索引）。"""
        return list(self._cameras)

    @property
    def is_open(self) -> bool:
        """所有相机是否已打开并配置完成。"""
        return self._open

    @property
    def running(self) -> bool:
        """rig 是否处于可触发（采集）状态。"""
        return self._running

    @property
    def frame_count(self) -> int:
        """累计取到的帧数（每台相机每触发一次计一帧）。"""
        return self._frame_count

    @property
    def exposure_budget_s(self) -> float:
        """本组曝光预算（秒）：各台相机**串行**取帧的曝光之和。

        一次触发依次对 A、B 取帧，故总耗时按和而非最大值估算。每台优先取
        最近一次设备回读值（:meth:`refresh_exposure`），未读到 / 回读失败时
        回退到配置或上次设置值（:attr:`_exposure_us`），绝不把配置值伪装成
        设备真值。自动曝光开启时配置值仍是保守下界。
        """
        total_ms = sum(
            self._budget_exposure_ms(k) for k in range(len(self._cameras))
        )
        return total_ms / 1000.0

    def _budget_exposure_ms(self, index: int) -> float:
        """单台相机的预算曝光（毫秒）：设备回读优先，配置值兜底。"""
        device = self._device_exposure_ms[index]
        if device is not None:
            return float(device)
        return float(self._exposure_us[index]) / 1000.0

    def description(self) -> str:
        """rig 的描述文本（``A: ...  B: ...``）。"""
        return self._description

    def camera_description(self, index: int) -> str:
        """第 ``index`` 台相机的描述文本；索引越界返回空串。"""
        if index < 0 or index >= len(self._cameras):
            return ""
        camera = self._cameras[index]
        description = getattr(camera, "description", None)
        if callable(description):
            try:
                return str(description())
            except Exception as exc:  # pragma: no cover - 描述失败不应影响采集
                logger.opt(exception=exc).debug(
                    "读取相机 {} 描述失败，回退为类型名", index
                )
        elif isinstance(description, str):
            return description
        return f"{type(camera).__name__}#{getattr(camera, 'cam_id', index)}"

    def _build_description(self) -> str:
        labels = ("A", "B")
        parts = [
            f"{labels[k]}: {self.camera_description(k)}"
            for k in range(len(self._cameras))
        ]
        return "  ".join(parts)

    # ---- 生命周期 -----------------------------------------------------
    @logger.catch(reraise=True)
    def open(
        self,
        info: Any = None,
        width: int = 400,
        height: int = 400,
        offset_x: int = 0,
        offset_y: int = 0,
        exposure_us: float = 1000.0,
        gain: float = 1.0,
        auto_exposure: bool = False,
        *,
        exposure_us_b: float | None = None,
        auto_exposure_b: bool | None = None,
        preserve_configuration: bool = False,
    ) -> tuple[bool, str]:
        """打开并配置全部相机。

        参数与原工程 ``Camera.open`` 对齐：``info`` 为原工程的设备信息，本移植
        不使用（相机已由构造参数决定）；``width`` / ``height`` / ``offset_x`` /
        ``offset_y`` 经 ``BaseCamera.reset_window`` 下发（ROI 中心由偏移换算）；
        ``exposure_us`` 为**微秒**（原工程单位），在 SDK 边界换成毫秒。

        ``exposure_us`` / ``auto_exposure`` 作用于 A（并作为共用默认值）；
        ``exposure_us_b`` / ``auto_exposure_b`` 只在非 ``None`` 时覆盖 B。旧调用
        的位置参数顺序完全不变。

        ``preserve_configuration=True`` 时改为**沿用相机现有曝光 / 开窗 /
        自动曝光 / 增益**：显式调用 ``BaseCamera.open_existing_configuration()``
        （后端未实现时它抛 :class:`CameraError`，本方法**不**退回 ``open()``
        去重写配置，而是直接上报失败）；随后仍会归一化软件触发并开流（触发
        模式与取流开关属于打开本身，不在「保留」范围内）。此时上述尺寸 / 曝光
        参数只用于预算回退，不落设备。``AcquisitionWorker`` 采用该模式，旧的
        独立 rig 测试仍走默认显式配置模式。

        返回:
            ``(ok, error)``；失败时已回滚（关闭已打开的相机）。
        """
        self.close()
        exposure_us_list = [
            float(exposure_us) if k == 0 or exposure_us_b is None else float(exposure_us_b)
            for k in range(len(self._cameras))
        ]
        auto_exposure_list = [
            bool(auto_exposure) if k == 0 or auto_exposure_b is None else bool(auto_exposure_b)
            for k in range(len(self._cameras))
        ]
        logger.debug(
            "打开相机 rig #{}: {} 台, ROI {}×{} @ ({}, {}), "
            "exposure={} ms, gain={}, auto_exposure={}, preserve={}",
            self._index,
            len(self._cameras),
            width,
            height,
            offset_x,
            offset_y,
            [value / 1000.0 for value in exposure_us_list],
            gain,
            auto_exposure_list,
            preserve_configuration,
        )
        error = ""
        with self._io_lock:
            self._device_exposure_ms = [None] * len(self._cameras)
            for k, camera in enumerate(self._cameras):
                label = "A" if k == 0 else "B"
                exposure_ms = exposure_us_list[k] / 1000.0
                auto = auto_exposure_list[k]
                try:
                    if preserve_configuration:
                        # 沿用设备现有曝光 / 开窗 / 自动曝光 / 增益：必须显式调用
                        # 后端的保留打开接口。后端未实现时由它抛 CameraError，
                        # 这里**不**退回 ``open()`` 去重写配置——失败即上报。
                        # 触发模式归一化与开流仍会写设备，保留打开不覆盖它们。
                        try:
                            camera.open_existing_configuration()
                        except AttributeError as exc:
                            raise CameraError(
                                "此后端未提供 open_existing_configuration()"
                            ) from exc
                        self._enable_software_trigger(camera, label)
                    else:
                        camera.open()
                        # 先归一硬件触发状态: 上一次遗留的 TriggerMode=On 会让
                        # 后续 reset_exposure_time 的丢帧循环在无触发时永久等待
                        # (见 _disable_software_trigger 的说明)。
                        self._disable_software_trigger(camera, label)
                        self._configure_window(camera, width, height, offset_x, offset_y)
                        camera.enable_auto_exposure(auto)
                        if not auto:
                            camera.reset_exposure_time(exposure_ms)
                            logger.debug("相机 {} 曝光下发: {} ms", label, exposure_ms)
                        if not self._apply_gain(camera, gain):
                            logger.warning("相机 {} 增益设置失败 (gain={})", label, gain)
                        self._enable_software_trigger(camera, label)
                except Exception as exc:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                    logger.exception("相机 {} 打开或参数配置失败", label)
                    error = (
                        f"相机 {label} 无法保留现有配置打开：{exc}"
                        if preserve_configuration
                        else f"相机 {label} 打开或参数配置失败：{exc}"
                    )
                    break
        if error:
            self.close()
            return False, error
        if not preserve_configuration:
            self._exposure_us = exposure_us_list
        with self._lifecycle_lock:
            self._open = True
        self._reset_rate()
        logger.debug("相机 rig #{} 已打开: {}", self._index, self._description)
        return True, ""

    def _configure_window(
        self,
        camera: BaseCamera,
        width: int,
        height: int,
        offset_x: int,
        offset_y: int,
    ) -> None:
        """按原工程的 Width/Height/Offset 语义下发 ROI。

        ``BaseCamera.reset_window`` 只接受 (center, size)，因此把偏移换算成
        窗口中心 ``(offset + size // 2)``；``width`` / ``height`` 非正时跳过。
        """
        if width <= 0 or height <= 0:
            return
        center = (int(offset_x) + int(width) // 2, int(offset_y) + int(height) // 2)
        result = camera.reset_window(center, (int(width), int(height)))
        if result is None:
            # 非大恒后端按契约返回 None（无回读）—— 以请求值记录，不回读。
            self._width = int(width)
            self._height = int(height)
            logger.debug(
                "相机 {} ROI（无回读）: size=({}, {}) center={}",
                getattr(camera, "cam_id", "?"),
                self._width,
                self._height,
                center,
            )
            return
        size, effective_center = result
        self._width = int(size[0])
        self._height = int(size[1])
        logger.debug(
            "相机 {} ROI 下发完成: size={} center={}",
            getattr(camera, "cam_id", "?"),
            size,
            effective_center,
        )

    def _enable_software_trigger(self, camera: BaseCamera, label: str) -> None:
        """尽力开启软件触发；后端不支持时退化为自由采集。"""
        try:
            camera.set_trigger_mode(True)
            camera.set_trigger_source("software")
            logger.debug("相机 {} 软件触发已启用", label)
        except Exception as exc:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
            logger.opt(exception=exc).debug(
                "相机 {} 不支持软件触发, 退化为自由取流", label
            )

    def _disable_software_trigger(self, camera: BaseCamera, label: str) -> None:
        """尽力关闭软件触发、归一到连续取流；后端不支持时忽略。

        大恒等后端的硬件 ``TriggerMode`` 是**设备级持久状态**，``close()`` 不会
        复位它。若上一进程/上一次采集被强杀而遗留 ``TriggerMode=On``，下一进程
        新建的驱动对象 ``_trigger_enabled=False``（按连续模式取帧），但设备仍在
        等软件触发；此时 ``reset_exposure_time`` 的丢弃帧循环会用**无界**
        ``get_image()`` 永久等待，表现为 open 挂死。故在 :meth:`open` 下发曝光
        之前、以及 :meth:`close` 释放设备之前都显式归一到连续模式，既不把自己
        卡死，也不把楔住的设备留给下一次采集。
        """
        try:
            camera.set_trigger_mode(False)
            logger.debug("相机 {} 软件触发已关闭, 归一到连续取流", label)
        except Exception as exc:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
            logger.opt(exception=exc).debug(
                "相机 {} 关闭软件触发失败 (后端可能不支持)", label
            )

    def _apply_gain(self, camera: BaseCamera, gain: float) -> bool:
        """按后端能力写增益：``set_gain`` → ``gain`` 属性 → 忽略。"""
        setter = getattr(camera, "set_gain", None)
        if callable(setter):
            try:
                applied = bool(setter(gain))
            except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                logger.exception("{} 写增益失败 (gain={})", type(camera).__name__, gain)
                return False
            logger.debug(
                "{} 增益下发: {} (applied={})", type(camera).__name__, gain, applied
            )
            return applied
        if hasattr(camera, "gain"):
            try:
                setattr(camera, "gain", float(gain))
            except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                logger.exception(
                    "{} 写增益属性失败 (gain={})", type(camera).__name__, gain
                )
                return False
            logger.debug("{} 增益属性已设置: {}", type(camera).__name__, gain)
            return True
        logger.debug("{} 不支持增益设置, 忽略 gain={}", type(camera).__name__, gain)
        return True

    def _lifecycle_snapshot(self) -> tuple[bool, int]:
        """原子读取 ``(是否处于可触发状态, 生命周期代号)``。"""
        with self._lifecycle_lock:
            return self._running, self._epoch

    def _stale_since(self, epoch: int) -> bool:
        """自 ``epoch`` 以来是否已停止 / 关闭（不记日志）。"""
        running, current = self._lifecycle_snapshot()
        return not running or current != epoch

    def _closed_since(self, epoch: int, label: str, group: int) -> bool:
        """自 ``epoch`` 以来是否已停止 / 关闭；是则记 warning 并返回 ``True``。"""
        running, current = self._lifecycle_snapshot()
        if running and current == epoch:
            return False
        logger.warning(
            "相机已关闭，跳过触发 (相机={}, group={}, epoch={}→{})",
            label,
            group,
            epoch,
            current,
        )
        return True

    def start(self) -> tuple[bool, str]:
        """进入可触发状态（不再启动采集线程，取帧发生在 ``trigger`` 内）。

        仍拒绝未打开的 rig；成功时递增生命周期代号，使早先快照的触发失效。
        """
        with self._lifecycle_lock:
            if not self._open:
                logger.warning("相机 rig #{} 未打开，拒绝进入可触发状态", self._index)
                return False, "相机未打开"
            self._running = True
            self._epoch += 1
        self._reset_rate()
        logger.debug("相机 rig #{} 进入可触发状态", self._index)
        return True, ""

    def close(self) -> None:
        """关闭全部相机并清空待配对组号（幂等）。"""
        self.stop()
        with self._lifecycle_lock:
            self._open = False
            self._epoch += 1
        # 设备关闭与回读 / 触发共用 IO 锁：正在进行的取帧或曝光回读结束后才归还
        # 设备，避免在驱动内部并发 close。持 IO 锁期间不再取生命周期锁（见
        # _io_lock 的说明）。
        with self._io_lock:
            for k, camera in enumerate(self._cameras):
                label = "A" if k == 0 else "B"
                try:
                    # 归还设备前恢复连续取流: 硬件 TriggerMode 不会随 close() 复位,
                    # 把 On 留在设备上会楔住下一次 open() (见 _disable_software_trigger)。
                    self._disable_software_trigger(camera, label)
                    camera.close()
                    logger.debug("相机 {} 已关闭", label)
                except Exception:  # pragma: no cover - 关闭失败只记录
                    logger.exception("关闭相机 {} 失败", label)
        logger.debug("相机 rig #{} 已关闭", self._index)

    def stop(self) -> None:
        """停止触发（幂等）：清空待配对组号并递增生命周期代号。"""
        with self._lifecycle_lock:
            self._running = False
            self._epoch += 1
        self.discard_pending()
        logger.debug("相机 rig #{} 已停止触发", self._index)

    def set_exposure(self, microseconds: float, camera: int | None = None) -> bool:
        """设置曝光（**微秒**，原工程单位）；``camera=None`` 应用全部。

        返回是否全部成功；同时更新该相机的配置曝光（配对预算回退值），设备
        返回生效值时也同步刷新设备回读缓存。
        """
        if not self._open:
            return False
        if camera is not None and not 0 <= camera < len(self._cameras):
            return False
        indices = range(len(self._cameras)) if camera is None else (camera,)
        exposure_ms = float(microseconds) / 1000.0
        ok = True
        with self._io_lock:
            for k in indices:
                label = "A" if k == 0 else "B"
                try:
                    effective = self._cameras[k].reset_exposure_time(exposure_ms)
                    self._exposure_us[k] = float(microseconds)
                    self._device_exposure_ms[k] = (
                        None if effective is None else float(effective)
                    )
                    logger.debug("相机 {} 曝光设置: {:.3f} ms", label, exposure_ms)
                except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                    logger.exception(
                        "相机 {} 曝光设置失败 (exposure_ms={:.3f})", label, exposure_ms
                    )
                    ok = False
        return ok

    def set_gain(self, gain: float, camera: int | None = None) -> bool:
        """设置增益；``camera`` 为 ``None`` 时应用到全部相机。"""
        if not self._open:
            return False
        if camera is not None and not 0 <= camera < len(self._cameras):
            return False
        targets = self._cameras if camera is None else [self._cameras[camera]]
        ok = True
        with self._io_lock:
            for target in targets:
                if not self._apply_gain(target, gain):
                    ok = False
        return ok

    def set_auto_exposure(self, enabled: bool, camera: int | None = None) -> bool:
        """启用 / 关闭自动曝光；``camera=None`` 应用全部相机。"""
        if not self._open:
            return False
        if camera is not None and not 0 <= camera < len(self._cameras):
            return False
        indices = range(len(self._cameras)) if camera is None else (camera,)
        ok = True
        with self._io_lock:
            for k in indices:
                label = "A" if k == 0 else "B"
                try:
                    if not self._cameras[k].enable_auto_exposure(bool(enabled)):
                        ok = False
                    logger.debug("相机 {} 自动曝光: enabled={}", label, bool(enabled))
                except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                    logger.exception(
                        "相机 {} 自动曝光设置失败 (enabled={})", label, bool(enabled)
                    )
                    ok = False
        return ok

    # ---- 设备回读 -----------------------------------------------------
    def _read_exposure_ms(self, camera: int) -> float | None:
        """读取单台设备生效曝光（ms），失败返回 ``None``（调用方须持 IO 锁）。"""
        try:
            return float(self._cameras[camera].get_exposure_time_ms())
        except Exception as exc:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
            logger.opt(exception=exc).debug(
                "相机 {} 曝光回读失败", "A" if camera == 0 else "B"
            )
            return None

    def get_exposure_ms(self, camera: int) -> float | None:
        """读取第 ``camera`` 台相机的**生效**曝光（ms）；失败返回 ``None``。

        只经 ``BaseCamera.get_exposure_time_ms()`` 取值，不回落到 rig 保存的
        配置值 —— 拿陈旧配置冒充设备真值会掩盖回读失败。
        """
        if not 0 <= camera < len(self._cameras):
            return None
        with self._io_lock:
            return self._read_exposure_ms(camera)

    def get_exposure_ms_all(self) -> list[float | None]:
        """逐台读取生效曝光（ms），顺序即 A/B；读不到的位置为 ``None``。"""
        with self._io_lock:
            return [self._read_exposure_ms(k) for k in range(len(self._cameras))]

    def refresh_exposure(self) -> list[float | None]:
        """回读各台设备曝光并刷新配对预算；返回逐台回读值（失败为 ``None``）。

        ``AcquisitionWorker`` 在打开后与每次触发前调用。失败时**不**覆盖上一次
        成功的设备值，也不把配置值伪装成真值：返回值该位置为 ``None``，预算
        仍用「上次设备值 → 配置值」的保守回退。
        """
        values = self.get_exposure_ms_all()
        for k, value in enumerate(values):
            if value is not None:
                self._device_exposure_ms[k] = float(value)
        logger.debug("rig #{} 曝光回读: {}", self._index, values)
        return values

    def get_auto_exposure_states(self) -> list[dict | None]:
        """逐台**只读**回读自动曝光状态；不支持 / 失败的位置为 ``None``。

        打开相机后由 worker 调用，用于界面显示与「显式曝光是否跳过该台」的
        判断；本方法不下发任何自动曝光或曝光写入。
        """
        with self._io_lock:
            states: list[dict | None] = []
            for k, camera in enumerate(self._cameras):
                getter = getattr(camera, "get_auto_exposure_state", None)
                if not callable(getter):
                    states.append(None)
                    continue
                try:
                    state = getter()
                except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                    logger.exception(
                        "相机 {} 自动曝光状态回读失败", "A" if k == 0 else "B"
                    )
                    states.append(None)
                else:
                    states.append(dict(state) if isinstance(state, dict) else None)
        return states

    def _read_window(self, camera: int) -> Window | None:
        """读取单台设备实际开窗；不支持 / 失败返回 ``None``（调用方须持 IO 锁）。"""
        getter = getattr(self._cameras[camera], "get_window", None)
        if not callable(getter):
            return None
        try:
            window = getter()
        except (CameraError, NotImplementedError) as exc:
            logger.opt(exception=exc).debug(
                "相机 {} 开窗回读不支持", "A" if camera == 0 else "B"
            )
            return None
        except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
            logger.exception(
                "相机 {} 开窗回读失败", "A" if camera == 0 else "B"
            )
            return None
        if window is None:
            return None
        (width, height), (cx, cy) = window
        return (int(width), int(height)), (int(cx), int(cy))

    def get_window_all(self) -> list[Window | None]:
        """逐台读取设备实际开窗 ``((w,h),(cx,cy))``；读不到的为 ``None``。"""
        with self._io_lock:
            return [self._read_window(k) for k in range(len(self._cameras))]

    def set_window(self, window: Window, camera: int | None = None) -> bool:
        """显式下发开窗 ``((w,h),(cx,cy))``；``camera=None`` 广播到全部相机。

        与 :meth:`get_window_all` / ``BaseCamera.get_window`` 同形，中心为绝对
        传感器像素。``open`` 不会自动调用本方法（打开沿用设备现有配置）；只有
        界面上的显式操作才下发。返回是否全部成功。
        """
        if not self._open:
            return False
        if camera is not None and not 0 <= camera < len(self._cameras):
            return False
        (width, height), (cx, cy) = window
        size = (int(width), int(height))
        center = (int(cx), int(cy))
        indices = range(len(self._cameras)) if camera is None else (camera,)
        ok = True
        with self._io_lock:
            for k in indices:
                label = "A" if k == 0 else "B"
                try:
                    self._cameras[k].reset_window(center, size)
                    logger.debug("相机 {} 开窗设置: size={} center={}", label, size, center)
                except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                    logger.exception(
                        "相机 {} 开窗设置失败 (size={}, center={})", label, size, center
                    )
                    ok = False
        if ok:
            self._width, self._height = size
        return ok

    # ---- 触发与采集 ---------------------------------------------------
    def _reset_rate(self) -> None:
        with self._rate_lock:
            self._rate_start = time.monotonic()
            self._rate_count = 0
            self._trigger_fps = 0.0

    def _next_group(self) -> int:
        """分配下一个单调递增的组号（调用方须持有 ``_pending_lock``）。"""
        self._group += 1
        return self._group

    @logger.catch(reraise=True)
    def trigger(self, group: int | None = None) -> tuple[bool, str]:
        """软件触发一次：每台相机各取一帧，帧经 ``on_frame`` 回调送达。

        关闭或已停止时是安全的空操作：只记 warning 并返回 ``(False, ...)``，
        不抛 :class:`CameraError`、也不打 ``logger.exception`` 堆栈。每台相机
        取帧前后都核对生命周期代号，若期间发生 stop / close（代号变化）就放弃
        本次触发，绝不向已关闭的相机取帧。

        参数:
            group: 组号；``None`` 时由 rig 单调递增分配（原工程由
                ``AcquisitionWorker`` 递增后传入，两种用法都支持）。

        返回:
            ``(ok, error)``；任一台相机取帧失败即丢弃本次组号并返回错误。
        """
        running, epoch = self._lifecycle_snapshot()
        if not running:
            logger.warning(
                "相机已关闭，跳过触发 (rig={}, group={})", self._index, group
            )
            return False, "相机未在采集"
        with self._pending_lock:
            assigned = self._next_group() if group is None else int(group)
            self._group = max(self._group, assigned)
            self._pending.append(assigned)

        frames: list[CameraFrame] = []
        # 取帧与 close / 曝光回读硬串行：close 先释放生命周期锁再等 IO 锁，因此
        # 这里持 IO 锁时再取生命周期锁（_closed_since / _stale_since）不会死锁。
        with self._io_lock:
            for k, camera in enumerate(self._cameras):
                label = "A" if k == 0 else "B"
                if self._closed_since(epoch, label, assigned):
                    self.discard_pending()
                    return False, "相机已关闭"
                try:
                    frames.append(self._grab(camera, assigned, k))
                except Exception as exc:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                    if self._closed_since(epoch, label, assigned):
                        self.discard_pending()
                        return False, "相机已关闭"
                    logger.exception(
                        "相机 {} 软件触发失败 (group={})", label, assigned
                    )
                    self.discard_pending()
                    message = f"相机 {label} 软件触发失败：{exc}"
                    return False, message

            with self._pending_lock:
                if self._pending:
                    self._pending.popleft()
            if self._stale_since(epoch):
                # 取帧期间发生了 stop / close：丢弃这组，避免旧组号帧被当成新会话
                # 的帧投递给 on_frame（重开后组号会从头计数，可能撞号）。
                logger.warning(
                    "相机已关闭，丢弃本组已取帧 (group={}, epoch={})",
                    assigned,
                    epoch,
                )
                self.discard_pending()
                return False, "相机已关闭"
        with self._rate_lock:
            self._rate_count += 1
            elapsed = time.monotonic() - self._rate_start
            if elapsed >= 1.0:
                self._trigger_fps = self._rate_count / elapsed
                self._rate_count = 0
                self._rate_start = time.monotonic()
                logger.debug("触发 fps 更新: {:.2f}", self._trigger_fps)

        for frame in frames:
            self._deliver(frame)
        logger.debug(
            "触发 group={} 完成: {} 帧, fps={:.2f}",
            assigned,
            len(frames),
            self._trigger_fps,
        )
        return True, ""

    def _grab(self, camera: BaseCamera, group: int, index: int) -> CameraFrame:
        """对单台相机执行一次软件触发并取回一帧。"""
        try:
            camera.trigger_software()
        except CameraError as exc:
            # 后端没有软件触发能力时退化为自由取流（等价于原工程模拟相机路径）。
            logger.opt(exception=exc).debug(
                "{} 不支持软件触发, 直接取帧", type(camera).__name__
            )
        image = camera.get_numpy_image(n_sample=1, skip_first=False)
        array = np.asarray(image)
        if array.ndim == 3:
            array = array[:, :, 0]
        if array.ndim != 2:
            logger.debug(
                "{} 返回非二维图像: shape={}", type(camera).__name__, array.shape
            )
            raise CameraError(
                f"{type(camera).__name__} 返回非二维图像 (shape={array.shape})"
            )
        array = np.ascontiguousarray(array)
        if self._width > 0 and array.shape != (self._height, self._width):
            logger.debug(
                "相机 {} 帧形状 {} 与 ROI {}×{} 不一致",
                type(camera).__name__,
                array.shape,
                self._width,
                self._height,
            )
        with self._rate_lock:
            trigger_fps = self._trigger_fps
        self._frame_count += 1
        return CameraFrame(
            camera=index,
            group=group,
            image=array,
            trigger_fps=trigger_fps,
        )

    def _deliver(self, frame: CameraFrame) -> None:
        """把帧交给回调；回调异常只记录，不影响 rig 状态。"""
        if self._on_frame is None:
            return
        try:
            self._on_frame(frame)
        except Exception:  # pragma: no cover - 调用方回调缺陷
            logger.exception(
                "on_frame 回调异常 (group={}, camera={})", frame.group, frame.camera
            )

    def discard_pending(self) -> None:
        """清空尚未配对的触发组号。"""
        with self._pending_lock:
            if self._pending:
                logger.debug("丢弃 {} 个未配对的组号", len(self._pending))
            self._pending.clear()


class SimulatedCamera(BaseCamera):
    """无硬件的模拟相机：在黑色画面上合成一个可移动的亮斑。

    本类实现 :class:`BaseCamera` 的**全部**抽象方法，供无硬件时验证整条
    采集 / 处理 / 控制链路（对应原工程 ``SimulatedCamera``，但改为 AO-Shaping
    的相机契约，并按帧推进光斑）。

    参数:
        cam_id: 相机索引（``0`` = A，``1`` = B）。
        exposure_time_ms: 初始曝光（毫秒）。
        skip_sampling: 兼容 ``BaseCamera`` 的参数，本类不使用。
        width / height: 画面尺寸（像素）。
        spot: 光斑初始中心 ``(x, y)``；``None`` 时取画面中心。
        spot_sigma_px: 高斯光斑的 σ（像素）。
        peak_intensity: 光斑峰值灰度（0~255）。
        motion: 每帧位移向量 ``(dx, dy)``（像素/帧）；``(0, 0)`` 表示静止。
        noise_std: 叠加的高斯噪声标准差（灰度）；``0`` 表示无噪声。
        seed: 噪声随机种子（``None`` 表示不固定）。
        description: 描述文本；``None`` 时按 ``cam_id`` 生成 ``USB SIM-A/B``。
    """

    def __init__(
        self,
        cam_id: int = 0,
        exposure_time_ms: float = 1.0,
        skip_sampling: bool = False,
        *,
        width: int = 400,
        height: int = 400,
        spot: tuple[float, float] | None = None,
        spot_sigma_px: float = 4.0,
        peak_intensity: float = 220.0,
        motion: tuple[float, float] = (0.0, 0.0),
        noise_std: float = 0.0,
        seed: int | None = 0,
        description: str | None = None,
    ) -> None:
        super().__init__(cam_id=cam_id, exposure_time_ms=exposure_time_ms, skip_sampling=skip_sampling)
        if width <= 0 or height <= 0:
            raise CameraError(f"模拟相机尺寸必须为正 (width={width}, height={height})")
        self.cam_width = int(width)
        self.cam_height = int(height)
        #: 当前 ROI 的绝对传感器中心 ``(cx, cy)``；构造时为全幅中心。
        self._window_center = (self.cam_width // 2, self.cam_height // 2)
        self.spot_sigma_px = float(spot_sigma_px)
        self.peak_intensity = float(peak_intensity)
        self.noise_std = float(noise_std)
        self._motion = (float(motion[0]), float(motion[1]))
        self._spot = (
            (float(spot[0]), float(spot[1]))
            if spot is not None
            else (self.cam_width / 2.0, self.cam_height / 2.0)
        )
        self._rng = np.random.default_rng(seed)
        self._open = False
        self._auto_exposure = False
        self._auto_exposure_mode = 0
        self._auto_exposure_target = int(self.AUTO_EXPOSURE_TARGET_MAX)
        self._auto_exposure_range = (0.011, 10_000.0, 100, 300)
        self._gain = 1.0
        self._trigger_enabled = False
        self._trigger_source = ""
        self._trigger_count = 0
        self._description = (
            description
            if description is not None
            else f"USB SIM-{'A' if cam_id == 0 else 'B'}"
        )
        logger.debug(
            "SimulatedCamera #{} 构造: {}×{}, spot={}, motion={}",
            cam_id,
            self.cam_width,
            self.cam_height,
            self._spot,
            self._motion,
        )

    # ---- 光斑配置 -----------------------------------------------------
    @property
    def spot(self) -> tuple[float, float]:
        """光斑当前中心 ``(x, y)``。"""
        return self._spot

    @spot.setter
    def spot(self, value: tuple[float, float]) -> None:
        self._spot = (float(value[0]), float(value[1]))

    @property
    def motion(self) -> tuple[float, float]:
        """每帧位移向量 ``(dx, dy)``（像素/帧）。"""
        return self._motion

    @motion.setter
    def motion(self, value: tuple[float, float]) -> None:
        self._motion = (float(value[0]), float(value[1]))

    @property
    def step(self) -> tuple[float, float]:
        """:attr:`motion` 的别名（逐帧步进向量）。"""
        return self._motion

    @step.setter
    def step(self, value: tuple[float, float]) -> None:
        self.motion = value

    @property
    def gain(self) -> float:
        """当前增益（本类仅记录，不改变成像）。"""
        return self._gain

    @gain.setter
    def gain(self, value: float) -> None:
        self._gain = float(value)

    def description(self) -> str:
        """相机描述文本。"""
        return self._description

    @property
    def opened(self) -> bool:
        """相机是否已打开（供离线测试检查关闭语义）。"""
        return self._open

    # ---- BaseCamera 抽象方法 ------------------------------------------
    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """上下文管理器退出：关闭相机。"""
        self.close()

    def initialize(self) -> None:
        """初始化（等价于 :meth:`open`）。"""
        self.open()

    def open(self) -> None:
        """打开模拟相机（纯内存操作，不会失败）。"""
        self._open = True
        self._reset_rate_state()
        logger.debug("SimulatedCamera #{} 已打开", self.cam_id)

    def open_existing_configuration(self) -> None:
        """保留现有曝光 / 开窗 / 自动曝光 / 增益打开（模拟后端显式实现）。

        基类默认实现抛 :class:`CameraError`（「此后端不支持保留现有配置打开」），
        模拟后端必须显式覆写才能用于 ``Camera.open(preserve_configuration=True)``。
        本实现只置打开标志：不重设曝光、开窗、自动曝光或增益，重开也不复位。
        """
        self.open()

    def close(self) -> None:
        """关闭模拟相机（幂等）。"""
        self._open = False
        self._trigger_enabled = False
        logger.debug("SimulatedCamera #{} 已关闭", self.cam_id)

    def _device_open(self) -> bool:
        """``BaseCamera._ensure_open`` 的设备状态判定。"""
        return self._open

    def reset_exposure_time(self, time_ms: float) -> float:
        """设置曝光（毫秒），按 ``DEFAULT_EXPOSURE_RANGE_MS`` 钳制并返回生效值。"""
        value = float(time_ms)
        min_ms, max_ms = self.get_exposure_range()
        self.exposure_time_ms = min(max(value, min_ms), max_ms)
        logger.debug(
            "SimulatedCamera #{} 曝光设置: 请求 {:.3f} ms → 生效 {:.3f} ms",
            self.cam_id,
            value,
            self.exposure_time_ms,
        )
        return self.exposure_time_ms

    def reset_window(
        self,
        center: tuple[int, int] | tuple[np.intp, ...],
        size: tuple[int, int],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """重设 ROI：更新画面尺寸，并把光斑夹回新画面内。"""
        cx, cy = int(center[0]), int(center[1])
        if size == (0, 0):
            logger.debug(
                "SimulatedCamera #{} ROI 保持 {}×{} center=({}, {})",
                self.cam_id,
                self.cam_width,
                self.cam_height,
                cx,
                cy,
            )
            return (self.cam_width, self.cam_height), (cx, cy)
        width, height = int(size[0]), int(size[1])
        if width <= 0 or height <= 0:
            raise CameraError(f"ROI 尺寸必须为正 (size={size})")
        self.cam_width = width
        self.cam_height = height
        self._window_center = (cx, cy)
        self._spot = (
            min(max(self._spot[0], 0.0), float(width - 1)),
            min(max(self._spot[1], 0.0), float(height - 1)),
        )
        logger.debug(
            "SimulatedCamera #{} ROI 重设: {}×{} center=({}, {}) spot={}",
            self.cam_id,
            width,
            height,
            cx,
            cy,
            self._spot,
        )
        return (width, height), (cx, cy)

    def get_window(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """当前 ROI ``((width, height), (center_x, center_y))``（实际值）。

        与 :meth:`reset_window` 的入参同形；构造后为全幅、中心在画面中央，
        重设后返回重设生效的值。供 ``Camera.get_window_all`` 回读，模拟相机
        不需要为此访问任何硬件。
        """
        return (self.cam_width, self.cam_height), self._window_center

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        """采集一帧（或多帧平均），并按 :attr:`motion` 推进光斑。

        参数:
            n_sample: 平均帧数，必须为正。
            skip_first: 为 ``True`` 时先丢弃一帧（模拟改曝光 / ROI 后的陈旧帧）。

        返回:
            单帧为 ``uint8`` 裸数组；多帧平均为 ``float32``。
        """
        if n_sample <= 0:
            raise AssertionError(f"n_sample 必须为正数，收到 {n_sample}")
        self._ensure_open("模拟相机未打开")
        if skip_first:
            self._advance()
        frames: list[np.ndarray] = []
        for _ in range(int(n_sample)):
            frames.append(self._render())
            self._advance()
        if len(frames) == 1:
            return frames[0]
        return np.mean(np.stack(frames), axis=0).astype(np.float32)

    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
        """启用 / 关闭自动曝光（本类仅记录状态）。"""
        self._auto_exposure = bool(enable)
        self._auto_exposure_mode = int(mode) if enable else 0
        logger.debug(
            "SimulatedCamera #{} 自动曝光: enabled={} mode={}",
            self.cam_id,
            self._auto_exposure,
            self._auto_exposure_mode,
        )
        return True

    def get_auto_exposure_state(self) -> dict[str, Any]:
        """返回自动曝光状态字典。"""
        return {
            "enabled": self._auto_exposure,
            "mode": self._auto_exposure_mode,
            "target": self._auto_exposure_target,
        }

    def set_auto_exposure_range(
        self,
        max_time_ms: int = 350,
        min_time_ms: int = 0,
        max_gain: int = 300,
        min_gain: int = 100,
    ) -> bool:
        """记录自动曝光的曝光 / 增益范围。"""
        self._auto_exposure_range = (
            float(min_time_ms),
            float(max_time_ms),
            int(min_gain),
            int(max_gain),
        )
        return True

    @staticmethod
    def get_cam_list() -> list[str]:
        """列出“可用”的模拟相机名。"""
        return ["SIM-A", "SIM-B"]

    # ---- 触发（非抽象，供 rig 使用）------------------------------------
    def trigger_software(self) -> None:
        """软件触发计数；成像由 :meth:`get_numpy_image` 负责。"""
        self._trigger_count += 1
        logger.trace(
            "SimulatedCamera #{} 软件触发 #{}", self.cam_id, self._trigger_count
        )

    def set_trigger_mode(self, enabled: bool) -> None:
        """记录触发模式开关。"""
        self._trigger_enabled = bool(enabled)

    def set_trigger_source(self, source: str) -> None:
        """记录触发源。"""
        self._trigger_source = str(source)

    def set_gain(self, gain: float) -> bool:
        """记录增益。"""
        self._gain = float(gain)
        return True

    @property
    def trigger_count(self) -> int:
        """累计软件触发次数。"""
        return self._trigger_count

    # ---- 成像 ---------------------------------------------------------
    def _reset_rate_state(self) -> None:
        self._trigger_count = 0

    def _advance(self) -> None:
        """按 :attr:`motion` 推进一帧；碰到画面边界时反弹。"""
        dx, dy = self._motion
        if dx == 0.0 and dy == 0.0:
            return
        x = self._spot[0] + dx
        y = self._spot[1] + dy
        max_x = float(max(self.cam_width - 1, 1))
        max_y = float(max(self.cam_height - 1, 1))
        if x < 0.0 or x > max_x:
            dx = -dx
            x = min(max(x, 0.0), max_x)
        if y < 0.0 or y > max_y:
            dy = -dy
            y = min(max(y, 0.0), max_y)
        if (dx, dy) != self._motion:
            self._motion = (dx, dy)
        self._spot = (x, y)

    def _render(self) -> np.ndarray:
        """按当前光斑位置合成一帧 ``uint8`` 图像。"""
        xv, yv = self._get_grid(self.cam_width, self.cam_height)
        cx, cy = self._spot
        sigma = max(self.spot_sigma_px, 1e-3)
        spot = np.exp(-(((xv - cx) ** 2 + (yv - cy) ** 2) / (2.0 * sigma**2)))
        image = spot * self.peak_intensity
        if self.noise_std > 0.0:
            image = image + self._rng.normal(0.0, self.noise_std, image.shape)
        return np.clip(image, 0.0, 255.0).astype(np.uint8)
