"""采集配对：与 ``acquisitionworker.cpp`` 一致的帧配对与触发逻辑（无 Qt 移植）。

流程（与原工程逐条对应，唯一差别是没有 Qt 事件循环）：

1. ``open_cameras`` 打开 1~2 台相机并配置参数，随后发出
   ``acquiringChanged`` 等价的回调并触发第一次采集。
2. 每次触发把组号**单调递增**后下发给全部相机，并启动 **3 秒**配对超时。
3. 全部相机都收到当前组号的帧后，停超时、发出 ``pairReady`` 等价回调。
   原工程在这里用 ``QTimer.singleShot(0, ...)`` 续触发下一组；本移植没有事件
   循环，因此由调用方显式再次调用 :meth:`issue_trigger`（或使用
   :meth:`run` 连续采集），见下方说明。
4. 超时则关闭相机并提示「同步帧超时，采集已停止」。

单相机约定：原工程固定两台相机，没有单相机分支。本移植允许 ``N = 1``：
此时一次触发只产生 A 帧，配对回调的第二参数为 ``None``（B 不填充），
下游按「单光斑」处理即可。

Qt 信号 → 普通回调：
``pairReady`` → ``on_pair_ready``；``acquiringChanged`` → ``on_acquiring_changed``；
``warning`` → ``on_warning``。回调可为 ``None``（只记日志）。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence

from loguru import logger

from ao_shaping.drivers.ccd.base import BaseCamera
from ao_shaping.tools.dual_spot_fsm.camera import MAX_CAMERAS, Camera, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.types import AcquisitionSettings, CameraFrame

#: 同步帧超时（秒），对应原工程的 3000 ms。
SYNC_TIMEOUT_S = 3.0

#: 超时提示文本（与原工程一致）。
SYNC_TIMEOUT_MESSAGE = "同步帧超时，采集已停止"


class AcquisitionWorker:
    """对应 ``acquisitionworker.h`` 的 ``AcquisitionWorker``（无 Qt 版本）。

    参数:
        on_warning: 警告回调（替代 ``warning`` 信号）。
        on_pair_ready: 配对完成回调 ``(a, b)``（替代 ``pairReady`` 信号）；
            单相机时 ``b`` 为 ``None``。
        on_acquiring_changed: 采集状态回调 ``(acquiring, text, group)``
            （替代 ``acquiringChanged`` 信号）。
        timeout_s: 配对超时（秒），默认 :data:`SYNC_TIMEOUT_S`（3 s）。
        cameras: 可选的 ``BaseCamera`` 实例（1~2 台），供
            :meth:`open_cameras` 在非模拟模式下使用（本移植不做 SDK 枚举）。
        camera_type: 可选的相机注册表类型名（如 ``"daheng"``），未传
            ``cameras`` 且非模拟模式时经 ``create_camera`` 构造两台相机。
    """

    def __init__(
        self,
        on_warning: Callable[[str], None] | None = None,
        on_pair_ready: Callable[[CameraFrame, CameraFrame | None], None] | None = None,
        on_acquiring_changed: Callable[[bool, str, int], None] | None = None,
        *,
        timeout_s: float = SYNC_TIMEOUT_S,
        cameras: Sequence[BaseCamera] | None = None,
        camera_type: str | None = None,
    ) -> None:
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s 必须为正数，收到 {timeout_s}")
        self._on_warning = on_warning
        self._on_pair_ready = on_pair_ready
        self._on_acquiring_changed = on_acquiring_changed
        self._timeout_s = float(timeout_s)
        self._injected_cameras = list(cameras) if cameras is not None else None
        self._camera_type = camera_type
        self._rig: Camera | None = None
        self._camera_count = 0
        self._frames: list[CameraFrame | None] = [None, None]
        self._received: list[bool] = [False, False]
        self._timeout: threading.Timer | None = None
        self._running = False
        self._auto_exposure = False
        self._group = 0
        self._completed_group = 0
        self._lock = threading.RLock()

    # ---- 只读属性 -----------------------------------------------------
    @property
    def group(self) -> int:
        """最近一次软件触发的组号（单调递增）。"""
        return self._group

    @property
    def running(self) -> bool:
        """是否处于采集状态。"""
        return self._running

    @property
    def camera_count(self) -> int:
        """当前采集链路的相机台数（未打开时为 0）。"""
        return self._camera_count

    @property
    def rig(self) -> Camera | None:
        """当前的相机 rig（未打开时为 ``None``）。"""
        return self._rig

    # ---- 生命周期 -----------------------------------------------------
    def open_cameras(
        self,
        settings: AcquisitionSettings,
        cameras: Sequence[BaseCamera] | None = None,
    ) -> None:
        """打开并配置相机，随后触发第一组采集。

        参数:
            settings: 采集参数（尺寸 / 偏移 / 曝光 / 增益 / 模拟开关）。
            cameras: 本次使用的 ``BaseCamera`` 实例（1~2 台）；省略时按构造参数
                ``cameras`` / ``camera_type`` / ``settings.simulate`` 决定。
        """
        logger.debug(
            "open_cameras: 尺寸={}x{} 偏移=({},{}) 曝光={}us 增益A={} 增益B={} 自动曝光={} 模拟={}",
            settings.width,
            settings.height,
            settings.offset_x,
            settings.offset_y,
            settings.exposure_us,
            settings.gain_a,
            settings.gain_b,
            settings.auto_exposure,
            settings.simulate,
        )
        self.close_cameras()
        with self._lock:
            self._rig = None
            self._camera_count = 0

        base: list[BaseCamera] = []
        if cameras is not None:
            base = list(cameras)
        elif self._injected_cameras is not None:
            base = list(self._injected_cameras)

        rig: Camera | None = None
        if base:
            if not 1 <= len(base) <= MAX_CAMERAS:
                self._warn(
                    f"需要 1~{MAX_CAMERAS} 台相机，收到 {len(base)} 台"
                )
                return
            rig = Camera(0, base, on_frame=self.on_frame)
        elif self._camera_type is not None:
            rig = Camera(0, camera_type=self._camera_type, on_frame=self.on_frame)
        elif settings.simulate:
            rig = Camera(
                0,
                self._build_simulated_pair(settings),
                on_frame=self.on_frame,
            )
        else:
            self._warn("未提供相机实例（本移植不含 SDK 枚举，非模拟模式需显式传入 BaseCamera）")
            return

        ok, error = rig.open(
            None,
            settings.width,
            settings.height,
            settings.offset_x,
            settings.offset_y,
            settings.exposure_us,
            settings.gain_a,
            settings.auto_exposure,
        )
        if not ok:
            rig.close()
            self.close_cameras()
            self._warn(error)
            return
        ok, error = rig.start()
        if not ok:
            rig.close()
            self.close_cameras()
            self._warn(error)
            return
        if rig.camera_count > 1:
            # 原工程 B 相机用自己的增益；rig.open 只拿了 A 的增益。
            rig.set_gain(settings.gain_b, 1)

        with self._lock:
            self._rig = rig
            self._camera_count = rig.camera_count
            self._auto_exposure = bool(settings.auto_exposure)
            self._running = True
            self._group = 0
            self._completed_group = 0
            self._frames = [None, None]
            self._received = [False, False]

        logger.debug(
            "open_cameras: 相机已打开并开始采集，台数={} 描述={}",
            self._camera_count,
            self._describe_rig(rig),
        )
        self._acquiring_changed(True, self._describe_rig(rig), self._group)
        self.issue_trigger()

    def _build_simulated_pair(self, settings: AcquisitionSettings) -> list[BaseCamera]:
        """按采集参数构造一对运动方向不同的模拟相机（A/B）。"""
        width = max(int(settings.width), 1)
        height = max(int(settings.height), 1)
        return [
            SimulatedCamera(
                0,
                width=width,
                height=height,
                spot=(width / 2.0 - width / 40.0, height / 2.0),
                motion=(2.0, 1.0),
                description="USB SIM-A",
            ),
            SimulatedCamera(
                1,
                width=width,
                height=height,
                spot=(width / 2.0 + width / 40.0, height / 2.0),
                motion=(-2.0, 1.5),
                description="USB SIM-B",
            ),
        ]

    def _describe_rig(self, rig: Camera) -> str:
        text = f"A: {rig.camera_description(0)}"
        if rig.camera_count > 1:
            text += f"  B: {rig.camera_description(1)}"
        return text

    def close_cameras(self) -> None:
        """停止采集、停止超时并关闭相机（幂等）。"""
        with self._lock:
            was_running = self._running
            self._running = False
            self._cancel_timeout_locked()
            self._received = [False, False]
            self._frames = [None, None]
            rig = self._rig
        if rig is not None:
            try:
                rig.close()
            except Exception:  # pragma: no cover - 关闭失败只记录
                logger.exception("关闭相机失败")
        if was_running:
            logger.debug("采集已停止: 组号={}", self._group)
            self._acquiring_changed(False, "相机已关闭", self._group)

    def shutdown(self) -> None:
        """关闭相机并释放 rig（幂等）。"""
        self.close_cameras()
        with self._lock:
            self._rig = None
            self._camera_count = 0

    # ---- 采集参数 -----------------------------------------------------
    def set_exposure(self, microseconds: float) -> None:
        """设置曝光（**微秒**，原工程单位）；自动曝光开启时忽略。"""
        with self._lock:
            rig = self._rig
            if not self._running or self._auto_exposure or rig is None:
                return
        if not rig.set_exposure(microseconds):
            self._warn("曝光设置失败")

    def set_gain(self, camera: int, gain: float) -> None:
        """设置第 ``camera`` 台（0=A, 1=B）相机的增益。"""
        with self._lock:
            rig = self._rig
            if not self._running or camera < 0 or camera > 1 or rig is None:
                return
        if not rig.set_gain(gain, camera):
            self._warn("A 增益设置失败" if camera == 0 else "B 增益设置失败")

    def set_auto_exposure(self, enabled: bool, manual_exposure: float) -> None:
        """启用 / 关闭自动曝光；关闭时回落到 ``manual_exposure``（微秒）。"""
        with self._lock:
            self._auto_exposure = bool(enabled)
            rig = self._rig
            running = self._running
        if not running or rig is None:
            return
        if not rig.set_auto_exposure(bool(enabled)):
            self._warn("自动曝光设置失败")
        elif not enabled and not rig.set_exposure(manual_exposure):
            self._warn("曝光设置失败")

    # ---- 配对与触发 ---------------------------------------------------
    def _arm_timeout_locked(self) -> None:
        """启动 3 秒配对超时（单次）。"""
        self._cancel_timeout_locked()
        timer = threading.Timer(self._timeout_s, self._on_timeout)
        timer.daemon = True
        self._timeout = timer
        timer.start()

    def _cancel_timeout_locked(self) -> None:
        if self._timeout is not None:
            self._timeout.cancel()
            self._timeout = None

    def _on_timeout(self) -> None:
        with self._lock:
            if not self._running:
                return
            if not self._missing_frames_locked():
                return
            missing = [k for k in range(self._camera_count) if not self._received[k]]
            group = self._group
        logger.debug("配对超时: 组号={} 缺失相机={}", group, missing)
        self.close_cameras()
        self._warn(SYNC_TIMEOUT_MESSAGE)

    def _missing_frames_locked(self) -> bool:
        return any(
            not self._received[k] for k in range(self._camera_count)
        )

    def issue_trigger(self) -> None:
        """软件触发一组采集（组号单调递增），并启动配对超时。"""
        with self._lock:
            rig = self._rig
            if not self._running or rig is None:
                return
            self._received = [False, False]
            self._frames = [None, None]
            self._group += 1
            group = self._group
            self._arm_timeout_locked()

        logger.debug("软件触发组号 {}（相机 {} 台）", group, self._camera_count)
        ok, error = rig.trigger(group)
        if not ok:
            # 超时 / 外部关闭可能在触发期间已发生，此时不再重复告警。
            with self._lock:
                still_running = self._running
            if not still_running:
                return
            self.close_cameras()
            self._warn(error or "相机软件触发失败")

    def on_frame(self, frame: CameraFrame) -> None:
        """接收一帧；当前组号的两台相机都到齐后发配对回调。"""
        with self._lock:
            if not self._running or frame.group != self._group:
                logger.debug(
                    "丢弃帧: 组号不匹配 frame.group={} 当前组号={} running={}",
                    frame.group,
                    self._group,
                    self._running,
                )
                return
            if frame.camera < 0 or frame.camera >= self._camera_count:
                logger.debug(
                    "丢弃帧: 相机索引非法 camera={} 台数={}",
                    frame.camera,
                    self._camera_count,
                )
                return
            if self._received[frame.camera]:
                logger.debug(
                    "丢弃重复帧: 组号={} camera={}",
                    frame.group,
                    frame.camera,
                )
                return
            self._frames[frame.camera] = frame
            self._received[frame.camera] = True
            if self._missing_frames_locked():
                missing = [
                    k for k in range(self._camera_count) if not self._received[k]
                ]
                logger.debug(
                    "收到帧: 组号={} camera={}（等待配对，缺相机={}）",
                    frame.group,
                    frame.camera,
                    missing,
                )
                return
            self._cancel_timeout_locked()
            a = self._frames[0]
            b = self._frames[1] if self._camera_count > 1 else None
            self._frames = [None, None]
            self._received = [False, False]
            self._completed_group = self._group
        self._emit_pair(a, b)

    def _continue_trigger(self, completed: int) -> None:
        """原工程 ``QTimer.singleShot(0, ...)`` 的续触发入口（显式调用）。"""
        with self._lock:
            if not self._running or self._group != completed:
                return
        self.issue_trigger()

    @logger.catch(reraise=True)
    def run(
        self,
        max_groups: int = 0,
        *,
        stop: threading.Event | None = None,
        idle_sleep_s: float = 0.01,
    ) -> int:
        """连续采集：逐组触发并等待配对完成，替代 Qt 事件循环的续触发链。

        参数:
            max_groups: 最多完成的组数；``0`` 表示直到停止 / 超时。
            stop: 外部停止事件；置位后不再触发新组。
            idle_sleep_s: 等待配对完成时的轮询间隔（秒）。

        返回:
            实际完成的组数。
        """
        logger.debug(
            "开始连续采集: max_groups={} 停止事件={} 空闲轮询={}s",
            max_groups,
            stop is not None,
            idle_sleep_s,
        )
        done = 0
        while max_groups <= 0 or done < max_groups:
            with self._lock:
                if not self._running:
                    break
                target = self._completed_group + 1
            if stop is not None and stop.is_set():
                break
            self.issue_trigger()
            deadline = time.monotonic() + max(self._timeout_s * 2.0, 0.05)
            advanced = False
            while True:
                with self._lock:
                    advanced = self._completed_group >= target
                    alive = self._running
                if advanced or not alive:
                    break
                if stop is not None and stop.is_set():
                    break
                if time.monotonic() >= deadline:
                    logger.warning("等待第 {} 组配对超时，停止连续采集", target)
                    break
                time.sleep(idle_sleep_s)
            if not advanced:
                break
            done += 1
        logger.debug("连续采集结束: 完成组数={} running={}", done, self._running)
        return done

    # ---- 回调 ---------------------------------------------------------
    def _emit_pair(self, a: CameraFrame | None, b: CameraFrame | None) -> None:
        if a is None:
            return
        if self._on_pair_ready is None:
            logger.debug("配对完成 (group={})，未注册 on_pair_ready", a.group)
            return
        logger.debug(
            "配对完成: 组号={} 相机A={} 相机B={}",
            a.group,
            a.camera,
            b.camera if b is not None else None,
        )
        try:
            self._on_pair_ready(a, b)
        except Exception:  # pragma: no cover - 调用方回调缺陷
            logger.exception("on_pair_ready 回调异常 (group={})", a.group)

    def _acquiring_changed(self, acquiring: bool, text: str, group: int) -> None:
        if self._on_acquiring_changed is None:
            logger.debug("acquiringChanged: {} {} group={}", acquiring, text, group)
            return
        try:
            self._on_acquiring_changed(acquiring, text, group)
        except Exception:  # pragma: no cover - 调用方回调缺陷
            logger.exception("on_acquiring_changed 回调异常")

    def _warn(self, message: str) -> None:
        logger.warning(message)
        if self._on_warning is None:
            return
        try:
            self._on_warning(message)
        except Exception:  # pragma: no cover - 调用方回调缺陷
            logger.exception("on_warning 回调异常")
