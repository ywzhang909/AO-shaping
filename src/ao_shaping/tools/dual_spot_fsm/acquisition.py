"""采集配对：与 ``acquisitionworker.cpp`` 一致的帧配对与触发逻辑（无 Qt 移植）。

流程（与原工程逐条对应，唯一差别是没有 Qt 事件循环）：

1. ``open_cameras`` 打开 1~2 台相机并配置参数，随后发出
   ``acquiringChanged`` 等价的回调并触发第一次采集。
2. 每次触发把组号**单调递增**后下发给全部相机，并启动配对超时：截止时间为
   「固定超时」与「本组最大配置曝光预算」的较大值（见 :func:`pairing_deadline_s`），
   因此长曝光不会被固定的 3 秒误杀。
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
from typing import TYPE_CHECKING

from loguru import logger

from ao_shaping.drivers.ccd.base import BaseCamera
from ao_shaping.tools.dual_spot_fsm.camera import MAX_CAMERAS, Camera, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.types import AcquisitionSettings, CameraFrame, Window

if TYPE_CHECKING:
    from ao_shaping.gui.dual_spot_fsm.roi_constraints import RoiConstraintSet

#: 同步帧超时（秒），对应原工程的 3000 ms —— 作为**下限**而非唯一依据。
SYNC_TIMEOUT_S = 3.0

#: 曝光预算系数：触发到取回一帧至少要覆盖一次完整曝光，再留半次用于
#: 「曝光从下一帧边界才开始」的调度抖动。
EXPOSURE_BUDGET_FACTOR = 1.5

#: 曝光预算的固定裕量（秒）：取帧、传输、回调调度的开销上界。
EXPOSURE_BUDGET_MARGIN_S = 0.25

#: 超时提示文本（与原工程一致）。
SYNC_TIMEOUT_MESSAGE = "同步帧超时，采集已停止"


def pairing_deadline_s(timeout_s: float, exposure_s: float) -> float:
    """返回一组帧的配对截止时间（秒）。

    截止时间取「固定超时」与「本组曝光预算」的较大值::

        max(timeout_s, exposure_s * EXPOSURE_BUDGET_FACTOR + EXPOSURE_BUDGET_MARGIN_S)

    ``exposure_s`` 为各台相机**串行**取帧的曝光之和（双相机 A→B 依次取帧，
    故不是最大值）。这样长曝光 / 慢帧不会被固定 3 s 误杀，而死等仍由曝光
    预算给出有界上限。
    """
    budget = max(0.0, float(exposure_s)) * EXPOSURE_BUDGET_FACTOR
    return max(float(timeout_s), budget + EXPOSURE_BUDGET_MARGIN_S)


class AcquisitionWorker:
    """对应 ``acquisitionworker.h`` 的 ``AcquisitionWorker``（无 Qt 版本）。

    参数:
        on_warning: 警告回调（替代 ``warning`` 信号）。
        on_pair_ready: 配对完成回调 ``(a, b)``（替代 ``pairReady`` 信号）；
            单相机时 ``b`` 为 ``None``。
        on_acquiring_changed: 采集状态回调 ``(acquiring, text, group)``
            （替代 ``acquiringChanged`` 信号）。
        on_roi_constraints_ready: 可选的设备开窗约束回调；相机成功打开后以
            实测约束（读不到时用保守默认）调用一次，供界面校验设置对话框。
        timeout_s: 配对超时下限（秒），默认 :data:`SYNC_TIMEOUT_S`（3 s）；
            实际截止时间还会按本组**设备回读曝光之和**放宽（见
            :func:`pairing_deadline_s`）。
        cameras: 可选的 ``BaseCamera`` 实例（1~2 台），供
            :meth:`open_cameras` 在非模拟模式下使用（本移植不做 SDK 枚举）。
        camera_type: A 相机（也是旧配置共用值）的注册表类型名（如 ``"daheng"``），
            未传 ``cameras`` 且非模拟模式时经 ``create_camera`` 构造。
        camera_type_b: 可选的 B 相机类型名；``None`` 表示沿用 ``camera_type``。
        cam_id_a: A 相机的后端局部设备索引（默认 0）。
        cam_id_b: B 相机的后端局部设备索引（默认 0）。``cam_id`` 不是全局
            序号，而是各后端从 0 枚举自身设备列表的下标，因此不同后端可以
            合法地同为 0；同一后端要多台设备时由调用方显式设为 1、2…。
        camera_count: 按 ``camera_type`` 构造的相机台数（1~2，默认 2）。
    """

    def __init__(
        self,
        on_warning: Callable[[str], None] | None = None,
        on_pair_ready: Callable[[CameraFrame, CameraFrame | None], None] | None = None,
        on_acquiring_changed: Callable[[bool, str, int], None] | None = None,
        on_roi_constraints_ready: Callable[[RoiConstraintSet], None] | None = None,
        *,
        timeout_s: float = SYNC_TIMEOUT_S,
        cameras: Sequence[BaseCamera] | None = None,
        camera_type: str | None = None,
        camera_type_b: str | None = None,
        cam_id_a: int | str = 0,
        cam_id_b: int | str = 0,
        camera_count: int = MAX_CAMERAS,
    ) -> None:
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s 必须为正数，收到 {timeout_s}")
        if not 1 <= camera_count <= MAX_CAMERAS:
            raise ValueError(
                f"camera_count 必须为 1~{MAX_CAMERAS}，收到 {camera_count}"
            )
        self._on_warning = on_warning
        self._on_pair_ready = on_pair_ready
        self._on_acquiring_changed = on_acquiring_changed
        self._on_roi_constraints_ready = on_roi_constraints_ready
        self._timeout_s = float(timeout_s)
        self._injected_cameras = list(cameras) if cameras is not None else None
        self._camera_type = camera_type
        self._camera_type_b = camera_type_b
        self._cam_id_a = cam_id_a
        self._cam_id_b = cam_id_b
        self._camera_count_hint = int(camera_count)
        self._rig: Camera | None = None
        self._camera_count = 0
        self._frames: list[CameraFrame | None] = [None, None]
        self._received: list[bool] = [False, False]
        self._timeout: threading.Timer | None = None
        self._running = False
        #: 每台相机（A/B）的自动曝光状态；``_auto_exposure`` 保留为 A 的别名
        #: 以兼容旧代码。
        self._auto_exposure_by_index: list[bool] = [False, False]
        self._group = 0
        self._completed_group = 0
        #: 采集会话代号：每次打开 / 关闭各递增一次。触发在锁内快照它，
        #: 调用 rig 前后核对，代号变化即按「已停止」处理，不碰已关闭的 rig。
        self._generation = 0
        self._lock = threading.RLock()

    @property
    def _auto_exposure(self) -> bool:
        """A 相机（旧配置共用）的自动曝光状态（兼容属性）。"""
        return self._auto_exposure_by_index[0]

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

    # ---- 生命周期代号 -------------------------------------------------
    def _bump_generation_locked(self) -> int:
        """递增采集会话代号并返回新值（调用方须持有 ``_lock``）。"""
        self._generation += 1
        return self._generation

    def _generation_changed(self, generation: int) -> bool:
        """采集会话代号是否已从 ``generation`` 变化（关闭 / 重开）。"""
        with self._lock:
            return self._generation != generation

    # ---- 生命周期 -----------------------------------------------------
    def _create_typed_cameras(self) -> list[BaseCamera]:
        """按 A/B 类型与 ``cam_id`` 构造相机（只会构造，不会打开设备）。

        B 的类型为 ``None`` 时沿用 A；``camera_count=1`` 时只构造 A。
        """
        from ao_shaping.drivers.ccd.common import create_camera

        type_a = self._camera_type
        if type_a is None:
            raise ValueError("未配置相机类型")
        cameras = [create_camera(type_a, cam_id=self._cam_id_a)]
        if self._camera_count_hint > 1:
            type_b = self._camera_type_b or type_a
            cameras.append(create_camera(type_b, cam_id=self._cam_id_b))
        return cameras

    def open_cameras(
        self,
        settings: AcquisitionSettings,
        cameras: Sequence[BaseCamera] | None = None,
    ) -> None:
        """打开并沿用相机现有配置开始采集，随后触发第一组采集。

        默认**不**把 ``settings`` 的曝光 / 开窗 / 自动曝光 / 增益写进设备：打开
        走 ``Camera.open(preserve_configuration=True)``，即沿用设备现有值（触发
        模式归一化与开流仍会写设备，属于打开本身）。界面值只用于显示与显式
        操作；设置的真值以 ``get_exposure_ms_all`` / ``get_window_all`` 回读为准。
        后端未实现 ``open_existing_configuration()`` 时打开**失败**并经
        ``on_warning`` 上报，不回退去重写设备配置。

        参数:
            settings: 采集参数（模拟相机构造尺寸 / 显式设置 / 回调开关）。
            cameras: 本次使用的 ``BaseCamera`` 实例（1~2 台）；省略时按构造参数
                ``cameras`` / ``camera_type`` / ``settings.simulate`` 决定。
        """
        logger.debug(
            "open_cameras: 尺寸={}x{} 偏移=({},{}) 曝光A={}us 曝光B={}us "
            "增益A={} 增益B={} 自动曝光A={} 自动曝光B={} 模拟={}",
            settings.width,
            settings.height,
            settings.offset_x,
            settings.offset_y,
            settings.exposure_us_for(0),
            settings.exposure_us_for(1),
            settings.gain_a,
            settings.gain_b,
            settings.auto_exposure_for(0),
            settings.auto_exposure_for(1),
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
            type_b = self._camera_type_b or self._camera_type
            if (
                self._camera_count_hint > 1
                and self._camera_type == type_b
                and str(self._cam_id_a) == str(self._cam_id_b)
            ):
                self._warn(
                    f"A/B 相机 cam_id 重复（{self._cam_id_a!r}），已拒绝打开"
                )
                return
            try:
                base = self._create_typed_cameras()
            except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                logger.exception("open_cameras: 构造相机失败")
                self._warn("相机构造失败，未打开")
                return
            rig = Camera(0, base, on_frame=self.on_frame)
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
            exposure_us_b=settings.exposure_us_b,
            auto_exposure_b=settings.auto_exposure_b,
            # 默认沿用相机现有配置：不在打开时写曝光 / 开窗 / 自动曝光，界面显示
            # 以设备回读为准（见 get_exposure_ms_all / get_window_all）。
            preserve_configuration=True,
        )
        if not ok:
            try:
                rig.close()
            except Exception as exc:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                logger.opt(exception=exc).warning(
                    "open_cameras: 关闭相机失败（open 路径）：{}", exc
                )
            self.close_cameras()
            self._warn(error)
            return
        # 打开后回读设备真实曝光，作为配对预算；读失败保留有界回退（不伪装真值）。
        rig.refresh_exposure()
        ok, error = rig.start()
        if not ok:
            try:
                rig.close()
            except Exception as exc:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                logger.opt(exception=exc).warning(
                    "open_cameras: 关闭相机失败（start 路径）：{}", exc
                )
            self.close_cameras()
            self._warn(error)
            return

        # 自动曝光只回读（不写）：界面把 ``_auto_exposure_by_index`` 作为显示与
        # 「显式曝光是否应跳过」的依据；读不到时回退到设置值。
        states = rig.get_auto_exposure_states()
        auto_flags = [settings.auto_exposure_for(k) for k in (0, 1)]
        for k in range(rig.camera_count):
            state = states[k] if k < len(states) else None
            if isinstance(state, dict) and "enabled" in state:
                auto_flags[k] = bool(state["enabled"])

        with self._lock:
            self._rig = rig
            self._camera_count = rig.camera_count
            self._auto_exposure_by_index = auto_flags
            self._running = True
            self._group = 0
            self._completed_group = 0
            self._frames = [None, None]
            self._received = [False, False]
            self._bump_generation_locked()

        # 锁外回调：界面据此更新设置对话框的开窗校验约束。
        self._notify_roi_constraints(rig)
        logger.debug(
            "open_cameras: 相机已打开并开始采集，台数={} 描述={}",
            self._camera_count,
            self._describe_rig(rig),
        )
        self._acquiring_changed(True, self._describe_rig(rig), self._group)
        self.issue_trigger()

    def _notify_roi_constraints(self, rig: Camera) -> None:
        """把 rig 的开窗约束回调给界面；无回调或读不到时静默跳过。

        Args:
            rig: 已成功打开的相机 rig。
        """
        if self._on_roi_constraints_ready is None:
            return
        try:
            self._on_roi_constraints_ready(self._read_roi_constraints(rig))
        except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
            logger.exception("开窗约束回调失败（不影响采集）")

    def _read_roi_constraints(self, rig: Camera) -> RoiConstraintSet:
        """读取第一台相机的设备开窗约束，读不到时返回保守默认。

        设备驱动可暴露 ``get_roi_constraints()`` 方法或 ``roi_constraints``
        属性；两者都没有时按「未从设备读取」处理。

        Args:
            rig: 已成功打开的相机 rig。

        Returns:
            设备实测约束，或 :meth:`RoiConstraintSet.conservative`。
        """
        from ao_shaping.gui.dual_spot_fsm.roi_constraints import RoiConstraintSet

        cameras = rig.cameras
        if cameras:
            camera = cameras[0]
            getter = getattr(camera, "get_roi_constraints", None)
            if callable(getter):
                try:
                    constraints = getter()
                except Exception:  # policy: 相机后端能力差异 (GenICam/属性写) 异常面不可枚举, 记日志并返回失败标记
                    logger.exception("读取设备开窗约束失败，改用保守默认")
                else:
                    if isinstance(constraints, RoiConstraintSet):
                        return constraints
            constraints = getattr(camera, "roi_constraints", None)
            if isinstance(constraints, RoiConstraintSet):
                return constraints
        return RoiConstraintSet.conservative()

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
            self._bump_generation_locked()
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

    def set_camera_type(
        self, camera_type: str | None, camera: int | None = None
    ) -> None:
        """设置非模拟模式下打开相机所用的相机类型名。

        切换类型只在相机未打开时生效：采集中（:attr:`running` 为 ``True``）
        拒绝修改并告警，因为运行期改类型不会重建已打开的 rig。界面侧应先
        关闭相机再调用本方法，避免直接改写私有属性。

        参数:
            camera_type: 注册表类型名（如 ``"daheng"``）；``None`` 表示清除。
            camera: ``None`` 保留旧行为 —— 设置 A 并让 B 沿用 A（清除 B 的
                独立类型）；``0`` 只改 A；``1`` 只改 B。改完需停止并重新
                :meth:`open_cameras` 才生效（不做运行期热切换）。
        """
        with self._lock:
            if self._running:
                logger.warning(
                    "采集中，拒绝修改相机类型 (当前={}, 请求={}, camera={})",
                    self._camera_type,
                    camera_type,
                    camera,
                )
                return
            if camera is None:
                self._camera_type = camera_type
                self._camera_type_b = None
            elif camera == 0:
                self._camera_type = camera_type
            elif camera == 1:
                self._camera_type_b = camera_type
            else:
                logger.warning("set_camera_type: 非法相机索引 {}，已忽略", camera)

    # ---- 采集参数 -----------------------------------------------------
    def set_exposure(self, microseconds: float, camera: int | None = None) -> None:
        """设置曝光（**微秒**，原工程单位）；自动曝光的相机会被跳过。

        ``camera=None`` 时对全部手动曝光的相机生效；``0``/``1`` 只改对应相机。
        """
        with self._lock:
            rig = self._rig
            if not self._running or rig is None:
                return
            if camera is not None and not 0 <= camera < self._camera_count:
                logger.warning("set_exposure: 非法相机索引 {}，已忽略", camera)
                return
            indices = (
                list(range(self._camera_count)) if camera is None else [camera]
            )
            targets = [
                k for k in indices if not self._auto_exposure_by_index[k]
            ]
        if not targets:
            logger.debug("set_exposure: 目标相机均在自动曝光，已忽略")
            return
        ok = True
        for k in targets:
            if not rig.set_exposure(microseconds, k):
                ok = False
        if not ok:
            self._warn("曝光设置失败")

    def set_gain(self, camera: int, gain: float) -> None:
        """设置第 ``camera`` 台（0=A, 1=B）相机的增益。"""
        with self._lock:
            rig = self._rig
            if not self._running or camera < 0 or camera > 1 or rig is None:
                return
        if not rig.set_gain(gain, camera):
            self._warn("A 增益设置失败" if camera == 0 else "B 增益设置失败")

    def set_auto_exposure(
        self,
        enabled: bool,
        manual_exposure: float,
        camera: int | None = None,
    ) -> None:
        """启用 / 关闭自动曝光；关闭时回落到 ``manual_exposure``（微秒）。

        ``camera=None`` 时应用到全部相机（旧行为）；``0``/``1`` 只改对应相机。
        """
        with self._lock:
            rig = self._rig
            running = self._running
            if camera is not None and not 0 <= camera < self._camera_count:
                logger.warning(
                    "set_auto_exposure: 非法相机索引 {}，已忽略", camera
                )
                return
            indices = (
                list(range(self._camera_count)) if camera is None else [camera]
            )
            for k in indices:
                self._auto_exposure_by_index[k] = bool(enabled)
        if not running or rig is None:
            return
        if not rig.set_auto_exposure(bool(enabled), camera):
            self._warn("自动曝光设置失败")
            return
        if enabled:
            return
        ok = True
        for k in indices:
            if not rig.set_exposure(manual_exposure, k):
                ok = False
        if not ok:
            self._warn("曝光设置失败")

    def get_exposure_ms_all(self) -> list[float | None]:
        """读取各相机的生效曝光（ms）。

        先在锁内取 rig 快照，**锁外**再做设备回读；未打开时返回空列表。
        """
        with self._lock:
            rig = self._rig
        if rig is None:
            return []
        return rig.get_exposure_ms_all()

    def get_window_all(self) -> list[Window | None]:
        """读取各相机的实际开窗 ``((w,h),(cx,cy))``；未打开时返回空列表。

        与 :meth:`get_exposure_ms_all` 相同：锁内取快照、锁外回读设备；不支持
        回读的相机该位置为 ``None``（不伪造界面值）。
        """
        with self._lock:
            rig = self._rig
        if rig is None:
            return []
        return rig.get_window_all()

    def set_window(self, window: Window, camera: int | None = None) -> None:
        """显式下发开窗 ``((w,h),(cx,cy))``；``camera=None`` 时广播到全部相机。

        打开相机时**不会**自动下发；只有界面上的显式操作才调用本方法。``0``/
        ``1`` 只改对应相机（单台写入），失败经 ``on_warning`` 报告。
        """
        with self._lock:
            rig = self._rig
            if not self._running or rig is None:
                return
            if camera is not None and not 0 <= camera < self._camera_count:
                logger.warning("set_window: 非法相机索引 {}，已忽略", camera)
                return
        if not rig.set_window(window, camera):
            self._warn("开窗设置失败")

    # ---- 配对与触发 ---------------------------------------------------
    def _pairing_deadline_s(self) -> float:
        """本组配对截止时间（秒）：固定超时与曝光预算取较大值。"""
        with self._lock:
            rig = self._rig
        exposure_s = rig.exposure_budget_s if rig is not None else 0.0
        return pairing_deadline_s(self._timeout_s, exposure_s)

    def _arm_timeout_locked(self, generation: int, group: int) -> threading.Timer:
        """启动本组配对超时（单次）；返回本组所用的定时器。

        回调携带 ``generation`` / ``group``，到期时核对，因此旧会话遗留的
        定时器不会关闭重开后的新会话。
        """
        self._cancel_timeout_locked()
        timer = threading.Timer(
            self._pairing_deadline_s(),
            self._on_timeout,
            args=(generation, group),
        )
        timer.daemon = True
        self._timeout = timer
        timer.start()
        return timer

    def _cancel_timeout_locked(self) -> None:
        if self._timeout is not None:
            self._timeout.cancel()
            self._timeout = None

    def _on_timeout(self, generation: int, group: int) -> None:
        with self._lock:
            if not self._running:
                return
            if generation != self._generation or group != self._group:
                logger.debug(
                    "忽略过期配对超时: 定时器组号={} 代号={}, 当前组号={} 代号={}",
                    group,
                    generation,
                    self._group,
                    self._generation,
                )
                return
            if self._timeout is not None:
                self._timeout = None
            if not self._missing_frames_locked():
                return
            missing = [k for k in range(self._camera_count) if not self._received[k]]
        logger.debug("配对超时: 组号={} 缺失相机={}", group, missing)
        # 先报警再关设备：``close_cameras`` 要等待进行中的取帧 / 曝光回读
        # （设备 IO 互斥），排在后面会让界面看到的超时时刻被设备清理拖后。
        self._warn(SYNC_TIMEOUT_MESSAGE)
        self.close_cameras()

    def _missing_frames_locked(self) -> bool:
        return any(
            not self._received[k] for k in range(self._camera_count)
        )

    def issue_trigger(self) -> None:
        """软件触发一组采集（组号单调递增），并启动配对超时。

        关闭竞态：锁内快照 rig 与采集会话代号，调用 rig 前后核对代号；若期间
        发生 :meth:`close_cameras` / 重开（代号变化），按「已停止」处理并
        warning，绝不向已关闭的 rig 触发，也不重复告警。
        """
        with self._lock:
            rig = self._rig
            if not self._running or rig is None:
                logger.debug("issue_trigger 忽略: 采集未运行 (rig={})", rig)
                return
            generation = self._generation
        if self._generation_changed(generation):
            return
        # 触发前回读设备实际曝光（锁外做设备 IO），本组预算按生效值计算；
        # 回读失败时保留「上次设备值 / 配置值」的有界回退，不伪装真值。
        rig.refresh_exposure()
        with self._lock:
            if (
                not self._running
                or self._rig is not rig
                or self._generation != generation
            ):
                logger.warning(
                    "相机已关闭，跳过触发 (代号={})", generation
                )
                return
            self._received = [False, False]
            self._frames = [None, None]
            self._group += 1
            group = self._group
            timer = self._arm_timeout_locked(generation, group)

        if self._generation_changed(generation):
            with self._lock:
                if self._timeout is timer:
                    self._cancel_timeout_locked()
            logger.warning(
                "相机已关闭，跳过触发 (group={}, 代号={})", group, generation
            )
            return

        logger.debug("软件触发组号 {}（相机 {} 台）", group, self._camera_count)
        ok, error = rig.trigger(group)

        if self._generation_changed(generation):
            logger.warning(
                "触发期间相机已关闭/重开，丢弃本次结果 (group={}, 代号={})",
                group,
                generation,
            )
            return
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
            deadline = time.monotonic() + max(
                self._pairing_deadline_s() * 2.0, 0.05
            )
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
