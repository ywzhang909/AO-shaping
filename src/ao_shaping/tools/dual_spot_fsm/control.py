"""闭环控制：与 DualSpotFSM/controlworker.cpp 完全一致。

误差定义::

    双相机: error = (B - referenceB) - (A - referenceA)
    单相机: error = (A - referenceA)

增量式 PID（与原工程逐项相同）::

    hz     = max(1, processingFps)
    first  = error - previous
    second = error - 2*previous + older
    change = P*first + I*error/hz + D*second*hz
    command += change，并按快反软行程限制（默认 ±24000 urad）逐帧限幅

本模块移植自 ``DualSpotFSM/python/src/dual_spot_fsm/control.py``，去掉了全部 Qt：
``controlworker.cpp`` 的 ``loopStopped`` / ``commandSent`` / ``portStateChanged``
信号由普通回调属性取代。
"""

from __future__ import annotations

from collections.abc import Callable

from loguru import logger

from ao_shaping.tools.dual_spot_fsm.fsm import Fsm
from ao_shaping.tools.dual_spot_fsm.loop_limits import (
    LoopLimits,
    bounded,
    in_bounds,
    step_clamped,
    validate_loop_limits,
)
from ao_shaping.tools.dual_spot_fsm.types import POSITION_LIMIT, ControlSample, Point


def _sub(a: Point, b: Point) -> Point:
    """逐分量相减。"""
    return (a[0] - b[0], a[1] - b[1])


def compute_error(
    a: Point,
    b: Point,
    reference_a: Point,
    reference_b: Point,
    *,
    dual: bool,
) -> Point:
    """按原工程口径计算误差：双相机 ``(B-refB)-(A-refA)``，单相机 ``(A-refA)``。

    这是 ``controlworker.cpp`` 与 GUI 显示共用的一处定义；``b`` / ``reference_b``
    只在 ``dual=True`` 时被读取，单相机调用方可以传任意占位值。
    """
    if not dual:
        return _sub(a, reference_a)
    return _sub(_sub(b, reference_b), _sub(a, reference_a))


def _clamp(value: float, low: float = -POSITION_LIMIT, high: float = POSITION_LIMIT) -> float:
    """限制到 ``[low, high]``（默认即快反协议位置行程）。"""
    return min(high, max(low, value))


class ControlWorker:
    """对应 ``ControlWorker`` 的增量式 PID 闭环（无 Qt、无线程）。"""

    def __init__(
        self,
        fsm: Fsm | None = None,
        cameras: int = 2,
        error_limit: float | None = None,
    ) -> None:
        self._fsm = fsm
        self._cameras = 1 if int(cameras) <= 1 else 2
        self._error_limit = None if error_limit is None else abs(float(error_limit))
        self._loop = False
        self._history = False
        self._have_command = False
        self._reference_a: Point = (0.0, 0.0)
        self._reference_b: Point = (0.0, 0.0)
        self._command: Point = (0.0, 0.0)
        self._previous: Point = (0.0, 0.0)
        self._older: Point = (0.0, 0.0)
        self._p = 0.0
        self._i = 0.0
        self._d = 0.0
        self._after_group = 0
        self._last_sample_group = 0
        self._run_allowed = False
        #: 快反软行程限制；默认全行程，与原工程 ``m_limits`` 默认值一致。
        self._limits = LoopLimits()
        #: 串口状态变化回调（替代 ``portStateChanged`` 信号）：``(是否打开, 消息)``。
        self.on_port_state: Callable[[bool, str], None] | None = None
        #: 命令发送成功回调（替代 ``commandSent`` 信号）。
        self.on_command_sent: Callable[[Point], None] | None = None
        #: 快反实际位置回调（替代 ``actualChanged`` 信号）。
        self.on_actual_changed: Callable[[Point], None] | None = None
        #: 闭环停止回调（替代 ``loopStopped`` 信号）。
        self.on_loop_stopped: Callable[[str], None] | None = None

    # ---- 回调转发 ---------------------------------------------------------
    def _emit_port_state(self, opened: bool, message: str) -> None:
        if self.on_port_state is None:
            return
        try:
            self.on_port_state(opened, message)
        except Exception:  # pragma: no cover - 调用方回调缺陷
            logger.exception("on_port_state 回调异常 (opened={})", opened)

    def _emit_command_sent(self, position: Point) -> None:
        if self.on_command_sent is None:
            return
        try:
            self.on_command_sent(position)
        except Exception:  # pragma: no cover - 调用方回调缺陷
            logger.exception("on_command_sent 回调异常 (position={})", position)

    def _emit_loop_stopped(self, message: str) -> None:
        if self.on_loop_stopped is None:
            return
        try:
            self.on_loop_stopped(message)
        except Exception:  # pragma: no cover - 调用方回调缺陷
            logger.exception("on_loop_stopped 回调异常 (message={})", message)

    def _forward_actual(self, position: Point) -> None:
        if self.on_actual_changed is None:
            return
        try:
            self.on_actual_changed(position)
        except Exception:  # pragma: no cover - 调用方回调缺陷
            logger.exception("on_actual_changed 回调异常 (position={})", position)

    # ---- 快反行程限制 -----------------------------------------------------
    @property
    def loop_limits(self) -> LoopLimits:
        """当前快反软行程限制（对应原工程 ``m_limits``）。"""
        return self._limits

    def set_loop_limits(self, limits: LoopLimits) -> str | None:
        """更新快反软行程限制（对应原工程 ``ControlWorker::setLimits``）。

        闭环运行中若当前指令位置不在新边界内则拒绝，避免下一步被边界拉出大跳变。

        Args:
            limits: 新的软限制。

        Returns:
            ``None`` 表示已应用；否则返回中文原因（供状态栏显示，不抛出异常）。
        """
        reason = validate_loop_limits(limits)
        if reason is not None:
            logger.warning("快反限制无效，未应用 reason={} limits={}", reason, limits)
            return reason
        if (
            self._loop
            and self._have_command
            and not in_bounds(self._command, limits)
        ):
            reason = "闭环运行中当前指令位置不在新边界内"
            logger.warning(
                "快反限制未应用：{} command={} limits={}", reason, self._command, limits
            )
            return reason
        self._limits = limits
        logger.debug("快反限制已更新 limits={}", limits)
        return None

    # ---- 生命周期 ---------------------------------------------------------
    def inhibit(self) -> None:
        """抑制后续命令发送（``controlworker.cpp`` 的安全门）。"""
        self._run_allowed = False

    def _ensure_fsm(self) -> Fsm:
        if self._fsm is None:
            self._fsm = Fsm()
            self._fsm.on_actual_changed = self._forward_actual
            logger.debug("已创建默认 Fsm 并挂接 on_actual_changed")
        return self._fsm

    def open_port(self, port: str, baud: int) -> None:
        """打开快反串口。"""
        self.close_port()
        fsm = self._ensure_fsm()
        success, error = fsm.open(port, baud)
        self._have_command = False
        logger.debug("打开快反串口: port={} baud={} 结果={}", port, baud, success)
        self._emit_port_state(success, "快反已连接" if success else error)

    def close_port(self) -> None:
        """关闭快反串口并复位闭环状态。"""
        self.inhibit()
        self._loop = False
        self._history = False
        self._have_command = False
        if self._fsm is not None:
            self._fsm.close()
        logger.debug("快反串口已关闭，闭环状态已复位")
        self._emit_port_state(False, "快反已断开")

    def manual_send(self, position: Point) -> None:
        """闭环未运行时手动发送一个位置（越界值先钳到软边界，最后一道防线）。"""
        if self._loop or self._fsm is None or not self._fsm.is_open():
            logger.debug("手动发送被忽略: 闭环运行中或串口未打开")
            return
        bounded_position = bounded(position, self._limits)
        if bounded_position != position:
            logger.warning(
                "手动位置越界，已钳位后下发 requested={} sent={} limits={}",
                position,
                bounded_position,
                self._limits,
            )
        if self._fsm.send(bounded_position[0], bounded_position[1]):
            self._command = bounded_position
            self._have_command = True
            logger.debug("手动发送位置: {}", bounded_position)
            self._emit_command_sent(bounded_position)
        else:
            logger.error("手动快反位置发送失败: {}", bounded_position)
            self._emit_loop_stopped("手动快反位置发送失败")

    def start_loop(
        self,
        reference_a: Point,
        reference_b: Point,
        p: float,
        i: float,
        d: float,
    ) -> None:
        """以当前位置为起点启动闭环。"""
        if self._fsm is None or not self._fsm.is_open() or not self._have_command:
            logger.warning("闭环启动失败: 需要已连接的快反和初始位置")
            self._emit_loop_stopped("闭环需要已连接的快反和初始位置")
            return
        # 保守拒绝：限制非法或当前起始位置在新边界外时，不启动闭环（避免首步大跳变）。
        if validate_loop_limits(self._limits) is not None or not in_bounds(
            self._command, self._limits
        ):
            logger.warning(
                "闭环启动被拒绝：快反限制与当前位置不匹配 command={} limits={}",
                self._command,
                self._limits,
            )
            self._emit_loop_stopped("快反限制与当前位置不匹配，已拒绝启动闭环")
            return
        self._reference_a = reference_a
        self._reference_b = reference_b
        self._after_group = self._last_sample_group
        self.set_pid(p, i, d)
        self._history = False
        self._loop = True
        self._run_allowed = True
        logger.debug(
            "闭环启动: references=A={} B={} PID={}/{}/{} 相机数={}",
            reference_a,
            reference_b,
            p,
            i,
            d,
            self._cameras,
        )

    def stop_loop(self) -> None:
        """停止闭环并抑制后续发送。"""
        self.inhibit()
        self._loop = False
        self._history = False
        logger.debug("闭环已停止")

    def set_pid(self, p: float, i: float, d: float) -> None:
        """设置 PID 系数。"""
        self._p = float(p)
        self._i = float(i)
        self._d = float(d)
        logger.debug("PID 参数变更: P={} I={} D={}", self._p, self._i, self._d)

    def set_error_limit(self, limit: float | None) -> None:
        """设置误差安全门阈值；超过即 ``inhibit()``。``None`` 表示关闭。"""
        self._error_limit = None if limit is None else abs(float(limit))
        logger.debug("误差安全门阈值变更: {}", self._error_limit)

    # ---- 闭环 -----------------------------------------------------------------
    @logger.catch(reraise=True)
    def process_sample(self, sample: ControlSample) -> None:
        """处理一次采样：算增量式 PID，发送限定后的新命令。"""
        if sample.group <= self._last_sample_group:
            return
        self._last_sample_group = sample.group
        if not self._loop or not self._run_allowed or sample.group <= self._after_group:
            return
        if self._cameras <= 1:
            if not sample.valid_a:
                self._history = False
                return
        elif not (sample.valid_a and sample.valid_b):
            self._history = False
            return
        error = compute_error(
            sample.a,
            sample.b,
            self._reference_a,
            self._reference_b,
            dual=self._cameras > 1,
        )

        if (
            self._error_limit is not None
            and max(abs(error[0]), abs(error[1])) > self._error_limit
        ):
            self.inhibit()
            logger.warning("误差超限 {}，已抑制闭环输出", error)
            return

        if not self._history:
            self._previous = error
            self._older = error
            self._history = True

        hz = max(1.0, float(sample.processing_fps))
        first = _sub(error, self._previous)
        second = (
            error[0] - 2.0 * self._previous[0] + self._older[0],
            error[1] - 2.0 * self._previous[1] + self._older[1],
        )
        change = (
            self._p * first[0] + self._i * error[0] / hz + self._d * second[0] * hz,
            self._p * first[1] + self._i * error[1] / hz + self._d * second[1] * hz,
        )
        next_command = step_clamped(
            (self._command[0] + change[0], self._command[1] + change[1]),
            self._command,
            self._limits,
        )

        if not self._run_allowed:
            return
        if self._fsm is None or not self._fsm.send(next_command[0], next_command[1]):
            self._loop = False
            self._history = False
            logger.error("快反串口发送失败，闭环已停止")
            self._emit_loop_stopped("快反串口发送失败，闭环已停止")
            return

        self._command = next_command
        self._emit_command_sent(next_command)
        self._older = self._previous
        self._previous = error
        logger.debug(
            "闭环采样: 组号={} 误差={} 增量={} 新命令={} (P={} I={} D={}, hz={})",
            sample.group,
            error,
            change,
            next_command,
            self._p,
            self._i,
            self._d,
            hz,
        )
