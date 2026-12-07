"""质心处理：与 processor.cpp 完全一致的算法，用 NumPy 向量化实现。

C++ 逐像素循环等价于：

    raw = max(0, src - dark)
    v   = max(0, raw - threshold)      # 作为质心权重
    dst = uint8(v)                     # 显示图，截断/回绕同 uchar
    mass = Σ v
    sumX = Σ x * v
    sumY = Σ y * v
    valid = mass > 0 and max(v) > 0
    centroid = (sumX / mass, sumY / mass)

NumPy 版本只把求和改成整行/整列的 float64 求和后再与坐标点积，
像素级结果（显示图、最小值、最大值、有效性）逐位一致，
质心差异仅在 double 舍入量级（<1e-9 px）。

本移植版与原始 ``dual_spot_fsm.processing`` 的差异：

- 完全去掉 Qt：``Processor`` 不再继承 ``QThread``，改用
  ``threading.Thread``，结果通过普通回调（``on_result`` /
  ``on_control_sample`` / ``on_dark``）投递，不再有 Qt 信号。
- 输入除 ``uint8`` 外还接受 ``uint16``：阈值参数始终按 0..255 标度
  给出，内部按 ``full_scale``（uint8 为 255、uint16 为 65535）线性放大，
  两种位深的阈值语义完全一致。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np
from loguru import logger

from ao_shaping.tools.dual_spot_fsm._backends import (
    _UINT8_FULL_SCALE,
    _compute,
    _work_dtype,
)
from ao_shaping.tools.dual_spot_fsm.types import (
    CameraFrame,
    ControlSample,
    PairResult,
    SpotResult,
)


def _scaled_threshold(threshold: int, full_scale: int) -> int:
    """把 0..255 标度的阈值换算到当前位深（uint8 不变，uint16 放大 257 倍）。"""
    value = int(threshold)
    if value == 0:
        return 0
    return (value * full_scale) // _UINT8_FULL_SCALE


def process_frame(
    image: np.ndarray,
    dark: np.ndarray | None,
    threshold: int,
) -> SpotResult:
    """处理单帧，返回与 C++ ``Processor::process`` 相同的结果。

    Args:
        image: 2-D 单通道图像，``uint8`` 或 ``uint16``。
        dark: 与 ``image`` 同尺寸的暗场，可为 ``None``。
        threshold: 0..255 标度的阈值；uint16 图像内部按 65535/255 放大。

    Returns:
        与 C++ 逐像素循环一致的 :class:`SpotResult`；无效帧的 ``centroid``
        保持 ``(0.0, 0.0)``。
    """
    if image.ndim != 2:
        raise ValueError("图像必须是单通道的二维数组")
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("图像必须是 uint8 或 uint16 类型")
    if dark is not None and dark.shape != image.shape:
        raise ValueError("暗场尺寸与图像不一致")

    # 阈值换算与工作数组 dtype 由后端模块统一给出，保证三种后端语义一致。
    _work, full_scale = _work_dtype(image)
    thr = _scaled_threshold(threshold, full_scale)

    dst, lo, hi, valid, mass, sum_x, sum_y = _compute(image, dark, thr)

    result = SpotResult(
        image=dst,  # 越界时按 uchar 回绕，与 C++ 相同
        valid=valid,
        minimum=lo,
        maximum=hi,
        trigger_fps=0.0,
    )
    if valid:
        result.centroid = (sum_x / mass, sum_y / mass)

    # 热路径：每帧只记一条参数化 debug（阈值 0..255 与实际放大值/暗场应用/质心有效性/min/max）。
    logger.debug(
        "帧处理: 位深全量={} 阈值0..255={} 实阈值={} 暗场={} 有效={} "
        "min={} max={} 质心=({:.4f}, {:.4f})",
        full_scale,
        threshold,
        thr,
        "应用" if dark is not None else "无",
        valid,
        lo,
        hi,
        result.centroid[0],
        result.centroid[1],
    )
    return result


class Processor:
    """对应 processor.h 的 Processor 线程（无 Qt 版本）。

    队列最多保留两组帧，满了丢弃最旧的一组；处理结果通过普通回调发出。
    回调在后台线程中被调用，回调实现若需要操作界面 / 串口，应自行转投
    到自己的线程或事件循环。回调抛出的异常会被记录为警告，不会终止处理
    线程。

    Args:
        on_result: 每处理完一对帧调用一次，参数为 :class:`PairResult`。
        on_control_sample: 每处理完一对帧调用一次，参数为
            :class:`ControlSample`。
        on_dark: 暗场标定完成时调用，参数为 ``(dark_a, dark_b)``。
        on_warning: 可恢复错误提示，参数为一条字符串。
        autostart: 为 ``True`` 时构造完成后立即启动后台线程（与原始实现一致）。
    """

    def __init__(
        self,
        on_result: Callable[[PairResult], None] | None = None,
        on_control_sample: Callable[[ControlSample], None] | None = None,
        on_dark: Callable[[np.ndarray, np.ndarray], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        *,
        autostart: bool = True,
    ) -> None:
        self.on_result = on_result
        self.on_control_sample = on_control_sample
        self.on_dark = on_dark
        self.on_warning = on_warning

        self._condition = threading.Condition(threading.Lock())
        self._queue: deque[tuple[CameraFrame, CameraFrame]] = deque()
        self._stopping = False
        self._dark_requested = False
        self._threshold = [0, 0]
        self._dark: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
        self._thread: threading.Thread | None = None
        if autostart:
            self.start()

    # ---- 生命周期 -----------------------------------------------------
    def start(self) -> None:
        """启动后台处理线程；已在运行时为空操作。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self.run,
            name="dual-spot-processor",
            daemon=True,
        )
        self._thread.start()
        logger.debug("处理器线程已启动: name={}", self._thread.name)

    def shutdown(self) -> None:
        """停止后台线程并等待其退出。"""
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join()
        self._thread = None
        logger.debug("处理器线程已停止")

    @property
    def is_running(self) -> bool:
        """后台线程是否仍在运行。"""
        return self._thread is not None and self._thread.is_alive()

    # ---- 输入 ---------------------------------------------------------
    def enqueue(self, a: CameraFrame, b: CameraFrame) -> None:
        """把一对同步帧放入队列；队列满时丢弃最旧的一组。"""
        with self._condition:
            if self._stopping:
                return
            if len(self._queue) >= 2:
                dropped = self._queue.popleft()
                logger.debug("帧组队列已满, 丢弃最旧组: group={}", dropped[0].group)
            self._queue.append((a, b))
            self._condition.notify()

    def set_threshold(self, camera: int, value: int) -> None:
        """设置指定相机（0=A，1=B）的 0..255 阈值。"""
        if camera < 0 or camera > 1:
            return
        value = int(value)
        with self._condition:
            self._threshold[camera] = value
        logger.debug("阈值设置: 相机={} 值0..255={}", camera, value)

    def set_dark(self, a: np.ndarray | None, b: np.ndarray | None) -> None:
        """显式设置暗场模板（任一可为 ``None``）。"""
        with self._condition:
            self._dark = (a, b)
        logger.debug(
            "显式设置暗场: a={} b={}",
            None if a is None else a.shape,
            None if b is None else b.shape,
        )

    def dark_size_matches(self, size: tuple[int, int]) -> bool:
        """暗场模板是否与给定 ``(width, height)`` 尺寸一致。"""
        with self._condition:
            a, b = self._dark
            return (
                a is not None
                and b is not None
                and (a.shape[1], a.shape[0]) == size
                and (b.shape[1], b.shape[0]) == size
            )

    def request_dark_calibration(self) -> None:
        """请求用下一对同步帧作为暗场模板（应在遮光条件下调用）。"""
        with self._condition:
            self._dark_requested = True
        logger.debug("请求暗场标定: 等待下一对同步帧")

    def clear_dark(self) -> None:
        """清除暗场模板。"""
        with self._condition:
            self._dark = (None, None)
        logger.debug("清除暗场模板")

    # ---- 回调投递 -----------------------------------------------------
    def _emit_warning(self, message: str) -> None:
        callback = self.on_warning
        if callback is None:
            logger.warning("双光斑处理警告: {}", message)
            return
        try:
            callback(message)
        except Exception as exc:  # policy: 观察者失败不得毁掉处理线程 (移植 README 回调契约), 记日志后继续
            logger.opt(exception=exc).warning("on_warning 回调异常")

    def _emit_result(self, result: PairResult) -> None:
        callback = self.on_result
        if callback is not None:
            try:
                callback(result)
            except Exception as exc:  # policy: 观察者失败不得毁掉处理线程 (移植 README 回调契约), 记日志后继续
                logger.opt(exception=exc).warning("on_result 回调异常")

    def _emit_sample(self, sample: ControlSample) -> None:
        callback = self.on_control_sample
        if callback is not None:
            try:
                callback(sample)
            except Exception as exc:  # policy: 观察者失败不得毁掉处理线程 (移植 README 回调契约), 记日志后继续
                logger.opt(exception=exc).warning("on_control_sample 回调异常")

    def _emit_dark(self, a: np.ndarray, b: np.ndarray) -> None:
        callback = self.on_dark
        if callback is not None:
            try:
                callback(a, b)
            except Exception as exc:  # policy: 观察者失败不得毁掉处理线程 (移植 README 回调契约), 记日志后继续
                logger.opt(exception=exc).warning("on_dark 回调异常")

    # ---- 工作循环 -----------------------------------------------------
    @logger.catch(reraise=True)
    def run(self) -> None:
        """后台线程主循环，逐对处理队列中的同步帧。"""
        started = time.perf_counter()
        count = 0
        fps = 0.0
        while True:
            with self._condition:
                while not self._queue and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                frame_a, frame_b = self._queue.popleft()
                dark_a, dark_b = self._dark
                threshold_a, threshold_b = self._threshold
                calibrate = self._dark_requested
                self._dark_requested = False

            if frame_a.image is None or frame_b.image is None:
                self._emit_warning(f"同步帧缺少图像数据，已丢弃: group={frame_a.group}")
                continue

            if calibrate:
                with self._condition:
                    # 遮光条件下用该同步帧作为暗场模板。
                    self._dark = (frame_a.image.copy(), frame_b.image.copy())
                    dark_a, dark_b = self._dark
                logger.debug("暗场标定完成: 以 group={} 帧为模板", frame_a.group)
                self._emit_dark(self._dark[0], self._dark[1])

            if dark_a is not None or dark_b is not None:
                if (
                    dark_a is None
                    or dark_b is None
                    or dark_a.shape != frame_a.image.shape
                    or dark_b.shape != frame_b.image.shape
                ):
                    logger.debug(
                        "暗场尺寸与当前帧不匹配, 本次不应用: group={} "
                        "dark_a={} dark_b={} frame_a={} frame_b={}",
                        frame_a.group,
                        None if dark_a is None else dark_a.shape,
                        None if dark_b is None else dark_b.shape,
                        frame_a.image.shape,
                        frame_b.image.shape,
                    )
                    dark_a = None
                    dark_b = None

            try:
                result = PairResult(group=frame_a.group)
                result.a = process_frame(frame_a.image, dark_a, threshold_a)
                result.a.trigger_fps = frame_a.trigger_fps
                result.b = process_frame(frame_b.image, dark_b, threshold_b)
                result.b.trigger_fps = frame_b.trigger_fps
            except ValueError as exc:
                logger.exception("帧处理失败, 丢弃该帧组: group={}", frame_a.group)
                self._emit_warning(f"帧处理失败: {exc}")
                continue

            count += 1
            elapsed = time.perf_counter() - started
            if elapsed >= 1.0:
                fps = count / elapsed
                logger.debug("处理速率更新: fps={:.2f}", fps)
                count = 0
                started = time.perf_counter()
            result.processing_fps = fps

            self._emit_sample(
                ControlSample(
                    group=result.group,
                    a=result.a.centroid,
                    b=result.b.centroid,
                    valid_a=result.a.valid,
                    valid_b=result.b.valid,
                    processing_fps=result.processing_fps,
                )
            )
            self._emit_result(result)
