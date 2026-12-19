"""预览投递通道：最新帧单槽覆盖，画面与识别延迟彻底解耦。

界面卡顿的根因是「界面画出的那一帧」要等识别结果。这里把两条通道分开：

* **预览槽**（:class:`PreviewSlot`）：采集线程每次取到新帧，立刻把（等比缩小后的）
  原生画面写进这里，随后才去做耗时的识别。界面用现有定时器主动取走并清空，
  于是画面延迟只由「取帧 + 界面定时器」决定，与识别耗时无关；槽位只有一格，
  新帧覆盖旧帧，积压上限恒为 1，绝不会越积越旧。

识别仍在采集线程里逐帧进行，只是不再挡在画面之前：识别慢只会拉低取帧节拍，
画面永远是最新一帧。完整帧率照旧交给录像（录像走它自己的通道）。

画面帧与它对应的分析结果按帧序号关联（:meth:`PreviewSlot.put_analysis`），
这样界面画面是新的、叠加的框也是同一帧的判定结果，不会出现「新画面叠旧框」。
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import cv2

import numpy as np

#: 每帧暂存的识别结果个数上限（只留最新几帧，界面稍微慢一拍也能配到框）。
ANALYSIS_HISTORY = 4


class PreviewSlot:
    """最新画面单槽 + 最近若干帧的识别结果，按帧序号配对。"""

    def __init__(self, history: int = ANALYSIS_HISTORY) -> None:
        self._lock = threading.Lock()
        self._frame: object | None = None
        self._sequence = -1
        self._analysis: OrderedDict[int, object] = OrderedDict()
        self._history = max(1, history)
        self._overwrites = 0

    def put(self, frame: object, sequence: int) -> None:
        """覆盖写入最新画面；旧画面直接被丢弃，不排队。"""
        with self._lock:
            if self._frame is not None:
                self._overwrites += 1
            self._frame = frame
            self._sequence = sequence

    def put_analysis(self, sequence: int, analysis: object) -> None:
        """登记某帧的识别结果；只保留最近 ``history`` 帧。"""
        with self._lock:
            self._analysis[sequence] = analysis
            self._analysis.move_to_end(sequence)
            while len(self._analysis) > self._history:
                self._analysis.popitem(last=False)

    def take(self) -> tuple[object | None, object | None]:
        """取走当前画面并清空；同时返回与它同序号的识别结果（没有则 ``None``）。"""
        with self._lock:
            frame = self._frame
            sequence = self._sequence
            self._frame = None
            analysis = self._analysis.get(sequence) if frame is not None else None
            if frame is not None:
                self._analysis.clear()
            return frame, analysis

    @property
    def overwrites(self) -> int:
        """因界面未及时取走而被新帧覆盖的画面数（投递侧丢帧，不是延迟）。"""
        with self._lock:
            return self._overwrites

    @property
    def sequence(self) -> int:
        """当前画面所属帧序号（没有画面时 -1）；诊断读数用。"""
        with self._lock:
            return self._sequence if self._frame is not None else -1

    def pending(self) -> int:
        with self._lock:
            return 0 if self._frame is None else 1

    def peek(self) -> tuple[object | None, object | None]:
        """读当前画面但不清空；识别结果按帧序号配对，不消费。"""
        with self._lock:
            frame = self._frame
            analysis = self._analysis.get(self._sequence) if frame is not None else None
            return frame, analysis

    def clear(self) -> None:
        with self._lock:
            self._frame = None
            self._sequence = -1
            self._analysis.clear()


def shrink(frame: np.ndarray, max_width: int) -> np.ndarray:
    """把画面等比缩到宽度不超过 ``max_width``；本来就够小则原样返回。

    只用于显示与投递：缩小时用 ``INTER_AREA``（先平均再抽取，无锯齿混叠），
    不改变任何识别口径。
    """
    width = int(frame.shape[1])
    if max_width is None or width <= max_width:
        return frame
    ratio = max_width / float(width)
    height = max(1, int(round(frame.shape[0] * ratio)))
    return cv2.resize(frame, (max_width, height), interpolation=cv2.INTER_AREA)
