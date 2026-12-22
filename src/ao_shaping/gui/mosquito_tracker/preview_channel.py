"""预览投递通道：画面与同帧识别结果配对后交付界面。

界面卡顿的根因是「界面画出的那一帧」要等识别结果。这里把两条通道分开：

* **预览通道**（:class:`PreviewSlot`）：采集线程每次取到新帧，立刻把（等比缩小后的）
  原生画面写进这里，随后才去做耗时的识别。界面用现有定时器主动取帧，于是画面
  延迟只由「取帧 + 界面定时器」决定，与识别耗时无关。

识别仍在采集线程里逐帧进行，只是不再挡在画面之前：识别慢只会拉低取帧节拍。
画面与识别结果按帧序号配对，取帧时交付「最近一幅已经有识别结果的画面」和
**它自己那一帧**的结果（框、目标、原因、Δ 同源同帧），界面因此不会把新画面
叠上旧框，也不会出现「状态行有计数、画面却写着仅预览」。

配对窗口是有界的：画面与结果各留最近 ``ANALYSIS_HISTORY`` 帧，超限丢弃最旧
一帧，界面未及时取走的画面按覆盖计数，绝不堆积无界队列。尚无任何识别结果的
启动阶段（或只投递画面的纯预览阶段）仍交付画面本身，由界面显示占位文案。
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import cv2

import numpy as np

#: 画面与识别结果各自保留的帧数上限（界面稍慢也能配到同一帧，且延迟有界）。
ANALYSIS_HISTORY = 4


class PreviewSlot:
    """最近若干帧的（画面，帧序号）与同帧识别结果，按帧序号配对后取走。"""

    def __init__(self, history: int = ANALYSIS_HISTORY) -> None:
        self._lock = threading.Lock()
        self._frames: OrderedDict[int, object] = OrderedDict()
        self._analysis: OrderedDict[int, object] = OrderedDict()
        self._history = max(1, history)
        self._overwrites = 0

    def put(self, frame: object, sequence: int) -> None:
        """写入一帧待显示画面；超限时丢最旧一帧，不排队也无界增长。"""
        with self._lock:
            self._frames[sequence] = frame
            self._frames.move_to_end(sequence)
            while len(self._frames) > self._history:
                self._frames.popitem(last=False)
                self._overwrites += 1
            self._prune_locked()

    def put_analysis(self, sequence: int, analysis: object) -> None:
        """登记某帧的识别结果；只保留最近 ``history`` 帧。"""
        with self._lock:
            self._analysis[sequence] = analysis
            self._analysis.move_to_end(sequence)
            while len(self._analysis) > self._history:
                self._analysis.popitem(last=False)
            self._prune_locked()

    def take(self) -> tuple[object | None, object | None]:
        """取走「最近一幅已有识别结果的画面」及它自己那一帧的结果。

        - 已有配对（结果是同一帧）：交付该画面与结果，比它旧的画面与结果一并丢弃；
        - 最新画面的结果尚未登记、但更旧一帧已配对：交付更旧那一帧，画面与框同源；
        - 只有一帧还没结果（采集线程正在算它）：返回 ``(None, None)``，界面沿用
          上一幅画面，绝不在有识别结果的运行中冒出一帧占位；
        - 连续两帧都没有结果：当前阶段只投递画面（启动、建背景、暗场标定），
          交付最新画面且结果为 ``None``，界面显示占位文案。
        """
        with self._lock:
            if not self._frames:
                return None, None
            paired = [seq for seq in self._frames if seq in self._analysis]
            if paired:
                sequence = paired[-1]
                frame = self._frames[sequence]
                analysis = self._analysis[sequence]
                self._drop_through_locked(sequence)
                return frame, analysis
            # 识别在采集线程里同步做：能配对的帧一旦存在，最多只有一帧在途。
            # 因而「连续两帧没有结果」只可能出现在不做识别的纯预览阶段。
            if len(self._frames) >= 2:
                sequence = next(reversed(self._frames))
                frame = self._frames[sequence]
                self._drop_through_locked(sequence)
                return frame, None
            return None, None

    def _prune_locked(self) -> None:
        """丢弃已不可能配到画面的识别结果（比最旧保留画面还旧）。"""
        oldest = next(iter(self._frames), None)
        while self._analysis:
            sequence = next(iter(self._analysis))
            if oldest is None or sequence < oldest:
                self._analysis.popitem(last=False)
            else:
                break

    def _drop_through_locked(self, sequence: int) -> None:
        """丢掉不晚于 ``sequence`` 的画面与结果：已交付的帧不再重复显示。"""
        while self._frames:
            first = next(iter(self._frames))
            if first > sequence:
                break
            self._frames.popitem(last=False)
        while self._analysis:
            first = next(iter(self._analysis))
            if first > sequence:
                break
            self._analysis.popitem(last=False)

    @property
    def overwrites(self) -> int:
        """因界面未及时取走而被丢弃的画面数（投递侧丢帧，不是延迟）。"""
        with self._lock:
            return self._overwrites

    @property
    def sequence(self) -> int:
        """最新待显示画面的帧序号（没有画面时 -1）；诊断读数用。"""
        with self._lock:
            newest = next(reversed(self._frames), None)
            return -1 if newest is None else newest

    def pending(self) -> int:
        """待显示画面数（0 到 ``history``，有界）。"""
        with self._lock:
            return len(self._frames)

    def peek(self) -> tuple[object | None, object | None]:
        """读最近一幅可与结果配对的画面但不清空；结果始终与画面同帧。"""
        with self._lock:
            paired = [seq for seq in self._frames if seq in self._analysis]
            if paired:
                sequence = paired[-1]
                return self._frames[sequence], self._analysis[sequence]
            newest = next(reversed(self._frames), None)
            if newest is None:
                return None, None
            return self._frames[newest], None

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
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
    return cv2.resize(
        frame, (max_width, height), interpolation=cv2.INTER_AREA
    )
