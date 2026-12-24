"""预览通道配对离线锁定：画面与同帧识别结果同源交付（全部离线，不打开设备）。

覆盖五项行为：结果晚于画面到达仍配同一帧、结果绝不配到别的画面、历史超限
有界丢弃、generation 变化清空、启动阶段仍交付占位画面。
"""

from __future__ import annotations

import numpy as np

from ao_shaping.gui.mosquito_tracker.detector import DetectionConfig, FrameAnalysis
from ao_shaping.gui.mosquito_tracker.preview_channel import PreviewSlot, shrink
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

_SHAPE = (8, 12)
_PLACEHOLDER = "仅预览，未做识别"


def _frame(tag: int) -> np.ndarray:
    return np.full(_SHAPE, tag % 256, dtype=np.uint8)


def _analysis(index: int) -> FrameAnalysis:
    return FrameAnalysis(
        frame_index=index,
        valid=True,
        invalid_reason="",
        detections=(),
        confirmed=(),
        target=None,
        center=(1.0, 2.0),
        delta=None,
    )


def _worker() -> TrackerWorker:
    return TrackerWorker(DetectionConfig())


def test_result_registered_after_frame_still_pairs_that_frame() -> None:
    """画面先投递、结果后登记：仍交付同一帧的画面与结果。"""
    slot = PreviewSlot()
    frame = _frame(7)
    slot.put(frame, 7)
    # 结果未到时不抢跑：界面沿用上一幅，而不是先交付一帧占位画面。
    assert slot.take() == (None, None)
    analysis = _analysis(7)
    slot.put_analysis(7, analysis)
    shown, paired = slot.take()
    assert shown is frame
    assert paired is analysis
    assert paired.frame_index == 7


def test_result_never_pairs_with_another_frame() -> None:
    """结果只配它自己那一帧：不提前配新画面，也不把旧结果补到新画面上。"""
    slot = PreviewSlot()
    f11, f12, f13, f14, f15 = (_frame(n) for n in (11, 12, 13, 14, 15))
    for number, frame in ((11, f11), (12, f12), (13, f13)):
        slot.put(frame, number)
    a11 = _analysis(11)
    slot.put_analysis(11, a11)
    shown, paired = slot.take()
    assert shown is f11 and paired is a11

    # 12、13 还没结果，14 的结果先到：只交付 14 自己的画面与结果。
    slot.put(f14, 14)
    a14 = _analysis(14)
    slot.put_analysis(14, a14)
    shown, paired = slot.take()
    assert shown is f14 and paired is a14

    # 更早一帧的迟到结果不会配到更新的画面上，直接被丢弃。
    slot.put(f15, 15)
    slot.put_analysis(12, _analysis(12))
    assert slot.take() == (None, None)


def test_paired_frame_is_preferred_over_unanalysed_newer_preview() -> None:
    """最新画面还没结果、更旧一帧已配对：交付旧一帧，画面与框同源。"""
    slot = PreviewSlot()
    f5, f6 = _frame(5), _frame(6)
    slot.put(f5, 5)
    slot.put(f6, 6)
    a6 = _analysis(6)
    slot.put_analysis(6, a6)
    shown, paired = slot.take()
    assert shown is f6 and paired is a6
    assert slot.pending() == 0


def test_history_is_bounded_and_drops_oldest() -> None:
    """保留窗口有界：超限丢最旧画面并计数，取帧后不留队列。"""
    slot = PreviewSlot(history=3)
    frames = {number: _frame(number) for number in range(1, 7)}
    for number, frame in frames.items():
        slot.put(frame, number)
    assert slot.pending() == 3
    assert slot.overwrites == 3
    assert slot.sequence == 6
    for number in frames:
        slot.put_analysis(number, _analysis(number))
    shown, paired = slot.take()
    assert shown is frames[6]
    assert paired is not None and paired.frame_index == 6
    assert slot.pending() == 0


def test_generation_change_clears_frame_and_result() -> None:
    """generation 变化（断开 / 重建背景）：预览通道的画面与结果一并作废。"""
    worker = _worker()
    try:
        worker._publish_preview(  # 测试直接驱动投递侧
            _frame(3), exposure_ms=10.0, fps=13.0, sequence=3
        )
        worker._publish_analysis(3, _analysis(3))
        shown = worker.take_preview()
        assert shown is not None
        assert shown.sequence == 3
        assert shown.analysis.frame_index == 3

        worker._publish_preview(
            _frame(4), exposure_ms=10.0, fps=13.0, sequence=4
        )
        before = worker.generation()
        worker._clear_latest()
        assert worker.generation() == before + 1
        assert worker.take_preview() is None
        assert worker.preview_pending() == 0
    finally:
        worker.shutdown(timeout=1.0)


def test_startup_preview_only_stage_shows_placeholder() -> None:
    """还没有任何识别结果时交付画面本身，界面显示占位文案。"""
    slot = PreviewSlot()
    first, second = _frame(1), _frame(2)
    slot.put(first, 1)
    # 单帧在途：采集线程正在算它的结果，不交付占位。
    assert slot.take() == (None, None)
    slot.put(second, 2)
    frame, paired = slot.take()
    assert frame is second
    assert paired is None

    worker = _worker()
    try:
        worker._publish_preview(
            _frame(5), exposure_ms=10.0, fps=13.0, sequence=5
        )
        worker._publish_preview(
            _frame(6), exposure_ms=10.0, fps=13.0, sequence=6
        )
        placeholder = worker.take_preview()
        assert placeholder is not None
        assert placeholder.sequence == 6
        assert placeholder.analysis.valid is False
        assert placeholder.analysis.invalid_reason == _PLACEHOLDER
    finally:
        worker.shutdown(timeout=1.0)


def test_preview_shrink_pairs_full_res_analysis_shape() -> None:
    """预览画面等比缩小、识别在全分辨率做：交付帧仍带全分辨率坐标空间。

    修复前显示层把全分辨率框直接画在缩小画面上（1920 宽对 1280 显示几乎放大
    1.5 倍并右移）；现在投递侧随帧携带 ``analysis_shape``，界面据此把分析坐标
    折回画面像素，原始/处理后两视图框位一致。本测试锁定投递侧语义。
    """
    worker = _worker()
    try:
        full = np.zeros((1080, 1920), dtype=np.uint8)
        worker.preview_max_width = 320  # 强制等比缩小；小图避免测试搬大块内存
        worker._publish_preview(full, exposure_ms=10.0, fps=13.0, sequence=1)
        worker._publish_analysis(1, _analysis(1))
        delivered = worker.take_preview()
        assert delivered is not None
        assert delivered.analysis_shape == full.shape
        assert delivered.frame.shape != full.shape
        assert delivered.frame.shape[1] <= 320
        assert delivered.frame.shape[0] == round(
            1080 * delivered.frame.shape[1] / 1920
        )
    finally:
        worker.shutdown(timeout=1.0)
