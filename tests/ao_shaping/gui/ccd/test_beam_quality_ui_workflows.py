"""界面工作流测试: 采集状态 / 非模态错误反馈 / 曝光回读 / 快照失败 / 测量可信度。

全部在 ``QT_QPA_PLATFORM=offscreen`` 下离线运行, 不接触任何相机硬件;
时间由可注入的 ``_clock`` 推进, 因此断流与限频提示的测试不依赖真等秒数。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# ------------------------------------------------------------------ 公共夹具
@pytest.fixture(scope="module")
def qt_app():
    """离屏 QApplication (复用进程内已存在的实例)。"""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _pump_until(qt_app, predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qt_app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def _dispose(qt_app, window) -> None:
    """关窗 + 排队销毁: 只 close 不 deleteLater 会让离屏 Qt 在进程退出时偶发崩溃。"""
    window._source = None
    window.close()
    window.deleteLater()
    qt_app.processEvents()


class _Clock:
    """可手动推进的假时钟 (注入窗口的 ``_clock``)。"""

    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class _StubSource:
    """够用的假帧源: 排队出帧 / 可注入读取失败 / 可注入设定曝光失败。"""

    def __init__(self, *, exposure_ms: float = 20.0, fps: float = 10.0) -> None:
        self.is_running = True
        self.fps = float(fps)
        self.exposure_ms = float(exposure_ms)
        self.exposure_range_ms = (0.01, 10000.0)
        self.frames: list[tuple[np.ndarray, float]] = []
        self.fail_remaining = 0
        self.fail_message = "模拟读取失败"
        self.exposure_result: float | None = None
        self.exposure_error: str | None = None
        self.exposure_requests: list[float] = []
        self.stopped = False

    def push_frame(self, img: np.ndarray, timestamp: float) -> None:
        self.frames.append((img, float(timestamp)))

    def drain_latest(self):
        if self.fail_remaining > 0:
            self.fail_remaining -= 1
            raise RuntimeError(self.fail_message)
        return self.frames.pop(0) if self.frames else None

    def set_exposure_ms(self, ms: float) -> float:
        self.exposure_requests.append(float(ms))
        if self.exposure_error is not None:
            raise RuntimeError(self.exposure_error)
        applied = (
            self.exposure_result if self.exposure_result is not None else float(ms)
        )
        self.exposure_ms = float(applied)
        return float(applied)

    def stop(self) -> None:
        self.stopped = True
        self.is_running = False


def _frame() -> np.ndarray:
    """一个亮斑: 足以让分析产出椭圆与高斯拟合。"""
    y, x = np.mgrid[0:64, 0:64]
    img = np.exp(-(((x - 31.5) / 5.0) ** 2 + ((y - 31.5) / 5.0) ** 2)) * 200.0 + 5.0
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _make_window(qt_app, *, clock: _Clock | None = None, exposure_ms: float = 20.0):
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    source = _StubSource(exposure_ms=exposure_ms)
    window._source = source  # type: ignore[assignment]
    if clock is not None:
        window._clock = clock
        window._acq_since = clock()
    window._set_controls_enabled(True)
    return window, source


# ------------------------------------------------------- 断流阈值 (纯函数)
@pytest.mark.parametrize(
    ("exposure_ms", "expected"),
    [
        (None, 2.0),
        (20.0, 2.0),
        (1000.0, 3.0),
        (0.0, 2.0),
        (-5.0, 2.0),
        (float("nan"), 2.0),
        ("not-a-number", 2.0),
    ],
)
def test_stall_threshold_is_max_of_two_seconds_and_three_exposures(
    exposure_ms, expected: float
) -> None:
    from ao_shaping.gui.ccd.beam_quality.app import stall_threshold_s

    assert stall_threshold_s(exposure_ms) == pytest.approx(expected)


# --------------------------------------------------------------- 采集状态机
def test_acquisition_state_walks_waiting_streaming_stalled_and_recovers(qt_app) -> None:
    """首次出帧前是"等待首帧", 出帧后"采集中", 超过阈值"断流", 再来帧就恢复。"""
    from ao_shaping.gui.ccd.beam_quality.app import (
        ACQ_STALLED,
        ACQ_STREAMING,
        ACQ_WAITING,
    )

    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock)
    try:
        window._on_poll()
        assert window._acq_state == ACQ_WAITING
        assert "等待首帧" in window._acq_label.text()

        # 出帧 → 采集中, 并显示源与帧间隔
        source.push_frame(_frame(), 10.0)
        window._on_poll()
        assert window._acq_state == ACQ_STREAMING
        assert window._video.stream_note is None, "实时出帧时画面不该带非实时角标"
        clock.advance(0.6)  # 状态栏重绘是限频的, 推过限频窗口再取新帧
        source.push_frame(_frame(), 10.05)
        window._on_poll()
        label = window._acq_label.text()
        assert "采集中" in label
        assert "帧间隔 50.0 ms" in label

        # 超过 max(2 s, 3 x 20 ms) 仍无新帧 → 断流, 画面必须标成非实时
        clock.advance(2.5)
        window._on_poll()
        assert window._acq_state == ACQ_STALLED
        assert "断流" in window._acq_label.text()
        assert "阈值" in window._acq_label.text()
        assert window._video.stream_note is not None
        assert "非实时" in window._video.stream_note

        # 再来一帧 → 自动恢复采集
        clock.advance(0.05)
        source.push_frame(_frame(), 20.0)
        window._on_poll()
        assert window._acq_state == ACQ_STREAMING
        assert window._video.stream_note is None
    finally:
        _dispose(qt_app, window)


def test_long_exposure_does_not_trip_the_two_second_stall_threshold(qt_app) -> None:
    """曝光 1 s 时阈值是 3 s: 2.5 s 没有新帧属于正常出帧慢, 不能误报断流。"""
    from ao_shaping.gui.ccd.beam_quality.app import ACQ_STREAMING

    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock, exposure_ms=1000.0)
    try:
        source.push_frame(_frame(), 1.0)
        window._on_poll()
        assert window._acq_state == ACQ_STREAMING
        clock.advance(2.5)
        window._on_poll()
        assert window._acq_state == ACQ_STREAMING, "未到 3 s 阈值不得判成断流"
        clock.advance(0.8)
        window._on_poll()
        assert window._acq_state != ACQ_STREAMING
    finally:
        _dispose(qt_app, window)


# --------------------------------------------------------- 运行错误反馈
def test_frame_read_error_is_visible_rate_limited_and_recovers(qt_app) -> None:
    """drain_latest 抛错 → 错误状态 + 非模态提示条; 不抛给事件循环, 出帧后恢复。"""
    from ao_shaping.gui.ccd.beam_quality.app import ACQ_ERROR, ACQ_STREAMING

    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock)
    try:
        source.fail_remaining = 3
        window._on_poll()  # 不能抛异常
        assert window._acq_state == ACQ_ERROR
        assert not window._error_banner.isHidden()
        assert "读取帧失败" in window._error_banner.text()
        assert "模拟读取失败" in window._error_banner.text()
        first_text = window._error_banner.text()

        window._on_poll()  # 1 s 内重复失败: 计数照加, 但不重绘提示条
        assert window._error_counts["读取帧失败"] == 2
        assert window._error_banner.text() == first_text

        clock.advance(1.5)
        window._on_poll()  # 超过限频窗口, 重绘并带连续次数
        assert "已连续 3 次" in window._error_banner.text()

        source.push_frame(_frame(), 1.0)
        window._on_poll()
        assert window._acq_state == ACQ_STREAMING
        assert window._error_banner.isHidden()
        assert window._error_counts == {}
    finally:
        _dispose(qt_app, window)


def test_analysis_failure_is_reported_without_killing_polling(
    qt_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """分析异常 → 可见错误, 定时器继续跑; 下一帧成功即自动恢复。"""
    from ao_shaping.gui.ccd.beam_quality import app as app_module
    from ao_shaping.gui.ccd.beam_quality.app import ACQ_ERROR, ACQ_STREAMING

    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock)
    try:
        source.push_frame(_frame(), 1.0)
        window._on_poll()
        assert window._acq_state == ACQ_STREAMING
        assert window._last_metrics is not None

        def _boom(*_args, **_kwargs):
            raise ValueError("模拟分析失败")

        original = app_module.analyze_frame
        monkeypatch.setattr(app_module, "analyze_frame", _boom)
        source.push_frame(_frame(), 1.05)
        window._on_poll()
        assert window._acq_state == ACQ_ERROR
        assert "帧分析失败" in window._error_banner.text()
        assert "模拟分析失败" in window._error_banner.text()

        monkeypatch.setattr(app_module, "analyze_frame", original)
        clock.advance(0.1)
        source.push_frame(_frame(), 2.0)
        window._on_poll()
        assert window._acq_state == ACQ_STREAMING
        assert window._error_banner.isHidden()
    finally:
        _dispose(qt_app, window)


def test_busy_message_names_the_pending_camera_operation(qt_app) -> None:
    """ "正忙" 必须说清在等哪个操作, 而不是一句无信息的"请稍候"。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    try:
        window._busy = True
        window._busy_label = "正在打开 大恒…"
        accepted = window._start_job("正在关闭…", lambda: None, lambda *_: None)
        assert accepted is False
        message = window.statusBar().currentMessage()
        assert "相机操作尚未完成" in message
        assert "正在打开 大恒…" in message
    finally:
        window._busy = False
        _dispose(qt_app, window)


# ------------------------------------------------------------ 关闭后的画面
def test_close_keeps_last_frame_but_marks_it_non_live(qt_app) -> None:
    from ao_shaping.gui.ccd.beam_quality.app import ACQ_STOPPED

    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock)
    try:
        source.push_frame(_frame(), 1.0)
        window._on_poll()
        assert window._last_frame is not None

        window.close_source()
        assert _pump_until(qt_app, lambda: not window._busy)
        assert window._source is None
        assert window._last_frame is not None, "关闭后保留最后一帧给人看"
        assert window._acq_state == ACQ_STOPPED
        assert "已停止" in window._acq_label.text()
        assert "非实时" in window._acq_label.text()
        note = window._video.stream_note
        assert note is not None and "非实时" in note
        assert not window._snapshot_btn.isEnabled()
    finally:
        _dispose(qt_app, window)


# ------------------------------------------------------- 请求值 vs 生效值
def test_apply_exposure_distinguishes_requested_from_effective(qt_app) -> None:
    """设备把请求夹到自己的量程时, 必须同时看到"请求"和"生效"两个数。"""
    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock)
    try:
        source.exposure_result = 12.0
        window._exposure_spin.setValue(10.0)
        window.apply_exposure()
        assert _pump_until(qt_app, lambda: not window._busy)
        assert window._exposure_spin.value() == pytest.approx(12.0)
        hint = window._exposure_state.text()
        assert "生效曝光: 12.000 ms" in hint
        assert "请求 10.000 ms" in hint
        assert "已被设备调整" in hint
    finally:
        _dispose(qt_app, window)


def test_apply_exposure_failure_reads_back_the_effective_value(qt_app) -> None:
    """失败时不能只报错: 把相机实际生效的曝光回读并填回控件。"""
    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock, exposure_ms=20.0)
    try:
        source.exposure_error = "模拟曝光失败"
        window._exposure_spin.setValue(10.0)
        window.apply_exposure()
        assert _pump_until(qt_app, lambda: not window._busy)
        assert window._exposure_spin.value() == pytest.approx(20.0), (
            "回读值必须写回控件"
        )
        hint = window._exposure_state.text()
        assert "生效曝光: 20.000 ms" in hint
        assert "请求 10.000 ms 未生效" in hint
        assert not window._error_banner.isHidden()
        assert "设置曝光失败" in window._error_banner.text()
    finally:
        _dispose(qt_app, window)


# --------------------------------------------------------------- 快照失败
def test_snapshot_write_failure_is_visible_and_harmless(
    qt_app, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """写入失败只提示, 不抛给事件循环; 路径过长时状态栏用短摘要。"""
    from ao_shaping.gui.ccd.beam_quality import app as app_module

    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock)
    target = tmp_path / "deep" / "a-very-long-directory-name" / "beam.png"
    try:
        source.push_frame(_frame(), 1.0)
        window._on_poll()
        monkeypatch.setattr(
            app_module.QFileDialog,
            "getSaveFileName",
            lambda *a, **k: (str(target), "PNG 图像 (*.png)"),
        )

        def _fail(_frame):
            raise OSError("模拟磁盘写入失败")

        monkeypatch.setattr(app_module, "to_uint8", _fail)
        window.save_snapshot()  # 不能抛异常
        assert not window._error_banner.isHidden()
        assert "保存快照失败" in window._error_banner.text()
        assert "模拟磁盘写入失败" in window._error_banner.text()
        message = window.statusBar().currentMessage()
        assert "保存快照失败" in message
        assert "…" in message, "长路径要压成短摘要"
    finally:
        _dispose(qt_app, window)


# ------------------------------------------------------------ 测量可信度
def _metrics(
    *,
    sat_ratio: float = 0.0,
    spread: float | None = 0.5,
    x_r2: float | None = 0.99,
    y_r2: float | None = 0.99,
    with_ellipse: bool = True,
):
    from ao_shaping.gui.ccd.beam_quality.analyzer import (
        EllipseParams,
        FrameMetrics,
        GaussianFit,
    )

    def _fit(r2: float | None) -> GaussianFit | None:
        if r2 is None:
            return None
        return GaussianFit(
            amplitude=1.0, center=8.0, sigma=2.0, offset=0.0, r_squared=r2
        )

    return FrameMetrics(
        max_value=200.0,
        mean_value=10.0,
        std_value=12.0,
        sat_ratio=sat_ratio,
        cx=8.0,
        cy=8.0,
        ellipse=(
            EllipseParams(
                center=(8.0, 8.0), semi_major=4.0, semi_minor=3.0, angle_deg=0.0
            )
            if with_ellipse
            else None
        ),
        x_profile=np.zeros(17),
        y_profile=np.zeros(17),
        x_fit=_fit(x_r2),
        y_fit=_fit(y_r2),
        center_spread_px=spread,
    )


def test_confidence_is_readable_for_a_clean_measurement() -> None:
    from ao_shaping.gui.ccd.beam_quality.app import CONFIDENCE_OK, assess_confidence

    verdict, reasons = assess_confidence(_metrics())
    assert verdict == CONFIDENCE_OK
    assert reasons == []


@pytest.mark.parametrize(
    ("kwargs", "expected_fragment"),
    [
        ({"sat_ratio": 0.02}, "饱和 2.00%"),
        ({"spread": 5.0}, "四法定心差 5.0 px"),
        ({"x_r2": None}, "X 向拟合失败"),
        ({"y_r2": 0.5}, "Y 向 R² 0.500 < 0.90"),
    ],
)
def test_confidence_flags_real_symptoms_without_new_criteria(
    kwargs, expected_fragment: str
) -> None:
    """只汇总已有字段: 饱和 / 定心差容差 / 拟合失败 / R² 偏低。"""
    from ao_shaping.gui.ccd.beam_quality.app import CONFIDENCE_NOTICE, assess_confidence

    verdict, reasons = assess_confidence(_metrics(**kwargs))
    assert verdict == CONFIDENCE_NOTICE
    assert any(expected_fragment in reason for reason in reasons)


def test_confidence_says_unreadable_when_nothing_was_measured() -> None:
    from ao_shaping.gui.ccd.beam_quality.app import (
        CONFIDENCE_UNREADABLE,
        assess_confidence,
    )

    verdict, reasons = assess_confidence(
        _metrics(with_ellipse=False, x_r2=None, y_r2=None)
    )
    assert verdict == CONFIDENCE_UNREADABLE
    assert any("形状不可判读" in reason for reason in reasons)

    verdict, reasons = assess_confidence(None)
    assert verdict == CONFIDENCE_UNREADABLE
    assert reasons == ["尚无测量结果"]


def test_confidence_label_is_written_on_every_live_frame(qt_app) -> None:
    clock = _Clock()
    window, source = _make_window(qt_app, clock=clock)
    try:
        source.push_frame(_frame(), 1.0)
        window._on_poll()
        assert window._last_metrics is not None
        assert "测量可信度:" in window._confidence_label.text()
        assert "—" not in window._confidence_label.text()
        assert window._confidence_label.accessibleName() == "测量可信度"
    finally:
        _dispose(qt_app, window)
