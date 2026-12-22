"""趋势控件工作流测试: 环形缓冲范围标签 / 清空确认 / 暂停说明 / 导出反馈。

``QT_QPA_PLATFORM=offscreen`` 下离线运行; 确认对话框通过注入
``_confirm_clear`` 替身来避免弹真模态框。
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _values(max_value: float = 120.0) -> dict[str, float]:
    """一条趋势采样需要的全部标量 (键同 trend_buffer.SCALAR_KEYS)。"""
    return {
        "max": max_value,
        "mean": 30.0,
        "std": 12.0,
        "cx": 8.0,
        "cy": 8.0,
        "sat_ratio": 0.0,
        "semi_major": 4.0,
        "semi_minor": 3.0,
        "sigma_x": 3.5,
        "sigma_y": 2.5,
    }


def _dispose(qt_app, widget) -> None:
    """关窗 + 排队销毁: 只 close 不 deleteLater 会让离屏 Qt 在进程退出时偶发崩溃。"""
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()


def _widget(qt_app):
    from ao_shaping.gui.ccd.beam_quality.trend_buffer import TrendBuffer
    from ao_shaping.gui.ccd.beam_quality.trend_widget import TrendWidget

    buffer = TrendBuffer()
    widget = TrendWidget(buffer)
    return widget, buffer


def _fill(buffer, count: int, span_s: float = 1.0) -> None:
    for index in range(count):
        buffer.append(float(index) * span_s, _values(100.0 + index))


# ------------------------------------------------------ "全部" 时间窗的范围
def test_all_window_label_shows_sample_count_and_covered_time(qt_app) -> None:
    from PySide6.QtCore import Qt

    from ao_shaping.gui.ccd.beam_quality.trend_widget import WINDOWS

    widget, buffer = _widget(qt_app)
    try:
        assert widget._window_combo.itemText(len(WINDOWS) - 1) == "全部 (0 条)"

        _fill(buffer, 2, span_s=10.0)  # 0 s 与 10 s 两条 → 覆盖 10.0 s
        widget.update_buffer()
        widget.refresh()
        last = len(WINDOWS) - 1
        assert widget._window_combo.itemText(last) == "全部 (2 条 · 覆盖 10.0 s)"
        tooltip = widget._window_combo.itemData(last, Qt.ItemDataRole.ToolTipRole)
        assert "3600" in str(tooltip) and "2 条" in str(tooltip)
    finally:
        _dispose(qt_app, widget)


def test_all_window_label_reports_long_span_in_minutes(qt_app) -> None:
    from ao_shaping.gui.ccd.beam_quality.trend_widget import WINDOWS

    widget, buffer = _widget(qt_app)
    try:
        buffer.append(0.0, _values())
        buffer.append(180.0, _values())  # 3 min
        widget.update_buffer()
        widget.refresh()
        assert "覆盖 3.0 min" in widget._window_combo.itemText(len(WINDOWS) - 1)
    finally:
        _dispose(qt_app, widget)


# --------------------------------------------------------------- 清空确认
def test_clear_is_a_noop_on_an_empty_buffer(qt_app) -> None:
    widget, buffer = _widget(qt_app)
    try:
        calls: list[int] = []
        widget._confirm_clear = lambda count: calls.append(count) or True
        assert widget.clear() is False
        assert calls == [], "空缓冲不该打扰用户确认"
        assert "暂无数据可清空" in widget._status.text()
        assert len(buffer) == 0
    finally:
        _dispose(qt_app, widget)


def test_clear_asks_before_deleting_samples(qt_app) -> None:
    widget, buffer = _widget(qt_app)
    try:
        _fill(buffer, 3)
        calls: list[int] = []
        widget._confirm_clear = lambda count: calls.append(count) or True
        assert widget.clear() is True
        assert calls == [3]
        assert len(buffer) == 0
        assert "已清空 3 条趋势记录" in widget._status.text()
        assert widget._window_combo.itemText(3) == "全部 (0 条)"
    finally:
        _dispose(qt_app, widget)


def test_declining_the_confirmation_keeps_every_sample(qt_app) -> None:
    widget, buffer = _widget(qt_app)
    try:
        _fill(buffer, 3)
        widget._confirm_clear = lambda count: False
        assert widget.clear() is False
        assert len(buffer) == 3
        assert "已保留 3 条趋势记录" in widget._status.text()
    finally:
        _dispose(qt_app, widget)


# ------------------------------------------------------------------ 暂停
def test_pause_notice_says_acquisition_continues(qt_app) -> None:
    widget, buffer = _widget(qt_app)
    try:
        _fill(buffer, 2)
        widget.update_buffer()
        widget._pause_btn.setChecked(True)
        assert buffer.paused
        assert widget._pause_btn.text() == "继续记录"
        assert "趋势记录已暂停，采集继续" in widget._status.text()

        # 暂停只停趋势记录, 采集侧照常推进 (append 被缓冲丢弃)
        assert buffer.append(5.0, _values(max_value=250.0)) is None
        assert len(buffer) == 2

        # 限时提示到期后, 常规 5 Hz 重绘也必须继续说明"已暂停"
        widget._notice_until = 0.0
        widget.refresh()
        assert "趋势记录已暂停，采集继续" in widget._status.text()
        assert "保留 2 条" in widget._status.text()
    finally:
        _dispose(qt_app, widget)


# ------------------------------------------------------------------ 导出
def test_export_reports_success_with_full_path_in_tooltip(qt_app, tmp_path) -> None:
    widget, buffer = _widget(qt_app)
    try:
        _fill(buffer, 2)
        target = tmp_path / "trend" / "beam_trend.csv"
        written = widget.export_csv(target)
        assert written == target
        assert target.is_file()
        assert len(buffer) == 2, "导出成功不该清缓冲"
        assert "已导出 2 条" in widget._status.text()
        assert widget._status.toolTip() == str(target)
    finally:
        _dispose(qt_app, widget)


def test_export_failure_is_visible_and_keeps_samples(
    qt_app, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget, buffer = _widget(qt_app)
    try:
        _fill(buffer, 3)
        target = tmp_path / "locked.csv"

        def _boom(path):
            raise OSError("模拟磁盘写入失败")

        monkeypatch.setattr(buffer, "export_csv", _boom)
        assert widget.export_csv(target) is None
        assert len(buffer) == 3, "导出失败必须保留全部数据"
        message = widget._status.text()
        assert "导出失败" in message
        assert "模拟磁盘写入失败" in message
        assert "数据仍在缓冲中，共 3 条" in message
        assert widget._status.toolTip() == str(target)
    finally:
        _dispose(qt_app, widget)


def test_export_on_an_empty_buffer_does_not_open_a_dialog(
    qt_app, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ao_shaping.gui.ccd.beam_quality import trend_widget as trend_module

    widget, _buffer = _widget(qt_app)
    try:

        def _unexpected(*_args, **_kwargs):
            raise AssertionError("空缓冲不该弹文件对话框")

        monkeypatch.setattr(trend_module.QFileDialog, "getSaveFileName", _unexpected)
        assert widget.export_csv() is None
        assert "暂无数据可导出" in widget._status.text()
    finally:
        _dispose(qt_app, widget)


def test_export_notice_survives_periodic_refresh(qt_app, tmp_path) -> None:
    """5 Hz 常规重绘不能把刚写出的导出结果立刻冲掉。"""
    widget, buffer = _widget(qt_app)
    try:
        _fill(buffer, 2)
        widget.export_csv(tmp_path / "ok.csv")
        widget.refresh()
        assert "已导出 2 条" in widget._status.text()
    finally:
        _dispose(qt_app, widget)


# ----------------------------------------------------- 可访问性与路径摘要
def test_trend_controls_expose_accessible_names(qt_app) -> None:
    widget, _buffer = _widget(qt_app)
    try:
        assert widget.accessibleName() == "光束质量趋势"
        for attr in (
            "_window_combo",
            "_view_combo",
            "_radius_method_combo",
            "_pause_btn",
            "_clear_btn",
            "_export_btn",
            "_status",
        ):
            assert getattr(widget, attr).accessibleName(), attr
        assert widget._clear_btn.toolTip()
        assert widget._export_btn.toolTip()
    finally:
        _dispose(qt_app, widget)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.0, "0.0 s"), (9.5, "9.5 s"), (90.0, "1.5 min"), (7200.0, "2.0 h")],
)
def test_span_text_is_compact(seconds: float, expected: str) -> None:
    from ao_shaping.gui.ccd.beam_quality.trend_widget import span_text

    assert span_text(seconds) == expected


def test_short_path_keeps_only_the_tail_of_a_long_path() -> None:
    from ao_shaping.gui.ccd.beam_quality.trend_widget import (
        STATUS_PATH_CHARS,
        short_path,
    )

    short = short_path("C:/very/long/directory/tree/that/keeps/going/beam_trend.csv")
    assert len(short) == STATUS_PATH_CHARS
    assert short.startswith("…")
    assert short.endswith("beam_trend.csv")
    assert short_path("a.csv") == "a.csv"
