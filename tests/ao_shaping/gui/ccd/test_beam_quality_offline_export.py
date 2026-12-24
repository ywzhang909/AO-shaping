"""A1-A6 界面接线测试: 单帧饱和入趋势 / 口径标签 / 椭圆形状子图 / 离线测量 / 导出 / 径向窗口。

``QT_QPA_PLATFORM=offscreen`` 下离线运行; 假帧源只实现 ``_on_poll`` 用到的
最小协议, 不接触任何相机硬件。
"""

from __future__ import annotations

import csv
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from ao_shaping.gui.ccd.beam_quality.analyzer import analyze_frame
from ao_shaping.gui.ccd.beam_quality.measurement import MeasurementConfig
from ao_shaping.gui.ccd.beam_quality.trend_buffer import CSV_HEADER, TrendBuffer


@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _dispose(qt_app, widget) -> None:
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()


def _scalars(**overrides) -> dict[str, float]:
    values = {
        "max": 120.0,
        "mean": 30.0,
        "std": 12.0,
        "cx": 8.0,
        "cy": 8.0,
        "sat_ratio": 0.0,
        "semi_major": 4.0,
        "semi_minor": 3.0,
        "sigma_x": 3.5,
        "sigma_y": 2.5,
        "angle_deg": 45.0,
        "ellipticity": 0.75,
        "sat_max": 0.0,
        "sat_events": 0.0,
    }
    values.update(overrides)
    return values


def _gaussian(
    size: int = 96,
    center: tuple[float, float] = (48.0, 48.0),
    sigma: float = 7.0,
    amplitude: float = 900.0,
) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    r2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    return amplitude * np.exp(-r2 / (2.0 * sigma**2))


# ------------------------------------------------------------------ A2 口径标签
def test_radius_method_labels_state_width_conventions(qt_app) -> None:
    """旧键公式冻结, 标签写明全宽/半宽口径; 新键是等价的另一半表述。"""
    from ao_shaping.gui.ccd.beam_quality.trend_widget import RADIUS_METHODS, TrendWidget

    methods = {key: (label, func) for key, label, func in RADIUS_METHODS}
    assert "全宽" in methods["fwhm"][0]
    assert "半宽" in methods["e2"][0]
    assert "半高半宽" in methods["fwhm_half"][0]
    assert "全宽" in methods["e2_full"][0]

    buffer = TrendBuffer()
    buffer.append(time.time(), _scalars(sigma_x=8.0, sigma_y=2.0))
    sample = buffer.records(None)[-1]
    assert methods["fwhm_half"][1](sample) == pytest.approx(
        methods["fwhm"][1](sample) / 2.0
    )
    assert methods["e2_full"][1](sample) == pytest.approx(
        methods["e2"][1](sample) * 2.0
    )

    widget = TrendWidget(buffer)
    try:
        labels = [
            widget._radius_method_combo.itemText(i)
            for i in range(widget._radius_method_combo.count())
        ]
        assert any("全宽" in text for text in labels)
        assert any("半宽" in text for text in labels)
    finally:
        _dispose(qt_app, widget)


def test_trend_csv_new_columns_and_nan_cells(qt_app, tmp_path) -> None:
    """CSV 追加 angle_deg/ellipticity/sat_max/sat_events; NaN 写空单元格。"""
    buffer = TrendBuffer()
    buffer.append(
        time.time(), _scalars(angle_deg=float("nan"), sat_max=0.5, sat_events=2.0)
    )
    target = buffer.export_csv(tmp_path / "trend.csv")
    with target.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    for key in ("angle_deg", "ellipticity", "sat_max", "sat_events"):
        assert key in CSV_HEADER
        assert key in rows[0]
    assert rows[0]["angle_deg"] == ""
    assert float(rows[0]["ellipticity"]) == pytest.approx(0.75)
    assert float(rows[0]["sat_max"]) == pytest.approx(0.5)
    assert float(rows[0]["sat_events"]) == pytest.approx(2.0)

    from ao_shaping.gui.ccd.beam_quality.trend_widget import TrendWidget

    widget = TrendWidget(buffer)
    try:
        written = widget.export_csv(tmp_path / "trend_notes.csv")
        assert written is not None
        lines = written.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("#"), "控件导出顶部带口径说明注释行"
        header_line = next(line for line in lines if not line.startswith("#"))
        assert header_line.split(",") == list(CSV_HEADER)
    finally:
        _dispose(qt_app, widget)


# ------------------------------------------------------------------ A3 椭圆形状子图
def test_ellipse_shape_view_instant_angle_and_ellipticity(qt_app) -> None:
    """方位角跨 ±90° 只画瞬时值不均值; 椭圆度取 b/a 右轴。"""
    from ao_shaping.gui.ccd.beam_quality.trend_widget import (
        VIEW_CONTENT_ELLIPSE_SHAPE,
        VIEW_CONTENT_ITEMS,
        TrendWidget,
    )

    buffer = TrendBuffer()
    buffer.append(
        time.time(),
        _scalars(angle_deg=89.0, semi_major=4.0, semi_minor=2.0, ellipticity=0.5),
    )
    buffer.append(
        time.time() + 0.1,
        _scalars(angle_deg=-89.0, semi_major=4.0, semi_minor=1.0, ellipticity=0.25),
    )
    widget = TrendWidget(buffer)
    try:
        widget.show()
        index = next(
            i
            for i, (key, _label) in enumerate(VIEW_CONTENT_ITEMS)
            if key == VIEW_CONTENT_ELLIPSE_SHAPE
        )
        widget._view_combo.setCurrentIndex(index)
        widget.update_buffer()
        widget.refresh()
        assert widget._shape_view.isVisible()
        assert not widget._ellipse_view.isVisible()
        angle_points = [p.y() for p in widget._angle_series.points()]
        assert angle_points == pytest.approx([89.0, -89.0]), "跨 ±90° 不做均值"
        ellipticity = [p.y() for p in widget._ellipticity_series.points()]
        assert ellipticity == pytest.approx([0.5, 0.25])
        assert widget._shape_axis_y_right.titleText() == "椭圆度 b/a"
    finally:
        _dispose(qt_app, widget)


# ------------------------------------------------------------------ A1 应用层单帧饱和
class _FakeSource:
    """最小假帧源: 依次吐出给定帧, 之后返回 None。"""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self.exposure_ms = 2.0
        self.fps = 30.0
        self.dropped_frames = 0

    def drain_latest(self):
        if not self._frames:
            return None
        return self._frames.pop(0), time.monotonic()


def test_poll_records_single_frame_saturation_under_averaging(qt_app) -> None:
    """两帧平均稀释 sat_ratio, 趋势采样仍带 sat_max=1 与饱和事件计数。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    try:
        saturated = np.full((32, 32), 255, dtype=np.uint8)
        clean = np.zeros((32, 32), dtype=np.uint8)
        window._source = _FakeSource([saturated, clean])
        window._last_source_desc = "合成测试源"
        window._avg_spin.setValue(2)

        window._last_append_ts = 0.0
        window._on_poll()
        window._last_append_ts = 0.0
        window._on_poll()
        samples = window._buffer.records(None)
        assert len(samples) == 2
        assert samples[0].sat_ratio == pytest.approx(1.0)
        assert samples[0].sat_max == pytest.approx(1.0)
        assert samples[-1].sat_ratio < 1.0, "平均后饱和占比被稀释"
        assert samples[-1].sat_max == pytest.approx(1.0), "单帧峰值仍报饱和"
        assert samples[-1].sat_events == pytest.approx(1.0)
    finally:
        window._source = None
        _dispose(qt_app, window)


# ------------------------------------------------------------------ A4 离线测量接线
def test_offline_load_default_and_dark_config(qt_app, tmp_path) -> None:
    """离线加载默认与实时口径一致; 启用暗场先减暗帧, 背景来源与 px/μm 并列显示。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    img = _gaussian()
    dark = np.full_like(img, 5.0)
    raw_path = tmp_path / "frame.npy"
    np.save(raw_path, img + dark)

    window = BeamQualityApp()
    try:
        metrics = window.load_offline_image(raw_path)
        assert metrics is not None
        reference = analyze_frame(img + dark)
        assert metrics.cx == pytest.approx(reference.cx, abs=1e-6)
        assert window._last_metrics is metrics
        assert "帧内中值" in window._info_values["background"].text()
        scale_text = window._info_values["scale"].text()
        assert "px" in scale_text and "μm" not in scale_text
        assert window._info_values["exposure"].text() == "— (离线文件)"

        window._measurement_config = MeasurementConfig(
            pixel_pitch_um=2.2, use_dark=True, dark_frame=dark, dark_source="合成暗场"
        )
        dark_metrics = window.load_offline_image(raw_path)
        assert dark_metrics is not None
        expected = analyze_frame(img, background=0.0)
        assert dark_metrics.cx == pytest.approx(expected.cx, abs=1e-6)
        assert "暗帧减除" in window._info_values["background"].text()
        assert "μm" in window._info_values["scale"].text()

        assert window.load_offline_image(tmp_path / "missing.npy") is None
        assert "离线图像分析失败" in window.statusBar().currentMessage()
    finally:
        _dispose(qt_app, window)


# ------------------------------------------------------------------ A5 当前结果导出接线
def test_export_result_json_csv_and_failure(qt_app, tmp_path) -> None:
    """控件导出当前结果到 tmp_path; 失败只改状态栏不崩 UI。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    try:
        assert window.export_result(tmp_path / "none.json") is None, (
            "无结果时不弹窗不写出"
        )

        np.save(tmp_path / "frame.npy", _gaussian())
        assert window.load_offline_image(tmp_path / "frame.npy") is not None

        json_path = window.export_result(tmp_path / "result.json")
        assert json_path is not None and json_path.is_file()
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert "半高" in payload["conventions"]["ellipse"]
        assert payload["background_source"]
        assert payload["timestamp_iso"]

        csv_path = window.export_result(tmp_path / "result.csv")
        assert csv_path is not None
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        assert float(rows[0]["semi_major_px"]) > 0.0

        assert window.export_result(tmp_path / "result.txt") is None, "不支持的后缀"

        blocked = tmp_path / "blocked.json"
        blocked.mkdir()
        assert window.export_result(blocked) is None
        assert "导出失败" in window.statusBar().currentMessage()
    finally:
        _dispose(qt_app, window)


# ------------------------------------------------------------------ A6 径向窗口接线
def test_radial_window_optional_and_handles_blank(qt_app, tmp_path) -> None:
    """独立径向窗口按需打开; 高斯帧给半高半径, 空白帧报失败而不异常。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp
    from ao_shaping.gui.ccd.beam_quality.radial_profile_widget import (
        RadialProfileWidget,
    )

    widget = RadialProfileWidget()
    try:
        profile = widget.update_frame(_gaussian(), (48.0, 48.0))
        assert profile is not None
        assert "半高半径" in widget._status.text()
        assert widget.update_frame(np.zeros((16, 16))) is None
        assert "不可用" in widget._status.text()
    finally:
        _dispose(qt_app, widget)

    window = BeamQualityApp()
    try:
        assert window._radial_window is None
        window._radial_btn.setChecked(True)
        assert window._radial_window is not None
        assert window._radial_window.isVisible()
        np.save(tmp_path / "frame.npy", _gaussian())
        assert window.load_offline_image(tmp_path / "frame.npy") is not None
        assert "半高半径" in window._radial_window._status.text()
        window._radial_btn.setChecked(False)
        assert not window._radial_window.isVisible()
    finally:
        if window._radial_window is not None:
            _dispose(qt_app, window._radial_window)
        _dispose(qt_app, window)
