"""光束质量分析 (PySide6) 的离线测试: 算法 / 缓冲 / 帧源 / 界面冒烟。

全部用例都不需要硬件: 分析是纯 numpy/scipy, 帧源用 :class:`SimBeamSource`,
界面在 ``QT_QPA_PLATFORM=offscreen`` 下实例化。
"""

from __future__ import annotations

import csv
import math
import os
import time

# 必须在任何 QApplication 之前设置: CI / 无显示环境下用离屏后端
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from scipy import ndimage

from ao_shaping.gui.ccd.beam_quality import frame_source as frame_source_module
from ao_shaping.gui.ccd.beam_quality.analyzer import (
    FWHM_TO_SIGMA,
    _background_estimate,
    _gaussian_1d_jac,
    _largest_component,
    analyze_frame,
    bin_2x2,
    gaussian_1d,
)
from ao_shaping.gui.ccd.beam_quality.frame_source import SimBeamSource
from ao_shaping.gui.ccd.beam_quality.trend_buffer import (
    CSV_HEADER,
    SCALAR_KEYS,
    TrendBuffer,
)


def _gaussian_frame(
    width: int = 260,
    height: int = 300,
    cx: float = 120.4,
    cy: float = 150.7,
    sigma_x: float = 18.0,
    sigma_y: float = 11.0,
    amplitude: float = 180.0,
    background: float = 5.0,
    angle_deg: float = 0.0,
    noise: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """合成 (可旋转的) 高斯光斑, 供算法用例使用。"""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    dx = xx - cx
    dy = yy - cy
    if angle_deg:
        phi = np.deg2rad(angle_deg)
        u = dx * np.cos(phi) + dy * np.sin(phi)
        v = -dx * np.sin(phi) + dy * np.cos(phi)
    else:
        u, v = dx, dy
    beam = amplitude * np.exp(
        -(u**2) / (2.0 * sigma_x**2) - (v**2) / (2.0 * sigma_y**2)
    )
    frame = background + beam
    if noise:
        frame = frame + np.random.default_rng(seed).normal(0.0, noise, size=frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------- 算法
def test_analyze_frame_centroid_and_gaussian() -> None:
    """质心误差 < 1 px, 椭圆轴长 < 10%, 高斯 sigma 回收 < 10%。"""
    sigma_x, sigma_y = 18.0, 11.0
    cx, cy = 120.4, 150.7
    img = _gaussian_frame(cx=cx, cy=cy, sigma_x=sigma_x, sigma_y=sigma_y, noise=0.8)

    metrics = analyze_frame(img)

    assert abs(metrics.cx - cx) < 1.0
    assert abs(metrics.cy - cy) < 1.0
    assert metrics.max_value == pytest.approx(185.0, abs=3.0)
    assert metrics.sat_ratio == 0.0
    assert metrics.ellipse is not None

    # 半高阈值下的全宽 = 2.3548 * sigma
    assert metrics.ellipse.fwhm_major == pytest.approx(
        FWHM_TO_SIGMA * sigma_x, rel=0.10
    )
    assert metrics.ellipse.fwhm_minor == pytest.approx(
        FWHM_TO_SIGMA * sigma_y, rel=0.10
    )
    assert abs(metrics.ellipse.angle_deg) < 3.0

    assert metrics.x_fit is not None
    assert metrics.y_fit is not None
    assert metrics.x_fit.sigma == pytest.approx(sigma_x, rel=0.10)
    assert metrics.y_fit.sigma == pytest.approx(sigma_y, rel=0.10)
    assert metrics.x_fit.center == pytest.approx(cx, abs=1.0)
    assert metrics.y_fit.center == pytest.approx(cy, abs=1.0)
    # 剖面长度等于图宽/图高
    assert metrics.x_profile.size == img.shape[1]
    assert metrics.y_profile.size == img.shape[0]


def test_analyze_frame_rotated_ellipse_angle() -> None:
    """旋转 30 度的高斯: 椭圆倾角应≈30 度, 长短轴对应旋转后的 sigma。"""
    angle = 30.0
    sigma_major, sigma_minor = 20.0, 10.0
    img = _gaussian_frame(sigma_x=sigma_major, sigma_y=sigma_minor, angle_deg=angle)

    metrics = analyze_frame(img)

    assert metrics.ellipse is not None
    assert metrics.ellipse.angle_deg == pytest.approx(angle, abs=5.0)
    assert metrics.ellipse.fwhm_major == pytest.approx(
        FWHM_TO_SIGMA * sigma_major, rel=0.10
    )
    assert metrics.ellipse.fwhm_minor == pytest.approx(
        FWHM_TO_SIGMA * sigma_minor, rel=0.10
    )


def test_analyze_frame_blank_and_saturated() -> None:
    """全黑帧不该抛异常; 全饱和帧的饱和占比为 1。"""
    blank = np.zeros((40, 50), dtype=np.uint8)
    metrics = analyze_frame(blank)
    assert metrics.ellipse is None
    assert np.isfinite(metrics.cx) and np.isfinite(metrics.cy)
    assert metrics.x_fit is None or np.isfinite(metrics.x_fit.sigma)

    saturated = np.full((32, 32), 255, dtype=np.uint8)
    assert analyze_frame(saturated).sat_ratio == pytest.approx(1.0)


def test_analyze_frame_rejects_empty_and_non_finite() -> None:
    """空画面 / NaN / Inf 都不能算出有意义的指标, 显式报错。"""
    with pytest.raises(ValueError, match="空画面"):
        analyze_frame(np.empty((0, 0), dtype=np.uint8))

    base = _gaussian_frame().astype(np.float64)
    for bad in (float("nan"), float("inf"), float("-inf")):
        img = base.copy()
        img[10, 10] = bad
        with pytest.raises(ValueError, match="NaN/Inf"):
            analyze_frame(img)


def test_saturation_threshold_uses_effective_full_scale() -> None:
    """高位深容器以生效满量程判饱和, None 保留原 255 阈值。"""
    img = np.zeros((20, 20), dtype=np.uint16)
    img[10, 10] = 3072

    physical_scale = analyze_frame(img, full_scale=4095.0)
    legacy_scale = analyze_frame(img, full_scale=None)
    old_ratio = float(np.count_nonzero(img >= 255) / img.size)

    assert physical_scale.sat_ratio == 0.0
    assert physical_scale.sat_threshold == 4095.0
    assert legacy_scale.sat_ratio == old_ratio
    assert legacy_scale.sat_threshold == 255.0


@pytest.mark.parametrize("invalid_scale", [0.0, -1.0, float("inf"), float("nan")])
def test_saturation_threshold_rejects_invalid_full_scale(
    invalid_scale: float,
) -> None:
    with pytest.raises(ValueError, match="full_scale"):
        analyze_frame(np.zeros((8, 8), dtype=np.uint8), full_scale=invalid_scale)


def test_four_center_methods_and_spread() -> None:
    """中心读数覆盖四法; 对称高斯趋于一致, 偏心光斑产生非零差值。"""
    yy, xx = np.mgrid[:96, :128]
    symmetric = 200.0 * np.exp(-((xx - 64.0) ** 2 + (yy - 48.0) ** 2) / 128.0)
    centered = analyze_frame(symmetric.astype(np.float64), full_scale=255.0)

    assert set(centered.centers) == {"centroid", "box_centroid", "ellipse", "peak"}
    assert centered.center_spread_px == pytest.approx(0.0, abs=0.2)

    displaced = _gaussian_frame(
        cx=116.0, cy=140.0, width=260, height=300, noise=0.8, seed=4
    )
    displaced_metrics = analyze_frame(displaced)
    assert displaced_metrics.center_spread_px is not None
    assert displaced_metrics.center_spread_px > 0.0


def test_analyze_frame_scalars_and_rescale() -> None:
    """趋势缓冲要的标量字段齐全; binning 后坐标可换算回原始像素。"""
    img = _gaussian_frame()
    metrics = analyze_frame(img)
    scalars = metrics.as_scalars()
    assert set(scalars) == set(SCALAR_KEYS)

    binned = bin_2x2(img)
    assert binned.shape == (img.shape[0] // 2, img.shape[1] // 2)
    raw_binned_metrics = analyze_frame(binned, full_scale=255.0)
    binned_metrics = raw_binned_metrics.rescaled(2.0)
    assert binned_metrics.sat_threshold == 255.0
    assert binned_metrics.centers.keys() == metrics.centers.keys()
    for method, center in metrics.centers.items():
        assert binned_metrics.centers[method] == pytest.approx(center, abs=1.5)
    assert binned_metrics.center_spread_px == pytest.approx(
        raw_binned_metrics.center_spread_px * 2.0
    )
    assert binned_metrics.cx == pytest.approx(metrics.cx, abs=1.5)
    assert binned_metrics.cy == pytest.approx(metrics.cy, abs=1.5)
    assert binned_metrics.pixel_scale == 2.0
    assert binned_metrics.width == img.shape[1]
    assert binned_metrics.ellipse is not None
    assert binned_metrics.ellipse.fwhm_major == pytest.approx(
        metrics.ellipse.fwhm_major, rel=0.10
    )


def test_analyze_frame_scalars_include_ellipse() -> None:
    """as_scalars 含椭圆半轴与高斯 σ; 无椭圆/无拟合时为 NaN。"""
    img = _gaussian_frame()
    scalars = analyze_frame(img).as_scalars()
    assert scalars["semi_major"] > 0.0
    assert scalars["semi_minor"] > 0.0
    assert scalars["sigma_x"] > 0.0
    assert scalars["sigma_y"] > 0.0

    blank_scalars = analyze_frame(np.zeros((40, 50), dtype=np.uint8)).as_scalars()
    assert np.isnan(blank_scalars["semi_major"])
    assert np.isnan(blank_scalars["semi_minor"])
    assert np.isnan(blank_scalars["sigma_x"])
    assert np.isnan(blank_scalars["sigma_y"])


def test_trend_buffer_ellipse_nan_and_values() -> None:
    """椭圆半轴经趋势缓冲 round-trip; 无椭圆 (NaN) 原样存入。"""
    buffer = TrendBuffer()
    sample = buffer.append(1.0, _fake_scalars(5.0, semi_major=12.0, semi_minor=8.0))
    assert sample is not None
    assert sample.semi_major == pytest.approx(12.0)
    assert sample.semi_minor == pytest.approx(8.0)

    sample_nan = buffer.append(2.0, _fake_scalars(6.0))
    assert sample_nan is not None
    assert np.isnan(sample_nan.semi_major)
    assert np.isnan(sample_nan.semi_minor)
    assert np.isnan(sample_nan.sigma_x)
    assert np.isnan(sample_nan.sigma_y)

    sample_sigma = buffer.append(
        3.0,
        _fake_scalars(7.0, semi_major=10.0, semi_minor=5.0, sigma_x=4.0, sigma_y=3.0),
    )
    assert sample_sigma is not None
    assert sample_sigma.sigma_x == pytest.approx(4.0)
    assert sample_sigma.sigma_y == pytest.approx(3.0)


# ------------------------------------------------------------------ 趋势图部件
def _single_sample_buffer(
    *,
    semi_major: float | None,
    semi_minor: float | None,
    sigma_x: float | None,
    sigma_y: float | None,
) -> TrendBuffer:
    """含一个样本的缓冲 (椭圆/高斯可选), 供趋势图口径用例使用。"""
    buffer = TrendBuffer()
    buffer.append(
        3.0,
        _fake_scalars(
            7.0,
            semi_major=semi_major,
            semi_minor=semi_minor,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
        ),
    )
    return buffer


def _radius_points(series) -> list[tuple[float, float]]:
    """把 QLineSeries 的点提成 (x, y) 列表 (y 为半径值)。"""
    return [(p.x(), p.y()) for p in series.points()]


def test_trend_widget_view_content_switching(qt_app) -> None:
    """「查看内容」下拉互斥切换亮度/椭圆/半径子图; 中心位置子图恒显。"""
    from ao_shaping.gui.ccd.beam_quality.trend_widget import (
        VIEW_CONTENT_BRIGHTNESS,
        VIEW_CONTENT_ELLIPSE,
        VIEW_CONTENT_ITEMS,
        VIEW_CONTENT_RADIUS,
        TrendWidget,
    )

    widget = TrendWidget()
    widget.show()
    qt_app.processEvents()
    assert widget.view_content == VIEW_CONTENT_BRIGHTNESS, "默认看亮度"
    assert widget._view.isVisible()
    assert not widget._ellipse_view.isVisible()
    assert not widget._radius_view.isVisible()
    assert widget._center_view.isVisible(), "中心位置子图恒显"

    # 切到椭圆两轴长度
    ellipse_index = next(
        i
        for i, (key, _label) in enumerate(VIEW_CONTENT_ITEMS)
        if key == VIEW_CONTENT_ELLIPSE
    )
    widget._view_combo.setCurrentIndex(ellipse_index)
    qt_app.processEvents()
    assert widget.view_content == VIEW_CONTENT_ELLIPSE
    assert not widget._view.isVisible()
    assert widget._ellipse_view.isVisible()
    assert widget._center_view.isVisible()

    # 切到光斑半径
    radius_index = next(
        i
        for i, (key, _label) in enumerate(VIEW_CONTENT_ITEMS)
        if key == VIEW_CONTENT_RADIUS
    )
    widget._view_combo.setCurrentIndex(radius_index)
    qt_app.processEvents()
    assert widget.view_content == VIEW_CONTENT_RADIUS
    assert not widget._view.isVisible()
    assert not widget._ellipse_view.isVisible()
    assert widget._radius_view.isVisible()
    assert widget._center_view.isVisible()
    assert widget._radius_method_combo.isEnabled(), "看半径时口径下拉可用"

    # 切回亮度
    widget._view_combo.setCurrentIndex(0)
    qt_app.processEvents()
    assert widget.view_content == VIEW_CONTENT_BRIGHTNESS
    assert widget._view.isVisible()
    assert not widget._radius_view.isVisible()
    assert not widget._radius_method_combo.isEnabled(), "不看半径时口径下拉禁用"
    widget.close()
    # close() 只隐藏不销毁；不显式 deleteLater 时顶层 TrendWidget 的
    # QChart/QChartView 树要等解释器退出才由 GC 析构，顺序错乱即触发
    # "shared QObject was deleted directly" + 堆损坏（分片 exit=139，
    # 2026-12-09 CI sweep 实测：用例全绿但进程崩溃退出）。
    widget.deleteLater()
    qt_app.processEvents()


def test_trend_widget_four_radius_methods(qt_app) -> None:
    """四种半径口径各自正确: 等效/半轴均值来自半轴, FWHM/1-e² 来自 σ。"""
    from ao_shaping.gui.ccd.beam_quality.trend_widget import (
        RADIUS_METHODS,
        TrendWidget,
    )

    buffer = _single_sample_buffer(
        semi_major=16.0, semi_minor=4.0, sigma_x=8.0, sigma_y=2.0
    )
    widget = TrendWidget(buffer)
    base = buffer.records(None)[-1]

    for key, _label, fn in RADIUS_METHODS:
        widget._radius_method_combo.setCurrentIndex(
            next(i for i, (k, _l, _f) in enumerate(RADIUS_METHODS) if k == key)
        )
        widget.update_buffer()  # 取窗内样本
        widget.refresh()
        expect = fn(base)
        points = _radius_points(widget._radius_series)
        assert points, f"口径 {key} 应有点"
        assert points[-1][1] == pytest.approx(expect), f"口径 {key} 半径不符"

    # 显式数值: 等效 √(16·4)=8; 半轴均值 10; FWHM 2.3548·5≈11.77; 1/e² 2·5=10
    for key, expected in (
        ("equiv", math.sqrt(16.0 * 4.0)),
        ("mean_axis", 0.5 * (16.0 + 4.0)),
        ("fwhm", FWHM_TO_SIGMA * 0.5 * (8.0 + 2.0)),
        ("e2", 2.0 * 0.5 * (8.0 + 2.0)),
    ):
        fn = next(f for k, _l, f in RADIUS_METHODS if k == key)
        assert fn(base) == pytest.approx(expected), f"口径 {key} 公式不符"
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()


def test_trend_widget_radius_skips_nan_points(qt_app) -> None:
    """无椭圆且无高斯的样本 → 半径点被跳过 (NaN 不画点)。"""
    from ao_shaping.gui.ccd.beam_quality.trend_widget import (
        RADIUS_METHODS,
        TrendWidget,
    )

    buffer = _single_sample_buffer(
        semi_major=None, semi_minor=None, sigma_x=None, sigma_y=None
    )
    widget = TrendWidget(buffer)
    widget._radius_method_combo.setCurrentIndex(0)  # 等效半径
    widget.update_buffer()
    widget.refresh()
    assert _radius_points(widget._radius_series) == []
    assert widget._radius_axis_y.min() == pytest.approx(0.0)
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()

    # 只有椭圆、无高斯: 椭圆口径有点, 高斯口径该点被跳过
    ellipse_buffer = _single_sample_buffer(
        semi_major=10.0, semi_minor=5.0, sigma_x=None, sigma_y=None
    )
    ellipse_widget = TrendWidget(ellipse_buffer)
    ellipse_widget._radius_method_combo.setCurrentIndex(0)
    ellipse_widget.update_buffer()
    ellipse_widget.refresh()
    assert _radius_points(ellipse_widget._radius_series) != []
    fwhm_index = next(i for i, (k, _l, _f) in enumerate(RADIUS_METHODS) if k == "fwhm")
    ellipse_widget._radius_method_combo.setCurrentIndex(fwhm_index)
    ellipse_widget.update_buffer()
    ellipse_widget.refresh()
    assert _radius_points(ellipse_widget._radius_series) == []
    ellipse_widget.close()
    ellipse_widget.deleteLater()
    qt_app.processEvents()


def test_analyze_frame_center_methods() -> None:
    """中心口径可选: 椭圆拟合中心 (默认) / 质心 / 框内质心 / 峰值, 未知键报错。"""
    cx, cy = 120.4, 150.7
    img = _gaussian_frame(cx=cx, cy=cy, sigma_x=18.0, sigma_y=11.0, noise=0.8)

    default_metrics = analyze_frame(img)  # 默认 = 椭圆拟合中心
    assert default_metrics.ellipse is not None
    assert default_metrics.cx == pytest.approx(
        default_metrics.ellipse.center[0], abs=1e-6
    )
    assert default_metrics.cy == pytest.approx(
        default_metrics.ellipse.center[1], abs=1e-6
    )

    centroid_metrics = analyze_frame(img, center_method="centroid")
    assert centroid_metrics.cx == pytest.approx(cx, abs=1.0)
    assert centroid_metrics.cy == pytest.approx(cy, abs=1.0)

    # 椭圆口径: 中心取包围椭圆中心 (与质心接近但口径不同)
    ellipse_metrics = analyze_frame(img, center_method="ellipse")
    assert ellipse_metrics.ellipse is not None
    assert ellipse_metrics.cx == pytest.approx(
        ellipse_metrics.ellipse.center[0], abs=1e-6
    )
    assert ellipse_metrics.cy == pytest.approx(
        ellipse_metrics.ellipse.center[1], abs=1e-6
    )

    # 框内质心: 落在半高最大连通域的外接框内
    box_metrics = analyze_frame(img, center_method="box_centroid")
    bg = float(np.median(img))
    level = bg + 0.5 * (float(img.max()) - bg)
    labels, count = ndimage.label(img > level)
    assert count > 0
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    ys, xs = np.nonzero(labels == int(np.argmax(sizes)))
    assert xs.min() <= box_metrics.cx <= xs.max() + 1
    assert ys.min() <= box_metrics.cy <= ys.max() + 1

    # 峰值口径: 中心取全局 argmax
    peak_metrics = analyze_frame(img, center_method="peak")
    peak_row, peak_col = np.unravel_index(int(np.argmax(img)), img.shape)
    assert peak_metrics.cx == pytest.approx(float(peak_col), abs=1e-6)
    assert peak_metrics.cy == pytest.approx(float(peak_row), abs=1e-6)

    # 剖面都过各自口径的中心 (x_profile 长度仍为图宽)
    assert default_metrics.x_profile.size == img.shape[1]
    assert centroid_metrics.x_profile.size == img.shape[1]
    assert ellipse_metrics.x_profile.size == img.shape[1]
    assert box_metrics.x_profile.size == img.shape[1]
    assert peak_metrics.x_profile.size == img.shape[1]

    # 未知键必须抛 ValueError, 不静默回退
    with pytest.raises(ValueError):
        analyze_frame(img, center_method="nope")


def test_analyze_frame_center_ellipse_falls_back_when_blank() -> None:
    """全黑帧没有椭圆: 椭圆口径回退质心, 不抛异常。"""
    blank = np.zeros((40, 50), dtype=np.uint8)
    metrics = analyze_frame(blank, center_method="ellipse")
    assert metrics.ellipse is None
    assert np.isfinite(metrics.cx) and np.isfinite(metrics.cy)


# ------------------------------------------------------------------ 趋势缓冲
def _fake_scalars(
    value: float,
    *,
    semi_major: float | None = None,
    semi_minor: float | None = None,
    sigma_x: float | None = None,
    sigma_y: float | None = None,
) -> dict[str, float]:
    return {
        "max": value,
        "mean": value / 10.0,
        "std": 1.0,
        "cx": 100.0,
        "cy": 200.0,
        "sat_ratio": 0.0,
        # None 表示"无椭圆"→ NaN, 趋势图跳过该点
        "semi_major": float("nan") if semi_major is None else semi_major,
        "semi_minor": float("nan") if semi_minor is None else semi_minor,
        # None 表示"无高斯拟合"→ NaN
        "sigma_x": float("nan") if sigma_x is None else sigma_x,
        "sigma_y": float("nan") if sigma_y is None else sigma_y,
    }


def test_trend_buffer_append_pause_clear(tmp_path) -> None:
    buffer = TrendBuffer(maxlen=10)
    assert len(buffer) == 0

    for index in range(3):
        sample = buffer.append(1000.0 + index, _fake_scalars(10.0 * index))
        assert sample is not None
    assert len(buffer) == 3
    assert buffer.t0 == pytest.approx(1000.0)
    assert buffer.latest is not None and buffer.latest.max == pytest.approx(20.0)

    # 暂停: 不记录, 已有数据保留
    buffer.paused = True
    assert buffer.append(1003.0, _fake_scalars(99.0)) is None
    assert len(buffer) == 3
    buffer.paused = False
    assert buffer.append(1004.0, _fake_scalars(40.0)) is not None
    assert len(buffer) == 4

    # 时间窗 (相对最新样本); 1003 那一秒被暂停吞掉, 因此只剩 2.0 与 4.0
    recent = buffer.records(2.0)
    assert [round(buffer.relative_time(s), 1) for s in recent] == [2.0, 4.0]
    assert len(buffer.records(None)) == 4

    # 环形: maxlen 生效
    for index in range(20):
        buffer.append(2000.0 + index, _fake_scalars(float(index)))
    assert len(buffer) == 10

    buffer.clear()
    assert len(buffer) == 0
    assert buffer.t0 is None
    assert buffer.records(30.0) == []


def test_trend_buffer_export_csv(tmp_path) -> None:
    buffer = TrendBuffer()
    for index in range(5):
        buffer.append(
            time.time() + index * 0.1,
            _fake_scalars(
                float(index),
                semi_major=10.0 + index,
                semi_minor=4.0 + index,
                sigma_x=3.0 + index,
                sigma_y=2.0 + index,
            ),
        )

    target = tmp_path / "nested" / "trend.csv"
    written = buffer.export_csv(target)
    assert written == target and target.exists()

    with target.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == CSV_HEADER
    assert len(rows) == 6  # 表头 + 5 条
    assert len(rows[-1]) == len(CSV_HEADER)
    assert float(rows[-1][2]) == pytest.approx(4.0)  # max 列
    assert float(rows[-1][1]) == pytest.approx(0.4)  # t_rel_s 列
    assert float(rows[-1][8]) == pytest.approx(14.0)  # semi_major 列
    assert float(rows[-1][9]) == pytest.approx(8.0)  # semi_minor 列
    assert float(rows[-1][10]) == pytest.approx(7.0)  # sigma_x 列
    assert float(rows[-1][11]) == pytest.approx(6.0)  # sigma_y 列


# -------------------------------------------------------------------- 帧源
def test_sim_source_produces_frames_within_two_seconds() -> None:
    source = SimBeamSource(width=160, height=120, fps=40.0, seed=1)
    assert source.is_running is False
    source.start()
    try:
        frame = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and frame is None:
            frame = source.drain_latest()
            time.sleep(0.005)
        assert frame is not None, "2 秒内没有拿到仿真帧"
        img, timestamp = frame
        assert img.shape == (120, 160)
        assert img.dtype == np.uint8
        assert isinstance(timestamp, float)
        assert source.is_running is True
        # 再取几帧以让帧率 EMA 收敛
        for _ in range(50):
            source.drain_latest()
            time.sleep(0.005)
        assert source.fps > 1.0
    finally:
        source.stop()
    assert source.is_running is False
    # 幂等
    source.stop()


def test_miicam_import_is_lazy() -> None:
    """MIICamera 不得在 frame_source 模块导入期被拉进来 (无 SDK 机器也要能导入)。"""
    assert "frame_source" in frame_source_module.__name__
    assert not hasattr(frame_source_module, "MIICamera")
    assert frame_source_module.MIICamFrameSource is not None
    # 构造函数不碰相机: 只记录参数
    source = frame_source_module.MIICamFrameSource(cam_id=3, exposure_ms=5.0)
    assert source.is_running is False
    assert source.exposure_ms == pytest.approx(5.0)
    assert source.cam_id == 3
    assert source.drain_latest() is None
    source.stop()  # 未打开时 stop 必须幂等且不抛


# ---------------------------------------------------------------- 界面冒烟
@pytest.fixture(scope="module")
def qt_app():
    """离屏 QApplication (一个进程只能有一个)。"""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_app_scope_hint_is_read_only_and_distinguishes_model_page(qt_app) -> None:
    """诊断页说明阈值和页面边界, 冷启动不打开任何信号源。

    2026-11-20 版面整理: 这段口径不再常驻四行文字 (会挤掉读数), 改由左栏底部的
    ⓘ 图标承载 —— 事实一条不少, 只是搬到 tooltip / 无障碍描述上。因此断言改到
    新的承载处: 三句话仍然必须写在那里, 图标必须是"只有图标、没有常驻文字"。
    """
    from ao_shaping.gui.ccd.beam_quality.app import (
        CENTER_SPREAD_TOOLTIP,
        INFO_ROWS,
        BeamQualityApp,
    )

    window = BeamQualityApp()
    tooltip = window._scope_hint.toolTip()
    description = window._scope_hint.accessibleDescription()
    for text in (tooltip, description):
        assert "饱和占比按帧的生效满量程统计" in text
        assert "MONO12 为 4095" in text
        assert "帧未带位深注记时回退 dtype" in text
        assert "迁移学习闭环整形页" in text
    assert ("center_spread", "四法定心差") in INFO_ROWS
    assert window._info_values["center_spread"].toolTip() == CENTER_SPREAD_TOOLTIP
    assert "最大两两欧氏距离" in CENTER_SPREAD_TOOLTIP
    assert "2026-11-23" in CENTER_SPREAD_TOOLTIP
    # 只有图标: 常驻文字为空 (说明按需悬停查看), 但图标存在且可被读屏软件识别
    assert window._scope_hint.text() == ""
    assert not window._scope_hint.icon().isNull()
    assert window._scope_hint.accessibleName()
    assert window._source is None
    assert not window._snapshot_btn.isEnabled()
    # 开窗参数非法时拒绝打开帧源, 状态栏给出原因 (不静默截断)
    window._roi_enable.setChecked(True)
    window._roi_width_spin.setRange(0, 10000)  # 突破 spin 下限制造非法值
    window._roi_width_spin.setValue(0)
    window.open_source()
    qt_app.processEvents()
    assert window._source is None
    assert not window._busy
    assert "开窗参数非法" in window.statusBar().currentMessage()
    window.close()


def test_scope_hint_opens_with_mouse_and_keyboard(qt_app, monkeypatch) -> None:
    """分析口径不再只依赖悬停: 鼠标点击与空格激活都能读到同一说明。"""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox

    from ao_shaping.gui.ccd.beam_quality.app import (
        SCOPE_HINT_TEXT,
        BeamQualityApp,
    )

    calls: list[tuple[object, str, str]] = []

    def _fake_information(parent: object, title: str, text: str) -> None:
        calls.append((parent, title, text))

    monkeypatch.setattr(QMessageBox, "information", _fake_information)
    window = BeamQualityApp()
    try:
        window.show()
        qt_app.processEvents()
        QTest.mouseClick(
            window._scope_hint,
            Qt.MouseButton.LeftButton,
            pos=window._scope_hint.rect().center(),
        )
        window._scope_hint.setFocus()
        QTest.keyClick(window._scope_hint, Qt.Key.Key_Space)
        assert len(calls) == 2
        for parent, title, text in calls:
            assert parent is window
            assert title == "分析口径"
            assert text == SCOPE_HINT_TEXT
    finally:
        window.close()


def test_left_control_scroll_is_keyboard_scrollable(qt_app) -> None:
    """狭窄高度下, 焦点可进入左栏并用 PageDown 到达被裁掉的控件。"""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    try:
        window.show()
        window._left_scroll.setFixedHeight(220)
        qt_app.processEvents()
        scroll_bar = window._left_scroll.verticalScrollBar()
        assert scroll_bar.maximum() > 0
        scroll_bar.setValue(0)
        window._left_scroll.setFocus()
        qt_app.processEvents()
        assert window._left_scroll.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert window._left_scroll.hasFocus()
        QTest.keyClick(window._left_scroll, Qt.Key.Key_PageDown)
        qt_app.processEvents()
        assert scroll_bar.value() > 0
    finally:
        window.close()


def test_app_smoke_with_sim_source(qt_app) -> None:
    """离屏实例化主窗口 + 仿真源跑一会儿 + 关闭不崩、不留运行中的源。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp, SOURCE_KINDS

    window = BeamQualityApp()
    window.show()
    kinds = [kind for _label, kind in SOURCE_KINDS]
    window._source_combo.setCurrentIndex(kinds.index("sim"))
    # 开窗只在关闭态可配置; 勾选后仿真源按请求尺寸生成帧, 状态栏报告生效值
    assert window._capture_btn.isEnabled()
    window._roi_enable.setChecked(True)
    window._roi_width_spin.setValue(320)
    window._roi_height_spin.setValue(240)
    window.open_source()
    # open_source 是异步的 (后台线程执行硬件打开), 泵事件等 done 回调落地
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and window._source is None:
        qt_app.processEvents()
        time.sleep(0.01)
    assert window._source is not None
    assert not window._capture_btn.isEnabled()
    assert "生效开窗 320×240 (中心 160,120)" in window.statusBar().currentMessage()

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and window._processed == 0:
        qt_app.processEvents()
        time.sleep(0.01)
    assert window._processed > 0, "3 秒内界面没有处理任何一帧"
    assert window._last_metrics is not None
    assert window._snapshot_btn.isEnabled()

    # 读数每 ~1 s 刷新一次 (_update_stats); 等到第一次刷新再断言
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and window._ui_fps == 0.0:
        qt_app.processEvents()
        time.sleep(0.01)
    # 读数写进 "信息" 网格的数值列 (不再是 "分辨率: --" 整段文字);
    # 1 帧平均且未开自动曝光 → 补充说明行收起。
    assert window._info_values["resolution"].text() != "—"
    assert window._info_label.isHidden()
    stats = window._stats_label.text()
    assert "已处理" in stats and "UI" in stats and "fps" in stats

    # 趋势缓冲在同一段时间里也应收到样本 (10 Hz 节流)
    assert len(window._buffer) > 0
    window._trend.update_buffer()
    window._trend.refresh()

    window.close_source()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and window._busy:
        qt_app.processEvents()
        time.sleep(0.01)
    assert not window._busy
    assert window._source is None
    assert not window._snapshot_btn.isEnabled()
    assert window._capture_btn.isEnabled()
    window.close()
    qt_app.processEvents()


def test_close_source_reports_stop_failure(qt_app) -> None:
    """界面断开与设备停止成功是两件事; 后者失败时必须明确反馈。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    class _FailingStopSource:
        def stop(self) -> None:
            raise RuntimeError("模拟停止失败")

    window = BeamQualityApp()
    try:
        window._source = _FailingStopSource()
        window._set_controls_enabled(True)
        window.close_source()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and window._busy:
            qt_app.processEvents()
            time.sleep(0.01)
        assert not window._busy
        message = window.statusBar().currentMessage()
        assert "界面已断开" in message
        assert "停止帧源失败" in message
        assert "模拟停止失败" in message
        assert "请检查设备状态" in message
    finally:
        window.close()


def test_app_center_method_combo_default_and_change(qt_app) -> None:
    """中心计算下拉框默认质心; 切换口径立即重析当前帧并刷新准线。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp, SOURCE_KINDS
    from ao_shaping.gui.ccd.beam_quality.analyzer import (
        CENTER_METHODS,
        DEFAULT_CENTER_METHOD,
    )

    window = BeamQualityApp()
    window.show()

    # 下拉框项与 CENTER_METHODS 一一对应, 默认选中质心
    assert window._center_method_combo.count() == len(CENTER_METHODS)
    default_index = next(
        i
        for i, (key, _label) in enumerate(CENTER_METHODS)
        if key == DEFAULT_CENTER_METHOD
    )
    assert window._center_method_combo.currentIndex() == default_index
    assert window._center_method == DEFAULT_CENTER_METHOD

    # 开仿真源, 等分析出第一帧
    kinds = [kind for _label, kind in SOURCE_KINDS]
    window._source_combo.setCurrentIndex(kinds.index("sim"))
    window.open_source()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and window._source is None:
        qt_app.processEvents()
        time.sleep(0.01)
    assert window._source is not None
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and window._last_metrics is None:
        qt_app.processEvents()
        time.sleep(0.01)
    assert window._last_metrics is not None

    # 切到峰值口径: 键更新且重析出可用结果
    peak_index = next(
        i for i, (key, _label) in enumerate(CENTER_METHODS) if key == "peak"
    )
    window._center_method_combo.setCurrentIndex(peak_index)
    qt_app.processEvents()
    assert window._center_method == "peak"
    assert window._last_metrics is not None

    window.close()
    qt_app.processEvents()


def test_apply_orientation_swap_and_mirror() -> None:
    """交换 X/Y 再镜像: 坐标按变换后的画面重排, 全关时原样返回不拷贝。"""
    from ao_shaping.gui.ccd.beam_quality.analyzer import apply_orientation

    img = np.arange(6, dtype=np.float32).reshape(2, 3)  # [[0,1,2],[3,4,5]]
    assert apply_orientation(img, False, False, False) is img

    swapped = apply_orientation(img, True, False, False)
    assert swapped.shape == (3, 2)
    # 转置: 旧的第 0 行变成新的第 0 列
    np.testing.assert_array_equal(swapped[:, 0], img[0])

    np.testing.assert_array_equal(
        apply_orientation(img, False, True, False), img[:, ::-1]
    )
    np.testing.assert_array_equal(
        apply_orientation(img, False, False, True), img[::-1]
    )
    # 镜像按变换后的画面含义: 先转置, 再沿新的列/行翻转
    both = apply_orientation(img, True, True, True)
    np.testing.assert_array_equal(both, np.rot90(img, 2).T)
    assert both.flags["C_CONTIGUOUS"]


def test_app_orientation_switches_move_readings(qt_app) -> None:
    """交换 X/Y 后读数的 cx/cy 互换, X/Y 剖面也互换; 镜像让坐标反向。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    img = _gaussian_frame(width=200, height=140, cx=60.0, cy=100.0, noise=0.0)
    window._last_view = img
    window._last_frame = img

    base = window._analyze(window._orient(img))
    assert base is not None
    assert base.cx < base.cy  # 光斑偏左偏下

    window._swap_xy_check.setChecked(True)
    qt_app.processEvents()
    assert window._swap_xy is True
    swapped = window._last_metrics
    assert swapped is not None
    # 分析在转置后的画面上完成: 新 cx 是旧的 cy
    assert swapped.cx == pytest.approx(base.cy, abs=0.5)
    assert swapped.cy == pytest.approx(base.cx, abs=0.5)
    np.testing.assert_allclose(swapped.x_profile, base.y_profile, rtol=1e-5)
    np.testing.assert_allclose(swapped.y_profile, base.x_profile, rtol=1e-5)

    window._mirror_x_check.setChecked(True)
    qt_app.processEvents()
    assert window._mirror_x is True
    mirrored = window._last_metrics
    assert mirrored is not None
    # 交换后横向长度 = 原图高 140, X 镜像后 cx 关于中线对称
    assert mirrored.cx == pytest.approx(140.0 - 1.0 - swapped.cx, abs=0.6)
    assert mirrored.cy == pytest.approx(swapped.cy, abs=0.5)

    # 全部关回去: 读数回到未纠正的画面
    window._swap_xy_check.setChecked(False)
    window._mirror_x_check.setChecked(False)
    qt_app.processEvents()
    restored = window._last_metrics
    assert restored is not None
    assert restored.cx == pytest.approx(base.cx, abs=0.5)
    assert restored.cy == pytest.approx(base.cy, abs=0.5)

    window.close()
    qt_app.processEvents()


def test_apply_exposure_does_not_block_ui_thread(qt_app) -> None:
    """应用曝光必须在后台线程执行 (实验系统 MiiCam 改曝光 ~10s),
    同步调用会把整个窗口冻住 (2026-10-31 实验系统实测)。"""
    import threading

    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    gate = threading.Event()

    class _SlowSource:
        is_running = True
        fps = 1.0
        exposure_ms = 20.0
        last_frame_info = None

        def set_exposure_ms(self, ms: float) -> float:
            gate.wait(5.0)  # 模拟硬件阻塞
            return ms

    window._source = _SlowSource()  # type: ignore[assignment]
    window._exposure_spin.setValue(5.0)

    t0 = time.monotonic()
    window.apply_exposure()
    assert time.monotonic() - t0 < 0.5, "apply_exposure 必须立即返回"
    assert window._busy

    gate.set()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and window._busy:
        qt_app.processEvents()
        time.sleep(0.01)
    assert not window._busy, "后台任务应在放行后完成"
    assert window._exposure_spin.value() == 5.0
    window._source = None
    window.close()


# ------------------------------------------------- 通用相机帧源 (注入假后端)
class _FakeBackend:
    """假 BaseCamera: 记录 open/start/close, ``start_stream`` 里立刻推 2 帧。"""

    def __init__(self) -> None:
        self.opened = False
        self.closed = False
        self.streaming = False
        self.exposure_ms = 20.0
        self.exposure_requests: list[float] = []
        self.frames_pushed = 0
        self.last_frame_info = None

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def start_stream(self, on_frame) -> None:
        self.streaming = True
        for value in (7, 9):
            self.frames_pushed += 1
            on_frame(np.full((4, 4), value, dtype=np.uint8))

    def stop_stream(self) -> None:
        self.streaming = False

    def set_exposure_ms(self, ms: float) -> float:
        self.exposure_requests.append(float(ms))
        self.exposure_ms = float(ms)
        return self.exposure_ms

    def get_exposure_time_ms(self) -> float:
        return self.exposure_ms


def test_camera_frame_source_uses_injected_backend() -> None:
    """构造不碰硬件; start 走 open→start_stream, 信箱只留最新帧, stop 关闭设备。"""
    from ao_shaping.gui.ccd.beam_quality.frame_source import CameraFrameSource

    backend = _FakeBackend()
    source = CameraFrameSource(
        camera_type="daheng", cam_id=2, exposure_ms=3.0, camera=backend
    )
    assert source.is_running is False
    assert backend.opened is False, "构造期不得打开设备"

    forwarded: list[tuple[int, int]] = []
    source.start(on_frame=lambda img, _ts: forwarded.append(img.shape))
    try:
        assert backend.opened and backend.streaming
        assert source.is_running is True
        assert forwarded == [(4, 4), (4, 4)], "on_frame 必须逐帧转发"

        drained = source.drain_latest()
        assert drained is not None
        img, _ts = drained
        assert int(img[0, 0]) == 9, "信箱只保留最新帧"
        assert source.drain_latest() is None

        assert source.set_exposure_ms(5.5) == pytest.approx(5.5)
        assert backend.exposure_requests == pytest.approx([5.5])
        assert source.exposure_ms == pytest.approx(5.5)
    finally:
        source.stop()

    assert source.is_running is False
    assert backend.closed is True
    assert backend.streaming is False
    source.stop()  # 幂等


def test_camera_frame_source_closes_backend_when_stream_start_fails() -> None:
    """起流失败必须先把设备关掉再抛, 否则下一次 open 会撞 REPEAT_OPENED。"""
    from ao_shaping.gui.ccd.beam_quality.frame_source import CameraFrameSource

    class _BadStream(_FakeBackend):
        def start_stream(self, on_frame) -> None:
            raise RuntimeError("no frames")

    backend = _BadStream()
    source = CameraFrameSource(camera_type="daheng", camera=backend)
    with pytest.raises(RuntimeError):
        source.start()
    assert source.is_running is False
    assert backend.closed is True


def test_camera_frame_source_keeps_backward_compatible_alias() -> None:
    from ao_shaping.gui.ccd.beam_quality.frame_source import (
        CameraFrameSource,
        MIICamFrameSource,
    )

    assert MIICamFrameSource is CameraFrameSource


# ------------------------------------------------ 界面接线: 自动曝光 / 多帧平均
class _FakeExposureSource:
    """假帧源: 只提供界面用到的属性, ``set_exposure_ms`` 立即生效。"""

    is_running = True
    fps = 50.0
    last_frame_info = None

    def __init__(self, exposure_ms: float = 20.0) -> None:
        self.exposure_ms = float(exposure_ms)
        self.requests: list[float] = []

    def set_exposure_ms(self, ms: float) -> float:
        self.requests.append(float(ms))
        self.exposure_ms = float(ms)
        return self.exposure_ms

    def drain_latest(self):
        return None


def _pump_until(qt_app, predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qt_app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_auto_exposure_tick_pushes_exposure_toward_target(qt_app) -> None:
    """帧最大值 100、目标 200、曝光 20ms → 一步翻倍到 40ms (后台作业执行)。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    source = _FakeExposureSource(exposure_ms=20.0)
    window._source = source  # type: ignore[assignment]
    window._auto_check.setChecked(True)
    window._auto_timer.stop()  # 只手动触发一次 tick, 免得泵事件时定时器又推一步
    window._auto_stat_combo.setCurrentIndex(0)  # 最大值
    window._auto_target_spin.setValue(200.0)
    window._last_frame = np.full((8, 8), 100, dtype=np.uint8)
    window._last_frame_ts = time.monotonic()

    window._on_auto_exposure_tick()
    assert _pump_until(qt_app, lambda: not window._busy), "曝光作业应完成"
    assert source.requests == pytest.approx([40.0])
    assert source.exposure_ms == pytest.approx(40.0)
    assert "自动曝光" in window._auto_hint

    window._source = None
    window.close()


def test_auto_exposure_tick_noop_when_converged(qt_app) -> None:
    """已在容差带内不动相机 —— 每次改曝光都要重拉流, 不能空转。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    source = _FakeExposureSource(exposure_ms=20.0)
    window._source = source  # type: ignore[assignment]
    window._auto_check.setChecked(True)
    window._auto_timer.stop()
    window._auto_target_spin.setValue(200.0)
    window._last_frame = np.full((8, 8), 201, dtype=np.uint8)
    window._last_frame_ts = time.monotonic()

    window._on_auto_exposure_tick()
    qt_app.processEvents()
    assert source.requests == []
    assert not window._busy
    assert "已收敛" in window._auto_hint

    window._source = None
    window.close()


def test_auto_exposure_tick_ignores_frames_from_old_exposure(qt_app) -> None:
    """比上次改曝光更早拍到的帧不作反馈。

    实验系统实测: 拿旧曝光下的画面当反馈, 闭环会一步步把曝光推到上限
    (2026-11-01: 最大值≈90 时曝光被推到 10 s)。
    """
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    source = _FakeExposureSource(exposure_ms=20.0)
    window._source = source  # type: ignore[assignment]
    window._auto_check.setChecked(True)
    window._auto_timer.stop()
    window._auto_target_spin.setValue(200.0)
    window._last_frame = np.full((8, 8), 100, dtype=np.uint8)
    window._last_frame_ts = 100.0
    window._exposure_applied_at = 200.0  # 该帧比曝光切换更早

    window._on_auto_exposure_tick()
    qt_app.processEvents()
    assert source.requests == [], "旧曝光下的帧不能驱动闭环"

    # 来了一张曝光切换之后的帧 → 恢复动作
    window._last_frame_ts = 200.5
    window._on_auto_exposure_tick()
    assert _pump_until(qt_app, lambda: not window._busy)
    assert source.requests == pytest.approx([40.0])

    window._source = None
    window.close()


def test_exposure_change_clears_average_window(qt_app) -> None:
    """改曝光后必清平均窗口: 两个曝光下的帧不能平均成一个亮度。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    source = _FakeExposureSource(exposure_ms=20.0)
    window._source = source  # type: ignore[assignment]
    window._avg_spin.setValue(3)
    window._averager.push(np.full((4, 4), 5, dtype=np.uint8))
    window._last_view = np.zeros((4, 4), dtype=np.float32)
    window._exposure_spin.setValue(30.0)

    window.apply_exposure()
    assert _pump_until(qt_app, lambda: not window._busy)
    assert window._averager.size == 3
    assert window._averager.filled == 0, "旧曝光下的帧必须丢掉"
    assert window._last_view is None
    assert window._exposure_applied_at > 0.0

    window._source = None
    window.close()


def test_average_spin_rebuilds_averager(qt_app) -> None:
    """平均帧数改变 → 滚动窗口重建, 旧历史作废。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    window._avg_spin.setValue(4)
    assert window._averager.size == 4
    window._averager.push(np.full((4, 4), 3, dtype=np.uint8))
    assert window._averager.filled == 1

    window._avg_spin.setValue(1)
    assert window._averager.size == 1
    assert window._averager.filled == 0
    window.close()


def test_poll_uses_averaged_frame_for_analysis(qt_app) -> None:
    """多帧平均后的画面既用于显示, 也用于分析/自动曝光反馈。"""
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()

    class _OneShotSource(_FakeExposureSource):
        def __init__(self) -> None:
            super().__init__()
            self.pending = np.full((32, 32), 40, dtype=np.uint8)

        def drain_latest(self):
            frame, self.pending = self.pending, None
            return None if frame is None else (frame, time.time())

    window._source = _OneShotSource()  # type: ignore[assignment]
    window._avg_spin.setValue(2)  # 窗口未攒满 → 均值 = 当前帧
    window._on_poll()
    assert window._last_view is not None
    assert window._last_view.shape == (32, 32)
    assert window._processed == 1

    window._source = None
    window.close()


def test_hidden_page_stops_redraw_but_keeps_trend(qt_app, monkeypatch) -> None:
    """页 0 隐藏后: 分析降到 1 Hz、不重绘视频/剖面/读数, 趋势缓冲仍连续。"""
    from ao_shaping.gui.ccd.beam_quality.analyzer import FrameMetrics
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    class _ThreeFrameSource:
        fps = 30.0
        exposure_ms = 5.0
        dropped_frames = 0

        def __init__(self) -> None:
            self.pending = [
                np.full((8, 8), value, dtype=np.uint8) for value in (20, 30, 40)
            ]

        def drain_latest(self) -> tuple[np.ndarray, float] | None:
            if not self.pending:
                return None
            return self.pending.pop(0), time.time()

        def stop(self) -> None:
            return None

    metrics = FrameMetrics(
        max_value=100.0,
        mean_value=30.0,
        std_value=5.0,
        sat_ratio=0.0,
        cx=4.0,
        cy=4.0,
        ellipse=None,
        x_profile=np.zeros(8),
        y_profile=np.zeros(8),
        width=8,
        height=8,
    )
    calls = {"analyze": 0, "video": 0, "profile": 0, "spread": 0, "stats": 0}

    def _analyze(_img: np.ndarray) -> FrameMetrics:
        calls["analyze"] += 1
        return metrics

    window = BeamQualityApp()
    window.show()
    qt_app.processEvents()
    assert window._poll_timer.interval() == BeamQualityApp.POLL_INTERVAL_MS

    monkeypatch.setattr(window, "_analyze", _analyze)
    monkeypatch.setattr(
        window._video, "set_frame", lambda *_a: calls.update(video=calls["video"] + 1)
    )
    monkeypatch.setattr(
        window._profile,
        "update_metrics",
        lambda *_a: calls.update(profile=calls["profile"] + 1),
    )
    monkeypatch.setattr(
        window,
        "_update_center_spread",
        lambda *_a: calls.update(spread=calls["spread"] + 1),
    )
    monkeypatch.setattr(
        window, "_update_stats", lambda *_a: calls.update(stats=calls["stats"] + 1)
    )

    window._source = _ThreeFrameSource()  # type: ignore[assignment]
    window._poll_timer.start()
    window._trend_timer.start()
    window.set_render_active(False)
    assert not window._render_active
    assert window._poll_timer.interval() == BeamQualityApp.HIDDEN_POLL_INTERVAL_MS
    assert window._poll_timer.isActive()
    assert not window._trend_timer.isActive()
    assert not window._auto_timer.isActive()

    for _ in range(2):
        window._last_append_ts = 0.0
        window._on_poll()
    assert calls["analyze"] == 2
    assert calls["video"] == calls["profile"] == 0
    assert calls["spread"] == calls["stats"] == 0
    assert len(window._buffer) == 2, "隐藏页仍需写趋势缓冲, 否则回页 0 会断线"

    window.set_render_active(True)
    assert window._render_active
    assert window._poll_timer.interval() == BeamQualityApp.POLL_INTERVAL_MS
    assert window._poll_timer.isActive()
    assert window._trend_timer.isActive()
    window._last_append_ts = 0.0
    window._ui_fps_since = time.monotonic() - 2.0
    window._on_poll()
    assert calls["analyze"] == 3
    assert calls["video"] == calls["profile"] == calls["spread"] == calls["stats"] == 1
    assert len(window._buffer) == 3
    window.close()


def test_stacked_page_switch_toggles_render_gate(qt_app) -> None:
    """外壳 QStackedWidget 切页必须触发页 0 的 hide/showEvent 门控。"""
    from PySide6.QtWidgets import QStackedWidget, QWidget

    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    shell = QStackedWidget()
    page = BeamQualityApp()
    shell.addWidget(page)
    shell.addWidget(QWidget())
    shell.show()
    qt_app.processEvents()
    assert page._render_active

    shell.setCurrentIndex(1)
    qt_app.processEvents()
    assert not page._render_active
    assert page._poll_timer.interval() == BeamQualityApp.HIDDEN_POLL_INTERVAL_MS

    shell.setCurrentIndex(0)
    qt_app.processEvents()
    assert page._render_active
    assert page._poll_timer.interval() == BeamQualityApp.POLL_INTERVAL_MS
    shell.close()
    qt_app.processEvents()


def test_background_estimate_strides_large_frames() -> None:
    """大帧中值抽样对平滑背景只引入亚 count 级偏差。"""
    yy, xx = np.mgrid[0:400, 0:600]
    frame = (5.0 + 20.0 * xx / 599.0 + 3.0 * np.sin(yy / 7.0)).astype(np.float32)
    exact = float(np.median(frame))
    assert abs(_background_estimate(frame) - exact) < 0.5
    small = frame[:100, :100]
    assert _background_estimate(small) == pytest.approx(float(np.median(small)))


def test_largest_component_crop_matches_full_label() -> None:
    """包围盒内标注与全幅标注选出同一个连通域（多组件 + 空图）。"""
    mask = np.zeros((300, 400), dtype=bool)
    mask[40:80, 50:90] = True
    mask[100:130, 200:240] = True
    labeled, num = ndimage.label(mask)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    expected = labeled == int(np.argmax(counts))
    assert num == 2
    got = _largest_component(mask)
    assert got is not None
    expected_y, expected_x = np.nonzero(expected)
    assert np.array_equal(got[0], expected_y)
    assert np.array_equal(got[1], expected_x)
    assert _largest_component(np.zeros_like(mask)) is None


def test_gaussian_jac_matches_finite_difference() -> None:
    """解析雅可比是数值差分的等价替换（拟合提速的前提）。"""
    x = np.linspace(0.0, 100.0, 17)
    params = (12.0, 50.0, 9.0, 3.0)
    analytic = _gaussian_1d_jac(x, *params)
    eps = 1e-5
    for index in range(len(params)):
        plus = list(params)
        minus = list(params)
        plus[index] += eps
        minus[index] -= eps
        numeric = (gaussian_1d(x, *plus) - gaussian_1d(x, *minus)) / (2.0 * eps)
        assert analytic[:, index] == pytest.approx(numeric, abs=1e-4, rel=1e-4)


# --------------------------------------------------------------------------- #
# 闭环测量口径离线修正: binning 触发、原生帧饱和、曝光目标量纲
# --------------------------------------------------------------------------- #


def test_saturation_is_counted_on_native_frame_before_binning() -> None:
    """2x2 均值会把单个饱和像素稀释到阈值以下，必须在原生帧统计。"""
    native = np.zeros((16, 16), dtype=np.uint16)
    native[3, 5] = 4095
    native[8:12, 8:12] = 300  # 一个非饱和的亮斑，保证分析有信号
    binned = bin_2x2(native)

    assert float(binned.max()) < 4095.0  # 合并后确实看不到饱和了
    assert analyze_frame(binned, full_scale=4095.0).sat_ratio == 0.0
    got = analyze_frame(binned, full_scale=4095.0, saturation_img=native)
    assert got.sat_ratio == pytest.approx(1.0 / 256.0)


def test_target_counts_converts_mono8_to_sensor_full_scale() -> None:
    """MONO8 目标 200 在 12-bit 帧上应是 3211.8 counts，而不是 200。"""
    from ao_shaping.gui.ccd.beam_quality.exposure_control import target_counts

    assert target_counts(200.0, 255.0) == pytest.approx(200.0)
    assert target_counts(200.0, 4095.0) == pytest.approx(200.0 * 4095.0 / 255.0)
    with pytest.raises(ValueError, match="full_scale"):
        target_counts(200.0, 0.0)


def test_app_analyze_keeps_native_saturation_when_binning(qt_app) -> None:
    """界面分析链路: binning 后饱和占比仍来自合并前的原生帧。"""
    from types import SimpleNamespace

    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    camera = SimpleNamespace(effective_full_scale=lambda _img: 4095.0)
    window._source = SimpleNamespace(_cam=camera)  # type: ignore[assignment]

    native = np.zeros((1100, 2000), dtype=np.uint16)
    native[500, 700] = 4095  # 单个饱和像素，2x2 均值后只剩 1023.75
    native[400:420, 900:920] = 500
    metrics = window._analyze(native)
    assert metrics is not None
    assert metrics.pixel_scale == pytest.approx(2.0)
    assert metrics.sat_ratio == pytest.approx(1.0 / (1100 * 2000))

    window._source = None
    window.close()


def test_auto_exposure_tick_converts_mono8_target_for_mono12_frame(qt_app) -> None:
    """12-bit 帧: 目标 200(8-bit) 应换算成 3211.8 counts，曝光随之增大。"""
    from types import SimpleNamespace

    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

    window = BeamQualityApp()
    source = _FakeExposureSource(exposure_ms=20.0)
    source._cam = SimpleNamespace(effective_full_scale=lambda _img: 4095.0)
    window._source = source  # type: ignore[assignment]
    window._auto_check.setChecked(True)
    window._auto_timer.stop()
    window._auto_stat_combo.setCurrentIndex(0)  # 最大值
    window._auto_target_spin.setValue(200.0)
    window._last_frame = np.full((8, 8), 1000, dtype=np.uint16)
    window._last_frame_ts = time.monotonic()

    window._on_auto_exposure_tick()
    assert _pump_until(qt_app, lambda: not window._busy), "曝光作业应完成"
    expected = 20.0 * (200.0 * 4095.0 / 255.0) / 1000.0
    assert source.requests == pytest.approx([expected], abs=1e-3)
    assert "3212/4095" in window._auto_hint

    window._source = None
    window.close()
