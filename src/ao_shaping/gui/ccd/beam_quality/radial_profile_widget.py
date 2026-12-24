"""可选径向/圆环剖线显示 (独立于 X/Y 剖面与 FrameMetrics)。

上半图是按同心环统计的平均强度与半高半径标线, 下半图是在半高半径圆环上的
方位角强度分布; 空白或非有限帧只把状态栏改为失败说明, 不抛异常。
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QMargins, QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ao_shaping.gui.ccd.beam_quality.profiles import (
    AzimuthalProfile,
    RadialProfile,
    azimuthal_profile,
    radial_profile,
)


def _make_chart(
    title: str, y_title: str, series: QLineSeries, color: QColor
) -> tuple[QChartView, QValueAxis, QValueAxis]:
    pen = QPen(color)
    pen.setWidthF(1.5)
    series.setPen(pen)
    chart = QChart()
    chart.addSeries(series)
    axis_x = QValueAxis()
    axis_x.setTitleText("半径 (px)" if "半径" in y_title else "方位角 (°)")
    axis_x.setLabelFormat("%.1f")
    axis_y = QValueAxis()
    axis_y.setTitleText(y_title)
    axis_y.setLabelFormat("%.0f")
    chart.addAxis(axis_x, Qt.AlignmentFlag.AlignBottom)
    chart.addAxis(axis_y, Qt.AlignmentFlag.AlignLeft)
    series.attachAxis(axis_x)
    series.attachAxis(axis_y)
    chart.setTitle(title)
    chart.legend().setVisible(False)
    chart.setMargins(QMargins(2, 2, 2, 2))
    chart.setAnimationOptions(QChart.AnimationOption.NoAnimation)
    view = QChartView(chart)
    view.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    return view, axis_x, axis_y


class RadialProfileWidget(QWidget):
    """径向环剖线与圆环方位角剖线的可选控件。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._radial_series = QLineSeries()
        self._radial_series.setName("环均值")
        self._half_series = QLineSeries()
        self._half_series.setName("半高半径")
        half_pen = QPen(QColor(255, 90, 70))
        half_pen.setWidthF(1.4)
        half_pen.setStyle(Qt.PenStyle.DashLine)
        self._half_series.setPen(half_pen)
        self._az_series = QLineSeries()
        self._az_series.setName("圆环方位角")

        (
            self._radial_view,
            self._radial_axis_x,
            self._radial_axis_y,
        ) = _make_chart(
            "径向环剖线", "平均灰度 (px)", self._radial_series, QColor(70, 170, 255)
        )
        self._radial_view.chart().addSeries(self._half_series)
        self._half_series.attachAxis(self._radial_axis_x)
        self._half_series.attachAxis(self._radial_axis_y)
        self._radial_view.setMinimumHeight(120)

        (
            self._az_view,
            self._az_axis_x,
            self._az_axis_y,
        ) = _make_chart(
            "圆环方位角剖线", "灰度 (px)", self._az_series, QColor(110, 220, 150)
        )
        self._az_view.setMinimumHeight(110)

        self._status = QLabel("暂无径向剖线")
        self._status.setWordWrap(True)
        self._status.setAccessibleName("径向剖线状态")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self._radial_view, 2)
        layout.addWidget(self._az_view, 2)
        layout.addWidget(self._status, 0)

    def update_frame(
        self,
        frame: Any,
        center: tuple[float, float] | None = None,
    ) -> RadialProfile | None:
        """重算径向/圆环剖线; 失败返回 ``None`` 并展示原因, 不抛异常。"""
        profile = radial_profile(frame, center)
        if profile is None:
            self._radial_series.clear()
            self._half_series.clear()
            self._az_series.clear()
            self._status.setText("径向剖线不可用: 空白画面、非有限像素或非法参数")
            return None

        self._radial_series.replace(
            [
                QPointF(float(r), float(v))
                for r, v in zip(profile.radii_px, profile.mean_intensity)
            ]
        )
        if math.isfinite(profile.half_max_radius_px):
            y_low, y_high = (
                float(profile.mean_intensity.min()),
                float(profile.mean_intensity.max()),
            )
            r = profile.half_max_radius_px
            self._half_series.replace([QPointF(r, y_low), QPointF(r, y_high)])
        else:
            self._half_series.clear()

        r_max = float(profile.radii_px[-1])
        self._radial_axis_x.setRange(0.0, max(r_max, 1.0))
        self._radial_axis_y.setRange(
            float(profile.mean_intensity.min()),
            max(float(profile.mean_intensity.max()), 1.0),
        )

        az_radius = (
            profile.half_max_radius_px
            if math.isfinite(profile.half_max_radius_px)
            and profile.half_max_radius_px > 0.0
            else profile.peak_radius_px + 1.0
        )
        azimuthal: AzimuthalProfile | None = azimuthal_profile(
            frame, center, radius_px=max(az_radius, 1.0)
        )
        if azimuthal is None:
            self._az_series.clear()
        else:
            self._az_series.replace(
                [
                    QPointF(float(a), float(v))
                    for a, v in zip(azimuthal.angles_deg, azimuthal.mean_intensity)
                ]
            )
            self._az_axis_x.setRange(0.0, 360.0)
            self._az_axis_y.setRange(
                float(azimuthal.mean_intensity.min()),
                max(float(azimuthal.mean_intensity.max()), 1.0),
            )
        half_text = (
            f"{profile.half_max_radius_px:.2f} px"
            if math.isfinite(profile.half_max_radius_px)
            else "未降到半高"
        )
        self._status.setText(
            f"峰值半径 {profile.peak_radius_px:.2f} px · 半高半径 {half_text} "
            f"· 圆环方位角半径 {azimuthal.radius_px:.2f} px"
            if azimuthal is not None
            else f"峰值半径 {profile.peak_radius_px:.2f} px · 半高半径 {half_text}"
        )
        return profile
