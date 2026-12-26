"""WFS 校正 SLM 的离线预览组件（相位图与 RMS 迭代折线）。

仅做本地可视化：:func:`build_phase_preview` 用 Zernike 系数在低分辨率下
重建相位图，不下发 SLM；预览控件只读取页面传入的数据。模块导入不加载驱动、
不加载校正工具，numpy 与 PatternHelper 均在函数内延迟导入。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from loguru import logger
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPalette, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ao_shaping.gui.zernike.correction_config import (
    PHASE_PREVIEW_RESOLUTION,
    SLM_PANEL_W,
)


def build_phase_preview(
    coeffs_lam: Mapping[tuple[int, int], float],
    radius_px: float,
    n_max: int,
    *,
    resolution: tuple[int, int] = PHASE_PREVIEW_RESOLUTION,
) -> Any:
    """离线生成低分辨率矫正相位预览图（弧度数组，不下发 SLM）。"""
    import numpy as np

    from ao_shaping.utils.wavefront.pattern_helper import PatternHelper

    coeffs_rad = {
        nm: float(value) * 2.0 * math.pi
        for nm, value in coeffs_lam.items()
        if abs(float(value)) > 1e-9
    }
    width, height = resolution
    if not coeffs_rad or width <= 0 or height <= 0:
        return np.zeros((max(height, 0), max(width, 0)), dtype=float)
    helper = PatternHelper(resolution=(width, height))
    scale = width / float(SLM_PANEL_W)
    return helper.generate_zernike_polynomial(
        coefficients=coeffs_rad,
        radius=float(radius_px) * scale,
        n_max=max(int(n_max), 4),
    )


def _phase_range(phase: Any) -> tuple[float, float] | None:
    import numpy as np

    array = np.asarray(phase, dtype=float)
    if array.ndim != 2 or array.size == 0:
        return None
    finite = np.isfinite(array)
    if not finite.any():
        return None
    values = array[finite]
    return float(values.min()), float(values.max())


def _phase_to_qimage(phase: Any) -> QImage:
    import numpy as np

    array = np.asarray(phase, dtype=float)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("相位数组必须是非空二维数组")
    height, width = int(array.shape[0]), int(array.shape[1])
    finite = np.isfinite(array)
    norm = np.zeros_like(array)
    if finite.any():
        values = array[finite]
        low, high = float(values.min()), float(values.max())
        span = high - low
        if span > 1e-12:
            norm = np.where(finite, np.clip((array - low) / span, 0.0, 1.0), 0.0)
    red = np.interp(norm, [0.0, 0.45, 1.0], [18.0, 64.0, 250.0])
    green = np.interp(norm, [0.0, 0.50, 1.0], [30.0, 176.0, 214.0])
    blue = np.interp(norm, [0.0, 0.55, 1.0], [74.0, 188.0, 126.0])
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(red, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(green, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(blue, 0, 255).astype(np.uint8)
    buffer = rgb.tobytes()
    image = QImage(buffer, width, height, 3 * width, QImage.Format.Format_RGB888)
    return image.copy()


class PhasePreviewWidget(QWidget):
    """离线矫正相位图预览（只绘制传入数组，不访问设备）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._phase: Any | None = None
        self._image: QImage | None = None
        self.setMinimumSize(260, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip(
            "最近一次闭环校正相位的离线预览：颜色由深蓝到暖黄表示相位由低到高；"
            "预览在本地计算，不会打开设备或下发 SLM。"
        )

    def set_phase(self, phase: Any | None) -> None:
        self._phase = phase
        self._image = None
        self.update()

    def clear(self) -> None:
        self.set_phase(None)

    def has_phase(self) -> bool:
        return self._phase is not None

    def paintEvent(self, event: Any) -> None:  # Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(palette.color(QPalette.ColorRole.Mid), 1.0))
        painter.setBrush(palette.color(QPalette.ColorRole.AlternateBase))
        painter.drawRoundedRect(rect, 6.0, 6.0)
        if self._phase is None:
            painter.setPen(palette.color(QPalette.ColorRole.Mid))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "—")
            return
        if self._image is None:
            try:
                self._image = _phase_to_qimage(self._phase)
            except (TypeError, ValueError) as exc:
                logger.warning("相位预览绘制失败: {}", exc)
                self._phase = None
                painter.setPen(palette.color(QPalette.ColorRole.Mid))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "—")
                return
        inner = QRectF(self.rect()).adjusted(8.0, 8.0, -8.0, -8.0)
        target_size = self._image.size().scaled(
            inner.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio
        )
        target = QRectF(
            inner.center().x() - target_size.width() / 2.0,
            inner.center().y() - target_size.height() / 2.0,
            float(target_size.width()),
            float(target_size.height()),
        )
        painter.drawImage(target, self._image)


class RMSHistoryPlot(QWidget):
    """闭环残余 RMS 随迭代轮次变化的轻量折线图（QPainter 绘制）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._points: list[tuple[float, float]] = []
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip(
            "闭环校正每轮残余波前 RMS（λ）折线图：横轴为迭代轮次，"
            "轮次 0 为校正前基线；数据来自本次页面运行结果。"
        )

    def set_history_points(self, points: Sequence[tuple[float, float]]) -> None:
        clean: list[tuple[float, float]] = []
        for x, y in points:
            try:
                fx, fy = float(x), float(y)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fx) and math.isfinite(fy):
                clean.append((fx, fy))
        self._points = clean
        self.update()

    def points(self) -> list[tuple[float, float]]:
        return list(self._points)

    def paintEvent(self, event: Any) -> None:  # Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(palette.color(QPalette.ColorRole.Mid), 1.0))
        painter.setBrush(palette.color(QPalette.ColorRole.AlternateBase))
        painter.drawRoundedRect(rect, 6.0, 6.0)
        font = painter.font()
        font.setPointSizeF(max(font.pointSizeF() - 1.0, 7.0))
        painter.setFont(font)
        if not self._points:
            painter.setPen(palette.color(QPalette.ColorRole.Mid))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "—")
            return

        inner = QRectF(self.rect()).adjusted(48.0, 14.0, -16.0, -28.0)
        xs = [p[0] for p in self._points]
        ys = [p[1] for p in self._points]
        x_min, x_max = min(xs), max(xs)
        if x_max - x_min < 1e-9:
            x_max = x_min + 1.0
        y_min, y_max = min(ys), max(ys)
        padding = (y_max - y_min) * 0.12
        if padding <= 1e-12:
            padding = max(abs(y_max) * 0.1, 0.01)
        y_lo = y_min - padding
        y_hi = y_max + padding
        if y_hi - y_lo < 1e-9:
            y_hi = y_lo + 1e-3

        grid_color = QColor(palette.color(QPalette.ColorRole.Mid))
        grid_color.setAlpha(110)
        grid_pen = QPen(grid_color, 1.0)
        text_color = palette.color(QPalette.ColorRole.Text)
        painter.setPen(grid_pen)
        for step in range(5):
            frac = step / 4.0
            y = inner.bottom() - frac * inner.height()
            painter.drawLine(QPointF(inner.left(), y), QPointF(inner.right(), y))
            value = y_lo + frac * (y_hi - y_lo)
            painter.setPen(text_color)
            painter.drawText(
                QRectF(2.0, y - 9.0, inner.left() - 8.0, 18.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{value:.3f}",
            )
            painter.setPen(grid_pen)

        def _map(x: float, y: float) -> QPointF:
            fx = inner.left() + (x - x_min) / (x_max - x_min) * inner.width()
            fy = inner.bottom() - (y - y_lo) / (y_hi - y_lo) * inner.height()
            return QPointF(fx, fy)

        mapped = [_map(x, y) for x, y in self._points]
        accent = QColor("#2f7bbf")
        painter.setPen(QPen(accent, 2.2))
        if len(mapped) >= 2:
            painter.drawPolyline(mapped)
        for point in mapped:
            painter.setBrush(accent)
            painter.setPen(QPen(accent, 1.0))
            painter.drawEllipse(point, 3.4, 3.4)

        painter.setPen(text_color)
        labels_shown = (
            sorted({int(round(x)) for x in xs})
            if len(xs) <= 8
            else [int(round(x_min)), int(round(x_max))]
        )
        for tick in labels_shown:
            px = inner.left() + (tick - x_min) / (x_max - x_min) * inner.width()
            painter.drawText(
                QRectF(px - 20.0, inner.bottom() + 4.0, 40.0, 18.0),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                str(tick),
            )
