"""WFS 校正 SLM 的离线预览组件（相位图、RMS 迭代折线与响应矩阵热图）。

仅做本地可视化：:func:`build_phase_preview` 用 Zernike 系数在低分辨率下
重建相位图，:class:`MatrixHeatmapWidget` 用 QPainter 绘制响应矩阵热图与
色标，不下发 SLM；预览控件只读取页面传入的数据。模块导入不加载驱动、
不加载校正工具，numpy 与 PatternHelper 均在函数内延迟导入。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loguru import logger
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from ao_shaping.gui.zernike.correction_config import (
    PHASE_PREVIEW_RESOLUTION,
    SLM_PANEL_W,
    _effective_condition_number,
    format_condition_number,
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


# ── 响应矩阵热图 ──

#: 对称发散色带：蓝（负）—浅灰（0）—红（正）；热图与色标共用同一组断点。
_MATRIX_COLOR_STOPS: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (-1.0, (26, 76, 138)),
    (-0.5, (124, 168, 208)),
    (0.0, (246, 246, 242)),
    (0.5, (227, 150, 117)),
    (1.0, (176, 48, 40)),
)

_MATRIX_EMPTY_TIP = (
    "响应矩阵热图：尚未载入响应矩阵。选择已保存的矩阵或完成一次扫描后显示。"
)


@dataclass(frozen=True)
class MatrixSummary:
    """响应矩阵的只读统计：行列数、数值范围与有效条件数。

    ``condition_number`` 为有效条件数（仅非零列）：有效列少于两列或含非有限
    元素时为 ``None``，奇异矩阵为 ``inf``；``condition_text`` 直接取自
    :func:`format_condition_number`，与页面「条件数」一行的显示口径一致。
    """

    rows: int
    cols: int
    vmin: float
    vmax: float
    vmax_abs: float
    condition_number: float | None
    condition_text: str

    def info_text(self) -> str:
        """一行矩阵摘要：行列数、数值范围与条件数。"""
        return (
            f"{self.rows} 行 × {self.cols} 列；"
            f"数值 {self.vmin:.3g} … {self.vmax:.3g}（λ/λ）；"
            f"条件数 κ = {self.condition_text}"
        )

    def tooltip(self) -> str:
        """含条件数解释的热图 tooltip。"""
        cond = self.condition_number
        if cond is None:
            note = "当前矩阵有效列不足两列或含非有限值，无法计算条件数。"
        elif not math.isfinite(cond):
            note = "当前矩阵奇异（有效列上最小奇异值为 0），无法求逆。"
        else:
            note = (
                "条件数 κ 为矩阵非零列上最大与最小奇异值之比：越小矩阵越易求逆；"
                "过大时闭环对测量噪声与模式串扰更敏感。"
            )
        return (
            "响应矩阵热图：行 = WFS 系数项，列 = SLM 校正模式；"
            "颜色由蓝（负）经浅灰（0）到红（正），按最大绝对值对称归一化。\n"
            f"{self.info_text()}。\n"
            f"{note}"
        )


def summarize_matrix(matrix: Any | None) -> MatrixSummary | None:
    """统计响应矩阵的行列数、数值范围与条件数；无效输入返回 ``None``。

    ``None``、非二维、空数组或全部元素非有限的输入都视为无效。
    条件数与页面「条件数」口径一致：只在非零列（有效列）上计算，忽略未激励的
    全零列；有效列不足两列或含非有限元素时 ``condition_number`` 记为 ``None``
    （显示 ``N/A``），奇异矩阵记为 ``inf``。显示文本直接调用
    :func:`format_condition_number`，避免与页面一行出现不一致的数值写法。
    """
    if matrix is None:
        return None
    import numpy as np

    try:
        array = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2 or array.size == 0:
        return None
    finite = np.isfinite(array)
    if not finite.any():
        return None
    values = array[finite]
    vmax_abs = float(max(abs(float(values.min())), abs(float(values.max()))))
    condition: float | None = None
    condition_text = "N/A"
    if finite.all():
        try:
            effective = _effective_condition_number(array)
            condition_text = format_condition_number(array)
        except np.linalg.LinAlgError:
            effective = float("nan")
        condition = None if math.isnan(effective) else float(effective)
    return MatrixSummary(
        rows=int(array.shape[0]),
        cols=int(array.shape[1]),
        vmin=float(values.min()),
        vmax=float(values.max()),
        vmax_abs=vmax_abs,
        condition_number=condition,
        condition_text=condition_text,
    )


def _matrix_to_qimage(array: Any, vmax_abs: float) -> QImage:
    """把二维数值矩阵映射为逐像元 RGB 图像（蓝—浅灰—红，对称归一化）。"""
    import numpy as np

    rows, cols = int(array.shape[0]), int(array.shape[1])
    finite = np.isfinite(array)
    norm = np.zeros((rows, cols), dtype=float)
    if vmax_abs > 0.0:
        norm = np.where(finite, np.clip(array / vmax_abs, -1.0, 1.0), 0.0)
    positions = [stop for stop, _ in _MATRIX_COLOR_STOPS]
    lut = [rgb for _, rgb in _MATRIX_COLOR_STOPS]
    rgb = np.empty((rows, cols, 3), dtype=np.uint8)
    for channel in range(3):
        levels = [color[channel] for color in lut]
        mapped = np.interp(norm, positions, levels)
        rgb[..., channel] = np.clip(mapped, 0.0, 255.0).astype(np.uint8)
    buffer = rgb.tobytes()
    image = QImage(buffer, cols, rows, 3 * cols, QImage.Format.Format_RGB888)
    return image.copy()


def _axis_ticks(count: int, max_ticks: int) -> list[int]:
    """在 ``0..count-1`` 上均匀取不超过 ``max_ticks`` 个刻度，尽量保留末尾项。"""
    if count <= 0:
        return []
    if count <= max(2, max_ticks):
        return list(range(count))
    step = int(math.ceil(count / float(max_ticks)))
    ticks = list(range(0, count, step))
    if ticks[-1] != count - 1 and count - 1 - ticks[-1] >= max(1, step // 2):
        ticks.append(count - 1)
    return ticks


class MatrixHeatmapWidget(QWidget):
    """响应矩阵热图：QPainter 绘制色块、行列刻度与色标，只读取传入矩阵。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._summary: MatrixSummary | None = None
        self._image: QImage | None = None
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip(_MATRIX_EMPTY_TIP)

    def set_matrix(self, matrix: Any | None) -> None:
        """显示响应矩阵；传入 ``None`` 或无效输入时清空热图并复位 tooltip。"""
        self._summary = None
        self._image = None
        if matrix is None:
            self.setToolTip(_MATRIX_EMPTY_TIP)
            self.update()
            return
        summary = summarize_matrix(matrix)
        if summary is None:
            logger.warning("响应矩阵热图输入无效（需非空二维数值矩阵），已清空")
            self.setToolTip(_MATRIX_EMPTY_TIP)
            self.update()
            return
        import numpy as np

        array = np.asarray(matrix, dtype=float)
        self._summary = summary
        self._image = _matrix_to_qimage(array, summary.vmax_abs)
        self.setToolTip(summary.tooltip())
        self.update()

    def clear(self) -> None:
        """清空热图与 tooltip。"""
        self.set_matrix(None)

    def has_matrix(self) -> bool:
        """是否已载入可绘制的矩阵。"""
        return self._summary is not None

    def summary(self) -> MatrixSummary | None:
        """当前矩阵的统计信息。"""
        return self._summary

    def condition_number(self) -> float | None:
        """当前矩阵的条件数（奇异矩阵为 ``inf``，无法计算为 ``None``）。"""
        return None if self._summary is None else self._summary.condition_number

    def summary_text(self) -> str:
        """一行摘要（行列数、数值范围、条件数）；未载入时为 —。"""
        return "—" if self._summary is None else self._summary.info_text()

    def paintEvent(self, event: Any) -> None:  # Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        boundary = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(palette.color(QPalette.ColorRole.Mid), 1.0))
        painter.setBrush(palette.color(QPalette.ColorRole.AlternateBase))
        painter.drawRoundedRect(boundary, 6.0, 6.0)
        tick_font = painter.font()
        tick_size = tick_font.pointSizeF()
        if tick_size > 0.0:
            tick_font.setPointSizeF(max(tick_size - 1.0, 7.0))
        summary = self._summary
        if summary is None or self._image is None:
            painter.setFont(tick_font)
            painter.setPen(palette.color(QPalette.ColorRole.Mid))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "—")
            return
        width = float(self.width())
        height = float(self.height())
        if width < 160.0 or height < 110.0:
            return

        text_color = palette.color(QPalette.ColorRole.Text)
        muted = QColor(palette.color(QPalette.ColorRole.Mid))
        left, top, right, bottom = 68.0, 26.0, 88.0, 46.0
        grid_x = round(left)
        grid_y = round(top)
        grid_w = max(1, int(width - left - right))
        grid_h = max(1, int(height - top - bottom))
        cell_w = grid_w / float(summary.cols)
        cell_h = grid_h / float(summary.rows)

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(QRectF(grid_x, grid_y, grid_w, grid_h), self._image)
        painter.setPen(QPen(QColor(255, 255, 255, 70), 1.0))
        if cell_w >= 6.0:
            for col in range(1, summary.cols):
                x = grid_x + col * cell_w
                painter.drawLine(QPointF(x, grid_y), QPointF(x, grid_y + grid_h))
        if cell_h >= 6.0:
            for row in range(1, summary.rows):
                y = grid_y + row * cell_h
                painter.drawLine(QPointF(grid_x, y), QPointF(grid_x + grid_w, y))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(palette.color(QPalette.ColorRole.Mid), 1.0))
        painter.drawRect(QRectF(grid_x - 0.5, grid_y - 0.5, grid_w + 1.0, grid_h + 1.0))

        title_font = painter.font()
        title_size = title_font.pointSizeF()
        if title_size > 0.0:
            title_font.setPointSizeF(max(title_size - 0.5, 7.5))
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(text_color)
        painter.drawText(
            QRectF(10.0, 5.0, width - 20.0, 18.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "响应矩阵热图（行 = WFS 系数项，列 = SLM 校正模式）",
        )

        painter.setFont(tick_font)
        painter.setPen(text_color)
        for row in _axis_ticks(summary.rows, max(2, int(grid_h // 18))):
            y = grid_y + (row + 0.5) * cell_h
            painter.drawText(
                QRectF(grid_x - 34.0, y - 8.0, 28.0, 16.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                str(row),
            )
        for col in _axis_ticks(summary.cols, max(2, int(grid_w // 34))):
            x = grid_x + (col + 0.5) * cell_w
            painter.drawText(
                QRectF(x - 18.0, grid_y + grid_h + 3.0, 36.0, 16.0),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                str(col),
            )
        painter.setPen(muted)
        painter.save()
        painter.translate(14.0, grid_y + grid_h / 2.0)
        painter.rotate(-90.0)
        painter.drawText(
            QRectF(-grid_h / 2.0, -9.0, grid_h, 18.0),
            Qt.AlignmentFlag.AlignCenter,
            "行：WFS 系数项",
        )
        painter.restore()
        painter.drawText(
            QRectF(left, grid_y + grid_h + 21.0, grid_w, 18.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            "列：SLM 校正模式序号",
        )

        bar_w = 12.0
        bar_x = grid_x + grid_w + 16.0
        gradient = QLinearGradient(bar_x, grid_y, bar_x, grid_y + grid_h)
        for stop, rgb in _MATRIX_COLOR_STOPS:
            gradient.setColorAt((1.0 - stop) / 2.0, QColor(*rgb))
        painter.setPen(QPen(palette.color(QPalette.ColorRole.Mid), 1.0))
        painter.setBrush(gradient)
        painter.drawRect(QRectF(bar_x, grid_y, bar_w, grid_h))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(text_color)
        if summary.vmax_abs <= 0.0:
            marks: list[tuple[float, str]] = [(0.5, "0")]
        else:
            marks = [
                (0.0, f"+{summary.vmax_abs:.3g}"),
                (0.5, "0"),
                (1.0, f"-{summary.vmax_abs:.3g}"),
            ]
        for frac, label in marks:
            y = grid_y + frac * grid_h
            painter.drawLine(QPointF(bar_x + bar_w, y), QPointF(bar_x + bar_w + 3.0, y))
            painter.drawText(
                QRectF(bar_x + bar_w + 6.0, y - 8.0, 46.0, 16.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
        painter.setPen(muted)
        painter.drawText(
            QRectF(bar_x - 4.0, grid_y + grid_h + 3.0, 60.0, 16.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            "λ/λ",
        )


class ZernikeCoefficientsWidget(QWidget):
    """闭环后 Zernike 系数展示：SLM 矫正系数与 WFS 矫前/矫后系数对比柱状图。"""

    _POS_COLOR = QColor("#c0392b")
    _NEG_COLOR = QColor("#2f6fb0")
    _BEFORE_COLOR = QColor("#2f6fb0")
    _AFTER_COLOR = QColor("#c0392b")
    _GRID_COLOR = QColor("#c8ced6")
    _EMPTY_TEXT = "（暂无闭环 Zernike 系数）"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._correction: dict[tuple[int, int], float] | None = None
        self._w_before: list[float] | None = None
        self._w_after: list[float] | None = None
        self._modes: list[int] = []
        self.setMinimumSize(320, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip(
            "闭环校正后的 Zernike 系数（单位 λ）：上半部分为 SLM 下发矫正系数，"
            "按正负着色；下半部分为 WFS 矫前（蓝）与矫后（红）系数对比，"
            "仅读取结果，不访问设备。"
        )

    def set_data(
        self,
        correction: Any | None,
        w_before: Any | None,
        w_after: Any | None,
        modes: Any | None = None,
    ) -> None:
        self._correction = (
            {tuple(k): float(v) for k, v in correction.items()}
            if isinstance(correction, Mapping)
            else None
        )
        self._w_before = (
            [float(x) for x in w_before] if w_before is not None else None
        )
        self._w_after = (
            [float(x) for x in w_after] if w_after is not None else None
        )
        self._modes = [int(m) for m in (modes or [])]
        self.update()

    def clear(self) -> None:
        self.set_data(None, None, None, None)

    def has_data(self) -> bool:
        return (
            bool(self._correction)
            or bool(self._w_before)
            or bool(self._w_after)
        )

    def paintEvent(self, event: Any) -> None:  # Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        painter.fillRect(rect, self.palette().color(QPalette.ColorRole.Base))
        margin = 8
        divider_y = rect.top() + rect.height() // 2
        top_h = divider_y - rect.top() - margin
        bottom_rect = rect.adjusted(
            margin, margin, -margin, -margin
        )
        bottom_rect.setTop(divider_y + margin)
        top_rect = rect.adjusted(margin, margin, -margin, 0)
        top_rect.setHeight(max(40, top_h))
        self._draw_correction(painter, top_rect)
        painter.setPen(QPen(self._GRID_COLOR, 1))
        painter.drawLine(
            rect.left() + margin, divider_y, rect.right() - margin, divider_y
        )
        self._draw_wfs(painter, bottom_rect)
        painter.end()

    def _draw_title(
        self,
        painter: QPainter,
        rect: Any,
        title: str,
        *,
        legend: Sequence[tuple[str, QColor]] = (),
    ) -> float:
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Text)))
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            QRectF(rect.left(), rect.top(), rect.width(), 18.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            title,
        )
        font.setBold(False)
        painter.setFont(font)
        x = rect.right()
        for label, color in reversed(list(legend)):
            text_w = painter.fontMetrics().horizontalAdvance(label)
            x -= text_w
            painter.setPen(QPen(color))
            painter.drawText(
                QRectF(x, rect.top(), text_w, 18.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            x -= 14.0
            painter.fillRect(QRectF(x, rect.top() + 5.0, 10.0, 8.0), color)
            x -= 8.0
        return rect.top() + 22.0

    def _draw_grid_and_axis(
        self,
        painter: QPainter,
        plot: Any,
        max_abs: float,
    ) -> float:
        zero_y = plot.top() + plot.height() / 2.0
        painter.setPen(QPen(self._GRID_COLOR, 1))
        painter.drawLine(QPointF(plot.left(), zero_y), QPointF(plot.right(), zero_y))
        for frac in (-1.0, 1.0):
            y = zero_y + frac * plot.height() / 2.0
            painter.setPen(QPen(self._GRID_COLOR, 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Text)))
            painter.drawText(
                QRectF(plot.left(), y - 8.0, plot.width(), 16.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{frac * max_abs:+.3f}",
            )
        return zero_y

    def _draw_x_labels(
        self,
        painter: QPainter,
        labels: Sequence[str],
        centers: Sequence[float],
        baseline_y: float,
        max_label_h: float,
        rotate: bool,
    ) -> None:
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Text)))
        if not rotate:
            for label, cx in zip(labels, centers, strict=False):
                painter.drawText(
                    QRectF(cx - 22.0, baseline_y, 44.0, max_label_h),
                    Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                    label,
                )
            return
        step = max(1, len(labels) // 12)
        for i, (label, cx) in enumerate(zip(labels, centers, strict=False)):
            if i % step != 0 and i != len(labels) - 1:
                continue
            painter.save()
            painter.translate(cx, baseline_y + 2.0)
            painter.rotate(-55.0)
            painter.drawText(
                QRectF(0.0, -8.0, 60.0, 16.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            painter.restore()

    @staticmethod
    def _finite_items(
        values: Sequence[float],
    ) -> list[tuple[int, float]]:
        return [
            (i, float(v))
            for i, v in enumerate(values)
            if math.isfinite(float(v))
        ]

    def _draw_correction(self, painter: QPainter, rect: Any) -> None:
        top = self._draw_title(
            painter,
            rect,
            "SLM 矫正系数 (λ)",
            legend=(("正", self._POS_COLOR), ("负", self._NEG_COLOR)),
        )
        items = []
        if self._correction:
            for (n, m), v in sorted(
                self._correction.items(), key=lambda kv: (kv[0][0], kv[0][1])
            ):
                if math.isfinite(v):
                    items.append((f"{n},{m:+d}" if m else f"{n},0", float(v)))
        plot = QRectF(rect.left(), top, rect.width(), rect.bottom() - top - 28.0)
        if not items or plot.height() < 20.0:
            painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Text)))
            painter.drawText(
                plot,
                Qt.AlignmentFlag.AlignCenter,
                self._EMPTY_TEXT if not items else "",
            )
            return
        max_abs = max(abs(v) for _, v in items) or 1e-6
        zero_y = self._draw_grid_and_axis(painter, plot, max_abs)
        half_h = max(1.0, plot.height() / 2.0 - 2.0)
        slot = plot.width() / len(items)
        bar_w = max(2.0, min(28.0, slot * 0.68))
        centers: list[float] = []
        labels: list[str] = []
        for i, (label, value) in enumerate(items):
            cx = plot.left() + slot * (i + 0.5)
            centers.append(cx)
            labels.append(label)
            bar_h = abs(value) / max_abs * half_h
            y = zero_y - bar_h if value >= 0.0 else zero_y
            color = self._POS_COLOR if value >= 0.0 else self._NEG_COLOR
            painter.fillRect(QRectF(cx - bar_w / 2.0, y, bar_w, bar_h), color)
        self._draw_x_labels(
            painter,
            labels,
            centers,
            plot.bottom() + 2.0,
            26.0,
            rotate=len(items) > 8,
        )

    def _draw_wfs(self, painter: QPainter, rect: Any) -> None:
        top = self._draw_title(
            painter,
            rect,
            "WFS 系数 矫前 / 矫后 (λ)",
            legend=(
                ("矫前", self._BEFORE_COLOR),
                ("矫后", self._AFTER_COLOR),
            ),
        )
        before = self._finite_items(self._w_before or [])
        after = self._finite_items(self._w_after or [])
        by_index: dict[int, tuple[float | None, float | None]] = {}
        for i, v in before:
            if i >= 1:
                by_index.setdefault(i, (None, None))
                by_index[i] = (v, by_index[i][1])
        for i, v in after:
            if i >= 1:
                by_index.setdefault(i, (None, None))
                by_index[i] = (by_index[i][0], v)
        indices = sorted(by_index)[:]
        plot = QRectF(rect.left(), top, rect.width(), rect.bottom() - top - 28.0)
        if not indices or plot.height() < 20.0:
            painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Text)))
            painter.drawText(
                plot,
                Qt.AlignmentFlag.AlignCenter,
                self._EMPTY_TEXT if not indices else "",
            )
            return
        all_vals = [
            abs(v)
            for pair in by_index.values()
            for v in pair
            if v is not None and math.isfinite(v)
        ]
        max_abs = max(all_vals) if all_vals else 1e-6
        max_abs = max_abs or 1e-6
        zero_y = self._draw_grid_and_axis(painter, plot, max_abs)
        half_h = max(1.0, plot.height() / 2.0 - 2.0)
        slot = plot.width() / len(indices)
        pair_w = max(2.0, min(20.0, slot * 0.8))
        bar_w = max(1.0, pair_w / 2.0 - 0.5)
        centers: list[float] = []
        labels: list[str] = []
        for j, idx in enumerate(indices):
            v_before, v_after = by_index[idx]
            cx = plot.left() + slot * (j + 0.5)
            centers.append(cx)
            labels.append(f"Z{idx}")
            if v_before is not None and math.isfinite(v_before):
                bar_h = abs(v_before) / max_abs * half_h
                y = zero_y - bar_h if v_before >= 0.0 else zero_y
                painter.fillRect(
                    QRectF(cx - pair_w / 2.0, y, bar_w, bar_h),
                    self._BEFORE_COLOR,
                )
            if v_after is not None and math.isfinite(v_after):
                bar_h = abs(v_after) / max_abs * half_h
                y = zero_y - bar_h if v_after >= 0.0 else zero_y
                painter.fillRect(
                    QRectF(cx - pair_w / 2.0 + bar_w + 1.0, y, bar_w, bar_h),
                    self._AFTER_COLOR,
                )
        self._draw_x_labels(
            painter,
            labels,
            centers,
            plot.bottom() + 2.0,
            26.0,
            rotate=len(indices) > 8,
        )
