"""界面自定义控件：ImagePanel 与 Curve，逐项移植自上游 C++ 工程的 1:1 外观。

权威行为源为 ``DualSpotFSM/mainwindow.cpp`` 第 35–259 行（``ImagePanel`` 的
构造 / ``setFrame`` / ``paintEvent`` / ``contextMenuEvent``，``Curve`` 的
``add`` / ``addGap`` / ``clear`` / ``setTitle`` / ``setLineColor`` /
``paintEvent``）。调色板取自 ``theme.cpp``，本模块把用到的颜色值落成模块级
常量，不依赖 C++ 运行时。

移植要点：

- ``ImagePanel``：纸白卡片底 + 圆角深色观察井；无图像时画安静取景环与两行
  占位文案；有图像时居中等比绘制，并叠加中心十字、标定质心圆、实时质心圆、
  帧率 / 光斑最大值读数，以及「min N · 触发 X.X fps」脚注；右键菜单可切换
  三个叠加层。``_fps`` 是 ``processing_fps``（处理帧率），不是触发帧率。
- ``Curve``：圆角画布 + 横向网格与纵轴刻度值 + 虚线零参考线 + 纵向网格与帧序
  标签（右端最新）；有效帧连线、无效帧断开（绝不补零伪造数据）；当前点圆标与
  顶部「当前 / min / max」读数或「无有效帧」。
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QMenu, QWidget

from ao_shaping.tools.dual_spot_fsm.axis_mapping import (
    IDENTITY_MAPPING,
    AxisMapping,
)
from ao_shaping.tools.dual_spot_fsm.types import SpotResult

# ---- 主题调色板（源：DualSpotFSM/theme.cpp，此处为只读常量）---------------
_COLOR_SURFACE = QColor("#ffffff")  # Theme::surface()
_COLOR_TEXT_MUTED = QColor("#5b6470")  # Theme::textMuted()
_COLOR_ACCENT = QColor("#0f766e")  # Theme::accent()
_COLOR_CURVE_X = QColor("#c2410c")  # Theme::curveX()
_COLOR_CURVE_Y = QColor("#0f766e")  # Theme::curveY()
_COLOR_CURVE_GRID = QColor("#e7edf4")  # Theme::curveGrid()
_COLOR_CURVE_GRID_MINOR = QColor("#eff3f8")  # Theme::curveGridMinor()
_COLOR_CURVE_ZERO = QColor("#aab8c7")  # Theme::curveZero()
_COLOR_CURVE_AXIS = QColor("#5b6470")  # Theme::curveAxis()
_COLOR_CURVE_CANVAS = QColor("#fbfcfe")  # Theme::curveCanvas()
_COLOR_CURVE_BORDER = QColor("#e4ebf2")  # Theme::curveBorder()
_COLOR_IMAGE_WELL = QColor("#0d1520")  # Theme::imageWell()
_COLOR_IMAGE_BORDER = QColor("#22303f")  # Theme::imageBorder()
_COLOR_IMAGE_TEXT = QColor("#c9d6e4")  # Theme::imageText()
_COLOR_IMAGE_SUB_TEXT = QColor("#7c8c9e")  # Theme::imageSubText()
_COLOR_OVERLAY_GOOD = QColor("#7ee0a0")  # Theme::overlayGood()
_COLOR_OVERLAY_WARN = QColor("#ffd166")  # Theme::overlayWarn()
_COLOR_OVERLAY_BAD = QColor("#ff8a80")  # Theme::overlayBad()
_COLOR_OVERLAY_CALIBRATION = QColor("#6ea8ff")  # Theme::overlayCalibration()

# C++ 里 ``Curve`` 的构造默认线色（mainwindow.h）。
_COLOR_CURVE_DEFAULT_LINE = QColor("#d94b45")


def _to_qimage(image: np.ndarray) -> QImage | None:
    """把 uint8 单通道数组转成 QImage（保留底层字节引用）。"""
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        logger.debug(
            "_to_qimage 跳过非法输入: shape={} dtype={}",
            getattr(image, "shape", None),
            getattr(image, "dtype", None),
        )
        return None
    height, width = image.shape
    qimage = QImage(
        image.tobytes(),
        width,
        height,
        width,
        QImage.Format.Format_Grayscale8,
    )
    qimage._keep = image  # 持有引用，防止底层缓冲区被回收
    return qimage


class ImagePanel(QWidget):
    """对应 mainwindow.cpp 的 ImagePanel（第 35–135 行）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self._spot: SpotResult | None = None
        self._calibration = QPointF(0.0, 0.0)
        self._calibrated = False
        self._fps = 0.0
        self._show_calibration = True
        self._show_current = True
        self._show_center = True
        self._qimage: QImage | None = None
        #: 该面板所属相机的坐标方向；默认恒等，逐位保持原始画幅。
        self._axis_mapping: AxisMapping = IDENTITY_MAPPING

    # ---- 数据入口 -----------------------------------------------------
    def setFrame(
        self,
        spot: SpotResult,
        calibration: QPointF,
        calibrated: bool,
        processing_fps: float = 0.0,
        axis_mapping: AxisMapping | None = None,
    ) -> None:
        """对应 ``ImagePanel::setFrame``：存状态并重绘。

        Args:
            spot: 本帧光斑结果（含图像与质心）。
            calibration: 标定质心（图像坐标）。
            calibrated: 是否已有有效标定。
            processing_fps: 处理帧率；**不是**触发帧率（与上游 ``m_fps`` 一致）。
            axis_mapping: 该相机的坐标方向；``None`` 表示恒等。翻转只镜像画幅，
                不交换 X/Y，且不影响上游给出的质心数值。
        """
        self._spot = spot
        self._calibration = calibration
        self._calibrated = calibrated
        self._fps = float(processing_fps)
        self._axis_mapping = IDENTITY_MAPPING if axis_mapping is None else axis_mapping
        image: np.ndarray | None = spot.image if spot is not None else None
        if image is not None and (
            self._axis_mapping.flip_x or self._axis_mapping.flip_y
        ):
            # 画幅按 ROI 宽高镜像；不转置（swap_xy 只作用于闭环控制方向）。
            image = image[
                ::-1 if self._axis_mapping.flip_y else slice(None),
                ::-1 if self._axis_mapping.flip_x else slice(None),
            ]
        self._qimage = _to_qimage(image) if image is not None else None
        self._log_frame_state(spot)
        self.update()

    def set_frame(
        self,
        spot: SpotResult,
        calibration: QPointF,
        calibrated: bool,
        processing_fps: float = 0.0,
        axis_mapping: AxisMapping | None = None,
    ) -> None:
        """``setFrame`` 的 snake_case 别名（现有主窗口仍按此名调用）。"""
        self.setFrame(
            spot,
            calibration,
            calibrated,
            processing_fps,
            axis_mapping=axis_mapping,
        )

    def _log_frame_state(self, spot: SpotResult | None) -> None:
        if spot is None:
            logger.debug("ImagePanel 收到空 SpotResult")
            return
        logger.debug(
            "ImagePanel 更新帧 image_shape={} valid={} max={} trigger_fps={:.1f} "
            "processing_fps={:.1f} calibrated={}",
            None if spot.image is None else spot.image.shape,
            spot.valid,
            spot.maximum,
            spot.trigger_fps,
            self._fps,
            self._calibrated,
        )

    # ---- 绘制 ---------------------------------------------------------
    def _readout_texts(self) -> tuple[str, str, str]:
        """左上角两行读数与左下角脚注的文案（供 ``paintEvent`` 与测试共用）。

        无效帧一律显示破折号，绝不把 0 当成真实读数。
        """
        spot = self._spot
        fps_text = f"帧率 {self._fps:.1f} fps" if self._fps > 0 else "帧率 —"
        if spot is not None and spot.valid:
            max_text = f"光斑最大值 {spot.maximum}"
            min_text = f"min {spot.minimum}"
        else:
            max_text = "光斑最大值 —（丢失）"
            min_text = "min —"
        return fps_text, max_text, min_text

    def paintEvent(self, event) -> None:
        """对应 ``ImagePanel::paintEvent``：卡片底 + 观察井 + 图像 / 占位叠加。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 面板本体是纸白卡片；只有观察区保留深色，图像与叠加读数才有稳定的对比底。
        painter.fillRect(self.rect(), _COLOR_SURFACE)
        well = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(_COLOR_IMAGE_BORDER, 1))
        painter.setBrush(_COLOR_IMAGE_WELL)
        painter.drawRoundedRect(well, 8, 8)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(well, 8, 8)
        painter.setClipPath(clip_path)

        image = self._qimage
        if image is None:
            # 无图像占位：安静的取景环 + 两行说明，避免大片死黑被误读为“全黑图像”。
            self._paint_placeholder(painter, well)
            return

        spot = self._spot
        inner = well.toRect().adjusted(1, 1, -1, -1)
        scaled = image.size().scaled(inner.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(
            QPoint(
                inner.left() + (inner.width() - scaled.width()) // 2,
                inner.top() + (inner.height() - scaled.height()) // 2,
            ),
            scaled,
        )
        painter.drawImage(target, image)

        def map_point(point: tuple[float, float]) -> QPointF:
            """图像坐标 → 控件坐标（按 ROI 宽高镜像，不转置）。"""
            if image.width() <= 0 or image.height() <= 0:
                return QPointF(0.0, 0.0)
            x, y = point
            if self._axis_mapping.flip_x:
                x = image.width() - x
            if self._axis_mapping.flip_y:
                y = image.height() - y
            return QPointF(
                target.left() + x * target.width() / image.width(),
                target.top() + y * target.height() / image.height(),
            )

        painter.setBrush(Qt.BrushStyle.NoBrush)

        # 图像中心十字：细线，不抢光斑。
        if self._show_center:
            painter.setPen(QPen(_COLOR_OVERLAY_GOOD, 1))
            cx = target.left() + target.width() / 2.0
            cy = target.top() + target.height() / 2.0
            reach = min(target.width(), target.height()) * 0.18
            painter.drawLine(QPointF(cx - reach, cy), QPointF(cx + reach, cy))
            painter.drawLine(QPointF(cx, cy - reach), QPointF(cx, cy + reach))

        # 标定质心：蓝色圆 + 十字。
        if self._calibrated and self._show_calibration:
            center = map_point((self._calibration.x(), self._calibration.y()))
            painter.setPen(QPen(_COLOR_OVERLAY_CALIBRATION, 1.5))
            radius = 9.0
            painter.drawEllipse(center, radius, radius)
            painter.drawLine(
                QPointF(center.x() - radius, center.y()),
                QPointF(center.x() + radius, center.y()),
            )
            painter.drawLine(
                QPointF(center.x(), center.y() - radius),
                QPointF(center.x(), center.y() + radius),
            )

        # 实时质心：青绿色实心点 + 外圈。
        if spot is not None and spot.valid and self._show_current:
            live = map_point((spot.centroid[0], spot.centroid[1]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_COLOR_ACCENT)
            painter.drawEllipse(live, 4.0, 4.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_COLOR_ACCENT, 1.2))
            painter.drawEllipse(live, 7.0, 7.0)

        # 左上角读数面板：半透明黑底 + 两行，保证在任何图像上都读得清。
        valid = spot is not None and spot.valid
        fps_text, max_text, min_text = self._readout_texts()
        base_pt = min(max(target.width() // 42, 8), 14)
        big_font = QFont(self.font())
        big_font.setBold(True)
        big_font.setPointSize(base_pt)
        metrics = QFontMetrics(big_font)
        pad = max(6, base_pt // 2)
        row_h = metrics.height() + 4
        panel_w = (
            max(metrics.horizontalAdvance(fps_text), metrics.horizontalAdvance(max_text))
            + 2 * pad
            + 8
        )
        panel = QRect(
            target.left() + 8,
            target.top() + 8,
            max(1, min(panel_w, target.width() - 16)),
            2 * row_h + 2 * pad,
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 175))
        painter.drawRoundedRect(panel, 6, 6)
        painter.setFont(big_font)
        painter.setPen(_COLOR_OVERLAY_GOOD if self._fps > 0 else _COLOR_IMAGE_SUB_TEXT)
        painter.drawText(
            panel.adjusted(pad, pad, -pad, -pad - row_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            fps_text,
        )
        painter.setPen(_COLOR_OVERLAY_WARN if valid else _COLOR_OVERLAY_BAD)
        painter.drawText(
            panel.adjusted(pad, pad + row_h, -pad, -pad),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            max_text,
        )

        # 左下角脚注：最小值与触发帧率（无效帧显示 —，绝不显示 0）。
        row_two = target.bottom() - 24
        small_font = QFont(self.font())
        small_font.setPointSize(max(7, base_pt - 3))
        painter.setFont(small_font)
        painter.setPen(_COLOR_IMAGE_TEXT)
        fps_footer = (
            f"触发 {spot.trigger_fps:.1f} fps"
            if spot is not None and spot.trigger_fps > 0
            else "触发 — fps"
        )
        painter.drawText(
            QRect(target.left() + 8, row_two, max(1, target.width() - 16), 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"{min_text}  ·  {fps_footer}",
        )
        painter.setPen(_COLOR_TEXT_MUTED)
        painter.drawText(
            QRect(target.left() + 8, row_two, max(1, target.width() - 16), 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{image.width()}×{image.height()}",
        )

    def _paint_placeholder(self, painter: QPainter, well: QRectF) -> None:
        """空面板占位：安静的取景环 + 「无图像 / 等待相机采集」两行文案。"""
        center = well.center()
        radius = min(20.0, min(well.width(), well.height()) / 9.0)
        cy = center.y() - 28.0
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_COLOR_IMAGE_SUB_TEXT, 1))
        painter.drawEllipse(QPointF(center.x(), cy), radius, radius)
        painter.drawLine(
            QPointF(center.x() - radius * 1.4, cy),
            QPointF(center.x() + radius * 1.4, cy),
        )
        painter.drawLine(
            QPointF(center.x(), cy - radius * 1.4),
            QPointF(center.x(), cy + radius * 1.4),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_COLOR_ACCENT)
        painter.drawEllipse(QPointF(center.x(), cy), 2.2, 2.2)

        title_font = QFont(self.font())
        title_font.setBold(True)
        title_font.setPointSizeF(12.0)
        painter.setFont(title_font)
        painter.setPen(_COLOR_IMAGE_TEXT)
        painter.drawText(
            QRectF(well.left(), center.y() + 4, well.width(), 24),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            "无图像",
        )
        sub_font = QFont(self.font())
        sub_font.setPointSizeF(8.0)
        painter.setFont(sub_font)
        painter.setPen(_COLOR_IMAGE_SUB_TEXT)
        painter.drawText(
            QRectF(well.left(), center.y() + 30, well.width(), 20),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            "等待相机采集",
        )

    # ---- 右键菜单 -----------------------------------------------------
    def _build_overlay_menu(self) -> QMenu:
        """构造右键菜单：三个可勾选的叠加层开关（与 C++ 文案、初值一致）。"""
        menu = QMenu(self)
        calibration = menu.addAction("标定质心")
        calibration.setCheckable(True)
        calibration.setChecked(self._show_calibration)
        calibration.toggled.connect(self._set_show_calibration)
        current = menu.addAction("实时质心")
        current.setCheckable(True)
        current.setChecked(self._show_current)
        current.toggled.connect(self._set_show_current)
        center = menu.addAction("图像中心")
        center.setCheckable(True)
        center.setChecked(self._show_center)
        center.toggled.connect(self._set_show_center)
        return menu

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        """对应 ``ImagePanel::contextMenuEvent``：弹出三个可勾选的叠加层开关。"""
        logger.debug(
            "ImagePanel 右键菜单 show_calibration={} show_current={} show_center={}",
            self._show_calibration,
            self._show_current,
            self._show_center,
        )
        self._build_overlay_menu().exec(event.globalPos())

    def _set_show_calibration(self, checked: bool) -> None:
        self._show_calibration = bool(checked)
        self.update()

    def _set_show_current(self, checked: bool) -> None:
        self._show_current = bool(checked)
        self.update()

    def _set_show_center(self, checked: bool) -> None:
        self._show_center = bool(checked)
        self.update()


class Curve(QWidget):
    """对应 mainwindow.cpp 的 Curve（第 136–259 行）。"""

    kWindow: int = 300  # 与 C++ ``Curve::kWindow`` 一致

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(120)
        self._samples: list[tuple[float, bool]] = []
        self._title = ""
        self._line_color = QColor(_COLOR_CURVE_DEFAULT_LINE)

    # ---- 数据入口 -----------------------------------------------------
    @property
    def _values(self) -> list[float]:
        """有效样本值（无效帧断点不计入）；现有 GUI 测试按 ``len()`` 计数。"""
        return [value for value, valid in self._samples if valid]

    def add(self, value: float) -> None:
        """追加一个有效样本（对应 ``Curve::add``）。"""
        self._append(float(value), True)

    def addGap(self) -> None:
        """追加一个无效帧断点（对应 ``Curve::addGap``）：曲线断开，绝不补零。"""
        self._append(0.0, False)

    def _append(self, value: float, valid: bool) -> None:
        self._samples.append((value, valid))
        if len(self._samples) > self.kWindow:
            del self._samples[0]
        self.update()

    def clear(self) -> None:
        """清空全部样本（对应 ``Curve::clear``）。"""
        self._samples.clear()
        self.update()

    def setTitle(self, title: str) -> None:
        """记录标题（对应 ``Curve::setTitle``；标题由外层分组框呈现）。"""
        self._title = title
        self.update()

    def setLineColor(self, color: QColor) -> None:
        """设置曲线线色（对应 ``Curve::setLineColor``）。"""
        self._line_color = QColor(color)
        self.update()

    # ---- 绘制 ---------------------------------------------------------
    def paintEvent(self, event) -> None:
        """对应 ``Curve::paintEvent``：圆角画布 + 网格 + 零线 + 折线 + 读数。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        canvas = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(_COLOR_CURVE_BORDER, 1))
        painter.setBrush(_COLOR_CURVE_CANVAS)
        painter.drawRoundedRect(canvas, 8, 8)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(canvas, 8, 8)
        painter.setClipPath(clip_path)

        left = 52.0
        right = 12.0
        top = 30.0
        bottom = 14.0
        plot = QRectF(
            left,
            top,
            self.width() - left - right,
            self.height() - top - bottom,
        )
        if plot.width() <= 10.0 or plot.height() <= 10.0:
            return

        valid_values = [value for value, ok in self._samples if ok]
        maximum = max(valid_values) if valid_values else 0.0
        minimum = min(valid_values) if valid_values else 0.0
        if abs(maximum - minimum) < 1e-9:
            # 全零（或全等）时给一个固定跨度，避免网格与曲线退化成一个点。
            maximum = 0.5
            minimum = -0.5

        axis_font = QFont(self.font())
        axis_font.setFamily("Consolas")
        axis_font.setPointSize(8)

        def value_to_y(value: float) -> float:
            span = maximum - minimum
            if span <= 0.0:
                span = 1.0
            return plot.bottom() - (value - minimum) / span * plot.height()

        # 横向网格与纵轴刻度值。
        painter.setFont(axis_font)
        metrics = QFontMetrics(axis_font)
        decimals = 1 if maximum - minimum >= 1.0 else 2
        for i in range(5):
            value = maximum - (maximum - minimum) * i / 4.0
            y = plot.top() + plot.height() * i / 4.0
            painter.setPen(QPen(_COLOR_CURVE_GRID, 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(_COLOR_CURVE_AXIS)
            painter.drawText(
                QRectF(0.0, y - metrics.height() / 2.0, left - 6.0, metrics.height()),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{value:.{decimals}f}",
            )

        # 零参考线（虚线）；零点落在量程内才画。
        if minimum < 0.0 < maximum:
            zero_y = value_to_y(0.0)
            painter.setPen(QPen(_COLOR_CURVE_ZERO, 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(plot.left(), zero_y), QPointF(plot.right(), zero_y))

        # 纵向网格与帧序标签（右端最新，负值表示历史）。
        for i in range(5):
            x = plot.left() + plot.width() * i / 4.0
            painter.setPen(QPen(_COLOR_CURVE_GRID_MINOR, 1))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            painter.setPen(_COLOR_CURVE_AXIS)
            relative = -(self.kWindow - 1) + int((self.kWindow - 1) * i / 4)
            painter.drawText(
                QRectF(x - 30.0, plot.bottom() + 2.0, 60.0, 14.0),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                str(relative),
            )

        # 有效点连线、无效帧断开：绝不跨过断点补线。
        count = len(self._samples)
        offset = self.kWindow - count
        painter.setPen(
            QPen(
                self._line_color,
                1.8,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        polyline: list[QPointF] = []
        for i, (value, valid) in enumerate(self._samples):
            if not valid:
                if len(polyline) >= 2:
                    painter.drawPolyline(QPolygonF(polyline))
                polyline = []
                continue
            point = QPointF(
                plot.left() + (offset + i) / (self.kWindow - 1) * plot.width(),
                value_to_y(value),
            )
            polyline.append(point)
        if len(polyline) >= 2:
            painter.drawPolyline(QPolygonF(polyline))

        # 当前点圆标 + 顶部读数。
        if count > 0 and self._samples[-1][1]:
            value = self._samples[-1][0]
            point = QPointF(
                plot.left() + (count - 1) / (self.kWindow - 1) * plot.width(),
                value_to_y(value),
            )
            painter.setBrush(self._line_color)
            painter.setPen(QPen(_COLOR_SURFACE, 1.5))
            painter.drawEllipse(point, 3.5, 3.5)

        read_font = QFont(axis_font)
        read_font.setPointSize(9)
        read_font.setBold(True)
        painter.setFont(read_font)
        painter.setPen(_COLOR_CURVE_AXIS)
        if valid_values:
            text = (
                f"当前 {valid_values[-1]:.2f}"
                f" · min {min(valid_values):.2f}"
                f" · max {max(valid_values):.2f}"
            )
        else:
            text = "无有效帧"
        painter.drawText(
            QRectF(plot.left(), 2.0, plot.width(), top - 4.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            text,
        )
