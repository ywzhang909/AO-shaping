"""界面自定义控件：ImagePanel 与 Curve，与 mainwindow.cpp 中定义一致。

移植自 ``DualSpotFSM/python/src/dual_spot_fsm/widgets.py``，外观与行为逐项
对应原 Qt/C++ 工程（控件注册进 QUiLoader，加载 ``mainwindow.ui`` 后由
``centralwidget`` 内的同名标签实例化）。
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from PySide6.QtCore import QPoint, QPointF, QRect, Qt
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QMenu, QWidget

from ao_shaping.tools.dual_spot_fsm.types import SpotResult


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
    """对应 mainwindow.cpp 的 ImagePanel。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.setStyleSheet("background:#161b25")
        self._spot: SpotResult | None = None
        self._calibration = QPointF(0.0, 0.0)
        self._calibrated = False
        self._show_calibration = True
        self._show_current = True
        self._show_center = True
        self._qimage: QImage | None = None
        self._frame_state: tuple[bool, bool] = (False, False)

    def set_frame(
        self, spot: SpotResult, calibration: QPointF, calibrated: bool
    ) -> None:
        self._spot = spot
        self._calibration = calibration
        self._calibrated = calibrated
        if spot is not None and spot.image is not None:
            self._qimage = _to_qimage(spot.image)
        else:
            self._qimage = None
        self._log_frame_state(spot)
        self.update()

    def _log_frame_state(self, spot: SpotResult | None) -> None:
        """仅在「图像可用 / 质心有效」状态切换时各记一条 debug，避免逐帧刷屏。"""
        image_ok = self._qimage is not None
        centroid_ok = bool(spot is not None and spot.valid)
        if (image_ok, centroid_ok) != self._frame_state:
            self._frame_state = (image_ok, centroid_ok)
            logger.debug(
                "ImagePanel 状态切换: 图像={} 质心有效={} 已标定={}",
                image_ok,
                centroid_ok,
                self._calibrated,
            )

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#161b25"))
        if self._qimage is None or self._spot is None:
            painter.end()
            return
        image_size = self._qimage.size()
        scaled = image_size.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(
            QPoint(
                (self.width() - scaled.width()) // 2,
                (self.height() - scaled.height()) // 2,
            ),
            scaled,
        )
        painter.drawImage(target, self._qimage)

        def map_point(pt: QPointF) -> QPointF:
            return QPointF(
                target.left() + pt.x() * target.width() / image_size.width(),
                target.top() + pt.y() * target.height() / image_size.height(),
            )

        if self._show_center:
            center = map_point(
                QPointF(image_size.width() / 2.0, image_size.height() / 2.0)
            )
            painter.setPen(QPen(Qt.GlobalColor.green, 2))
            painter.drawLine(
                QPointF(center.x() - 9, center.y()),
                QPointF(center.x() + 9, center.y()),
            )
            painter.drawLine(
                QPointF(center.x(), center.y() - 9),
                QPointF(center.x(), center.y() + 9),
            )
        if self._show_calibration and self._calibrated:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(Qt.GlobalColor.blue)
            c = map_point(self._calibration)
            painter.drawEllipse(c, 5, 5)
        if self._show_current and self._spot.valid:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(Qt.GlobalColor.red)
            c = map_point(
                QPointF(self._spot.centroid[0], self._spot.centroid[1])
            )
            painter.drawEllipse(c, 5, 5)

        info = "min:%d  max:%d  fps:%.1f" % (
            self._spot.minimum,
            self._spot.maximum,
            self._spot.trigger_fps,
        )
        box = QRect(
            target.left() + 7,
            target.bottom() - 25,
            min(230, target.width() - 14),
            22,
        )
        painter.fillRect(box, QColor(0, 0, 0, 160))
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(
            box.adjusted(5, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, info
        )
        painter.end()

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        menu = QMenu(self)
        a = menu.addAction("标定质心")
        a.setCheckable(True)
        a.setChecked(self._show_calibration)
        b = menu.addAction("实时质心")
        b.setCheckable(True)
        b.setChecked(self._show_current)
        c = menu.addAction("图像中心")
        c.setCheckable(True)
        c.setChecked(self._show_center)
        chosen = menu.exec(event.globalPos())
        if chosen is not None:
            if chosen is a:
                self._show_calibration = a.isChecked()
            elif chosen is b:
                self._show_current = b.isChecked()
            elif chosen is c:
                self._show_center = c.isChecked()
            self.update()
            logger.debug(
                "ImagePanel 覆盖显示切换: 标定={} 实时={} 中心={}",
                self._show_calibration,
                self._show_current,
                self._show_center,
            )


class Curve(QWidget):
    """对应 mainwindow.cpp 的 Curve。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(120)
        self._values: list[float] = []

    def add(self, value: float) -> None:
        self._values.append(float(value))
        if len(self._values) > 300:
            del self._values[0]
        self.update()

    def clear(self) -> None:
        logger.debug("Curve 清空采样点: count={}", len(self._values))
        self._values.clear()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#e9edf3"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#9aa8b8"), 1))
        painter.drawLine(0, self.height() // 2, self.width(), self.height() // 2)
        if len(self._values) < 2:
            painter.end()
            return
        rng = 1.0
        for value in self._values:
            rng = max(rng, abs(value))
        path = QPainterPath()
        for k, value in enumerate(self._values):
            x = float(k) * self.width() / 299.0
            y = self.height() / 2.0 - value * (self.height() / 2.0 - 8) / rng
            if k == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        painter.setPen(QPen(QColor("#de4040"), 2))
        painter.drawPath(path)
        painter.end()