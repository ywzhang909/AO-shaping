"""通用 CCD 视频显示控件: 单帧 / 并排双帧 + 分析叠加 + ROI 框选。

沿用旧 ``beam_quality.video_widget`` 的显示策略 (针对「显示延迟/撕裂」):

* 每帧每 pane 只构造一次 ``QImage`` (直接引用 numpy 缓冲区, 由显示数组保活),
  一次 ``scaled()`` 得到目标尺寸副本, 再 ``QPixmap.fromImage``;
* 叠加绘制全部发生在缩放后的 pixmap 上 (坐标按缩放比换算), 与显示尺寸无关;
* 保持宽高比, 不做插值 (``FastTransformation``)。

本控件新增:

* :meth:`set_second_frame` / :meth:`set_side_by_side` 并排双帧语义
  (无第二帧时: 左原图 / 右处理后; 有第二帧时: 左右各自处理后);
* :meth:`set_grayscale` / :meth:`set_equalize` 显示前处理 (纯 numpy 管线);
* 左键拖拽框选归一化 ROI (同时作用于两个 pane), 双击复位。

``metrics`` 按鸭子类型读取 (``cx``/``cy``/``ellipse``/``max_value``/
``mean_value``/``sat_ratio``), 不导入任何设备域分析模块。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.common.video_processing import (
    equalize_clahe,
    equalize_global,
    grayscale,
    to_uint8,
)

# 叠加层配色 (深色画面上足够醒目)
_CROSS_COLOR = QColor(80, 255, 140)
_ELLIPSE_COLOR = QColor(80, 200, 255)
_TARGET_COLOR = QColor(255, 190, 60)
_ROI_COLOR = QColor(255, 120, 80)
_INFO_BG = QColor(0, 0, 0, 150)
_INFO_FG = QColor(225, 225, 235)
#: "非实时" 角标: 琥珀底 + 暖白字, 与实时画面的信息条区分开
_NOTE_BG = QColor(96, 68, 20, 225)
_NOTE_FG = QColor(255, 216, 145)

#: 质心十字线的半变体长 (叠加层像素)
CROSSHAIR_ARM_PX = 16.0

#: 均衡模式 (对外 API 的合法取值)
EQUALIZE_MODES: tuple[str, ...] = ("none", "global", "clahe")

#: 工具栏下拉框的显示顺序, 与 :data:`EQUALIZE_MODES` 一一对应
_EQUALIZE_LABELS: tuple[str, ...] = ("不处理", "全局均衡", "CLAHE")

#: 小于该像素距离的拖拽视为点击, 不改变 ROI
_MIN_DRAG_PX = 3.0

#: 无画面时的占位文字
_PLACEHOLDER = "无画面"


class VideoWidget(QWidget):
    """相机画面 + 分析叠加层 (单帧 / 并排双帧 / ROI 框选)。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        show_toolbar: bool = False,
    ) -> None:
        super().__init__(parent)

        self._label = self._make_pane_label()
        self._right_label = self._make_pane_label()
        self._right_label.hide()

        self._array: np.ndarray | None = None
        self._raw_array: np.ndarray | None = None
        self._metrics: object | None = None
        self._fps: float = 0.0
        self._target_contours: list[np.ndarray] | None = None
        #: 非实时角标 (None = 画面跟随实时帧流); 关闭采集后保留最后一帧并标出来
        self._stream_note: str | None = None
        self._label.setAccessibleName("光束画面")
        self.setAccessibleName("光束画面显示")
        self._label.setAccessibleDescription("暂无画面")

        self._second_array: np.ndarray | None = None
        self._second_raw: np.ndarray | None = None
        self._second_metrics: object | None = None
        self._second_fps: float = 0.0

        self._side_by_side = False
        self._grayscale = False
        self._equalize_mode = "none"

        self._roi: tuple[float, float, float, float] | None = None
        self._display_arrays: dict[str, np.ndarray] = {}
        self._display_rects: dict[str, QRectF] = {}

        self._drag_pane: QLabel | None = None
        self._drag_start: QPointF | None = None
        self._drag_current: QPointF | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        if show_toolbar:
            root.addLayout(self._build_toolbar())
        panes = QHBoxLayout()
        panes.setContentsMargins(0, 0, 0, 0)
        panes.setSpacing(2)
        panes.addWidget(self._label, 1)
        panes.addWidget(self._right_label, 1)
        root.addLayout(panes, 1)

        self._label.installEventFilter(self)
        self._right_label.installEventFilter(self)

    # ------------------------------------------------------------------ 接口
    def set_stream_note(self, note: str | None) -> None:
        """标出画面是否实时; ``None`` 表示跟随实时帧流。

        关闭采集后画面保留最后一帧, 但必须让操作员一眼看出它不是实时的:
        角标 + tooltip + 无障碍描述三处同时说明, 不只靠颜色。
        """
        note = note.strip() if note else None
        if note == self._stream_note:
            return
        self._stream_note = note or None
        self._label.setToolTip(self._stream_note or "")
        self._label.setAccessibleDescription(self._stream_note or "实时画面")
        if self._raw_array is not None or self._second_raw is not None:
            self._render()

    @property
    def stream_note(self) -> str | None:
        """当前的非实时角标文字 (实时画面为 None)。"""
        return self._stream_note

    def set_frame(
        self,
        img: np.ndarray,
        metrics: object | None = None,
        fps: float = 0.0,
    ) -> None:
        """显示一帧并刷新叠加层 (``_array`` 保持旧契约的 uint8 灰度数组)。"""
        self._raw_array = np.asarray(img)
        self._array = to_uint8(img)
        self._metrics = metrics
        self._fps = float(fps)
        self._render()

    def set_second_frame(
        self,
        img: np.ndarray | None,
        metrics: object | None = None,
        fps: float = 0.0,
    ) -> None:
        """设置第二帧 (仅并排模式下可见); 传 ``None`` 清除。"""
        if img is None:
            self._second_array = None
            self._second_raw = None
            self._second_metrics = None
            self._second_fps = 0.0
        else:
            self._second_raw = np.asarray(img)
            self._second_array = to_uint8(img)
            self._second_metrics = metrics
            self._second_fps = float(fps)
        self._render()

    def set_target_contours(self, contours: list[np.ndarray] | None) -> None:
        """叠加目标形状线框: 一组多段折线, 坐标与 ``set_frame`` 的数组同空间。

        每个轮廓是 ``(N, 2)`` 的 ``(x, y)`` 点集 (显示数组像素坐标), 按序连成
        折线。``None`` 或空列表清除线框; ROI 生效时坐标自动扣除 ROI 原点。
        """
        if contours:
            self._target_contours = [
                np.asarray(c, dtype=np.float64).reshape(-1, 2) for c in contours
            ]
        else:
            self._target_contours = None
        self._render()

    def set_side_by_side(self, enabled: bool) -> None:
        """开/关并排语义 (右侧 pane 用于处理后帧或第二帧)。"""
        self._side_by_side = bool(enabled)
        self._sync_toolbar()
        self._render()

    def set_grayscale(self, enabled: bool) -> None:
        """显示前是否做 Rec.601 灰度转换 (对已为 2D 的帧无可见变化)。"""
        self._grayscale = bool(enabled)
        self._sync_toolbar()
        self._render()

    def set_equalize(self, mode: str) -> None:
        """设置均衡模式: ``"none"`` / ``"global"`` / ``"clahe"``。"""
        key = str(mode).lower()
        if key not in EQUALIZE_MODES:
            raise ValueError(f"未知均衡模式 {mode!r}, 可选 {EQUALIZE_MODES}")
        self._equalize_mode = key
        self._sync_toolbar()
        self._render()

    def reset_zoom(self) -> None:
        """清除 ROI 框选与拖拽状态, 恢复整幅显示。"""
        self._roi = None
        self._drag_pane = None
        self._drag_start = None
        self._drag_current = None
        self._render()

    def clear(self) -> None:
        """清空画面与 ROI, 保留显示模式 (灰度/均衡/并排) 开关。"""
        self._array = None
        self._raw_array = None
        self._metrics = None
        self._fps = 0.0
        self._target_contours = None
        self._second_array = None
        self._second_raw = None
        self._second_metrics = None
        self._second_fps = 0.0
        self._roi = None
        self._drag_pane = None
        self._drag_start = None
        self._drag_current = None
        self._display_arrays.clear()
        self._display_rects.clear()
        for label in (self._label, self._right_label):
            label.clear()
            label.setText(_PLACEHOLDER)

    # ------------------------------------------------------------- Qt 事件
    def resizeEvent(self, event: QResizeEvent) -> None:  # Qt 覆写点
        super().resizeEvent(event)
        if self._raw_array is not None or self._second_raw is not None:
            self._render()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        """在 pane 标签上实现 ROI 拖拽 (坐标换算到图像归一化坐标)。"""
        if obj is not self._label and obj is not self._right_label:
            return super().eventFilter(obj, event)
        etype = event.type()
        if etype == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton:
                point = event.position()
                key = self._pane_key(obj)
                if self._display_rects.get(key) is not None:
                    self._drag_pane = obj
                    self._drag_start = QPointF(point)
                    self._drag_current = QPointF(point)
                    return True
        elif etype == QEvent.Type.MouseMove:
            if self._drag_pane is obj and self._drag_start is not None:
                self._drag_current = QPointF(event.position())
                self._render()
                return True
        elif etype == QEvent.Type.MouseButtonRelease:
            if self._drag_pane is obj and event.button() == Qt.MouseButton.LeftButton:
                self._finish_drag(QPointF(event.position()))
                return True
        elif etype == QEvent.Type.MouseButtonDblClick:
            if event.button() == Qt.MouseButton.LeftButton:
                self.reset_zoom()
                return True
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------- 工具栏
    def _sync_toolbar(self) -> None:
        """把程序化 setter 的结果回写工具栏 (阻断信号, 避免递归触发 setter)。

        工具栏是可选件 (``show_toolbar=False`` 时不存在), 故按属性存在与否处理。
        """
        grayscale_check = getattr(self, "_grayscale_check", None)
        if (
            grayscale_check is not None
            and grayscale_check.isChecked() != self._grayscale
        ):
            with QSignalBlocker(grayscale_check):
                grayscale_check.setChecked(self._grayscale)

        side_check = getattr(self, "_side_by_side_check", None)
        if side_check is not None and side_check.isChecked() != self._side_by_side:
            with QSignalBlocker(side_check):
                side_check.setChecked(self._side_by_side)

        equalize_combo = getattr(self, "_equalize_combo", None)
        if equalize_combo is not None:
            index = EQUALIZE_MODES.index(self._equalize_mode)
            if equalize_combo.currentIndex() != index:
                with QSignalBlocker(equalize_combo):
                    equalize_combo.setCurrentIndex(index)

    def _build_toolbar(self) -> QHBoxLayout:
        """构造可选工具栏, 控件直连对应 setter。"""
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        bar.setSpacing(6)

        self._grayscale_check = QCheckBox("灰度")
        self._grayscale_check.toggled.connect(self.set_grayscale)
        bar.addWidget(self._grayscale_check)

        self._equalize_combo = QComboBox()
        self._equalize_combo.addItems(list(_EQUALIZE_LABELS))
        self._equalize_combo.currentIndexChanged.connect(self._on_equalize_index)
        bar.addWidget(self._equalize_combo)

        self._side_by_side_check = QCheckBox("并排")
        self._side_by_side_check.toggled.connect(self.set_side_by_side)
        bar.addWidget(self._side_by_side_check)

        self._reset_button = QPushButton("复位 ROI")
        self._reset_button.clicked.connect(self.reset_zoom)
        bar.addWidget(self._reset_button)

        bar.addStretch(1)
        return bar

    def _on_equalize_index(self, index: int) -> None:
        """把下拉框下标映射成均衡模式名。"""
        if 0 <= index < len(EQUALIZE_MODES):
            self.set_equalize(EQUALIZE_MODES[index])

    # ------------------------------------------------------------- 渲染
    def _render(self) -> None:
        """按显示模式组装左右 pane 的数组并重绘。"""
        self._right_label.setVisible(self._side_by_side)

        left_arr: np.ndarray | None = None
        left_origin = (0.0, 0.0)
        right_arr: np.ndarray | None = None
        right_origin = (0.0, 0.0)
        right_metrics: object | None = None
        right_fps = 0.0

        if self._side_by_side:
            if self._second_raw is not None:
                left_arr, left_origin = self._prepare(self._raw_array)
                right_arr, right_origin = self._prepare(self._second_raw)
                right_metrics = self._second_metrics
                right_fps = self._second_fps
            else:
                left_arr, left_origin = self._prepare(self._raw_array, raw=True)
                right_arr, right_origin = self._prepare(self._raw_array)
        else:
            left_arr, left_origin = self._prepare(self._raw_array)

        self._render_pane(
            self._label, "left", left_arr, self._metrics, self._fps, True, left_origin
        )
        self._render_pane(
            self._right_label,
            "right",
            right_arr,
            right_metrics,
            right_fps,
            False,
            right_origin,
        )

    def _prepare(
        self,
        src: np.ndarray | None,
        *,
        raw: bool = False,
    ) -> tuple[np.ndarray | None, tuple[float, float]]:
        """源帧 → (裁剪后的显示数组, ROI 像素原点)。"""
        if src is None:
            return None, (0.0, 0.0)
        processed = to_uint8(src) if raw else self._process(src)
        return self._crop(processed)

    def _process(self, src: np.ndarray) -> np.ndarray:
        """按当前开关做灰度与均衡 (输出 2D uint8)。"""
        arr = grayscale(src) if self._grayscale else to_uint8(src)
        if self._equalize_mode == "global":
            arr = equalize_global(arr)
        elif self._equalize_mode == "clahe":
            arr = equalize_clahe(arr)
        return to_uint8(arr)

    def _crop(self, arr: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
        """按归一化 ROI 裁剪, 返回连续数组与该 pane 的像素原点。"""
        roi = self._roi
        if roi is None or arr.size == 0:
            return arr, (0.0, 0.0)
        height, width = int(arr.shape[0]), int(arr.shape[1])
        x0 = int(round(roi[0] * width))
        x1 = int(round(roi[2] * width))
        y0 = int(round(roi[1] * height))
        y1 = int(round(roi[3] * height))
        x0 = max(0, min(x0, width - 1))
        x1 = max(x0 + 1, min(x1, width))
        y0 = max(0, min(y0, height - 1))
        y1 = max(y0 + 1, min(y1, height))
        return (
            np.ascontiguousarray(arr[y0:y1, x0:x1]),
            (float(x0), float(y0)),
        )

    def _render_pane(
        self,
        label: QLabel,
        key: str,
        arr: np.ndarray | None,
        metrics: object | None,
        fps: float,
        show_contours: bool,
        origin: tuple[float, float],
    ) -> None:
        """把一帧画进 pane: 单次 QImage + 缩放 + 叠加层。"""
        if arr is None or arr.size == 0:
            self._display_arrays.pop(key, None)
            self._display_rects.pop(key, None)
            label.clear()
            label.setText(_PLACEHOLDER)
            return

        self._display_arrays[key] = arr
        height, width = int(arr.shape[0]), int(arr.shape[1])
        image = QImage(
            arr.data,
            width,
            height,
            int(arr.strides[0]),
            QImage.Format.Format_Grayscale8,
        )
        target = label.size()
        if target.width() < 2 or target.height() < 2:
            target = QSize(width, height)
        scaled = image.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        offset_x = (target.width() - scaled.width()) / 2.0
        offset_y = (target.height() - scaled.height()) / 2.0
        self._display_rects[key] = QRectF(
            offset_x,
            offset_y,
            float(scaled.width()),
            float(scaled.height()),
        )

        pixmap = QPixmap.fromImage(scaled)
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            scale = scaled.width() / width if width else 1.0
            self._paint_overlay(
                painter,
                scale,
                metrics,
                fps,
                origin[0],
                origin[1],
                show_contours,
            )
            self._paint_drag_rect(painter, label, offset_x, offset_y)
        finally:
            painter.end()
        label.setPixmap(pixmap)

    def _paint_overlay(
        self,
        painter: QPainter,
        scale: float,
        metrics: object | None,
        fps: float,
        origin_x: float,
        origin_y: float,
        show_contours: bool,
    ) -> None:
        """质心十字、椭圆、目标线框与信息条 (坐标扣除 ROI 原点)。"""
        info = f"fps {fps:5.1f}"
        if metrics is not None:
            cx = getattr(metrics, "cx", None)
            cy = getattr(metrics, "cy", None)
            if cx is not None and cy is not None:
                painter.setPen(QPen(_CROSS_COLOR, 1.4))
                px = (float(cx) - origin_x) * scale
                py = (float(cy) - origin_y) * scale
                arm = CROSSHAIR_ARM_PX
                painter.drawLine(QPointF(px - arm, py), QPointF(px + arm, py))
                painter.drawLine(QPointF(px, py - arm), QPointF(px, py + arm))

            ellipse = getattr(metrics, "ellipse", None)
            if ellipse is not None:
                semi_major = getattr(ellipse, "semi_major", None)
                center = getattr(ellipse, "center", None)
                if (
                    semi_major is not None
                    and float(semi_major) > 0.5
                    and center is not None
                    and len(center) >= 2
                ):
                    painter.setPen(QPen(_ELLIPSE_COLOR, 1.4))
                    painter.save()
                    painter.translate(
                        (float(center[0]) - origin_x) * scale,
                        (float(center[1]) - origin_y) * scale,
                    )
                    painter.rotate(float(getattr(ellipse, "angle_deg", 0.0) or 0.0))
                    a = float(semi_major) * scale
                    b = float(getattr(ellipse, "semi_minor", 0.0) or 0.0) * scale
                    painter.drawEllipse(QRectF(-a, -b, 2.0 * a, 2.0 * b))
                    painter.restore()

            max_value = getattr(metrics, "max_value", None)
            mean_value = getattr(metrics, "mean_value", None)
            sat_ratio = getattr(metrics, "sat_ratio", None)
            if (
                max_value is not None
                and mean_value is not None
                and sat_ratio is not None
            ):
                info = (
                    f"fps {fps:5.1f}   max {float(max_value):5.1f}   "
                    f"mean {float(mean_value):6.2f}   "
                    f"sat {float(sat_ratio) * 100:5.2f}%"
                )

        if show_contours and self._target_contours:
            painter.setPen(QPen(_TARGET_COLOR, 1.8))
            for contour in self._target_contours:
                if contour.shape[0] < 2:
                    continue
                points = QPolygonF(
                    [
                        QPointF(
                            (float(x) - origin_x) * scale,
                            (float(y) - origin_y) * scale,
                        )
                        for x, y in contour
                    ]
                )
                painter.drawPolyline(points)

        font = QFont()
        font.setPointSize(9)
        painter.setFont(font)
        metrics_font = QFontMetrics(font)
        bounds = metrics_font.boundingRect(info)
        bar_height = float(bounds.height()) + 6.0
        painter.fillRect(
            QRectF(6.0, 6.0, float(bounds.width()) + 12.0, bar_height),
            _INFO_BG,
        )
        painter.setPen(QPen(_INFO_FG, 1.0))
        painter.drawText(
            QPointF(12.0, 6.0 + float(bounds.height())),
            info,
        )

        note = self._stream_note
        if note and show_contours:
            device = painter.device()
            bar_width = float(device.width()) if device is not None else 0.0
            if bar_width > 24.0:
                note_width = float(metrics_font.horizontalAdvance(note) + 16)
                note_width = min(note_width, bar_width - 12.0)
                note_rect = QRectF(
                    max(bar_width - note_width - 6.0, 6.0),
                    6.0,
                    note_width,
                    bar_height,
                )
                painter.fillRect(note_rect, _NOTE_BG)
                painter.setPen(QPen(_NOTE_FG))
                painter.drawText(
                    note_rect,
                    int(Qt.AlignmentFlag.AlignCenter),
                    metrics_font.elidedText(
                        note, Qt.TextElideMode.ElideRight, int(note_width - 12)
                    ),
                )

    def _paint_drag_rect(
        self,
        painter: QPainter,
        label: QLabel,
        offset_x: float,
        offset_y: float,
    ) -> None:
        """拖拽中的 ROI 预览框 (标签坐标 → pixmap 坐标)。"""
        if (
            label is not self._drag_pane
            or self._drag_start is None
            or self._drag_current is None
        ):
            return
        start = self._drag_start - QPointF(offset_x, offset_y)
        current = self._drag_current - QPointF(offset_x, offset_y)
        painter.setPen(QPen(_ROI_COLOR, 1.2, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(start, current).normalized())

    # ------------------------------------------------------------- ROI 交互
    def _pane_key(self, label: QLabel) -> str:
        """pane 标签 → ``_display_arrays`` 键。"""
        return "left" if label is self._label else "right"

    def _point_to_norm(self, key: str, point: QPointF) -> tuple[float, float] | None:
        """标签坐标 → 全图归一化坐标 (叠加当前 ROI 映射)。"""
        rect = self._display_rects.get(key)
        if rect is None or rect.width() <= 0.0 or rect.height() <= 0.0:
            return None
        fx = (point.x() - rect.left()) / rect.width()
        fy = (point.y() - rect.top()) / rect.height()
        fx = min(max(fx, 0.0), 1.0)
        fy = min(max(fy, 0.0), 1.0)
        if self._roi is not None:
            x0, y0, x1, y1 = self._roi
            return (x0 + fx * (x1 - x0), y0 + fy * (y1 - y0))
        return (fx, fy)

    def _finish_drag(self, end: QPointF) -> None:
        """拖拽松手: 过短忽略, 否则写入归一化 ROI。"""
        start = self._drag_start
        pane = self._drag_pane
        self._drag_pane = None
        self._drag_start = None
        self._drag_current = None
        if start is None or pane is None:
            self._render()
            return
        delta = end - start
        if (delta.x() ** 2 + delta.y() ** 2) ** 0.5 < _MIN_DRAG_PX:
            self._render()
            return
        key = self._pane_key(pane)
        start_norm = self._point_to_norm(key, start)
        end_norm = self._point_to_norm(key, end)
        if start_norm is None or end_norm is None:
            self._render()
            return
        x0, x1 = sorted((start_norm[0], end_norm[0]))
        y0, y1 = sorted((start_norm[1], end_norm[1]))
        if x1 - x0 <= 0.0 or y1 - y0 <= 0.0:
            self._render()
            return
        self._roi = (x0, y0, x1, y1)
        self._render()

    # ------------------------------------------------------------- 辅助
    def _make_pane_label(self) -> QLabel:
        """构造一个 pane 标签 (深色背景 + 居中占位 + 十字光标)。"""
        label = QLabel(_PLACEHOLDER)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumSize(QSize(480, 320))
        label.setStyleSheet("background-color: #12121a; color: #8a8a96;")
        label.setCursor(Qt.CursorShape.CrossCursor)
        return label
