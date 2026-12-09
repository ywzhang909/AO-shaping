"""蚊虫识别监视界面：工作线程结果的只读呈现层。

职责边界：

- 界面**不碰相机、不做推理**；所有采集与判定都在
  :class:`ao_shaping.gui.mosquito_tracker.worker.TrackerWorker` 的后台线程里。
- ``QTimer``（33 ms）拉取 ``status()`` 与 ``latest()``，最新帧覆盖旧帧，
  界面永远不会因为刷新慢而堆积队列。
- 只显示「本帧已确认、且离图像中心最近」的目标；``target is None`` 时
  显示 ``--`` 与「未检出」，绝不把预测点当检测。
- ``generation`` 不一致的帧一律丢弃（工作线程断开/重连时递增）。
- 叠加框只取 ``FrameAnalysis.current_confirmations``（本帧真实观测），确认帧里
  夹带的上一帧种子观测不会被画到当帧。
- 录像开关只把「是否启用 + 预卷/录后秒数」交给
  :meth:`TrackerWorker.configure_recording`，编码与落盘全在录像模块的后台线程；
  界面只读 :meth:`TrackerWorker.recording_status` 显示状态与最近片段路径。

视觉沿用 ``dual_spot_fsm`` 的仪器面板：纸白卡片、墨色文字、单一青绿强调色，
唯一深色面是图像观察井；图像叠加层取 ``theme`` 的 ``IMAGE_* / OVERLAY_*`` 色板。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger
from PySide6.QtCore import QPointF, QRectF, QSizeF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QCloseEvent,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.dual_spot_fsm.theme import (
    DANGER,
    IMAGE_BORDER,
    IMAGE_SUB_TEXT,
    IMAGE_TEXT,
    IMAGE_WELL,
    OVERLAY_BAD,
    OVERLAY_CALIBRATION,
    OVERLAY_GOOD,
    SURFACE,
    make_field_label,
    make_hairline,
    make_section_label,
    repolish,
    set_button_variant,
)
from ao_shaping.gui.mosquito_tracker.detector import FrameAnalysis, Observation
from ao_shaping.gui.mosquito_tracker.sources import (
    CAMERA_KIND_LABELS,
    CameraSourceSpec,
    SIM_BASE_EXPOSURE_MS,
    SIM_GAIN_MAX,
    SIM_GAIN_MIN,
)
from ao_shaping.gui.mosquito_tracker.worker import (
    MonitorFrame,
    MonitorStatus,
    TrackerWorker,
)

#: 界面刷新周期（约 30 fps 的只读拉取，不参与采集节拍）。
_REFRESH_INTERVAL_MS = 33
#: 右侧信息栏固定宽度。
_SIDEBAR_WIDTH = 360
#: 录像预卷 / 录后秒数的界面默认值（与录像模块默认一致，1.5 s / 3 s）。
_DEFAULT_PRE_ROLL_S = 1.5
_DEFAULT_POST_ROLL_S = 3.0
#: 最近片段路径在侧栏里单行省略，超出部分靠 tooltip 与复制按钮取全。
_CLIP_PATH_MAX_CHARS = 40

_STATE_TEXT: dict[str, str] = {
    "disconnected": "未连接",
    "connecting": "连接中",
    "background": "建立背景",
    "running": "运行中",
    "error": "错误",
}

_STATE_SEVERITY: dict[str, str] = {
    "disconnected": "normal",
    "connecting": "warning",
    "background": "warning",
    "running": "success",
    "error": "error",
}

#: 状态栏里点亮的状态色点（``●`` 为纯装饰字符，不属于文案）。
_STATE_DOT = "●"

#: 顶部胶囊里的录像指示：光点 + 文字，随录像状态换色（``recState``）。
_RECORD_TEXT: dict[str, str] = {
    "idle": "未启用",
    "armed": "录像就绪",
    "recording": "录像中",
    "error": "录像异常",
}

#: 录像状态 → ``statusLabel`` 的 severity。主题只给 normal/success/warning/error
#: 四档，因此「录像就绪」走 warning（琥珀，提醒开始录像），「录像中」走 error
#: 档的红色以示醒目；未启用回落到 normal。
_RECORD_SEVERITY: dict[str, str] = {
    "idle": "normal",
    "armed": "warning",
    "recording": "error",
    "error": "error",
}


def _is_finite(value: float | None) -> bool:
    """``value`` 是可显示的有限实数（排除 ``None`` / NaN / inf）。"""
    return value is not None and bool(np.isfinite(value))


def _format_float(value: float | None, digits: int = 1) -> str:
    """定点数值；缺失或非有限值统一显示 ``--``。"""
    if not _is_finite(value):
        return "--"
    return f"{float(value):.{digits}f}"


def _format_pair(pair: tuple[float, float] | None) -> str:
    """图像坐标对；任一分量不可显示即整体显示 ``--``。"""
    if pair is None or len(pair) != 2:
        return "--"
    if not (_is_finite(pair[0]) and _is_finite(pair[1])):
        return "--"
    return f"({pair[0]:.1f}, {pair[1]:.1f})"


def _format_exposure(value: float | None) -> str:
    """曝光读数（毫秒）；单位随数值出现，缺失显示 ``--``。"""
    if not _is_finite(value):
        return "--"
    return f"{float(value):.2f} ms"


def _format_fps(value: float | None) -> str:
    """帧率读数；``0`` 视为尚未测到，显示 ``--`` 而非假的 0 fps。"""
    if not _is_finite(value) or float(value) <= 0.0:
        return "--"
    return f"{float(value):.1f} fps"


def _state_text(state: str) -> str:
    """状态码到中文文案；未知状态保留原码以免静默误解。"""
    return _STATE_TEXT.get(state, state or "未知")


def _state_severity(state: str) -> str:
    """状态码到 ``statusLabel`` 的 severity 属性。"""
    return _STATE_SEVERITY.get(state, "normal")


def _record_mode(enabled: bool, recording: bool, error: str) -> str:
    """录像状态码：``error`` 报错 > ``idle`` 未启用 > ``recording`` 录像中 >
    ``armed`` 已启用待触发。"""
    if error:
        return "error"
    if not enabled:
        return "idle"
    return "recording" if recording else "armed"


def _short_path(path: str, limit: int = _CLIP_PATH_MAX_CHARS) -> str:
    """中间省略的单行路径；全路径交给 tooltip 与复制按钮。"""
    if len(path) <= limit:
        return path
    tail = max(1, limit - 1) // 2
    head = max(1, limit - 1 - tail)
    return f"{path[:head]}…{path[-tail:]}"


def _current_frame_observations(analysis: FrameAnalysis) -> tuple[Observation, ...]:
    """当帧允许画框的观测：只取 ``frame_index`` 等于当前绝对帧号的确认观测。

    这是渲染侧的第二道锁：即使上游把上一帧的种子观测一并塞进 ``confirmed``，
    也不会在当帧画出过期框。``current_confirmations`` 缺失时退化为用
    ``confirmed`` 自行按帧号过滤，绝不整份照画。
    """
    confirmations = getattr(analysis, "current_confirmations", None)
    if confirmations is not None:
        return tuple(confirmations)
    return tuple(
        obs for obs in analysis.confirmed if obs.frame_index == analysis.frame_index
    )


def _mono_font(point_size: float, *, bold: bool = False) -> QFont:
    """等宽字体（中文回落到主题字族，离屏也不会出方框）。"""
    font = QFont()
    font.setFamilies(["Consolas", "Microsoft YaHei UI"])
    font.setPointSizeF(point_size)
    font.setBold(bold)
    return font


def _to_qimage(image: np.ndarray) -> QImage | None:
    """uint8 单通道数组转 ``QImage``；不合法输入返回 ``None``（不伪造画面）。"""
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        logger.debug(
            "MosquitoImagePanel 跳过非法帧: shape={} dtype={}",
            getattr(image, "shape", None),
            getattr(image, "dtype", None),
        )
        return None
    contiguous = np.ascontiguousarray(image)
    height, width = contiguous.shape
    qimage = QImage(
        contiguous.tobytes(),
        width,
        height,
        width,
        QImage.Format.Format_Grayscale8,
    )
    if qimage.isNull():
        logger.warning("MosquitoImagePanel 构造 QImage 失败: {}x{}", width, height)
        return None
    qimage._keep = contiguous  # 持有缓冲区引用，防止底层字节被回收
    return qimage


class MosquitoImagePanel(QWidget):
    """图像观察井：等比缩放 + 中心十字 + 最近确认目标标记。

    清空画面用 :meth:`set_frame` 传 ``None``；占位文案可通过
    :meth:`set_message` 按连接状态替换，默认即「未连接 · 点击「连接」开始」。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._frame: MonitorFrame | None = None
        self._image: QImage | None = None
        self._placeholder = "未连接 · 点击「连接」开始"
        self._detail = "选择相机来源后连接"

    # ---------------------------------------------------------------- 数据入口
    @property
    def has_frame(self) -> bool:
        """当前是否持有可绘制的一帧。"""
        return self._frame is not None and self._image is not None

    def set_frame(self, frame: MonitorFrame | None) -> None:
        """设置（或清空）当前帧；``None`` 回到占位画面。"""
        if frame is None:
            self._frame = None
            self._image = None
            self.update()
            return
        qimage = _to_qimage(frame.frame)
        if qimage is None:
            self._frame = None
            self._image = None
            self.update()
            return
        self._frame = frame
        self._image = qimage
        self.update()

    def set_message(self, text: str, detail: str = "") -> None:
        """替换无画面时的占位文案（仅内容变化时重绘）。"""
        if text == self._placeholder and detail == self._detail:
            return
        self._placeholder = text
        self._detail = detail
        self.update()

    # -------------------------------------------------------------------- 绘制
    def _geometry(self) -> tuple[QRectF, QRectF, float]:
        """返回 ``(观察井, 图像可用内区, 缩放比例)``；无图时比例为 0。"""
        well = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        inner = well.adjusted(6, 6, -6, -6)
        if self._image is None:
            return well, inner, 0.0
        width = self._image.width()
        height = self._image.height()
        if width <= 0 or height <= 0 or inner.width() <= 0 or inner.height() <= 0:
            return well, inner, 0.0
        scale = min(inner.width() / width, inner.height() / height)
        return well, inner, float(scale)

    def paintEvent(self, event) -> None:
        """纸白卡片 + 深色观察井 + 等比图像 + 叠加标记。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        painter.fillRect(self.rect(), QColor(SURFACE))
        well, inner, scale = self._geometry()

        painter.setPen(QPen(QColor(IMAGE_BORDER), 1))
        painter.setBrush(QColor(IMAGE_WELL))
        painter.drawRoundedRect(well, 8, 8)

        clip = QPainterPath()
        clip.addRoundedRect(well, 8, 8)
        painter.save()
        painter.setClipPath(clip)
        if self._frame is None or self._image is None or scale <= 0.0:
            self._paint_placeholder(painter, inner)
        else:
            self._paint_frame(painter, inner, scale)
        painter.restore()

        # 边框最后补一笔，保证图像不会盖住 1 px 观察井轮廓。
        painter.setPen(QPen(QColor(IMAGE_BORDER), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(well, 8, 8)

    def _paint_placeholder(self, painter: QPainter, inner: QRectF) -> None:
        """安静取景环 + 两行占位文案。"""
        center = inner.center()
        painter.setPen(QPen(QColor(IMAGE_BORDER), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, 36.0, 36.0)
        painter.drawEllipse(center, 21.0, 21.0)

        painter.setPen(QColor(IMAGE_TEXT))
        painter.setFont(_mono_font(11.0, bold=True))
        title_rect = QRectF(
            inner.left(),
            center.y() + 10.0,
            inner.width(),
            30.0,
        )
        painter.drawText(
            title_rect,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            self._placeholder,
        )
        if not self._detail:
            return
        painter.setPen(QColor(IMAGE_SUB_TEXT))
        painter.setFont(_mono_font(8.5))
        detail_rect = QRectF(
            inner.left(),
            center.y() + 34.0,
            inner.width(),
            22.0,
        )
        painter.drawText(
            detail_rect,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            self._detail,
        )

    def _paint_frame(self, painter: QPainter, inner: QRectF, scale: float) -> None:
        """绘制一帧与全部叠加层。"""
        frame = self._frame
        image = self._image
        if frame is None or image is None:  # 内部不变量；调用方已判空
            return
        width = image.width() * scale
        height = image.height() * scale
        target = QRectF(
            QPointF(
                inner.center().x() - width / 2.0,
                inner.center().y() - height / 2.0,
            ),
            QSizeF(width, height),
        )
        painter.drawImage(target, image)

        def to_point(x: float, y: float) -> QPointF:
            return QPointF(
                target.left() + (float(x) + 0.5) * scale,
                target.top() + (float(y) + 0.5) * scale,
            )

        def to_box(box_x: float, box_y: float, box_w: float, box_h: float) -> QRectF:
            return QRectF(
                target.left() + float(box_x) * scale,
                target.top() + float(box_y) * scale,
                float(box_w) * scale,
                float(box_h) * scale,
            )

        analysis = frame.analysis
        center_point = to_point(*analysis.center)
        self._paint_crosshair(painter, center_point)
        self._paint_confirmed(painter, target, to_point)

        if analysis.valid and analysis.target is not None:
            self._paint_target(
                painter,
                analysis.target,
                target,
                center_point,
                to_point,
                to_box,
            )
        if not analysis.valid:
            self._paint_invalid_badge(painter, inner)
        self._paint_legend(painter, inner)

    def _paint_crosshair(self, painter: QPainter, point: QPointF) -> None:
        """中心十字：细线 + 小圆，颜色弱于目标标记。"""
        color = QColor(IMAGE_SUB_TEXT)
        color.setAlpha(220)
        pen = QPen(color, 1.0)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        gap, tick = 5.0, 7.0
        painter.drawLine(
            QPointF(point.x() - gap - tick, point.y()), QPointF(point.x() - gap, point.y())
        )
        painter.drawLine(
            QPointF(point.x() + gap, point.y()), QPointF(point.x() + gap + tick, point.y())
        )
        painter.drawLine(
            QPointF(point.x(), point.y() - gap - tick), QPointF(point.x(), point.y() - gap)
        )
        painter.drawLine(
            QPointF(point.x(), point.y() + gap), QPointF(point.x(), point.y() + gap + tick)
        )
        painter.drawEllipse(point, 5.0, 5.0)

    def _paint_confirmed(
        self,
        painter: QPainter,
        target: QRectF,
        to_point,
    ) -> None:
        """非最近目标的已确认观测：冷色小圈，只做环境提示。"""
        frame = self._frame
        if frame is None:
            return
        analysis = frame.analysis
        nearest_id = None if analysis.target is None else analysis.target.track_id
        pen = QPen(QColor(OVERLAY_CALIBRATION), 1.2)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for observation in _current_frame_observations(analysis):
            if observation.track_id == nearest_id:
                continue
            point = to_point(observation.cx, observation.cy)
            if not target.contains(point):
                continue
            radius = float(
                max(6.0, min(22.0, 0.5 * max(observation.bbox_w, observation.bbox_h) + 4.0))
            )
            painter.drawEllipse(point, radius, radius)

    def _paint_target(
        self,
        painter: QPainter,
        observation,
        target: QRectF,
        center_point: QPointF,
        to_point,
        to_box,
    ) -> None:
        """最近确认目标：亮色圆 + bbox + 「目标 #id」标签。"""
        point = to_point(observation.cx, observation.cy)
        box = None
        if observation.bbox_w > 0 and observation.bbox_h > 0:
            box = to_box(
                observation.bbox_x,
                observation.bbox_y,
                observation.bbox_w,
                observation.bbox_h,
            )
        radius = 12.0
        if box is not None:
            radius = max(
                12.0,
                min(60.0, 0.5 * float(np.hypot(box.width(), box.height())) + 5.0),
            )

        accent = QColor(OVERLAY_GOOD)
        if box is not None:
            box_pen = QPen(accent, 1.4)
            painter.setPen(box_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(box)

        ring_pen = QPen(accent, 2.0)
        painter.setPen(ring_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(point, radius, radius)
        painter.setBrush(accent)
        painter.drawEllipse(point, 2.0, 2.0)

        text = f"目标 #{observation.track_id}"
        font = _mono_font(8.5, bold=True)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        plate_w = float(metrics.horizontalAdvance(text)) + 14.0
        plate_h = float(metrics.height()) + 8.0
        # 标签放到圆心背离图像中心的一侧，避免遮住十字与目标之间的连线。
        side = 1.0 if point.x() >= center_point.x() else -1.0
        if side > 0:
            left = point.x() + radius + 7.0
        else:
            left = point.x() - radius - 7.0 - plate_w
        if left < target.left() + 4.0 or left + plate_w > target.right() - 4.0:
            side = -side
            left = (
                point.x() + radius + 7.0
                if side > 0
                else point.x() - radius - 7.0 - plate_w
            )
        if left < target.left() + 4.0 or left + plate_w > target.right() - 4.0:
            left = min(
                max(point.x() - plate_w / 2.0, target.left() + 4.0),
                target.right() - plate_w - 4.0,
            )
        top = min(
            max(point.y() - plate_h / 2.0, target.top() + 4.0),
            target.bottom() - plate_h - 4.0,
        )
        plate = QRectF(left, top, plate_w, plate_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 175))
        painter.drawRoundedRect(plate, 5, 5)
        painter.setPen(accent)
        painter.drawText(
            plate.adjusted(7.0, 4.0, -7.0, -4.0),
            Qt.AlignmentFlag.AlignCenter,
            text,
        )

    def _paint_invalid_badge(self, painter: QPainter, inner: QRectF) -> None:
        """无效帧提示：把画面压暗一档，左上角写明原因。"""
        painter.fillRect(inner, QColor(0, 0, 0, 46))
        text = "曝光突变 · 本帧无检测"
        font = _mono_font(8.0, bold=True)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        plate = QRectF(
            inner.left() + 10.0,
            inner.top() + 10.0,
            float(metrics.horizontalAdvance(text)) + 16.0,
            float(metrics.height()) + 8.0,
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 170))
        painter.drawRoundedRect(plate, 5, 5)
        painter.setPen(QColor(OVERLAY_BAD))
        painter.drawText(
            plate.adjusted(8.0, 3.0, -8.0, -3.0),
            Qt.AlignmentFlag.AlignCenter,
            text,
        )

    def _paint_legend(self, painter: QPainter, inner: QRectF) -> None:
        """左下角图例：中心与最近确认目标。"""
        rows = (
            (IMAGE_SUB_TEXT, "＋ 中心"),
            (OVERLAY_GOOD, "● 最近确认目标"),
        )
        font = _mono_font(8.0)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        row_height = metrics.height() + 2.0
        width = max(metrics.horizontalAdvance(text) for _, text in rows) + 16.0
        height = row_height * len(rows) + 8.0
        plate = QRectF(
            inner.left() + 10.0,
            inner.bottom() - height - 10.0,
            float(width),
            float(height),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 160))
        painter.drawRoundedRect(plate, 5, 5)
        for index, (color, text) in enumerate(rows):
            row = plate.adjusted(
                8.0,
                4.0 + index * row_height,
                -8.0,
                -4.0 - (len(rows) - 1 - index) * row_height,
            )
            painter.setPen(QColor(color))
            painter.drawText(
                row,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                text,
            )


class MosquitoMonitorWindow(QMainWindow):
    """蚊虫识别监视线程的界面壳：拉取状态、驱动按钮、渲染最新帧。"""

    def __init__(
        self, worker: TrackerWorker, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.worker = worker

        self._generation: int | None = None
        self._shown: tuple[int, int] | None = None
        self._connect_mode: str | None = None
        self._severity: str | None = None
        self._last_clip_path = ""

        self.setWindowTitle("蚊虫识别监视")
        self.setMinimumSize(1040, 660)
        self.resize(1280, 880)
        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(_REFRESH_INTERVAL_MS)
        self._timer.timeout.connect(self.refresh_from_worker)
        self._timer.start()

        self.refresh_from_worker()

    # ------------------------------------------------------------------ 构建
    def _build_ui(self) -> None:
        """中央控件：顶部命令条 + 左观察井 + 右信息栏 + 底部说明。"""
        central = QWidget(self)
        central.setObjectName("centralwidget")
        self.setCentralWidget(central)

        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        content = QWidget(central)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(14, 12, 14, 12)
        content_layout.setSpacing(10)
        content_layout.addWidget(self._build_top_bar(content))

        body = QWidget(content)
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(12)

        self.panel = MosquitoImagePanel(body)
        body_layout.addWidget(self.panel, 1)
        body_layout.addWidget(self._build_sidebar(body), 0)

        content_layout.addWidget(body, 1)
        outer.addWidget(content, 1)
        outer.addWidget(self._build_footer(central))

    def _build_top_bar(self, parent: QWidget) -> QFrame:
        """品牌 + 监视范围 + 右侧状态胶囊（对应 dual_spot_fsm 的 ``topBar``）。"""
        top_bar = QFrame(parent)
        top_bar.setObjectName("topBar")
        top_bar.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )

        bar = QHBoxLayout(top_bar)
        bar.setContentsMargins(14, 6, 10, 6)
        bar.setSpacing(10)

        mark = QLabel("◎", top_bar)
        mark.setObjectName("brandMark")
        mark.setFixedSize(22, 22)
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setFont(_mono_font(11.0, bold=True))
        mark.setStyleSheet(f"color: {SURFACE};")

        brand = QLabel("蚊虫识别监视", top_bar)
        brand.setObjectName("brandTitle")
        tag = QLabel("冻结中值背景 · 双帧确认 · 最近目标", top_bar)
        tag.setObjectName("brandTag")

        bar.addWidget(mark)
        bar.addWidget(brand)
        bar.addWidget(tag)
        bar.addStretch(1)

        pill = QFrame(top_bar)
        pill.setObjectName("card")
        pill_layout = QHBoxLayout(pill)
        pill_layout.setContentsMargins(9, 1, 9, 1)
        pill_layout.setSpacing(0)
        self.top_status = QLabel(f"{_STATE_DOT} 未连接", pill)
        self.top_status.setObjectName("statusLabel")
        self.top_status.setProperty("severity", "normal")
        pill_layout.addWidget(self.top_status)
        bar.addWidget(pill)

        # 录像指示胶囊：只有启用录像后才出现，避免空闲时占位。
        self.recording_pill = QLabel("", top_bar)
        self.recording_pill.setObjectName("statusLabel")
        self.recording_pill.setProperty("severity", "normal")
        self.recording_pill.setToolTip("录像未启用：在右侧「录像」卡片打开开关")
        self.recording_pill.hide()
        bar.addWidget(self.recording_pill)
        return top_bar

    def _build_sidebar(self, parent: QWidget) -> QScrollArea:
        """固定宽度的卡片栈；小窗口下只让这一列滚动。"""
        scroll = QScrollArea(parent)
        scroll.setFixedWidth(_SIDEBAR_WIDTH)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        content = QWidget(scroll)
        content.setObjectName("scrollContent")
        stack = QVBoxLayout(content)
        stack.setContentsMargins(0, 0, 2, 0)
        stack.setSpacing(10)

        stack.addWidget(self._build_source_card(content))
        stack.addWidget(self._build_status_card(content))
        stack.addWidget(self._build_target_card(content))
        stack.addWidget(self._build_algorithm_card(content))
        stack.addWidget(self._build_recording_card(content))
        stack.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _make_card(
        self, parent: QWidget, index: str, title: str, tag: str = ""
    ) -> tuple[QFrame, QVBoxLayout]:
        """卡片骨架：编号章 + 标题 + 可选右标签（沿用 settingsdialog 的节奏）。"""
        frame = QFrame(parent)
        frame.setObjectName("card")
        frame.setFrameShape(QFrame.Shape.NoFrame)
        body = QVBoxLayout(frame)
        body.setContentsMargins(16, 13, 16, 14)
        body.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(9)
        chip = QLabel(index, frame)
        chip.setObjectName("indexChip")
        chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chip.setFixedSize(24, 18)
        title_label = QLabel(title, frame)
        title_label.setObjectName("cardTitle")
        head.addWidget(chip)
        head.addWidget(title_label)
        head.addStretch(1)
        if tag:
            tag_label = QLabel(tag, frame)
            tag_label.setObjectName("cardTag")
            head.addWidget(tag_label)
        body.addLayout(head)
        return frame, body

    def _value_label(
        self,
        parent: QWidget,
        text: str = "--",
        *,
        size: float = 9.5,
        bold: bool = False,
    ) -> QLabel:
        """右对齐的等宽读数标签。"""
        label = QLabel(text, parent)
        label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        label.setFont(_mono_font(size, bold=bold))
        return label

    def _make_seconds_spin(
        self, parent: QWidget, value: float, *, maximum: float
    ) -> QDoubleSpinBox:
        """秒数输入（0.1 s 步进、1 位小数）；与卡片里的其它数字同字体节奏。"""
        spin = QDoubleSpinBox(parent)
        spin.setDecimals(1)
        spin.setRange(0.0, maximum)
        spin.setSingleStep(0.1)
        spin.setSuffix(" s")
        spin.setValue(value)
        spin.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        return spin

    def _add_metric_row(
        self,
        body: QVBoxLayout,
        caption: str,
        value: QLabel,
        parent: QWidget,
    ) -> None:
        """一行「字段名 ………… 读数」。"""
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(make_field_label(caption, parent))
        row.addStretch(1)
        row.addWidget(value)
        body.addLayout(row)

    def _build_source_card(self, parent: QWidget) -> QFrame:
        """卡片 1：相机来源、连接 / 重建背景与预卷帧数。"""
        frame, body = self._make_card(parent, "01", "相机来源")

        body.addWidget(make_field_label("相机类型", frame))
        self.source_combo = QComboBox(frame)
        self.source_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        for kind, label in CAMERA_KIND_LABELS.items():
            self.source_combo.addItem(label, kind)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        body.addWidget(self.source_combo)

        self.target_caption = make_field_label("设备索引 / RTSP 地址", frame)
        body.addWidget(self.target_caption)
        target_row = QHBoxLayout()
        target_row.setSpacing(8)
        self.target_edit = QLineEdit(frame)
        self.target_edit.setPlaceholderText("0 或 rtsp://…")
        self.target_edit.setText("0")
        target_row.addWidget(self.target_edit, 1)
        self.browse_button = QPushButton("浏览…", frame)
        self.browse_button.setMinimumHeight(30)
        self.browse_button.setToolTip("选择本地视频文件（.avi / .mp4 / …）")
        set_button_variant(self.browse_button, "secondary")
        self.browse_button.clicked.connect(self._browse_sim_video)
        target_row.addWidget(self.browse_button)
        body.addLayout(target_row)

        self.sim_gain_row = QHBoxLayout()
        self.sim_gain_row.setSpacing(8)
        self.sim_gain_caption = make_field_label("仿真亮度增益", frame)
        self.sim_gain_spin = QDoubleSpinBox(frame)
        self.sim_gain_spin.setRange(SIM_GAIN_MIN, SIM_GAIN_MAX)
        self.sim_gain_spin.setSingleStep(0.1)
        self.sim_gain_spin.setDecimals(2)
        self.sim_gain_spin.setValue(1.0)
        self.sim_gain_spin.setSuffix(" ×")
        self.sim_gain_spin.setToolTip(
            f"仿真 CCD 的整幅亮度倍率（1.0 = 视频原样，"
            f"约 {SIM_BASE_EXPOSURE_MS:.0f} ms 等效曝光）；"
            ">1 变亮并可过曝，<1 变暗"
        )
        self.sim_gain_spin.valueChanged.connect(self._on_sim_gain_changed)
        self.sim_gain_row.addWidget(self.sim_gain_caption)
        self.sim_gain_row.addWidget(self.sim_gain_spin, 1)
        body.addLayout(self.sim_gain_row)
        self._set_sim_widgets_visible(False)


        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.connect_button = QPushButton("连接", frame)
        self.connect_button.setMinimumHeight(30)
        set_button_variant(self.connect_button, "primary")
        self.connect_button.clicked.connect(self.request_connect)
        self.rebuild_button = QPushButton("重建背景", frame)
        self.rebuild_button.setMinimumHeight(30)
        self.rebuild_button.setEnabled(False)
        self.rebuild_button.setToolTip("仅在运行中或正在建立背景时可用")
        set_button_variant(self.rebuild_button, "secondary")
        self.rebuild_button.clicked.connect(self.request_rebuild_background)
        buttons.addWidget(self.connect_button, 1)
        buttons.addWidget(self.rebuild_button, 1)
        body.addLayout(buttons)

        frames_row = QHBoxLayout()
        frames_row.setSpacing(8)
        frames_row.addWidget(make_field_label("预卷帧数", frame))
        self.bg_frames_spin = QSpinBox(frame)
        self.bg_frames_spin.setRange(20, 1000)
        self.bg_frames_spin.setSingleStep(20)
        self.bg_frames_spin.setSuffix(" 帧")
        self.bg_frames_spin.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.bg_frames_spin.setValue(self._initial_bg_frames())
        frames_row.addWidget(self.bg_frames_spin, 1)
        body.addLayout(frames_row)

        self.hint_label = QLabel(
            "大恒 / USB 用设备索引；RTSP 用流地址。连接后自动建立冻结背景。",
            frame,
        )
        self.hint_label.setObjectName("hintLabel")
        self.hint_label.setWordWrap(True)
        body.addWidget(self.hint_label)
        return frame

    def _build_status_card(self, parent: QWidget) -> QFrame:
        """卡片 2：来源、运行状态、帧率 / 帧序、背景进度与曝光。"""
        frame, body = self._make_card(parent, "02", "状态")

        self.source_value = self._value_label(frame, "--")
        self.source_value.setWordWrap(True)
        self._add_metric_row(body, "来源", self.source_value, frame)

        self.status_value = QLabel("未连接", frame)
        self.status_value.setObjectName("statusLabel")
        self.status_value.setProperty("severity", "normal")
        self.status_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._add_metric_row(body, "状态", self.status_value, frame)

        self.fps_value = self._value_label(frame, "--")
        self._add_metric_row(body, "处理帧率", self.fps_value, frame)

        self.frame_index_value = self._value_label(frame, "--")
        self._add_metric_row(body, "帧序号", self.frame_index_value, frame)

        self.bg_value = self._value_label(frame, "背景 --")
        self._add_metric_row(body, "预卷", self.bg_value, frame)

        self.exposure_value = self._value_label(frame, "--")
        self._add_metric_row(body, "曝光", self.exposure_value, frame)

        self.status_message = QLabel("未连接", frame)
        self.status_message.setObjectName("hintLabel")
        self.status_message.setWordWrap(True)
        body.addWidget(make_hairline(frame))
        body.addWidget(self.status_message)
        return frame

    def _build_target_card(self, parent: QWidget) -> QFrame:
        """卡片 3：中心 / 最近目标 / Δx Δy（本窗口的主读数）。"""
        frame, body = self._make_card(parent, "03", "目标", tag="最近邻")

        self.center_value = self._value_label(frame, "--", size=11.5, bold=True)
        self._add_metric_row(body, "中心 (cx, cy)", self.center_value, frame)

        self.target_value = self._value_label(frame, "--", size=11.5, bold=True)
        self.target_value.setWordWrap(True)
        self._add_metric_row(body, "目标 #id (x, y)", self.target_value, frame)

        self.target_state = QLabel("未检出", frame)
        self.target_state.setObjectName("hintLabel")
        self.target_state.setWordWrap(True)
        body.addWidget(self.target_state)

        body.addWidget(make_hairline(frame))

        deltas = QHBoxLayout()
        deltas.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(2)
        left.addWidget(make_section_label("Δx / px", frame))
        self.delta_x_value = QLabel("--", frame)
        self.delta_x_value.setObjectName("deltaX")
        self.delta_x_value.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        left.addWidget(self.delta_x_value)
        deltas.addLayout(left, 1)

        divider = QFrame(frame)
        divider.setObjectName("toolbarDivider")
        divider.setFrameShape(QFrame.Shape.VLine)
        divider.setFixedWidth(1)
        divider.setMinimumHeight(46)
        deltas.addWidget(divider, 0)

        right = QVBoxLayout()
        right.setSpacing(2)
        right.addWidget(make_section_label("Δy / px", frame))
        self.delta_y_value = QLabel("--", frame)
        self.delta_y_value.setObjectName("deltaY")
        self.delta_y_value.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        right.addWidget(self.delta_y_value)
        deltas.addLayout(right, 1)
        body.addLayout(deltas)

        hint = QLabel(
            "图像坐标 y 向下；Δ = 目标 − 中心；多个目标取欧氏最近。",
            frame,
        )
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        body.addWidget(hint)
        return frame

    def _build_algorithm_card(self, parent: QWidget) -> QFrame:
        """卡片 4：只读算法口径，便于现场核对界面读数从哪来。"""
        frame, body = self._make_card(parent, "04", "算法口径")
        body.addWidget(make_hairline(frame))

        lines = (
            "背景　冻结中值 · 360 帧",
            "归一　R = D/(255-B) · γ 0.55 · G ≥ 0.20",
            "门限　G ≥ 0.20 且 D ≥ 4",
            "护帧　曝光突变 > 6 判本帧无效",
            "确认　相邻两帧 · 距离 ≤ 12 px",
            "关联　门限 12 + 0.5·dt·|v|",
            "终止　连续漏检 > 8 帧",
        )
        for line in lines:
            label = QLabel(line, frame)
            label.setObjectName("hintLabel")
            label.setFont(_mono_font(8.0))
            label.setWordWrap(True)
            body.addWidget(label)
        return frame

    def _build_recording_card(self, parent: QWidget) -> QFrame:
        """卡片 5：入画触发录像开关、预卷 / 录后秒数、状态与最近片段路径。

        「录像中」时秒数输入只读：录像模块按触发瞬间取环形缓冲长度，运行中改值
        只影响下一次触发，界面上直接锁住以免误以为立刻生效。
        """
        frame, body = self._make_card(parent, "05", "录像", "入画触发")

        self.record_enabled_check = QCheckBox("启用录像 · 已有确认目标即录片段", frame)
        self.record_enabled_check.setToolTip(
            "打开后录像模块在后台记录，关闭不影响采集与识别"
        )
        body.addWidget(self.record_enabled_check)

        pre_row = QHBoxLayout()
        pre_row.setSpacing(8)
        pre_row.addWidget(make_field_label("预卷", frame))
        pre_row.addStretch(1)
        self.pre_roll_spin = self._make_seconds_spin(
            frame, _DEFAULT_PRE_ROLL_S, maximum=60.0
        )
        self.pre_roll_spin.setFixedWidth(92)
        pre_row.addWidget(self.pre_roll_spin)
        body.addLayout(pre_row)

        post_row = QHBoxLayout()
        post_row.setSpacing(8)
        post_row.addWidget(make_field_label("录后", frame))
        post_row.addStretch(1)
        self.post_roll_spin = self._make_seconds_spin(
            frame, _DEFAULT_POST_ROLL_S, maximum=60.0
        )
        self.post_roll_spin.setFixedWidth(92)
        post_row.addWidget(self.post_roll_spin)
        body.addLayout(post_row)

        body.addWidget(make_hairline(frame))

        self.record_state = QLabel("未启用", frame)
        self.record_state.setObjectName("statusLabel")
        self.record_state.setProperty("severity", "normal")
        self.record_state.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._add_metric_row(body, "状态", self.record_state, frame)

        self.record_clips_value = self._value_label(frame, "--")
        self._add_metric_row(body, "片段", self.record_clips_value, frame)

        self.record_dropped_value = self._value_label(frame, "--")
        self._add_metric_row(body, "丢帧", self.record_dropped_value, frame)

        body.addWidget(make_field_label("最近片段", frame))
        clip_row = QHBoxLayout()
        clip_row.setSpacing(6)
        self.clip_path_value = QLabel("--", frame)
        self.clip_path_value.setObjectName("hintLabel")
        self.clip_path_value.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.clip_path_value.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        clip_row.addWidget(self.clip_path_value, 1)

        self.copy_clip_button = QPushButton("复制路径", frame)
        self.copy_clip_button.setMinimumHeight(26)
        self.copy_clip_button.setEnabled(False)
        self.copy_clip_button.setToolTip("复制最近片段的完整路径")
        set_button_variant(self.copy_clip_button, "secondary")
        self.copy_clip_button.clicked.connect(self.request_copy_clip_path)
        clip_row.addWidget(self.copy_clip_button)
        body.addLayout(clip_row)

        self.record_hint = QLabel(
            "片段与 CSV 同行落盘；关闭录像不会停止采集与识别。", frame
        )
        self.record_hint.setObjectName("hintLabel")
        self.record_hint.setWordWrap(True)
        body.addWidget(self.record_hint)

        # 开关与秒数：任一变化都立即下发一次完整配置。
        self.record_enabled_check.toggled.connect(self.request_configure_recording)
        self.pre_roll_spin.valueChanged.connect(self.request_configure_recording)
        self.post_roll_spin.valueChanged.connect(self.request_configure_recording)
        return frame

    def _build_footer(self, parent: QWidget) -> QFrame:
        """底部说明条：判定口径与单位，不参与交互。"""
        footer = QFrame(parent)
        footer.setObjectName("footer")
        footer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(14, 5, 14, 5)
        layout.setSpacing(8)
        left = QLabel(
            "判定以冻结中值背景 + 双帧确认为准；无效帧不产生目标。",
            footer,
        )
        left.setObjectName("hintLabel")
        right = QLabel("单位  px · ms · fps", footer)
        right.setObjectName("hintLabel")
        layout.addWidget(left)
        layout.addStretch(1)
        layout.addWidget(right)
        return footer

    def _initial_bg_frames(self) -> int:
        """预卷帧数初值：能读到工作线程配置就照抄，否则用 360。"""
        config = getattr(self.worker, "config", None)
        value = getattr(config, "bg_frames", 360)
        try:
            return int(max(20, min(1000, int(value))))
        except (TypeError, ValueError):
            return 360

    # ------------------------------------------------------------------ 交互
    def _current_kind(self) -> str:
        """来源下拉里的用户数据（``daheng`` / ``usb`` / ``rtsp`` / ``miicam``）。"""
        kind = self.source_combo.currentData()
        return str(kind) if kind else "daheng"

    def _on_source_changed(self) -> None:
        """切换来源时只调整输入提示与仿真控件，不覆盖用户已填的设备索引。"""
        is_sim = self._current_kind() == "sim"
        self._set_sim_widgets_visible(is_sim)
        if is_sim:
            self.target_caption.setText("仿真视频路径")
            self.target_edit.setPlaceholderText("D:/videos/scene.avi")
        elif self._current_kind() == "rtsp":
            self.target_caption.setText("设备索引 / RTSP 地址")
            self.target_edit.setPlaceholderText("rtsp://192.168.0.10/live")
        else:
            self.target_caption.setText("设备索引 / RTSP 地址")
            self.target_edit.setPlaceholderText("0")

    def _set_sim_widgets_visible(self, visible: bool) -> None:
        """仿真来源专属控件（浏览按钮 / 增益滑条）只在选 sim 时出现。"""
        self.browse_button.setVisible(visible)
        self.sim_gain_caption.setVisible(visible)
        self.sim_gain_spin.setVisible(visible)

    def _browse_sim_video(self) -> None:
        """用文件对话框选一个本地视频，填进目标输入框。"""
        start = self.target_edit.text().strip() or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择仿真 CCD 视频",
            start,
            "视频文件 (*.avi *.mp4 *.mkv *.mov *.m4v *.flv *.wmv *.mpg *.mpeg *.ts *.matroska *.webm);;所有文件 (*.*)",
        )
        if path:
            self.target_edit.setText(path)
            self._show_hint(f"已选择视频：{path}")

    def _sim_exposure_ms(self) -> float:
        """界面增益对应的等效曝光（ms）。"""
        return self.sim_gain_spin.value() * SIM_BASE_EXPOSURE_MS

    def _on_sim_gain_changed(self, value: float) -> None:
        """运行中改增益：投递给采集线程，下一帧生效并触发一次背景重建。"""
        try:
            self.worker.set_exposure_ms(self._sim_exposure_ms())
        except Exception as exc:  # 宽捕获：界面不因下发失败闪退
            logger.opt(exception=exc).warning("下发仿真亮度增益失败: {}", exc)

    def set_sim_gain(self, gain: float) -> None:
        """外部（命令行 / 环境变量）设置仿真亮度增益。"""
        self.sim_gain_spin.blockSignals(True)
        self.sim_gain_spin.setValue(float(gain))
        self.sim_gain_spin.blockSignals(False)

    def _show_hint(self, text: str, *, error: bool = False) -> None:
        """底部提示；错误用危险色，正常回落主题的弱化文字。"""
        self.hint_label.setText(text)
        self.hint_label.setStyleSheet(f"color: {DANGER};" if error else "")

    def request_connect(self) -> None:
        """按表单构造 ``CameraSourceSpec`` 并请求连接（不打开任何设备）。"""
        kind = self._current_kind()
        raw = self.target_edit.text().strip()
        if kind == "sim":
            if not raw:
                self._show_hint("仿真 CCD 需要填写视频文件路径（可用「浏览…」选择）", error=True)
                return
            if not Path(raw).is_file():
                self._show_hint(f"视频文件不存在：{raw}", error=True)
                return
            target = raw
            self.worker.set_exposure_ms(self._sim_exposure_ms())
        elif kind == "rtsp":
            if not raw:
                self._show_hint("RTSP 来源需要填写流地址，例如 rtsp://…", error=True)
                return
            target = raw
        else:
            if not raw:
                raw = "0"
            try:
                index = int(raw)
            except ValueError:
                self._show_hint("设备索引必须是非负整数，例如 0。", error=True)
                return
            if index < 0:
                self._show_hint("设备索引必须是非负整数，例如 0。", error=True)
                return
            target = raw

        spec = CameraSourceSpec(kind=kind, target=target)
        try:
            self.worker.connect(spec)
        except Exception as exc:
            logger.opt(exception=exc).warning("请求连接失败: {}", spec.describe())
            self._show_hint(f"连接请求失败：{exc}", error=True)
            return
        logger.info("界面请求连接: {}", spec.describe())
        self._show_hint(f"已请求连接：{spec.describe()}")

    def request_disconnect(self) -> None:
        """请求断开；画面由工作线程的 generation 变化负责清空。"""
        try:
            self.worker.disconnect()
        except Exception as exc:
            logger.opt(exception=exc).warning("请求断开失败")
            self._show_hint(f"断开请求失败：{exc}", error=True)
            return
        logger.info("界面请求断开")
        self._show_hint("已请求断开。")

    def request_rebuild_background(self) -> None:
        """以当前预卷帧数请求重建冻结背景；保持场景静止由用户负责。"""
        frames = int(self.bg_frames_spin.value())
        try:
            self.worker.rebuild_background(frames)
        except Exception as exc:
            logger.opt(exception=exc).warning("请求重建背景失败: {} 帧", frames)
            self._show_hint(f"重建背景请求失败：{exc}", error=True)
            return
        logger.info("界面请求重建背景: {} 帧", frames)
        self._show_hint(f"已请求重建背景（{frames} 帧），请保持场景静止。")

    def request_configure_recording(self, *_args: object) -> None:
        """开关或秒数变化时，把完整录像配置下发给工作线程并回读状态。"""
        try:
            self.worker.configure_recording(
                bool(self.record_enabled_check.isChecked()),
                pre_roll_s=float(self.pre_roll_spin.value()),
                post_roll_s=float(self.post_roll_spin.value()),
            )
        except Exception as exc:
            logger.opt(exception=exc).warning("请求配置录像失败")
            self._show_hint(f"录像配置失败：{exc}", error=True)
            return
        logger.info(
            "界面配置录像: enabled={} pre={:.1f}s post={:.1f}s",
            self.record_enabled_check.isChecked(),
            self.pre_roll_spin.value(),
            self.post_roll_spin.value(),
        )
        self._refresh_recording()

    def request_copy_clip_path(self) -> None:
        """把最近片段的完整路径复制到剪贴板（只复制，不改任何录像状态）。"""
        path = getattr(self, "_last_clip_path", "")
        if not path:
            return
        QApplication.clipboard().setText(path)
        self._show_hint("已复制最近片段路径。")

    # ------------------------------------------------------------------ 刷新
    def refresh_from_worker(self) -> None:
        """QTimer 槽：各读一次状态与最新帧，更新读数与观察井（可在测试中直接调用）。"""
        status = self.worker.status()
        frame = self.worker.latest()

        if status.generation != self._generation:
            self._generation = status.generation
            self._shown = None
            self.panel.set_frame(None)

        usable = (
            frame
            if frame is not None and frame.generation == status.generation
            else None
        )

        self._apply_status(status, usable)
        self._apply_frame(usable, status)
        self._apply_controls(status)
        self._refresh_recording()

    def _refresh_recording(self) -> None:
        """读一次录像状态并渲染；工作线程没有该方法时退化为「未启用」而非报错。"""
        try:
            rec_status = self.worker.recording_status()
        except Exception as exc:  # 界面绝不因状态读取失败而停表
            logger.opt(exception=exc).warning("读取录像状态失败")
            rec_status = None
        self._apply_recording(rec_status)

    def _apply_recording(self, status: object | None) -> None:
        """录像卡片与顶部胶囊：状态、片段数、丢帧、最近片段路径。"""
        enabled = bool(getattr(status, "enabled", False))
        recording = bool(getattr(status, "recording", False))
        clip_count = int(getattr(status, "clip_count", 0) or 0)
        dropped = int(getattr(status, "dropped_frames", 0) or 0)
        error = str(getattr(status, "error", "") or "")
        path = str(getattr(status, "last_path", "") or "")
        mode = _record_mode(enabled, recording, error)
        severity = _RECORD_SEVERITY[mode]

        self.recording_pill.setText(f"{_STATE_DOT} {_RECORD_TEXT[mode]}")
        self.recording_pill.setProperty("severity", severity)
        repolish(self.recording_pill)
        self.recording_pill.setVisible(mode != "idle")
        if mode == "recording":
            self.recording_pill.setToolTip("正在写出本片段")
        elif mode == "armed":
            self.recording_pill.setToolTip("已启用：出现确认目标即录片段")
        else:
            self.recording_pill.setToolTip(error)

        self.record_state.setText(_RECORD_TEXT[mode])
        self.record_state.setProperty("severity", severity)
        repolish(self.record_state)
        self.record_clips_value.setText(f"{clip_count} 段")
        self.record_dropped_value.setText(f"{dropped} 帧")
        self.record_dropped_value.setToolTip(
            "录像写盘队列满时按「丢弃最新」记下的帧数；非零说明写盘跟不上。"
        )

        self._last_clip_path = path
        self.clip_path_value.setText(_short_path(path) if path else "--")
        self.clip_path_value.setToolTip(path)
        self.copy_clip_button.setEnabled(bool(path))

        self.pre_roll_spin.setReadOnly(recording)
        self.post_roll_spin.setReadOnly(recording)

        self.record_hint.setText(
            error or "片段与 CSV 同行落盘；关闭录像不会停止采集与识别。"
        )
        self.record_hint.setStyleSheet(f"color: {DANGER};" if error else "")

    def _apply_status(
        self, status: MonitorStatus, frame: MonitorFrame | None
    ) -> None:
        """状态卡片与顶部胶囊。"""
        state_text = _state_text(status.state)
        severity = _state_severity(status.state)

        self.top_status.setText(f"{_STATE_DOT} {state_text}")
        self.status_value.setText(state_text)
        if severity != self._severity:
            self._severity = severity
            for label in (self.top_status, self.status_value):
                label.setProperty("severity", severity)
                repolish(label)

        self.status_message.setText(self._status_message_text(status))

        self.source_value.setText(status.source or "--")
        self.source_value.setToolTip(status.source or "")

        fps = frame.fps if frame is not None else status.fps
        self.fps_value.setText(_format_fps(fps))

        exposure = (
            frame.exposure_ms if frame is not None else status.exposure_ms
        )
        self.exposure_value.setText(_format_exposure(exposure))

        self.bg_value.setText(self._background_text(status))

        if frame is not None:
            self.frame_index_value.setText(str(frame.analysis.frame_index))
        else:
            self.frame_index_value.setText("--")

    def _background_text(self, status: MonitorStatus) -> str:
        """背景进度 ``背景 120 / 360``；未连接时不冒充 0 进度。"""
        target = int(status.background_target)
        if target <= 0:
            return "背景 --"
        if status.state == "disconnected":
            return "背景 --"
        return f"背景 {int(status.background_frames)}/{target}"

    def _status_message_text(self, status: MonitorStatus) -> str:
        """状态行文案：工作线程消息优先；空消息回落到占位。"""
        message = (status.message or "").strip()
        return message or "--"

    def _apply_frame(
        self, frame: MonitorFrame | None, status: MonitorStatus
    ) -> None:
        """目标卡片读数 + 观察井画面；离开画面时换成对应占位文案。"""
        self._apply_target(frame)
        if frame is None:
            self.panel.set_message(*self._placeholder_for(status))
            if self.panel.has_frame:
                self._shown = None
                self.panel.set_frame(None)
            return

        key = (frame.generation, frame.sequence)
        if key != self._shown:
            self._shown = key
            self.panel.set_frame(frame)

    def _apply_target(self, frame: MonitorFrame | None) -> None:
        """最近目标 / 中心 / Δ；无效帧与无目标都不显示任何预测。"""
        if frame is None:
            self.center_value.setText("--")
            self.target_value.setText("--")
            self.target_state.setText("未检出")
            self.target_state.setStyleSheet("")
            self.delta_x_value.setText("--")
            self.delta_y_value.setText("--")
            return

        analysis = frame.analysis
        self.center_value.setText(_format_pair(analysis.center))

        if not analysis.valid:
            self.target_value.setText("--")
            self.target_state.setText(
                analysis.invalid_reason or "本帧无效（曝光突变）"
            )
            self.target_state.setStyleSheet(f"color: {DANGER};")
            self.delta_x_value.setText("--")
            self.delta_y_value.setText("--")
            return

        target = analysis.target
        if target is None:
            self.target_value.setText("--")
            self.target_state.setText("未检出")
            self.target_state.setStyleSheet("")
            self.delta_x_value.setText("--")
            self.delta_y_value.setText("--")
            return

        self.target_value.setText(
            f"#{target.track_id} · ({target.cx:.1f}, {target.cy:.1f})"
        )
        self.target_state.setText("已确认 · 最近确认目标")
        self.target_state.setStyleSheet("")
        delta = analysis.delta
        if delta is None:
            self.delta_x_value.setText("--")
            self.delta_y_value.setText("--")
            return
        self.delta_x_value.setText(_format_float(delta[0]))
        self.delta_y_value.setText(_format_float(delta[1]))

    def _apply_controls(self, status: MonitorStatus) -> None:
        """连接按钮的双态、来源表单的可编辑性与重建按钮的可用性。"""
        connected = status.state in {"connecting", "background", "running"}
        mode = "disconnect" if connected else "connect"
        if mode != self._connect_mode:
            self._connect_mode = mode
            if connected:
                self.connect_button.setText("断开")
                set_button_variant(self.connect_button, "danger")
            else:
                self.connect_button.setText("连接")
                set_button_variant(self.connect_button, "primary")

        self.source_combo.setEnabled(not connected)
        self.target_edit.setEnabled(not connected)

        can_rebuild = bool(status.running or status.state == "background")
        self.rebuild_button.setEnabled(can_rebuild)
        self.bg_frames_spin.setEnabled(can_rebuild)

    def _placeholder_for(self, status: MonitorStatus) -> tuple[str, str]:
        """无画面时的占位文案，跟随连接状态。"""
        if status.state == "connecting":
            return "正在连接相机…", "等待首帧"
        if status.state == "background":
            target = int(status.background_target)
            return (
                "正在建立冻结背景",
                f"{int(status.background_frames)} / {target} 帧 · 请保持场景静止",
            )
        if status.state == "error":
            return "连接异常", status.message or "请检查相机来源"
        if status.state == "running":
            return "等待画面", "已连接，尚未收到可用帧"
        return "未连接 · 点击「连接」开始", "选择相机来源后连接"

    # ------------------------------------------------------------------ 关闭
    def closeEvent(self, event: QCloseEvent) -> None:
        """窗口关闭时停表并释放采集线程（后台线程负责关相机）。"""
        self._timer.stop()
        self.worker.shutdown()
        event.accept()
