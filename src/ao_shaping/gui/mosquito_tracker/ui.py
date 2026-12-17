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
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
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
from ao_shaping.gui.mosquito_tracker.channels import (
    GRAY_WEIGHTS_BGR,
    ChannelWeightConfig,
    load_channel_config,
    save_channel_config,
    weight_config_label,
)
from ao_shaping.gui.mosquito_tracker.detector import (
    CONTINUITY_CONFIG,
    DEFAULT_CONFIG,
    JITTER_CONFIG,
    DetectionConfig,
    FrameAnalysis,
    Observation,
)
from ao_shaping.gui.mosquito_tracker.worker import (
    MonitorFrame,
    MonitorStatus,
    TrackerWorker,
)
from ao_shaping.gui.mosquito_tracker.ui_cameras import CameraControlsMixin

#: 界面刷新周期（约 30 fps 的只读拉取，不参与采集节拍）。
_REFRESH_INTERVAL_MS = 33
#: 右侧信息栏固定宽度。
_SIDEBAR_WIDTH = 360
#: 录像预卷 / 录后秒数的界面默认值（与录像模块默认一致，1.5 s / 3 s）。
_DEFAULT_PRE_ROLL_S = 1.5
_DEFAULT_POST_ROLL_S = 3.0
#: 最近片段路径在侧栏里单行省略，超出部分靠 tooltip 与复制按钮取全。
_CLIP_PATH_MAX_CHARS = 40

#: 通道加权预设：``(combo_key, label, config_mode, weights_bgr)``。
#: ``proportional`` 是自动候选（按各通道 CNR² 比例动态计算），不是固定权重，
#: 因此不作为手动预设；手动权重超出预设时界面回落「自定义权重」。
_CHANNEL_PRESETS: tuple[tuple[str, str, str, tuple[float, float, float]], ...] = (
    ("gray", "原始灰度", "gray", GRAY_WEIGHTS_BGR),
    ("equal", "等权 BGR", "manual", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
    ("b", "B 通道", "manual", (1.0, 0.0, 0.0)),
    ("g", "G 通道", "manual", (0.0, 1.0, 0.0)),
    ("r", "R 通道", "manual", (0.0, 0.0, 1.0)),
    ("warm_red", "暖红", "manual", (0.15, 0.35, 0.50)),
    ("cool_blue", "冷蓝", "manual", (0.50, 0.35, 0.15)),
    ("auto", "自动选择", "auto", GRAY_WEIGHTS_BGR),
)
#: 预设权重匹配容差（用于启动时把持久化配置映射回下拉项）。
_CHANNEL_WEIGHT_TOL = 0.02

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


class MosquitoMonitorWindow(CameraControlsMixin, QMainWindow):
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
        stack.addWidget(self._build_detection_card(content))
        stack.addWidget(self._build_channel_card(content))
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

    def _make_float_spin(
        self,
        parent: QWidget,
        value: float,
        *,
        minimum: float,
        maximum: float,
        step: float,
        suffix: str,
    ) -> QDoubleSpinBox:
        """检测参数用浮点输入（2 位小数、右对齐）；与卡片里的数字同字体节奏。"""
        spin = QDoubleSpinBox(parent)
        spin.setDecimals(2)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setValue(value)
        spin.setFixedWidth(128)
        spin.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        return spin

    def _make_int_spin(
        self,
        parent: QWidget,
        value: int,
        *,
        minimum: int,
        maximum: int,
        suffix: str,
    ) -> QSpinBox:
        """检测参数用整数输入（右对齐、与浮点输入同宽）。"""
        spin = QSpinBox(parent)
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setSuffix(suffix)
        spin.setFixedWidth(128)
        spin.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        return spin

    def _add_input_row(
        self,
        body: QVBoxLayout,
        caption: str,
        control: QWidget,
        parent: QWidget,
        *,
        hint: str = "",
    ) -> None:
        """一行「字段名 ………… 输入控件」；可选短提示挂在字段名上。"""
        label = make_field_label(caption, parent)
        if hint:
            label.setToolTip(hint)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(label)
        row.addStretch(1)
        row.addWidget(control)
        body.addLayout(row)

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

        self.channel_value = self._value_label(frame, "原始灰度")
        self.channel_value.setToolTip("当前生效的通道加权：权重 / 回退原因")
        self.channel_value.setWordWrap(True)
        self._add_metric_row(body, "通道", self.channel_value, frame)

        self.detected_frames_value = self._value_label(frame, "--")
        self.detected_frames_value.setToolTip("累计出现候选检测框的帧数")
        self._add_metric_row(body, "检出帧", self.detected_frames_value, frame)

        self.confirmed_frames_value = self._value_label(frame, "--")
        self.confirmed_frames_value.setToolTip("累计有当前帧确认观测的帧数")
        self._add_metric_row(body, "确认帧", self.confirmed_frames_value, frame)

        self.static_rejections_value = self._value_label(frame, "--")
        self.static_rejections_value.setToolTip("累计被静止判定拒绝的候选数")
        self._add_metric_row(body, "静止拒绝", self.static_rejections_value, frame)

        self.static_track_ends_value = self._value_label(frame, "--")
        self.static_track_ends_value.setToolTip("累计因静止判定终止的轨迹数")
        self._add_metric_row(body, "静止终止轨迹", self.static_track_ends_value, frame)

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
        """卡片 4：只读算法口径，随「06 检测参数」当前取值同步刷新。"""
        frame, body = self._make_card(parent, "04", "算法口径")
        body.addWidget(make_hairline(frame))

        self._algorithm_labels: dict[str, QLabel] = {}
        for key in (
            "bg",
            "normalize",
            "threshold",
            "guard",
            "recovery",
            "confirm",
            "associate",
            "terminate",
            "target",
        ):
            label = QLabel("", frame)
            label.setObjectName("hintLabel")
            label.setFont(_mono_font(8.0))
            label.setWordWrap(True)
            body.addWidget(label)
            self._algorithm_labels[key] = label
        return frame

    def _update_algorithm_summary(self, *_args: object) -> None:
        """把 06 当前控件值写进 04 卡片，避免显示口径与下发值不一致。"""
        if not hasattr(self, "_algorithm_labels"):
            return
        thr = float(self.thr_spin.value())
        core_frac = float(self.core_frac_spin.value())
        core_note = "" if core_frac >= 1.0 else f" · 核心 {core_frac:.2f}"
        lines = {
            "bg": f"背景　冻结中值 · {int(self.bg_frames_spin.value())} 帧",
            "normalize": f"归一　R = D/(255-B) · γ 0.55 · G ≥ {thr:.2f}",
            "threshold": (
                f"门限　G ≥ {thr:.2f} 且 D ≥ 4 · 面积 "
                f"{int(self.min_area_spin.value())}–{int(self.max_dim_spin.value())} px"
                f"{core_note}"
            ),
            "guard": (
                "护帧　曝光突变 > "
                f"{DEFAULT_CONFIG.exposure_guard_mean_abs:g} 判本帧无效"
            ),
            "recovery": (
                "恢复　稳帧 Δ均值 ≤ "
                f"{self.exposure_stable_mean_abs_spin.value():.1f}"
                f" · {self.exposure_stable_seconds_spin.value():.2f} s / "
                f"{int(self.exposure_stable_frames_spin.value())} 帧后自动重建背景"
            ),
            "confirm": (
                f"确认　相邻两帧 · 距离 ≤ {self.seed_gate_spin.value():.1f} px"
            ),
            "associate": (
                f"关联　门限 {self.gate_px_spin.value():.1f} + "
                f"{self.gate_speed_spin.value():.2f}·dt·|v|"
            ),
            "terminate": (
                f"终止　连续漏检 > {int(self.max_misses_spin.value())} 帧"
            ),
            "target": (
                "目标　锁定上一轨迹（缺席回退最近中心）"
                if self.target_lock_check.isChecked()
                else "目标　最近确认目标（每帧重选最近）"
            ),
        }
        for key, text in lines.items():
            self._algorithm_labels[key].setText(text)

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

    def _build_detection_card(self, parent: QWidget) -> QFrame:
        """卡片 6：运行时检测与静止拒绝参数；点「应用」才下发并重建冻结背景。"""
        frame, body = self._make_card(parent, "06", "检测参数", tag="门控 / 静止")

        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        preset_row.addWidget(make_field_label("参数预设", frame))
        self.detection_preset_combo = QComboBox(frame)
        self.detection_preset_combo.addItem("权威默认（蚊虫）", "default")
        self.detection_preset_combo.addItem("快速抖动小目标（螺丝钉）", "jitter")
        self.detection_preset_combo.addItem("抖动·优先连续", "continuity")
        self.detection_preset_combo.setToolTip(
            "载入预设到下方控件；需点「应用检测参数」才下发并重建冻结背景。"
            "快速抖动预设面向持续可见、周期性快速位移的小目标；"
            "抖动·优先连续预设以头部核心重定位加长丢跟容忍，均不改写全局默认"
        )
        self.detection_preset_combo.currentIndexChanged.connect(
            self._on_detection_preset_changed
        )
        preset_row.addWidget(self.detection_preset_combo, 1)
        body.addLayout(preset_row)

        self.target_lock_check = QCheckBox(
            "目标锁定上一轨迹（该轨迹缺席才回退最近中心）", frame
        )
        self.target_lock_check.setChecked(DEFAULT_CONFIG.target_lock)
        self.target_lock_check.setToolTip(
            "开启后界面目标持续取上一帧同一轨迹的观测，避免多目标时框在亮核/细线间跳动；"
            "只改变目标选择口径，不改变检测、确认与轨迹生命周期"
        )
        body.addWidget(self.target_lock_check)

        self.thr_spin = self._make_float_spin(
            frame,
            DEFAULT_CONFIG.thr,
            minimum=0.01,
            maximum=1.0,
            step=0.01,
            suffix="",
        )
        self.thr_spin.setToolTip(
            "归一化残差分数门限 G；默认 0.30，快速抖动小目标预设 0.35"
        )
        self._add_input_row(body, "检测阈值", self.thr_spin, frame)

        self.min_area_spin = self._make_int_spin(
            frame, DEFAULT_CONFIG.min_area, minimum=1, maximum=100000, suffix=" px"
        )
        self.min_area_spin.setToolTip("连通域最小面积；快速抖动小目标预设 4 px")
        self._add_input_row(body, "最小面积", self.min_area_spin, frame)

        self.max_dim_spin = self._make_int_spin(
            frame, DEFAULT_CONFIG.max_dim, minimum=1, maximum=100000, suffix=" px"
        )
        self.max_dim_spin.setToolTip("连通域最大边长；快速抖动小目标预设 20 px")
        self._add_input_row(body, "最大尺寸", self.max_dim_spin, frame)

        self.core_frac_spin = self._make_float_spin(
            frame,
            DEFAULT_CONFIG.core_frac,
            minimum=0.1,
            maximum=1.0,
            step=0.05,
            suffix="",
        )
        self.core_frac_spin.setToolTip(
            "超尺寸连通域的头部核心重定位门限系数；1.00 关闭，"
            "抖动·优先连续预设 0.50"
        )
        self._add_input_row(body, "核心重定位系数", self.core_frac_spin, frame)

        self.seed_gate_spin = self._make_float_spin(
            frame,
            DEFAULT_CONFIG.seed_gate_px,
            minimum=0.1,
            maximum=10000.0,
            step=0.5,
            suffix=" px",
        )
        self.seed_gate_spin.setToolTip("相邻两帧确认的最大距离；快速抖动小目标预设 70 px")
        self._add_input_row(body, "确认距离", self.seed_gate_spin, frame)

        self.gate_px_spin = self._make_float_spin(
            frame,
            DEFAULT_CONFIG.gate_px,
            minimum=0.1,
            maximum=10000.0,
            step=0.5,
            suffix=" px",
        )
        self.gate_px_spin.setToolTip("轨迹关联基础门限；快速抖动小目标预设 60 px")
        self._add_input_row(body, "关联门限", self.gate_px_spin, frame)

        self.gate_speed_spin = self._make_float_spin(
            frame,
            DEFAULT_CONFIG.gate_speed_px,
            minimum=0.0,
            maximum=100.0,
            step=0.05,
            suffix="",
        )
        self.gate_speed_spin.setToolTip(
            "关联门限随速度放大的系数（门限 + 系数·dt·|v|）；快速抖动预设 1.0"
        )
        self._add_input_row(body, "速度增益", self.gate_speed_spin, frame)

        self.max_misses_spin = self._make_int_spin(
            frame, DEFAULT_CONFIG.max_misses, minimum=0, maximum=100000, suffix=" 帧"
        )
        self.max_misses_spin.setToolTip("连续漏检超过该帧数终止轨迹；快速抖动预设 16 帧")
        self._add_input_row(body, "最大漏检", self.max_misses_spin, frame)

        self.static_enabled_check = QCheckBox(
            "启用静止拒绝（多帧近乎不动视为假目标）", frame
        )
        self.static_enabled_check.setChecked(True)
        self.static_enabled_check.setToolTip(
            "已确认轨迹连续多帧位移低于静止位移阈值、且达到时长/帧数阈值后，"
            "拒绝当前帧观测并终止该轨迹"
        )
        body.addWidget(self.static_enabled_check)

        self.min_displacement_spin = self._make_float_spin(
            frame, 0.0, minimum=0.0, maximum=1000.0, step=0.1, suffix=" px/帧"
        )
        self.min_displacement_spin.setToolTip(
            "fps 未知时的最小位移门限；fps 已知改用最低速度与 fps 换算"
        )
        self._add_input_row(
            body, "最小位移", self.min_displacement_spin, frame
        )

        self.max_displacement_spin = self._make_float_spin(
            frame, 4.0, minimum=0.0, maximum=1000.0, step=0.1, suffix=" px/帧"
        )
        self.max_displacement_spin.setToolTip(
            "fps 未知时的最大位移门限；fps 已知改用最高速度与 fps 换算"
        )
        self._add_input_row(
            body, "最大位移", self.max_displacement_spin, frame
        )

        self.min_speed_spin = self._make_float_spin(
            frame, 0.0, minimum=0.0, maximum=60000.0, step=1.0, suffix=" px/s"
        )
        self.min_speed_spin.setToolTip(
            "fps 已知时的最低速度门限，按 fps 换算为 px/帧；未知回退位移门限"
        )
        self._add_input_row(body, "最低速度", self.min_speed_spin, frame)

        self.max_speed_spin = self._make_float_spin(
            frame, 240.0, minimum=0.0, maximum=60000.0, step=1.0, suffix=" px/s"
        )
        self.max_speed_spin.setToolTip(
            "fps 已知时的最高速度门限，按 fps 换算为 px/帧；未知回退位移门限"
        )
        self._add_input_row(body, "最高速度", self.max_speed_spin, frame)

        self.static_displacement_spin = self._make_float_spin(
            frame, 0.5, minimum=0.0, maximum=1000.0, step=0.05, suffix=" px"
        )
        self.static_displacement_spin.setToolTip("相邻帧间位移不超过此值即累计为静止")
        self._add_input_row(
            body, "静止位移", self.static_displacement_spin, frame
        )

        self.static_seconds_spin = self._make_float_spin(
            frame, 0.25, minimum=0.02, maximum=60.0, step=0.05, suffix=" s"
        )
        self.static_seconds_spin.setToolTip(
            "fps 已知时的持续静止时长阈值，按 fps 换算帧数；未知回退静态帧数"
        )
        self._add_input_row(
            body, "静止时长", self.static_seconds_spin, frame
        )

        self.static_frames_spin = QSpinBox(frame)
        self.static_frames_spin.setRange(2, 3600)
        self.static_frames_spin.setValue(15)
        self.static_frames_spin.setSuffix(" 帧")
        self.static_frames_spin.setFixedWidth(128)
        self.static_frames_spin.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.static_frames_spin.setToolTip(
            "fps 未知时的持续静止帧数回退；默认阈值来自真实视频静止段最长 7 帧"
        )
        self._add_input_row(
            body, "静止帧数", self.static_frames_spin, frame
        )

        self.exposure_stable_mean_abs_spin = self._make_float_spin(
            frame, 1.0, minimum=0.1, maximum=50.0, step=0.1, suffix=" 灰度"
        )
        self.exposure_stable_mean_abs_spin.setToolTip(
            "曝光突变后，相邻帧平均亮度变化不超过该值视为稳帧"
        )
        self._add_input_row(
            body,
            "曝光稳帧Δ均值",
            self.exposure_stable_mean_abs_spin,
            frame,
        )

        self.exposure_stable_seconds_spin = self._make_float_spin(
            frame, 1.0, minimum=0.05, maximum=60.0, step=0.05, suffix=" s"
        )
        self.exposure_stable_seconds_spin.setToolTip(
            "fps 已知时连续稳帧达到该时长后自动重建背景；fps 未知回退稳帧帧数"
        )
        self._add_input_row(
            body,
            "曝光稳帧时长",
            self.exposure_stable_seconds_spin,
            frame,
        )

        self.exposure_stable_frames_spin = QSpinBox(frame)
        self.exposure_stable_frames_spin.setRange(1, 3600)
        self.exposure_stable_frames_spin.setValue(DEFAULT_CONFIG.exposure_stable_frames)
        self.exposure_stable_frames_spin.setSuffix(" 帧")
        self.exposure_stable_frames_spin.setToolTip(
            "fps 未知时连续稳帧达到该帧数后自动重建背景"
        )
        self._add_input_row(
            body, "曝光稳帧帧数", self.exposure_stable_frames_spin, frame
        )

        self.apply_detection_params_button = QPushButton("应用检测参数", frame)
        self.apply_detection_params_button.setMinimumHeight(26)
        self.apply_detection_params_button.setToolTip(
            "校验后下发参数，工作线程将重建流水线与冻结背景"
        )
        set_button_variant(self.apply_detection_params_button, "secondary")
        self.apply_detection_params_button.clicked.connect(
            self.apply_detection_params
        )
        body.addWidget(self.apply_detection_params_button)

        hint = QLabel(
            "fps 已知用 px/s 与静止秒数换算；fps 未知回退 px/帧与静止帧数。"
            "默认阈值来自真实视频静止段最长 7 帧。"
            "快速抖动预设面向持续可见、周期性快速位移的小目标；"
            "载入后需点应用才下发生效。",
            frame,
        )
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        body.addWidget(hint)

        for control in (
            self.target_lock_check,
            self.static_enabled_check,
            self.thr_spin,
            self.min_area_spin,
            self.max_dim_spin,
            self.core_frac_spin,
            self.min_displacement_spin,
            self.max_displacement_spin,
            self.min_speed_spin,
            self.max_speed_spin,
            self.seed_gate_spin,
            self.gate_px_spin,
            self.gate_speed_spin,
            self.max_misses_spin,
            self.static_displacement_spin,
            self.static_seconds_spin,
            self.static_frames_spin,
            self.exposure_stable_mean_abs_spin,
            self.exposure_stable_seconds_spin,
            self.exposure_stable_frames_spin,
        ):
            if isinstance(control, QCheckBox):
                control.toggled.connect(self._update_algorithm_summary)
            else:
                control.valueChanged.connect(self._update_algorithm_summary)

        self._update_algorithm_summary()
        return frame

    def _load_detection_config(self, cfg: DetectionConfig) -> None:
        """把一份 DetectionConfig 写入 06 控件，并同步 04 算法口径读数。"""
        controls: tuple[QWidget, ...] = (
            self.target_lock_check,
            self.static_enabled_check,
            self.thr_spin,
            self.min_area_spin,
            self.max_dim_spin,
            self.core_frac_spin,
            self.min_displacement_spin,
            self.max_displacement_spin,
            self.min_speed_spin,
            self.max_speed_spin,
            self.seed_gate_spin,
            self.gate_px_spin,
            self.gate_speed_spin,
            self.max_misses_spin,
            self.static_displacement_spin,
            self.static_seconds_spin,
            self.static_frames_spin,
            self.exposure_stable_mean_abs_spin,
            self.exposure_stable_seconds_spin,
            self.exposure_stable_frames_spin,
        )
        for control in controls:
            control.blockSignals(True)
        try:
            self.target_lock_check.setChecked(bool(cfg.target_lock))
            self.static_enabled_check.setChecked(bool(cfg.static_enabled))
            self.thr_spin.setValue(float(cfg.thr))
            self.min_area_spin.setValue(int(cfg.min_area))
            self.max_dim_spin.setValue(int(cfg.max_dim))
            self.core_frac_spin.setValue(float(cfg.core_frac))
            self.min_displacement_spin.setValue(float(cfg.min_displacement_px))
            self.max_displacement_spin.setValue(float(cfg.max_displacement_px))
            self.min_speed_spin.setValue(float(cfg.min_speed_px_s))
            self.max_speed_spin.setValue(float(cfg.max_speed_px_s))
            self.seed_gate_spin.setValue(float(cfg.seed_gate_px))
            self.gate_px_spin.setValue(float(cfg.gate_px))
            self.gate_speed_spin.setValue(float(cfg.gate_speed_px))
            self.max_misses_spin.setValue(int(cfg.max_misses))
            self.static_displacement_spin.setValue(
                float(cfg.static_displacement_px)
            )
            self.static_seconds_spin.setValue(float(cfg.static_seconds))
            self.static_frames_spin.setValue(int(cfg.static_frames))
            self.exposure_stable_mean_abs_spin.setValue(
                float(cfg.exposure_stable_mean_abs)
            )
            self.exposure_stable_seconds_spin.setValue(
                float(cfg.exposure_stable_seconds)
            )
            self.exposure_stable_frames_spin.setValue(
                int(cfg.exposure_stable_frames)
            )
        finally:
            for control in controls:
                control.blockSignals(False)
        self._update_algorithm_summary()

    def _on_detection_preset_changed(self, _index: int) -> None:
        """预设切换只改控件，不直接下发；由「应用检测参数」统一重建背景。"""
        preset = self.detection_preset_combo.currentData()
        if preset == "jitter":
            cfg = JITTER_CONFIG
        elif preset == "continuity":
            cfg = CONTINUITY_CONFIG
        else:
            cfg = DEFAULT_CONFIG
        self._load_detection_config(cfg)
        self._show_hint(
            f"已载入预设「{self.detection_preset_combo.currentText()}」，"
            "点击「应用检测参数」后生效并重建背景。"
        )

    def _build_channel_card(self, parent: QWidget) -> QFrame:
        """卡片 07：彩色通道加权（原始灰度 / 等权 / 单通道 / 暖红 / 冷蓝 / 自动）。"""
        frame, body = self._make_card(parent, "07", "通道加权", tag="BGR")

        # 生效权重只读回显（来自 worker 状态；与 02 状态卡同一来源）。
        self.channel_card_value = self._value_label(frame, "原始灰度")
        self.channel_card_value.setToolTip("当前实际生效的通道加权（权重或回退原因）")
        self.channel_card_value.setWordWrap(True)
        self._add_metric_row(body, "生效权重", self.channel_card_value, frame)

        # 模式选择：手动权重由下拉选定，自动按目标-背景 CNR 自动选择。
        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        mode_row.addWidget(make_field_label("模式", frame))
        self.channel_mode_combo = QComboBox(frame)
        for key, label, _mode, _weights in _CHANNEL_PRESETS:
            self.channel_mode_combo.addItem(label, key)
        self.channel_mode_combo.addItem("自定义权重", "custom")
        self.channel_mode_combo.setToolTip(
            "切换模式后点击「应用通道权重」生效并重建冻结背景；"
            "自动选择在来源内采样原始彩色帧后一次性判定，无正增益则保留原灰度；"
            "「比例权重」是自动候选之一，随场景按各通道 CNR² 比例动态计算。"
        )
        self.channel_mode_combo.currentIndexChanged.connect(self._on_channel_mode_changed)
        mode_row.addWidget(self.channel_mode_combo, 1)
        body.addLayout(mode_row)

        # 手动权重（B/G/R）：仅手动模式启用；自动与原始灰度忽略。
        weights_row = QHBoxLayout()
        weights_row.setSpacing(8)
        weights_row.addWidget(make_field_label("权重 B/G/R", frame))
        self.channel_w_b_spin = self._make_float_spin(
            frame, 0.333, minimum=0.0, maximum=1.0, step=0.05, suffix=""
        )
        self.channel_w_g_spin = self._make_float_spin(
            frame, 0.333, minimum=0.0, maximum=1.0, step=0.05, suffix=""
        )
        self.channel_w_r_spin = self._make_float_spin(
            frame, 0.334, minimum=0.0, maximum=1.0, step=0.05, suffix=""
        )
        for spin in (self.channel_w_b_spin, self.channel_w_g_spin, self.channel_w_r_spin):
            weights_row.addWidget(spin)
        weights_row.addStretch(1)
        body.addLayout(weights_row)

        hint = QLabel(
            "切换模式或权重都会重建冻结背景；来源只输出灰度或增益不足时自动保留原灰度。",
            frame,
        )
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        body.addWidget(hint)

        self.apply_channel_weights_button = QPushButton("应用通道权重", frame)
        self.apply_channel_weights_button.setMinimumHeight(26)
        self.apply_channel_weights_button.setToolTip(
            "把当前模式/权重下发给工作线程，并重建冻结背景。"
        )
        set_button_variant(self.apply_channel_weights_button, "secondary")
        self.apply_channel_weights_button.clicked.connect(self.apply_channel_weights)
        body.addWidget(self.apply_channel_weights_button)

        # 启动时从持久化配置同步控件（不触发下发）。
        self._sync_channel_controls(load_channel_config())
        return frame

    def _preset_for_config(self, cfg: ChannelWeightConfig) -> str:
        """把一份配置映射回下拉 key；手动自定义权重回落 ``custom``。"""
        mode = cfg.normalized_mode()
        if mode == "auto":
            return "auto"
        if mode == "gray":
            return "gray"
        weights = cfg.normalized_weights()
        if weights is None:
            # 非法手动权重（全零/负数）不崩溃，回落自定义，由应用时校验拦截。
            return "custom"
        for key, _label, preset_mode, preset_weights in _CHANNEL_PRESETS:
            if preset_mode != "manual":
                continue
            if (
                abs(preset_weights[0] - weights[0]) <= _CHANNEL_WEIGHT_TOL
                and abs(preset_weights[1] - weights[1]) <= _CHANNEL_WEIGHT_TOL
                and abs(preset_weights[2] - weights[2]) <= _CHANNEL_WEIGHT_TOL
            ):
                return key
        return "custom"

    def _sync_channel_controls(self, cfg: ChannelWeightConfig) -> None:
        """把一份通道配置写入 07 控件；blockSignals 避免误触发应用。"""
        key = self._preset_for_config(cfg)
        self.channel_mode_combo.blockSignals(True)
        index = self.channel_mode_combo.findData(key)
        self.channel_mode_combo.setCurrentIndex(max(0, index))
        self.channel_mode_combo.blockSignals(False)
        weights = cfg.normalized_weights()
        if weights is None:
            weights = self._preset_weights(key)
        for spin, value in zip(
            (self.channel_w_b_spin, self.channel_w_g_spin, self.channel_w_r_spin),
            weights,
        ):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        self._on_channel_mode_changed(self.channel_mode_combo.currentIndex())

    def _preset_weights(self, key: str) -> tuple[float, float, float]:
        for preset_key, _label, _mode, weights in _CHANNEL_PRESETS:
            if preset_key == key:
                return weights
        return GRAY_WEIGHTS_BGR

    def _on_channel_mode_changed(self, _index: int) -> None:
        """手动预设/自定义启用权重输入，自动/灰度禁用；不自动下发。"""
        key = self.channel_mode_combo.currentData()
        manual = key in {"manual", "custom"} or any(
            k == key and m == "manual" for k, _l, m, _w in _CHANNEL_PRESETS
        )
        for spin in (self.channel_w_b_spin, self.channel_w_g_spin, self.channel_w_r_spin):
            spin.setEnabled(manual)
        if key != "custom" and manual:
            # 选预设时把该预设权重载入输入框（自定义权重保持当前输入）。
            preset = self._preset_weights(key)
            for spin, value in zip(
                (self.channel_w_b_spin, self.channel_w_g_spin, self.channel_w_r_spin),
                preset,
            ):
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)

    def apply_channel_weights(self) -> None:
        """把当前模式/权重下发给工作线程；由后台校验并重建冻结背景。"""
        key = self.channel_mode_combo.currentData()
        if key == "auto":
            config = ChannelWeightConfig(mode="auto", weights=GRAY_WEIGHTS_BGR)
        elif key == "gray":
            config = ChannelWeightConfig(mode="gray", weights=GRAY_WEIGHTS_BGR)
        else:
            weights = (
                float(self.channel_w_b_spin.value()),
                float(self.channel_w_g_spin.value()),
                float(self.channel_w_r_spin.value()),
            )
            config = ChannelWeightConfig(mode="manual", weights=weights)
        try:
            self.worker.configure_channel_weights(config)
        except Exception as exc:
            self._show_hint(f"通道权重应用失败：{exc}", error=True)
            return
        save_channel_config(config)
        self._show_hint(
            f"通道权重已应用（{weight_config_label(config.normalized_weights())}），"
            "正在重建冻结背景"
        )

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


    # ------------------------------------------------------------------ 交互







    def _show_hint(self, text: str, *, error: bool = False) -> None:
        """底部提示；错误用危险色，正常回落主题的弱化文字。"""
        self.hint_label.setText(text)
        self.hint_label.setStyleSheet(f"color: {DANGER};" if error else "")



    # ------------------------------------------------------------ 相机列表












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

    def apply_detection_params(self) -> None:
        """把检测与静止拒绝参数下发给工作线程；由后台校验并重建冻结背景。"""
        try:
            self.worker.configure_detection(
                thr=float(self.thr_spin.value()),
                min_area=int(self.min_area_spin.value()),
                max_dim=int(self.max_dim_spin.value()),
                core_frac=float(self.core_frac_spin.value()),
                seed_gate_px=float(self.seed_gate_spin.value()),
                gate_px=float(self.gate_px_spin.value()),
                gate_speed_px=float(self.gate_speed_spin.value()),
                max_misses=int(self.max_misses_spin.value()),
                target_lock=bool(self.target_lock_check.isChecked()),
                min_displacement_px=float(self.min_displacement_spin.value()),
                max_displacement_px=float(self.max_displacement_spin.value()),
                min_speed_px_s=float(self.min_speed_spin.value()),
                max_speed_px_s=float(self.max_speed_spin.value()),
                static_enabled=bool(self.static_enabled_check.isChecked()),
                static_displacement_px=float(
                    self.static_displacement_spin.value()
                ),
                static_seconds=float(self.static_seconds_spin.value()),
                static_frames=int(self.static_frames_spin.value()),
                exposure_stable_mean_abs=float(
                    self.exposure_stable_mean_abs_spin.value()
                ),
                exposure_stable_seconds=float(
                    self.exposure_stable_seconds_spin.value()
                ),
                exposure_stable_frames=int(
                    self.exposure_stable_frames_spin.value()
                ),
            )
        except Exception as exc:
            logger.opt(exception=exc).warning("请求配置检测参数失败")
            self._show_hint(f"检测参数应用失败：{exc}", error=True)
            return
        logger.info(
            "界面配置检测参数: disp=({:.2f},{:.2f}) px/frame "
            "speed=({:.2f},{:.2f}) px/s static={} disp={:.2f}px seconds={:.2f}s frames={}",
            self.min_displacement_spin.value(),
            self.max_displacement_spin.value(),
            self.min_speed_spin.value(),
            self.max_speed_spin.value(),
            self.static_enabled_check.isChecked(),
            self.static_displacement_spin.value(),
            self.static_seconds_spin.value(),
            self.static_frames_spin.value(),
        )
        self._show_hint("检测参数已应用，正在重建冻结背景")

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
        self._collect_scan_result()
        self._collect_mode_result()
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

        # FPS 读数由工作线程低频推送的真实帧间隔测得；这里不再取单帧的
        # recorder fps（回放源可能固定 60），避免读数与真实采集节奏不符。
        self.fps_value.setText(_format_fps(status.fps))

        exposure = (
            frame.exposure_ms if frame is not None else status.exposure_ms
        )
        self.exposure_value.setText(_format_exposure(exposure))

        self.bg_value.setText(self._background_text(status))

        self.channel_value.setText(status.channel_label or "原始灰度")
        self.channel_value.setToolTip(status.channel_label or "")
        if hasattr(self, "channel_card_value"):
            self.channel_card_value.setText(status.channel_label or "原始灰度")
            self.channel_card_value.setToolTip(status.channel_label or "")

        self.detected_frames_value.setText(str(status.detected_frames))
        self.confirmed_frames_value.setText(str(status.confirmed_frames))

        self.static_rejections_value.setText(str(status.static_rejections))
        self.static_track_ends_value.setText(str(status.static_track_ends))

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
        """状态行文案：工作线程消息 + 累计观测计数（与 sidecar obs 行同口径）。

        区别于 hw 脚本里打印的 ``det=``（单帧候选框数），这里的 obs 是累计值，
        与 sidecar 行数一致，避免「状态行 det=0 而 sidecar 有观测」的歧义。
        detF/confF 为帧级累计（有候选帧数 / 有确认目标帧数），与 obs/targets
         口径不同；状态卡另设独立读数行。
        """
        message = (status.message or "").strip()
        base = message or "--"
        if status.state == "running":
            return (
                f"{base} · detF={status.detected_frames} · confF={status.confirmed_frames}"
                f" · obs={status.observations} · targets={status.confirmed_targets}"
            )
        return base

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
        self.target_state.setText(
            "已确认 · 锁定同一轨迹"
            if self.target_lock_check.isChecked()
            else "已确认 · 最近确认目标"
        )
        self.target_state.setStyleSheet("")
        delta = analysis.delta
        if delta is None:
            self.delta_x_value.setText("--")
            self.delta_y_value.setText("--")
            return
        self.delta_x_value.setText(_format_float(delta[0]))
        self.delta_y_value.setText(_format_float(delta[1]))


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
