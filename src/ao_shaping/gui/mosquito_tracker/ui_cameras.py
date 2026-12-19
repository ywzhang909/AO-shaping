"""蚊虫识别监视界面：相机来源卡片与相机相关交互（从 ui.py 拆出）。

职责边界：

- 本模块只负责相机来源表单、连接 / 断开分派、相机枚举与分辨率档位查询。
- 本模块**不直接打开设备**：连接与断开都经 ``self.worker`` 下发，占用与释放由采集线程负责。
- 通过 :class:`CameraControlsMixin` 混入 ``MosquitoMonitorWindow``；方法名与控件属性
  （``target_edit``、``resolution_combo``、``camera_table`` 等）保持不变。
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

from loguru import logger
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.dual_spot_fsm.theme import (
    ACCENT_SOFT,
    BORDER,
    DANGER,
    INK,
    SURFACE,
    SURFACE_ALT,
    TEXT,
    TEXT_MUTED,
    make_field_label,
    set_button_variant,
)
from ao_shaping.gui.mosquito_tracker.preroll_calibration import (
    CalibrationProgress,
    CalibrationResult,
)
from ao_shaping.gui.mosquito_tracker.worker import MonitorStatus
from ao_shaping.gui.mosquito_tracker.sources import (
    SIM_BASE_EXPOSURE_MS,
    SIM_GAIN_MAX,
    SIM_GAIN_MIN,
    CameraEntry,
    CameraSourceSpec,
    _daheng_available_ids,
    dshow_video_devices,
    dshow_video_modes,
    enumerate_cameras,
    normalize_daheng_target,
)

#: 相机列表的浅色表样式。主题 QSS 不覆盖 QTableView，系统深色调色板会把列表
#: 画成深底深字，与浅色卡片不协调；这里显式给白底 / 深字 / 细浅网格。
_CAMERA_TABLE_QSS = """
QTableWidget {
    background-color: %(surface)s;
    alternate-background-color: %(surface_alt)s;
    color: %(text)s;
    border: 1px solid %(border)s;
    border-radius: 6px;
    gridline-color: %(border)s;
    selection-background-color: %(accent_soft)s;
    selection-color: %(ink)s;
}
QTableWidget::item {
    padding: 2px 6px;
}
QTableWidget::item:selected {
    background-color: %(accent_soft)s;
    color: %(ink)s;
}
QHeaderView::section {
    background-color: %(surface_alt)s;
    color: %(text_muted)s;
    border: none;
    border-bottom: 1px solid %(border)s;
    padding: 4px 6px;
}
QTableCornerButton::section {
    background-color: %(surface_alt)s;
    border: none;
}
""" % {
    "surface": SURFACE,
    "surface_alt": SURFACE_ALT,
    "text": TEXT,
    "text_muted": TEXT_MUTED,
    "border": BORDER,
    "accent_soft": ACCENT_SOFT,
    "ink": INK,
}


#: 本地视频后缀：命中即按仿真 CCD（本地视频）处理，无需相机类型下拉。
_VIDEO_SUFFIXES = {
    ".avi", ".mp4", ".mkv", ".mov", ".m4v", ".flv", ".wmv",
    ".mpg", ".mpeg", ".ts", ".matroska", ".webm",
}
#: 流地址前缀：统一归到 rtsp（驱动注册表里的 ffmpeg 后端）。
_URL_PREFIXES = ("rtsp://", "http://", "https://", "rtmp://", "rtsp/", "ffmpeg:")
#: 可用整数索引的来源类型；其余类型（rtsp/sim）由前缀或文件路径判定。
_INDEX_KINDS = frozenset({"daheng", "usb", "uvc", "miicam"})

#: 预卷帧数滑块的目标上限与常规下限（真实工作线程目标的合法区间）。
_BG_FRAMES_MAX = 1000
_BG_FRAMES_MIN = 20

_KIND_PREFIXES = tuple(
    (f"{kind}:", kind)
    for kind in ("daheng", "usb", "uvc", "rtsp", "ffmpeg", "miicam", "sim")
)


def infer_source_target(
    raw: str,
    *,
    selected: CameraEntry | None = None,
) -> tuple[str, str]:
    """从输入框文本 / 表格选中项推断 ``(kind, target)``，不再依赖类型下拉。

    判定优先级：流地址 → 显式 ``kind:target`` → 本地视频路径 → 表格选中项 →
    裸整数（沿用选中项类型，否则默认大恒）。这样浏览本地视频时即使表格仍选中
    相机，也不会误把文件路径当成 daheng 索引。
    """
    text = raw.strip()
    lowered = text.lower()
    # 流地址优先于 kind: 前缀，避免 rtsp://... 被切成 kind=rtsp + target=//...。
    if lowered.startswith(_URL_PREFIXES):
        return "rtsp", text
    for prefix, kind in _KIND_PREFIXES:
        if lowered.startswith(prefix):
            return kind, text[len(prefix):].strip()
    if text and (
        Path(text).is_file() or Path(text).suffix.lower() in _VIDEO_SUFFIXES
    ):
        return "sim", text
    if selected is not None:
        if not text or text == selected.target:
            return selected.kind, selected.target
        if text.lstrip("-").isdigit() and selected.kind in _INDEX_KINDS:
            return selected.kind, text
    if text.lstrip("-").isdigit():
        return "daheng", text
    # 未识别文本按大恒索引交给下游报错（错误信息包含 "整数" 提示）。
    return "daheng", text


class CameraControlsMixin:
    """相机来源卡片与相机交互；依赖宿主窗口提供 ``worker``、``_make_card``、``_show_hint``。"""

    # ------------------------------------------------------------------ 构建
    def _build_source_card(self, parent: QWidget) -> QFrame:
        """卡片 1：相机来源、连接 / 重建背景与预卷帧数。"""
        frame, body = self._make_card(parent, "01", "相机来源")

        list_row = QHBoxLayout()
        list_row.setSpacing(8)
        list_row.addWidget(make_field_label("可用相机（选中填入，双击打开）", frame), 1)
        self.refresh_cameras_button = QPushButton("刷新", frame)
        self.refresh_cameras_button.setToolTip(
            "枚举本机相机（大恒 / MiiCam 走 SDK 只读枚举；UVC 会短暂试开，仅未连接时可用）"
        )
        set_button_variant(self.refresh_cameras_button, "secondary")
        self.refresh_cameras_button.clicked.connect(self.request_scan_cameras)
        list_row.addWidget(self.refresh_cameras_button)
        self.play_video_button = QPushButton("播放视频…", frame)
        self.play_video_button.setToolTip(
            "选择本地视频文件，按仿真 CCD 循环播放（不占用任何相机）"
        )
        set_button_variant(self.play_video_button, "secondary")
        self.play_video_button.clicked.connect(self._play_video_file)
        list_row.addWidget(self.play_video_button)
        body.addLayout(list_row)
        self.camera_table = QTableWidget(0, 2, frame)
        self.camera_table.setHorizontalHeaderLabels(["唯一标识", "相机类型"])
        self.camera_table.verticalHeader().setVisible(False)
        self.camera_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.camera_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.camera_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.camera_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.camera_table.setMaximumHeight(130)
        self.camera_table.setAlternatingRowColors(True)
        self.camera_table.setStyleSheet(_CAMERA_TABLE_QSS)
        self.camera_table.itemSelectionChanged.connect(self._on_camera_selected)
        self.camera_table.cellDoubleClicked.connect(self._on_camera_double_clicked)
        body.addWidget(self.camera_table)

        self.resolution_row = QHBoxLayout()
        self.resolution_row.setSpacing(8)
        self.resolution_caption = make_field_label("分辨率档位", frame)
        self.resolution_combo = QComboBox(frame)
        self.resolution_combo.setToolTip("设备声明的档位；默认最高分辨率")
        self.resolution_combo.addItem("最高（自动）", None)
        self.resolution_row.addWidget(self.resolution_caption, 1)
        self.resolution_row.addWidget(self.resolution_combo, 1)
        body.addLayout(self.resolution_row)
        self.resolution_caption.setVisible(False)
        self.resolution_combo.setVisible(False)
        self._modes_result: list[tuple[int, int]] | None = None
        self._modes_thread: threading.Thread | None = None
        self._modes_uid = ""
        self._camera_entries: list[CameraEntry] = []
        self._scan_result: list[CameraEntry] | None = None
        self._scan_thread: threading.Thread | None = None

        # 保留为统一手工入口：相机列表只枚举本机已发现设备，RTSP/URL、本地视频、
        # 显式 kind:target、未枚举索引与需按大恒 SDK 口径归一化的索引都要在这里填。
        self.target_caption = make_field_label("来源索引 / 地址 / 视频路径", frame)
        body.addWidget(self.target_caption)
        target_row = QHBoxLayout()
        target_row.setSpacing(8)
        self.target_edit = QLineEdit(frame)
        self.target_edit.setPlaceholderText("0 或 rtsp://…")
        self.target_edit.setToolTip(
            "可填：裸索引（0；选中相机行时沿用该类型）、显式前缀（usb:1 / miicam:0 / "
            "daheng:0）、RTSP/流地址，或本地视频路径（.avi/.mp4 等）。"
            "相机列表仅列出本机已发现设备，其余入口统一从本框输入。"
        )
        self.target_edit.setText("0")
        target_row.addWidget(self.target_edit, 1)
        self.browse_button = QPushButton("浏览…", frame)
        self.browse_button.setMinimumWidth(64)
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
        self._build_exposure_section(frame, body)
        self.target_edit.textChanged.connect(self._on_target_text_changed)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.connect_button = QPushButton("连接", frame)
        self.connect_button.setMinimumHeight(30)
        set_button_variant(self.connect_button, "primary")
        # 双态按钮：按当前模式分派。旧代码恒连 request_connect，「断开」点击实为重连。
        self.connect_button.clicked.connect(self._on_connect_button_clicked)
        self.rebuild_button = QPushButton("重建背景", frame)
        self.rebuild_button.setMinimumHeight(30)
        self.rebuild_button.setEnabled(False)
        self.rebuild_button.setToolTip("仅在运行中或正在建立背景时可用")
        set_button_variant(self.rebuild_button, "secondary")
        self.rebuild_button.clicked.connect(self.request_rebuild_background)
        buttons.addWidget(self.connect_button, 1)
        buttons.addWidget(self.rebuild_button, 1)
        self.galvo_button = QPushButton("振镜调试", frame)
        self.galvo_button.setToolTip(
            "手动设置振镜电压/角度、保存X/Y软限位并在限位内扫描；不控制激光"
        )
        set_button_variant(self.galvo_button, "secondary")
        self.galvo_button.clicked.connect(self.request_galvo_debug)
        # 与连接/重建同行：单独占一行会把卡片最小宽度顶到 388 px，
        # 侧栏在最窄允许窗口（1040x660）下溢出。
        buttons.addWidget(self.galvo_button, 1)
        body.addLayout(buttons)


        frames_row = QHBoxLayout()
        frames_row.setSpacing(8)
        frames_row.addWidget(make_field_label("预卷帧数", frame))
        self.bg_frames_spin = QSpinBox(frame)
        initial_frames, initial_min = self._initial_bg_frames()
        self.bg_frames_spin.setRange(initial_min, _BG_FRAMES_MAX)
        self.bg_frames_spin.setSingleStep(20)
        self.bg_frames_spin.setSuffix(" 帧")
        self.bg_frames_spin.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.bg_frames_spin.setValue(initial_frames)
        frames_row.addWidget(self.bg_frames_spin, 1)
        body.addLayout(frames_row)

        self.hint_label = QLabel(
            "大恒 / MiiCam / USB 用设备索引；RTSP 用流地址。连接后自动建立冻结背景。",
            frame,
        )
        self.hint_label.setObjectName("hintLabel")
        self.hint_label.setWordWrap(True)
        body.addWidget(self.hint_label)
        return frame

    def _initial_bg_frames(self) -> tuple[int, int]:
        """预卷帧数初值：``(目标值, 控件下限)``，取工作线程当前目标，读不到就用 360。

        目标值必须与连接前比较用的 ``status().background_target`` 同口径（而不是
        ``DetectionConfig.bg_frames`` 的未裁剪值），否则未改动的界面值也要在连接前
        触发一次下发。真实工作线程的目标不会低于 20；只有测试替身这类极小数目标才
        需要把控件下限一并下调，否则 QSpinBox 会静默夹到 20、界面值与目标永久失配。
        """
        try:
            target = int(self.worker.status().background_target)
        except Exception:
            config = getattr(self.worker, "config", None)
            target = getattr(config, "bg_frames", _BG_FRAMES_MAX)
        try:
            target = int(min(_BG_FRAMES_MAX, target))
        except (TypeError, ValueError):
            target = _BG_FRAMES_MAX
        return target, min(_BG_FRAMES_MIN, target)

    # ------------------------------------------------------------------ 交互
    def _infer_source(self) -> tuple[str, str]:
        """按当前输入框文本 + 表格选中项推断来源；选中项不存在时默认大恒。"""
        return infer_source_target(
            self.target_edit.text(), selected=self._selected_entry()
        )

    def _on_target_text_changed(self) -> None:
        """手动改目标文本时同步仿真 / 分辨率控件（本地视频要露出增益滑条）。"""
        self._sync_source_controls()

    def _sync_source_controls(self) -> None:
        """可见控件随来源推断结果变化；目标输入框文案始终保持不变。"""
        kind, _ = self._infer_source()
        is_sim = kind == "sim"
        self._set_sim_widgets_visible(is_sim)
        self._set_resolution_visible(kind in {"usb", "uvc"})
        if is_sim:
            self.target_edit.setPlaceholderText("D:/videos/scene.avi")
        elif kind in {"rtsp", "ffmpeg"}:
            self.target_edit.setPlaceholderText("rtsp://192.168.0.10/live")
        else:
            self.target_edit.setPlaceholderText("0 或 daheng:0 / miicam:0 / usb:1")

    def _set_sim_widgets_visible(self, visible: bool) -> None:
        """仿真来源专属控件（浏览按钮 / 增益滑条）只在选 sim 时出现。"""
        self.browse_button.setVisible(visible)
        self.sim_gain_caption.setVisible(visible)
        self.sim_gain_spin.setVisible(visible)

    # ------------------------------------------------------------ 曝光控制
    def _build_exposure_section(self, frame: QFrame, body: QVBoxLayout) -> None:
        """手动曝光输入 + 设备量程回显。

        手动值不经 ``QDoubleSpinBox`` 静默钳制：越界值原样保留在输入框里并给出红色
        提示 + 建议区间（按设备能力夹取后的值），由用户确认后按下发按钮 —— 不静默
        截断，也不让「看起来生效」的假值混进设备。
        """
        self.exposure_row = QHBoxLayout()
        self.exposure_row.setSpacing(8)
        self.exposure_caption = make_field_label("曝光时间 (ms)", frame)
        self.exposure_edit = QLineEdit(frame)
        self.exposure_edit.setPlaceholderText("例如 5 或 0.301")
        self.exposure_edit.setToolTip(
            "相机工作曝光（毫秒）。下发后显示设备回读的生效值：设备会钳到量程"
            "并量化到整数微秒，回显值与输入值不同就说明设备只接受那个值"
        )
        self.exposure_edit.returnPressed.connect(self._apply_exposure_from_edit)
        self.exposure_apply_button = QPushButton("下发", frame)
        self.exposure_apply_button.setToolTip("把输入框里的曝光下发到相机（回车亦可）")
        set_button_variant(self.exposure_apply_button, "secondary")
        self.exposure_apply_button.clicked.connect(self._apply_exposure_from_edit)
        self.exposure_row.addWidget(self.exposure_caption, 1)
        self.exposure_row.addWidget(self.exposure_edit, 1)
        self.exposure_row.addWidget(self.exposure_apply_button)
        body.addLayout(self.exposure_row)

        self.exposure_range_label = QLabel("设备量程：连接后读取", frame)
        self.exposure_range_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self.exposure_range_label.setWordWrap(True)
        body.addWidget(self.exposure_range_label)

        self.exposure_feedback_label = QLabel("", frame)
        self.exposure_feedback_label.setWordWrap(True)
        self.exposure_feedback_label.setVisible(False)
        body.addWidget(self.exposure_feedback_label)

        # 预卷标定：一个动作跑「预卷背景（可选多曝光暗场）」，从当前工作曝光直接开始，
        # 由采集线程状态机逐帧推进（不阻塞预览），界面只读进度快照。
        preroll_row = QHBoxLayout()
        preroll_row.setSpacing(8)
        self.preroll_calibration_button = QPushButton("预卷标定", frame)
        self.preroll_calibration_button.setToolTip(
            "一键执行：在当前工作曝光上冻结背景预卷；"
            "勾选「含多曝光暗场」则镜头盖住后继续采多档暗场并恢复工作曝光。"
            "全程在采集线程逐帧推进，不阻塞预览。"
        )
        set_button_variant(self.preroll_calibration_button, "secondary")
        self.preroll_calibration_button.clicked.connect(self._run_preroll_calibration)
        self.preroll_include_dark_check = QCheckBox("含多曝光暗场", frame)
        self.preroll_include_dark_check.setChecked(False)
        self.preroll_include_dark_check.setToolTip(
            "勾选前请用遮光盖盖住镜头：暗场会依次采多档曝光取中值，结束后恢复工作曝光"
        )
        preroll_row.addWidget(self.preroll_calibration_button)
        preroll_row.addWidget(self.preroll_include_dark_check)
        preroll_row.addStretch(1)
        body.addLayout(preroll_row)

        self.preroll_progress_label = QLabel("", frame)
        self.preroll_progress_label.setWordWrap(True)
        self.preroll_progress_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self.preroll_progress_label.setVisible(False)
        body.addWidget(self.preroll_progress_label)
        #: 最近一次从界面下发的曝光（用于判断「界面改过、设备还没跟上」）。
        self._exposure_request: float | None = None
        self._exposure_range: tuple[float, float] = (0.0, 0.0)

    def _exposure_range_text(self) -> str:
        low, high = self._exposure_range
        if low <= 0 and high <= 0:
            return "设备量程：连接后读取"
        return f"设备量程：{low:g} – {high:g} ms"

    def set_exposure_range(self, low: float, high: float) -> None:
        """外部（连接后）写入设备量程，供输入校验提示。"""
        self._exposure_range = (float(low), float(high))
        self.exposure_range_label.setText(self._exposure_range_text())

    def _validate_exposure_input(self, text: str) -> tuple[float | None, str | None]:
        """解析输入框曝光：合法返回 ``(值, None)``，非法返回 ``(None, 提示)``。

        越界**不做截断**，而是给出错误说明与被设备接受的建议值（设备能力夹取后的
        值恰好落在输入框里，用户一眼能看到实际能用的值）。
        """
        raw = text.strip()
        if not raw:
            return None, "请输入曝光时间（ms）。"
        try:
            value = float(raw)
        except ValueError:
            return None, f"曝光必须是数字：{raw!r}"
        if not math.isfinite(value) or value <= 0:
            return None, f"曝光必须是正的有限数：{value!r}"
        low, high = self._exposure_range
        if high > 0 and (value < low or value > high):
            clamped = min(max(value, low), high)
            return (
                None,
                f"超出设备量程 [{low:g}, {high:g}] ms：输入 {value:g} ms，"
                f"设备可接受 {clamped:g} ms 附近。请改成量程内的值再下发。",
            )
        return value, None

    def _set_exposure_feedback(self, message: str, *, error: bool) -> None:
        self.exposure_feedback_label.setText(message)
        self.exposure_feedback_label.setStyleSheet(
            f"color: {DANGER};" if error else f"color: {TEXT_MUTED};"
        )
        self.exposure_feedback_label.setVisible(bool(message))

    def _apply_exposure_from_edit(self) -> None:
        """把输入框曝光下发到相机并回显设备真值（A 的界面入口）。"""
        value, problem = self._validate_exposure_input(self.exposure_edit.text())
        if problem is not None:
            self._set_exposure_feedback(problem, error=True)
            logger.warning("曝光输入被拒: {}", problem)
            return
        assert value is not None
        try:
            self.worker.set_exposure_ms(value)
        except Exception as exc:  # 宽捕获：界面不因下发失败闪退
            logger.opt(exception=exc).warning("下发曝光失败: {}", exc)
            self._set_exposure_feedback(f"下发失败：{exc}", error=True)
            return
        self._exposure_request = value
        self._set_exposure_feedback(f"已请求 {value:g} ms，等待设备回读…", error=False)

    def apply_exposure_result(
        self, result: tuple[float, float | None, str | None] | None
    ) -> None:
        """界面刷新时回显「请求值 / 设备生效值」（由定时器调用，线程安全读快照）。"""
        if result is None:
            return
        requested, applied, error = result
        if self._exposure_request is None or not math.isclose(
            requested, self._exposure_request, rel_tol=1e-9
        ):
            # 不是本界面发的请求（外部调用），仍然如实显示。
            self._exposure_request = requested
        if applied is None:
            self._set_exposure_feedback(
                f"请求 {requested:g} ms 未生效：{error or '来源不支持'}",
                error=True,
            )
            return
        text = f"请求 {requested:g} ms → 设备生效 {applied:g} ms"
        if not math.isclose(requested, applied, rel_tol=1e-6):
            text += "（设备按量程/量化取整）"
        self._set_exposure_feedback(text, error=False)
        if self.exposure_edit.text().strip():
            self.exposure_edit.setText(f"{applied:g}")

    def _run_preroll_calibration(self) -> None:
        """预卷标定：请求采集线程跑「预卷背景（可选暗场）」。

        设备句柄只由采集线程持有，界面线程只投递请求；进度与结果由刷新定时器
        通过 :meth:`apply_preroll_calibration` 渲染。预卷从当前工作曝光直接开始；
        勾选「含多曝光暗场」时需先盖住镜头，暗场结束后自动恢复工作曝光。
        """
        status = self.worker.status()
        if status.state == "disconnected" or status.source in ("", "--", None):
            self._set_exposure_feedback("相机未连接，无法预卷标定。", error=True)
            return
        if getattr(self, "_preroll_calibration_pending", False):
            self._set_exposure_feedback("预卷标定正在进行中…", error=False)
            return
        do_dark = bool(self.preroll_include_dark_check.isChecked())
        self._preroll_calibration_pending = True
        self.preroll_calibration_button.setEnabled(False)
        self.preroll_progress_label.setVisible(True)
        self.preroll_progress_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self.preroll_progress_label.setText("预卷标定进行中…")
        try:
            self.worker.request_preroll_calibration(do_dark=do_dark)
        except Exception as exc:  # 宽捕获：界面不因请求失败闪退
            self._preroll_calibration_pending = False
            self.preroll_calibration_button.setEnabled(True)
            logger.opt(exception=exc).warning("请求预卷标定失败: {}", exc)
            self._set_exposure_feedback(f"请求预卷标定失败：{exc}", error=True)
            return

    def apply_preroll_calibration(
        self,
        progress: CalibrationProgress,
        result: CalibrationResult | None = None,
    ) -> None:
        """界面刷新时渲染预卷标定进度与收尾结果（只读快照，线程安全）。

        ``ui.py`` 在 ``refresh_from_worker`` 里按
        ``self.apply_preroll_calibration(self.worker.preroll_progress(),
        self.worker.last_preroll_result())`` 调用；进度快照带「第几步 / 共几步」
        与「第 i / total 帧」，完成后同一份结果只落一次。
        """
        if progress.running:
            self._preroll_calibration_pending = True
            self.preroll_calibration_button.setEnabled(False)
            self.preroll_progress_label.setVisible(True)
            step_text = (
                f"第 {progress.step_index}/{progress.step_count} 步"
                if progress.step_count > 0
                else ""
            )
            frame_text = (
                f"（{progress.frame_index}/{progress.frame_total} 帧）"
                if progress.frame_total > 0
                else ""
            )
            message = (progress.message or "预卷标定进行中").strip()
            head = f"{step_text}：{message}" if step_text else message
            self.preroll_progress_label.setStyleSheet(f"color: {TEXT_MUTED};")
            self.preroll_progress_label.setText(f"预卷标定 {head}{frame_text}")
            return
        if result is None:
            return
        # 同一份收尾结果只渲染一次，避免定时器每拍重设输入框。
        if result is getattr(self, "_preroll_result_applied", None):
            return
        self._preroll_result_applied = result
        self._preroll_calibration_pending = False
        self.preroll_calibration_button.setEnabled(True)
        self.preroll_progress_label.setVisible(True)
        self.preroll_progress_label.setStyleSheet(
            f"color: {TEXT_MUTED};" if result.ok else f"color: {DANGER};"
        )
        self.preroll_progress_label.setText(result.message or "预卷标定结束")
        if result.exposure_ms is not None:
            self.exposure_edit.setText(f"{result.exposure_ms:g}")
        self._set_exposure_feedback(
            result.message or ("预卷标定完成。" if result.ok else "预卷标定失败。"),
            error=not result.ok,
        )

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

    def _play_video_file(self) -> None:
        """一步播放本地视频：选文件 → 切到仿真来源 → 填入路径 → 连接。

        与「浏览…」的区别是不用先改相机类型；相机已在运行时，``connect`` 会
        由采集线程先释放旧来源再打开视频，不会同时占用两台设备。
        """
        start = self.target_edit.text().strip() or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "播放视频（仿真 CCD）",
            start,
            "视频文件 (*.avi *.mp4 *.mkv *.mov *.m4v *.flv *.wmv *.mpg *.mpeg *.ts *.matroska *.webm);;所有文件 (*.*)",
        )
        if not path:
            return
        self.target_edit.setText(path)
        self._show_hint(f"正在播放视频：{path}")
        self.request_connect()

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

    # ------------------------------------------------------------ 连接 / 断开
    def request_connect(self) -> None:
        """按表单构造 ``CameraSourceSpec`` 并请求连接（不打开任何设备）。"""
        kind, target = self._infer_source()
        if kind == "sim":
            if not target:
                self._show_hint("仿真 CCD 需要填写视频文件路径（可用「浏览…」选择）", error=True)
                return
            if not Path(target).is_file():
                self._show_hint(f"视频文件不存在：{target}", error=True)
                return
            self.worker.set_exposure_ms(self._sim_exposure_ms())
        elif kind in {"rtsp", "ffmpeg"}:
            if not target:
                self._show_hint("RTSP 来源需要填写流地址，例如 rtsp://…", error=True)
                return
        else:
            if not target:
                target = "0"
            try:
                index = int(target)
            except ValueError:
                self._show_hint("设备索引必须是非负整数，例如 0。", error=True)
                return
            if index < 0:
                self._show_hint("设备索引必须是非负整数，例如 0。", error=True)
                return
            if kind == "daheng":
                # 0 基列表位次才是驱动 cam_id；兼容历史 SDK 1 基保存配置。
                ids = [
                    int(entry.target)
                    for entry in self._camera_entries
                    if entry.kind == "daheng" and str(entry.target).lstrip("-").isdigit()
                ]
                if not ids:
                    ids = _daheng_available_ids()
                try:
                    target = normalize_daheng_target(target, ids)
                except ValueError as exc:
                    self._show_hint(str(exc), error=True)
                    return

        spec = CameraSourceSpec(
            kind=kind,
            target=target,
            resolution=self._current_resolution() if kind in {"usb", "uvc"} else None,
        )
        try:
            # 预卷帧数是界面输入：先按界面值下发配置，工作线程随后按新值建背景，
            # 否则「连接前改的帧数」会被工作线程的旧配置覆盖（连接后再重建一次很浪费）。
            target_frames = int(self.bg_frames_spin.value())
            if target_frames != int(self.worker.status().background_target):
                self.worker.configure_detection(bg_frames=target_frames)
            self.worker.connect(spec)
        except Exception as exc:
            logger.opt(exception=exc).warning("请求连接失败: {}", spec.describe())
            self._show_hint(f"连接请求失败：{exc}", error=True)
            return
        logger.info("界面请求连接: {}", spec.describe())
        self._show_hint(f"已请求连接：{spec.describe()}")

    def _on_connect_button_clicked(self) -> None:
        """连接按钮槽：已连接态只断开，绝不重新连接。"""
        if self._connect_mode == "disconnect":
            self.request_disconnect()
        else:
            self.request_connect()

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

    def _on_camera_double_clicked(self, row: int, _col: int) -> None:
        if self._connect_mode == "disconnect":
            return
        self.camera_table.selectRow(row)
        self._on_camera_selected()
        self.request_connect()

    # ------------------------------------------------------------ 相机列表
    def request_scan_cameras(self) -> None:
        """后台线程枚举相机，结果由刷新定时器取回（不阻塞 Qt）。"""
        if self._connect_mode == "disconnect":
            self._show_hint("请先断开相机再刷新列表。", error=True)
            return
        if self._scan_thread is not None and self._scan_thread.is_alive():
            return

        def _run() -> None:
            try:
                self._scan_result = enumerate_cameras()
            except Exception as exc:  # 宽捕获：枚举失败给空表
                logger.warning("相机枚举失败: {}", exc)
                self._scan_result = []

        self.refresh_cameras_button.setEnabled(False)
        self._show_hint("正在枚举相机…")
        self._scan_thread = threading.Thread(target=_run, name="camera-scan", daemon=True)
        self._scan_thread.start()

    def _collect_scan_result(self) -> None:
        result = self._scan_result
        if result is None:
            return
        self._scan_result = None
        self.set_camera_entries(result)
        self.refresh_cameras_button.setEnabled(self._connect_mode != "disconnect")
        self._show_hint(f"找到 {len(result)} 台相机。")

    def set_camera_entries(self, entries: list[CameraEntry]) -> None:
        """用枚举结果重填列表（测试也直接调用）。"""
        self._camera_entries = list(entries)
        self.camera_table.setRowCount(len(entries))
        for row, entry in enumerate(entries):
            self.camera_table.setItem(row, 0, QTableWidgetItem(entry.uid))
            self.camera_table.setItem(row, 1, QTableWidgetItem(entry.type_label))

    def _selected_entry(self) -> CameraEntry | None:
        rows = self.camera_table.selectionModel().selectedRows()
        if not rows:
            return None
        row = rows[0].row()
        return self._camera_entries[row] if 0 <= row < len(self._camera_entries) else None

    def _on_camera_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        self._set_resolution_visible(entry.kind in {"usb", "uvc"})
        # 选中表格行直接把该条目的 target 填入输入框；后续文本编辑会按该条目
        # 的 kind 推断，除非用户显式写 kind: 前缀或填了流地址 / 视频路径。
        self.target_edit.setText(entry.target)
        self._sync_source_controls()
        if entry.kind in {"usb", "uvc"}:
            self._request_resolution_modes(entry)

    # ------------------------------------------------------------ 分辨率档位
    def _set_resolution_visible(self, visible: bool) -> None:
        self.resolution_caption.setVisible(visible)
        self.resolution_combo.setVisible(visible)

    def _request_resolution_modes(self, entry: CameraEntry) -> None:
        """后台查该 UVC 设备声明的档位（ffmpeg 约 1 s，不阻塞界面）。"""
        if self._modes_thread is not None and self._modes_thread.is_alive():
            return
        self._modes_uid = entry.uid

        def _run() -> None:
            try:
                index = int(entry.target)
                names = dshow_video_devices()
                if 0 <= index < len(names):
                    modes = dshow_video_modes(names[index][0])
                else:
                    modes = []
            except Exception as exc:  # 宽捕获：查档位失败只留「最高」
                logger.warning("查询分辨率档位失败: {}", exc)
                modes = []
            self._modes_result = modes

        self._modes_thread = threading.Thread(target=_run, name="camera-modes", daemon=True)
        self._modes_thread.start()

    def set_resolution_modes(
        self, modes: list[tuple[int, int]], current: tuple[int, int] | None = None
    ) -> None:
        """填充档位下拉（测试直接调用）；首项恒为「最高（自动）」= None。"""
        self.resolution_combo.blockSignals(True)
        self.resolution_combo.clear()
        self.resolution_combo.addItem("最高（自动）", None)
        for w, h in modes:
            self.resolution_combo.addItem(f"{w}×{h}", (w, h))
        if current is not None:
            for i in range(self.resolution_combo.count()):
                if self.resolution_combo.itemData(i) == current:
                    self.resolution_combo.setCurrentIndex(i)
                    break
        self.resolution_combo.blockSignals(False)

    def _collect_mode_result(self) -> None:
        modes = self._modes_result
        if modes is None:
            return
        self._modes_result = None
        entry = self._selected_entry()
        if entry is None or entry.kind != "usb" or entry.uid != self._modes_uid:
            return
        keep = self._current_resolution()
        self.set_resolution_modes(modes, keep)
        if modes:
            self._show_hint(f"该相机支持 {len(modes)} 个档位。")

    def _current_resolution(self) -> tuple[int, int] | None:
        data = self.resolution_combo.currentData()
        return data if isinstance(data, tuple) else None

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

        self.target_edit.setEnabled(not connected)
        self.camera_table.setEnabled(not connected)
        scanning = self._scan_thread is not None and self._scan_thread.is_alive()
        self.refresh_cameras_button.setEnabled(not connected and not scanning)

        can_rebuild = bool(status.running or status.state == "background")
        self.rebuild_button.setEnabled(can_rebuild)
        # 预卷帧数在连接前即可编辑：连接时按界面值建立冻结背景；连接中改值
        # 由「重建背景」按新值生效。
        self.bg_frames_spin.setEnabled(True)
