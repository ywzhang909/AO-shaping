"""蚊虫识别监视界面：相机来源卡片与相机相关交互（从 ui.py 拆出）。

职责边界：

- 本模块只负责相机来源表单、连接 / 断开分派、相机枚举与分辨率档位查询。
- 本模块**不直接打开设备**：连接与断开都经 ``self.worker`` 下发，占用与释放由采集线程负责。
- 通过 :class:`CameraControlsMixin` 混入 ``MosquitoMonitorWindow``；方法名与控件属性
  （``source_combo``、``target_edit``、``resolution_combo``、``camera_table`` 等）保持不变。
"""

from __future__ import annotations

import threading
from pathlib import Path

from loguru import logger
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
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
    QWidget,
)

from ao_shaping.gui.dual_spot_fsm.theme import (
    ACCENT_SOFT,
    BORDER,
    INK,
    SURFACE,
    SURFACE_ALT,
    TEXT,
    TEXT_MUTED,
    make_field_label,
    set_button_variant,
)
from ao_shaping.gui.mosquito_tracker.worker import MonitorStatus
from ao_shaping.gui.mosquito_tracker.sources import (
    CAMERA_KIND_LABELS,
    SIM_BASE_EXPOSURE_MS,
    SIM_GAIN_MAX,
    SIM_GAIN_MIN,
    CameraEntry,
    CameraSourceSpec,
    dshow_video_devices,
    dshow_video_modes,
    enumerate_cameras,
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
        self.refresh_cameras_button.setToolTip("枚举本机相机（会短暂试开 UVC 设备，仅未连接时可用）")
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
        """来源下拉里的用户数据（``daheng`` / ``usb`` / ``rtsp`` / ``miicam`` / ``sim``）。"""
        kind = self.source_combo.currentData()
        return str(kind) if kind else "daheng"

    def _on_source_changed(self) -> None:
        """切换来源时只调整输入提示与仿真控件，不覆盖用户已填的设备索引。"""
        is_sim = self._current_kind() == "sim"
        self._set_sim_widgets_visible(is_sim)
        if not is_sim:
            self._set_resolution_visible(self._current_kind() == "usb")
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
        index = self.source_combo.findData("sim")
        if index >= 0:
            self.source_combo.setCurrentIndex(index)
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

        spec = CameraSourceSpec(
            kind=kind,
            target=target,
            resolution=self._current_resolution() if kind in {"usb", "uvc"} else None,
        )
        try:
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
        self._set_resolution_visible(entry.kind == "usb")
        index = self.source_combo.findData(entry.kind)
        if index >= 0:
            self.source_combo.setCurrentIndex(index)
        self.target_edit.setText(entry.target)
        if entry.kind == "usb":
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

        self.source_combo.setEnabled(not connected)
        self.target_edit.setEnabled(not connected)
        self.camera_table.setEnabled(not connected)
        scanning = self._scan_thread is not None and self._scan_thread.is_alive()
        self.refresh_cameras_button.setEnabled(not connected and not scanning)

        can_rebuild = bool(status.running or status.state == "background")
        self.rebuild_button.setEnabled(can_rebuild)
        self.bg_frames_spin.setEnabled(can_rebuild)
