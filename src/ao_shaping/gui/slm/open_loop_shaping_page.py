"""SLM 开环整形页：Streamlit 控制器操作的 Qt 落地 + CCD 实时同步。

为什么要有这一页
----------------
桌面外壳的页 2「SLM 整形」原本只有动态过渡与单帧下发两个 tab，覆盖不到
:mod:`ao_shaping.gui.slm.multi_slm_controller` 里的设备扫描、连接/断开、波长、
模式、Pattern Shift、波前矫正、三层叠加、CSV 相位加载、A/B 周期切换、保存配置/
相位等整套开环操作。本模块把这套操作做成**同一页里的第三个 tab**，并在右侧放一
块 CCD 实时画面：每次 SLM 下发成功后主动取一帧，操作员能立刻看到面板上那张相位
在 CCD 上形成的实际光斑。

线程与设备纪律
--------------
* 所有硬件动作都经 :class:`_Task` 丢进单线程池，UI 线程只收信号；A/B 周期切换线程
  由控制器自己管理并在 ``release_devices`` 里停掉。
* CCD 帧源复用 :mod:`ao_shaping.gui.ccd.beam_quality.frame_source` 的
  ``SimBeamSource`` / ``CameraFrameSource``，与光束质量页共享 ``ccd_lease`` 单句柄
  租约；占用冲突由帧源报错，本页只展示原因，不抢、不重试。
* 切走 tab / 关窗都调用 :meth:`OpenLoopShapingPage.release_devices`，释放 SLM 与 CCD。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.ccd.beam_quality.frame_source import (
    CameraFrameSource,
    FrameSource,
    SimBeamSource,
)
from ao_shaping.gui.common.video_widget import VideoWidget
from ao_shaping.gui.slm.open_loop_controller import OpenLoopSlmController
from ao_shaping.gui.slm.pattern_specs import (
    PATTERN_TYPES,
    generate_phase_radians,
    specs_for,
)
from ao_shaping.gui.slm.static_shaping_page import make_preview_pixmap
from ao_shaping.utils.wavefront.pattern_helper import PatternHelper

__all__ = ["CcdLivePanel", "OpenLoopShapingPage"]

_DEFAULT_PANEL_RES: tuple[int, int] = (1920, 1200)
_DEFAULT_BITS: int = 10


def _default_source_factory(kind: str, cam_id: int, exposure_ms: float) -> FrameSource:
    """按界面选择构造帧源；真实相机走 ccd_lease，仿真源不占租约。"""
    if kind == "sim":
        return SimBeamSource(exposure_ms=exposure_ms, width=640, height=480)
    return CameraFrameSource(
        camera_type="daheng", cam_id=cam_id, exposure_ms=exposure_ms
    )


class _TaskSignals(QObject):
    """后台任务结果信号（带任务号，排队回 UI 线程后按号取回调）。"""

    done = Signal(int, object)
    failed = Signal(int, str)


class _Task(QRunnable):
    """把单个控制器动作丢到线程池，避免 SDK 调用冻住 UI。"""

    def __init__(self, task_id: int, label: str, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.task_id = task_id
        self._label = label
        self._fn = fn
        self.signals = _TaskSignals()

    def run(self) -> None:
        try:
            self.signals.done.emit(self.task_id, self._fn())
        except Exception as exc:  # policy: SDK 失败原文交给页面显示，不自动重试
            logger.exception("{}失败", self._label)
            self.signals.failed.emit(
                self.task_id, f"{self._label}失败：{exc}"
            )


class _SourceSignals(QObject):
    """帧源打开结果信号（带打开代次，便于丢弃迟到结果）。"""

    ready = Signal(int, object)
    failed = Signal(int, str)


class _SourceOpenTask(QRunnable):
    """在后台构造并 start 帧源（真实相机 open 会阻塞）。

    ``generation`` 是面板的打开代次：面板在任务在飞期间被 stop/关闭时代次+1，
    迟到的 ready 信号据此立刻停掉刚打开的帧源，避免泄漏相机租约。
    """

    def __init__(
        self,
        factory: Callable[[str, int, float], FrameSource],
        kind: str,
        cam_id: int,
        exposure_ms: float,
        generation: int = 0,
    ) -> None:
        super().__init__()
        self._factory = factory
        self._kind = kind
        self._cam_id = cam_id
        self._exposure_ms = exposure_ms
        self._generation = generation
        self.signals = _SourceSignals()

    def run(self) -> None:
        try:
            source = self._factory(self._kind, self._cam_id, self._exposure_ms)
            source.start()
        except Exception as exc:  # policy: 占用冲突如实上报，不自动重试
            logger.warning("CCD 帧源打开失败：{}", exc)
            self.signals.failed.emit(self._generation, f"CCD 打开失败：{exc}")
            return
        self.signals.ready.emit(self._generation, source)


class CcdLivePanel(QWidget):
    """CCD 实时画面：后台取帧、UI 定时取最新帧，可被 SLM 下发动作主动刷新。

    ``source_factory`` 是测试注入口：离屏测试塞 ``SimBeamSource``，不碰真相机。
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        source_factory: Callable[[str, int, float], FrameSource] | None = None,
    ) -> None:
        super().__init__(parent)
        self._factory = source_factory or _default_source_factory
        self._source: FrameSource | None = None
        self._open_task: _SourceOpenTask | None = None
        self._open_gen = 0
        self._frame_count = 0
        self._refresh_pending = False

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.poll_now)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        row = QHBoxLayout()
        self._kind_combo = QComboBox()
        self._kind_combo.addItem("仿真源", "sim")
        self._kind_combo.addItem("大恒相机", "daheng")
        row.addWidget(QLabel("画面来源"))
        row.addWidget(self._kind_combo)
        row.addWidget(QLabel("相机号"))
        self._cam_spin = QSpinBox()
        self._cam_spin.setRange(0, 15)
        row.addWidget(self._cam_spin)
        row.addWidget(QLabel("曝光 ms"))
        self._exposure_spin = QDoubleSpinBox()
        self._exposure_spin.setRange(0.01, 1000.0)
        self._exposure_spin.setDecimals(3)
        self._exposure_spin.setValue(0.5)
        row.addWidget(self._exposure_spin)
        self._open_btn = QPushButton("打开画面")
        self._open_btn.clicked.connect(self.start_async)
        row.addWidget(self._open_btn)
        self._close_btn = QPushButton("关闭画面")
        self._close_btn.clicked.connect(self.stop)
        self._close_btn.setEnabled(False)
        row.addWidget(self._close_btn)
        row.addStretch(1)
        root.addLayout(row)

        self._status = QLabel(
            "CCD 未打开 —— 选仿真源或真实相机后点「打开画面」；"
            "与光束质量页共用同一台相机时不能同时打开。"
        )
        self._status.setWordWrap(True)
        root.addWidget(self._status)

        self._video = VideoWidget(show_toolbar=True)
        self._video.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        root.addWidget(self._video, 1)

    @property
    def frame_count(self) -> int:
        """UI 已上屏的帧数（测试与状态展示用）。"""
        return self._frame_count

    @property
    def source(self) -> FrameSource | None:
        """当前帧源（只读引用，测试断言用）。"""
        return self._source

    def start_async(self) -> None:
        """后台打开帧源；真实相机占用冲突在信号里报告。"""
        if self._source is not None:
            return
        self._status.setText("正在打开 CCD…")
        self._open_btn.setEnabled(False)
        self._open_gen += 1
        task = _SourceOpenTask(
            self._factory,
            str(self._kind_combo.currentData()),
            int(self._cam_spin.value()),
            float(self._exposure_spin.value()),
            generation=self._open_gen,
        )
        self._open_task = task  # 保活：QRunnable 被 GC 会让信号悬空
        # 帧源在池线程里构造/start，结果信号必须排队回 UI 线程再碰控件。
        task.signals.ready.connect(
            self._install_source, Qt.ConnectionType.QueuedConnection
        )
        task.signals.failed.connect(
            self._on_open_failed, Qt.ConnectionType.QueuedConnection
        )
        self._pool.start(task)

    @Slot(int, object)
    def _install_source(self, generation: int, source: FrameSource) -> None:
        self._open_task = None
        if generation != self._open_gen:
            # 打开途中面板已被 stop/关闭：立刻释放刚拿到的相机租约。
            source.stop()
            return
        self._source = source
        self._open_btn.setEnabled(False)
        self._close_btn.setEnabled(True)
        self._status.setText("CCD 已打开，等待首帧；SLM 下发后会自动刷新。")
        self._timer.start()
        self.poll_now()

    @Slot(int, str)
    def _on_open_failed(self, generation: int, message: str) -> None:
        self._open_task = None
        if generation != self._open_gen:
            return
        self._open_btn.setEnabled(True)
        self._status.setText(message)
        logger.warning("CCD 画面打开失败：{}", message)

    def stop(self) -> None:
        """停帧源并释放租约；幂等。"""
        self._timer.stop()
        self._open_gen += 1  # 作废在飞的打开任务
        self._open_task = None
        source, self._source = self._source, None
        if source is not None:
            source.stop()
        self._video.clear()
        self._open_btn.setEnabled(True)
        self._close_btn.setEnabled(False)
        self._status.setText("CCD 已关闭。")
        logger.info("CCD 实时画面已关闭")

    def request_refresh(self) -> None:
        """SLM 下发完成钩子：尽量立刻取一帧，没新帧则等下一次定时轮询。"""
        self._refresh_pending = True
        if self._source is not None and self._source.is_running:
            self.poll_now()
        else:
            self._status.setText("SLM 已下发；CCD 未打开，无法确认光斑。")

    @Slot()
    def poll_now(self) -> None:
        """UI 线程取最新一帧；落后时丢掉中间帧，显示延迟有界。"""
        source = self._source
        if source is None:
            return
        frame = source.drain_latest()
        if frame is None:
            if self._refresh_pending:
                self._status.setText("SLM 已下发，等待 CCD 下一帧…")
            return
        img, _timestamp = frame
        self._video.set_frame(img, fps=source.fps)
        self._frame_count += 1
        suffix = "（SLM 下发后刷新）" if self._refresh_pending else ""
        self._status.setText(
            f"CCD 实时：{self._frame_count} 帧 · {source.fps:.1f} fps{suffix}"
        )
        self._refresh_pending = False

    def closeEvent(self, event: Any) -> None:  # Qt 覆写点
        self.stop()
        super().closeEvent(event)


class OpenLoopShapingPage(QWidget):
    """开环整形操作页：左侧操作分组，右侧相位预览 + CCD 实时画面。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        controller: OpenLoopSlmController | None = None,
        ccd_source_factory: Callable[[str, int, float], FrameSource] | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller or OpenLoopSlmController(slm_number=1)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._tasks: list[_Task] = []
        self._pending: dict[int, tuple[str, Callable[[Any], None] | None]] = {}
        self._next_task_id = 0
        self._last_phase: np.ndarray | None = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(420)
        form_host = QWidget()
        form = QVBoxLayout(form_host)
        scroll.setWidget(form_host)
        root.addWidget(scroll, 3)

        splitter = QSplitter(Qt.Orientation.Vertical, self)
        self._preview = QLabel("尚未生成或读取相位。")
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setMinimumHeight(200)
        splitter.addWidget(self._preview)
        self._ccd = CcdLivePanel(source_factory=ccd_source_factory)
        splitter.addWidget(self._ccd)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 4)

        self._status = QLabel("未连接 SLM —— 先点「扫描设备」，再连接。")
        self._status.setWordWrap(True)

        self._build_device_group(form)
        self._build_basic_group(form)
        self._build_correction_group(form)
        self._build_overlay_group(form)
        self._build_pattern_group(form)
        self._build_phase_group(form)
        self._build_toggle_group(form)
        form.addWidget(self._status)
        form.addStretch(1)

    # ------------------------------------------------------------------ 控件
    def _group(self, title: str, form: QVBoxLayout) -> QFormLayout:
        box = QGroupBox(title)
        inner = QFormLayout(box)
        form.addWidget(box)
        return inner

    def _file_row(
        self, form: QFormLayout, label: str, on_choose: Callable[[], None]
    ) -> QLineEdit:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit()
        edit.setReadOnly(True)
        button = QPushButton("选择…")
        button.clicked.connect(on_choose)
        h.addWidget(edit, 1)
        h.addWidget(button)
        form.addRow(label, row)
        return edit

    def _build_device_group(self, form: QVBoxLayout) -> None:
        g = self._group("① 设备与连接", form)
        self._device_combo = QComboBox()
        scan = QPushButton("扫描设备")
        scan.clicked.connect(
            lambda: self._run("扫描设备", self._controller.scan_devices, self._fill_devices)
        )
        g.addRow("SLM 设备", self._device_combo)
        g.addRow(scan)
        connect = QPushButton("连接")
        connect.clicked.connect(self._on_connect)
        disconnect = QPushButton("断开")
        disconnect.clicked.connect(
            lambda: self._run("断开 SLM", self._controller.disconnect)
        )
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(connect)
        h.addWidget(disconnect)
        g.addRow(row)
        cam_btn = QPushButton("刷新相机状态")
        cam_btn.clicked.connect(
            lambda: self._run(
                "刷新相机状态",
                self._controller.scan_camera_status,
                self._show_camera_status,
            )
        )
        g.addRow(cam_btn)
        self._camera_status = QLabel("未探测相机")
        self._camera_status.setWordWrap(True)
        g.addRow("相机", self._camera_status)

    def _on_connect(self) -> None:
        number = self._device_combo.currentData()
        if number is not None:
            self._controller.state.slm_number = int(number)
        self._run("连接 SLM", self._controller.connect)

    def _build_basic_group(self, form: QVBoxLayout) -> None:
        g = self._group("② 波长 / 模式 / Pattern Shift", form)
        self._wavelength_spin = QSpinBox()
        self._wavelength_spin.setRange(300, 1100)
        self._wavelength_spin.setValue(1064)
        g.addRow("波长 nm", self._wavelength_spin)
        wavelength_btn = QPushButton("设置波长")
        wavelength_btn.clicked.connect(self._on_set_wavelength)
        g.addRow(wavelength_btn)
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("内存模式", "内存模式")
        self._mode_combo.addItem("视频模式", "视频模式")
        g.addRow("显示模式", self._mode_combo)
        mode_btn = QPushButton("设置模式（不提供 DVI）")
        mode_btn.clicked.connect(self._on_set_mode)
        g.addRow(mode_btn)
        shift_row = QWidget()
        h = QHBoxLayout(shift_row)
        h.setContentsMargins(0, 0, 0, 0)
        self._shift_x = QSpinBox()
        self._shift_x.setRange(-1920, 1920)
        self._shift_y = QSpinBox()
        self._shift_y.setRange(-1200, 1200)
        h.addWidget(QLabel("X"))
        h.addWidget(self._shift_x)
        h.addWidget(QLabel("Y"))
        h.addWidget(self._shift_y)
        g.addRow("平移像素", shift_row)
        shift_btn = QPushButton("应用平移")
        shift_btn.clicked.connect(self._on_apply_shift)
        g.addRow(shift_btn)

    def _on_set_wavelength(self) -> None:
        """控件读数在主线程取好再交给工作线程，避免跨线程碰 QWidget。"""
        nm = int(self._wavelength_spin.value())
        self._run("设置波长", lambda: self._controller.set_wavelength(nm))

    def _on_set_mode(self) -> None:
        label = str(self._mode_combo.currentData())
        self._run("设置模式", lambda: self._controller.set_mode(label))

    def _on_apply_shift(self) -> None:
        x = int(self._shift_x.value())
        y = int(self._shift_y.value())
        self._run("应用平移", lambda: self._controller.apply_shift(x, y))

    def _build_correction_group(self, form: QVBoxLayout) -> None:
        g = self._group("③ 波前矫正 CSV", form)
        self._correction_edit = self._file_row(
            g, "矫正文件", self._choose_correction
        )
        load = QPushButton("加载矫正 CSV")
        load.clicked.connect(self._on_load_correction)
        g.addRow(load)
        self._correction_check = QCheckBox("启用波前矫正叠加")
        self._correction_check.setChecked(True)
        self._correction_check.toggled.connect(
            lambda checked: self._run(
                "切换波前矫正", lambda: self._controller.set_correction(bool(checked))
            )
        )
        g.addRow(self._correction_check)

    def _on_load_correction(self) -> None:
        path = self._correction_edit.text()
        self._run(
            "加载矫正 CSV",
            lambda: self._controller.load_correction_csv(path),
        )

    def _build_overlay_group(self, form: QVBoxLayout) -> None:
        g = self._group("④ 相位叠加（底相位 / 载波 / 离焦）", form)
        self._base_edit = self._file_row(g, "底相位灰度 CSV", self._choose_base)
        self._base_check = QCheckBox("叠加底相位")
        g.addRow(self._base_check)
        self._defocus_check = QCheckBox("叠加离焦")
        g.addRow(self._defocus_check)
        self._focal_spin = QDoubleSpinBox()
        self._focal_spin.setRange(-9999.0, 10000.0)
        self._focal_spin.setValue(-9999.0)
        g.addRow("离焦焦距 mm（-9999=自动）", self._focal_spin)
        self._defocus_amount = QDoubleSpinBox()
        self._defocus_amount.setRange(-10.0, 10.0)
        self._defocus_amount.setDecimals(3)
        g.addRow("Zernike (2,0) 细调", self._defocus_amount)
        self._blaze_check = QCheckBox("叠加载波（倾斜）")
        g.addRow(self._blaze_check)
        self._blaze_period = QSpinBox()
        self._blaze_period.setRange(-1, 1000)
        self._blaze_period.setValue(-1)
        g.addRow("载波周期 px（-1=关闭）", self._blaze_period)
        self._blaze_direction = QComboBox()
        self._blaze_direction.addItem("vertical", "vertical")
        self._blaze_direction.addItem("horizontal", "horizontal")
        g.addRow("载波方向", self._blaze_direction)
        self._pupil_center = QLineEdit("960,690")
        g.addRow("光瞳中心 x,y", self._pupil_center)
        apply_overlay = QPushButton("应用叠加到 SLM")
        apply_overlay.clicked.connect(self._on_apply_overlay)
        g.addRow(apply_overlay)

    def _build_pattern_group(self, form: QVBoxLayout) -> None:
        g = self._group("⑤ 图案生成与下发", form)
        self._pattern_combo = QComboBox()
        self._pattern_widgets: dict[str, QWidget] = {}
        for key, spec in PATTERN_TYPES.items():
            self._pattern_combo.addItem(spec.label, key)
        g.addRow("图案类型", self._pattern_combo)
        self._param_form = QFormLayout()
        holder = QWidget()
        holder.setLayout(self._param_form)
        g.addRow(holder)
        self._pattern_combo.currentIndexChanged.connect(self._on_pattern_index_changed)
        self._on_pattern_changed(str(self._pattern_combo.currentData()))
        preview = QPushButton("生成相位预览")
        preview.clicked.connect(self._on_generate_preview)
        g.addRow(preview)
        send = QPushButton("生成并下发到 SLM")
        send.clicked.connect(self._on_generate_send)
        g.addRow(send)

    def _build_phase_group(self, form: QVBoxLayout) -> None:
        g = self._group("⑥ CSV 相位 / 预览 / 保存", form)
        self._phase_csv_edit = self._file_row(g, "相位灰度 CSV", self._choose_phase_csv)
        load = QPushButton("从 CSV 加载并显示相位")
        load.clicked.connect(self._on_load_csv_phase)
        g.addRow(load)
        read = QPushButton("读取当前显示相位")
        read.clicked.connect(
            lambda: self._run(
                "读取相位", self._controller.read_displayed_phase, self._show_phase
            )
        )
        g.addRow(read)
        save_cfg = QPushButton("保存 SLM 配置")
        save_cfg.clicked.connect(
            lambda: self._run("保存配置", self._controller.save_config)
        )
        save_phase = QPushButton("保存当前相位 CSV…")
        save_phase.clicked.connect(self._on_save_phase_csv)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(save_cfg)
        h.addWidget(save_phase)
        g.addRow(row)

    def _on_load_csv_phase(self) -> None:
        path = self._phase_csv_edit.text()
        self._run(
            "加载 CSV 相位",
            lambda: self._controller.load_csv_phase(path),
            lambda _: self._ccd.request_refresh(),
        )

    def _build_toggle_group(self, form: QVBoxLayout) -> None:
        g = self._group("⑦ 周期切换 A / B", form)
        set_a = QPushButton("设为相位 A")
        set_a.clicked.connect(lambda: self._run("设为相位 A", self._capture_toggle_a))
        set_b = QPushButton("设为相位 B")
        set_b.clicked.connect(lambda: self._run("设为相位 B", self._capture_toggle_b))
        zero_a = QPushButton("A 置全 0")
        zero_a.clicked.connect(
            lambda: self._run(
                "A 置全 0", lambda: self._controller.set_toggle_phase("A", None)
            )
        )
        zero_b = QPushButton("B 置全 0")
        zero_b.clicked.connect(
            lambda: self._run(
                "B 置全 0", lambda: self._controller.set_toggle_phase("B", None)
            )
        )
        g.addRow("当前显示相位", set_a)
        g.addRow("", set_b)
        g.addRow("全 0 相位", zero_a)
        g.addRow("", zero_b)
        self._toggle_freq = QDoubleSpinBox()
        self._toggle_freq.setRange(0.1, 100.0)
        self._toggle_freq.setValue(1.0)
        g.addRow("切换频率 Hz", self._toggle_freq)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        start = QPushButton("开始切换")
        start.clicked.connect(self._on_start_toggle)
        stop = QPushButton("停止切换")
        stop.clicked.connect(lambda: self._run("停止切换", self._controller.stop_toggle))
        h.addWidget(start)
        h.addWidget(stop)
        g.addRow(row)

    # ------------------------------------------------------------------ 动作
    def _run(
        self,
        label: str,
        fn: Callable[[], Any],
        on_done: Callable[[Any], None] | None = None,
    ) -> None:
        """统一后台执行入口；完成/失败都回主线程更新状态。

        结果经绑定在本页 QObject 上的 ``@Slot`` 排队回 UI 线程（显式
        ``QueuedConnection``），保证控件只在主线程被碰；不在工作线程里直接
        调闭包回调。
        """
        self._next_task_id += 1
        task_id = self._next_task_id
        task = _Task(task_id, label, fn)
        self._tasks.append(task)
        self._pending[task_id] = (label, on_done)
        task.signals.done.connect(
            self._on_task_done, Qt.ConnectionType.QueuedConnection
        )
        task.signals.failed.connect(
            self._on_task_failed, Qt.ConnectionType.QueuedConnection
        )
        self._pool.start(task)

    @Slot(int, object)
    def _on_task_done(self, task_id: int, result: Any) -> None:
        entry = self._pending.pop(task_id, None)
        if entry is None:
            return
        label, on_done = entry
        self._tasks = [t for t in self._tasks if t.task_id != task_id]
        text = str(result)
        self._status.setText(f"{label}：{text}")
        logger.info("{}：{}", label, text)
        if on_done is not None:
            try:
                on_done(result)
            except Exception as exc:  # policy: 展示回调失败要报出来但别丢后续结果
                logger.exception("{}结果展示失败", label)
                self._status.setText(f"{label}结果展示失败：{exc}")

    @Slot(int, str)
    def _on_task_failed(self, task_id: int, message: str) -> None:
        entry = self._pending.pop(task_id, None)
        if entry is None:
            return
        self._tasks = [t for t in self._tasks if t.task_id != task_id]
        self._status.setText(message)

    def _fill_devices(self, devices: list[Any]) -> None:
        self._device_combo.clear()
        for info in devices:
            suffix = "（占用）" if getattr(info, "occupied", False) else ""
            self._device_combo.addItem(
                f"SLM {info.number} {getattr(info, 'serial', '')}{suffix}",
                int(info.number),
            )
        if devices:
            self._controller.state.slm_number = int(
                self._device_combo.currentData()
            )

    def _show_camera_status(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            self._camera_status.setText("未发现相机")
            return
        self._camera_status.setText(
            "；".join(
                f"{row.get('name', '相机')}: {row.get('status', '未知')}" for row in rows
            )
        )

    def _choose_correction(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择波前矫正 CSV", "", "CSV (*.csv)")
        if path:
            self._correction_edit.setText(path)

    def _choose_base(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择底相位灰度 CSV", "", "CSV (*.csv)")
        if path:
            self._base_edit.setText(path)

    def _choose_phase_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择相位灰度 CSV", "", "CSV (*.csv)")
        if path:
            self._phase_csv_edit.setText(path)

    def _on_apply_overlay(self) -> None:
        state = self._controller.state
        state.overlay_base = self._base_check.isChecked()
        state.defocus_enabled = self._defocus_check.isChecked()
        state.defocus_focal_mm = float(self._focal_spin.value())
        state.defocus_amount = float(self._defocus_amount.value())
        state.blaze_enabled = self._blaze_check.isChecked()
        state.blaze_period_px = int(self._blaze_period.value())
        state.blaze_direction = str(self._blaze_direction.currentData())
        state.pupil_center = self._pupil_center.text()
        base_path = Path(self._base_edit.text()) if self._base_edit.text() else None

        def work() -> str:
            if base_path is not None:
                self._load_base_phase(base_path)
            return self._controller.apply_overlays()

        self._run(
            "应用叠加",
            work,
            lambda _: self._ccd.request_refresh(),
        )

    def _load_base_phase(self, path: Path) -> str:
        """底相位 CSV 是灰度域；这里只读进内存，由叠加层在发送时施加。"""
        raw = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
        self._controller.state.base_phase = np.asarray(raw, dtype=np.uint16)
        return f"底相位已读取：{path.name}，形状 {raw.shape}"

    @Slot(int)
    def _on_pattern_index_changed(self, index: int) -> None:
        self._on_pattern_changed(str(self._pattern_combo.itemData(index)))

    def _on_pattern_changed(self, key: str) -> None:
        while self._param_form.rowCount():
            self._param_form.removeRow(0)
        self._pattern_widgets.clear()
        specs = PATTERN_TYPES.get(key)
        if specs is None:
            return
        for spec in specs_for(key):
            if spec.kind == "select":
                widget: QWidget = QComboBox()
                combo = widget
                for option in spec.options:
                    combo.addItem(option, option)
                if spec.default in spec.options:
                    combo.setCurrentIndex(spec.options.index(spec.default))
            elif spec.kind in ("int", "seed"):
                spin = QSpinBox()
                spin.setRange(
                    int(spec.min) if spec.min is not None else -(2**20),
                    int(spec.max) if spec.max is not None else 2**20,
                )
                if spec.default is not None:
                    spin.setValue(int(spec.default))
                widget = spin
            else:
                fspin = QDoubleSpinBox()
                fspin.setRange(
                    float(spec.min) if spec.min is not None else -(1e12),
                    float(spec.max) if spec.max is not None else 1e12,
                )
                fspin.setDecimals(6)
                if spec.default is not None:
                    fspin.setValue(float(spec.default))
                widget = fspin
            self._pattern_widgets[spec.name] = widget
            self._param_form.addRow(spec.label, widget)

    def _pattern_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for name, widget in self._pattern_widgets.items():
            if isinstance(widget, QComboBox):
                params[name] = widget.currentData()
            elif isinstance(widget, QSpinBox):
                params[name] = widget.value()
            else:
                params[name] = float(widget.value())
        return params

    def _generate_phase(self, key: str, params: dict[str, Any]) -> np.ndarray:
        """纯计算：用与 Streamlit 同一份图案注册表生成弧度相位（可在线程池跑）。"""
        helper = PatternHelper(_DEFAULT_PANEL_RES, bits=_DEFAULT_BITS)
        return generate_phase_radians(helper, key, params)

    def _sample_pattern(self) -> tuple[str, dict[str, Any]]:
        """在主线程采样图案类型与参数，工作线程只拿纯数据。"""
        return str(self._pattern_combo.currentData()), self._pattern_params()

    def _on_generate_preview(self) -> None:
        key, params = self._sample_pattern()
        self._run(
            "生成相位预览",
            lambda: self._generate_phase(key, params),
            self._show_generated_preview,
        )

    def _show_generated_preview(self, phase: np.ndarray) -> None:
        arr = np.asarray(phase, dtype=np.float64)
        gray = PatternHelper(_DEFAULT_PANEL_RES, bits=_DEFAULT_BITS).to_uint16(arr)
        self._last_phase = arr
        self._preview.setPixmap(make_preview_pixmap(gray))
        self._preview.setToolTip("模型前向预览，未含实测光路校正")

    def _on_generate_send(self) -> None:
        """生成弧度相位并在控制器锁内下发（叠加层由控制器统一套用）。"""
        key, params = self._sample_pattern()

        def work() -> tuple[np.ndarray, str]:
            phase = self._generate_phase(key, params)
            message = self._controller.send_phase(phase)
            return phase, message

        self._run("生成并下发", work, self._on_sent)

    def _on_sent(self, result: tuple[np.ndarray, str]) -> None:
        phase, message = result
        self._last_phase = np.asarray(phase, dtype=np.float64)
        self._status.setText(f"生成并下发：{message}")
        self._ccd.request_refresh()

    def _show_phase(self, result: tuple[np.ndarray | None, str]) -> None:
        gray, message = result
        self._status.setText(message)
        if gray is None:
            return
        self._preview.setPixmap(make_preview_pixmap(np.asarray(gray)))
        self._preview.setToolTip("从 SLM 回读的当前显示相位")

    def _on_save_phase_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "保存当前相位 CSV", "", "CSV (*.csv)")
        if path:
            self._run(
                "保存相位 CSV",
                lambda: self._controller.save_phase_csv(Path(path)),
            )

    def _capture_toggle_a(self) -> str:
        phase, _ = self._controller.read_displayed_phase()
        return self._controller.set_toggle_phase("A", phase)

    def _capture_toggle_b(self) -> str:
        phase, _ = self._controller.read_displayed_phase()
        return self._controller.set_toggle_phase("B", phase)

    def _on_start_toggle(self) -> None:
        freq = float(self._toggle_freq.value())
        self._run("开始切换", lambda: self._start_toggle(freq))

    def _start_toggle(self, freq_hz: float) -> str:
        self._controller.state.toggle_freq_hz = freq_hz
        return self._controller.start_toggle()

    # -------------------------------------------------------------- 生命周期
    def release_devices(self) -> None:
        """切走 tab 或关窗时释放 SLM 与 CCD；幂等，供宿主从外部调用。

        这里**同步**清理而不是再丢线程池：关窗时线程池可能先于任务被销毁，
        排队的 disconnect 就永远不会执行，设备上会留下悬空句柄。
        """
        try:
            self._controller.stop_toggle()
        except Exception as exc:  # policy: 释放路径不向外抛，保住另一路设备的清理
            logger.warning("停止 A/B 切换失败：{}", exc)
        self._ccd.stop()
        if self._controller.state.connected:
            try:
                self._controller.disconnect()
            except Exception as exc:
                logger.warning("断开 SLM 失败：{}", exc)

    def closeEvent(self, event: Any) -> None:  # Qt 覆写点
        self.release_devices()
        super().closeEvent(event)
