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
from threading import Lock
from time import monotonic
from typing import Any

import numpy as np
from loguru import logger
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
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

from ao_shaping.drivers.slm.santec import Santec
from ao_shaping.gui.ccd.beam_quality import ccd_lease
from ao_shaping.gui.ccd.beam_quality.frame_source import (
    CameraFrameSource,
    FrameSource,
    SimBeamSource,
)
from ao_shaping.gui.common.video_widget import VideoWidget
from ao_shaping.gui.slm.open_loop_controller import OpenLoopSlmController
from ao_shaping.gui.slm.pattern_controls import (
    PATTERN_REGISTRY,
    PREVIEW_COLORMAP_DEFAULT,
    PREVIEW_COLORMAP_LABELS,
    PatternControl,
    _phase_to_preview,
)
from ao_shaping.gui.slm.static_shaping_page import _PREVIEW_MAX_SIDE
from ao_shaping.utils.wavefront.pattern_helper import PatternHelper

__all__ = ["CcdLivePanel", "OpenLoopShapingPage"]


def _parse_zernike_coefficients(text: str) -> dict[tuple[int, int], float] | None:
    """解析 ``n m=值`` 形式的 Zernike 系数；空文本表示沿用默认全零系数。"""
    entries = [part.strip() for part in text.replace("\n", ";").split(";")]
    entries = [part for part in entries if part]
    if not entries:
        return None
    parsed: dict[tuple[int, int], float] = {}
    for entry in entries:
        left, sep, right = entry.partition("=")
        if not sep:
            raise ValueError(f"Zernike 系数缺少 '='：{entry}")
        parts = left.replace(",", " ").split()
        if len(parts) != 2:
            raise ValueError(f"Zernike 系数需写成 'n m=值'：{entry}")
        parsed[(int(parts[0]), int(parts[1]))] = float(right)
    return parsed


def _phase_preview_pixmap(gray: np.ndarray, colormap: str) -> QPixmap:
    """先抽样再复用原控制器的编码标度和配色，避免整屏浮点色图占用主线程。"""
    step = max(1, (max(gray.shape) + _PREVIEW_MAX_SIDE - 1) // _PREVIEW_MAX_SIDE)
    rgb = _phase_to_preview(gray[::step, ::step], colormap=colormap)
    data = np.ascontiguousarray(rgb * 255, dtype=np.uint8)
    height, width = data.shape[:2]
    image = QImage(data.data, width, height, width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


_DEFAULT_PANEL_RES: tuple[int, int] = (1920, 1200)
_DEFAULT_BITS: int = 10

_PATTERN_PARAM_LABELS: dict[str, str] = {
    "flat_gray": "灰度",
    "period": "周期 (像素)",
    "phase_range": "相位范围 (π)",
    "radius": "半径 (像素)",
    "focal_length_mm": "焦距 (mm)",
    "lens_radius": "透镜半径 (像素)",
    "lens_size": "子透镜尺寸 (像素)",
    "direction": "方向",
    "blaze_direction": "闪耀方向",
    "split_direction": "分割方向",
    "Cn2": "Cn² (m^-2/3)",
    "L": "传播距离 (m)",
    "n_max": "最大阶数",
    "order": "衍射级次",
    "fill_factor": "占空比",
    "topological_charge": "拓扑荷",
    "wavelength_nm": "波长 (nm)",
    "pixel_pitch_um": "像素间距 (μm)",
    "coefficients": "Zernike 系数 (n m=值，分号分隔)",
    "a": "周期 A (像素)",
    "b": "周期 B (像素)",
}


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
        self._lock = Lock()
        self._cancelled = False
        self._opened: FrameSource | None = None

    def cancel_open(self) -> None:
        """面板退出时，即使事件循环已停止也能释放尚未交接的帧源。"""
        with self._lock:
            self._cancelled = True
            source, self._opened = self._opened, None
        if source is not None:
            source.stop()

    def run(self) -> None:
        try:
            source = self._factory(self._kind, self._cam_id, self._exposure_ms)
            source.start()
        except Exception as exc:  # policy: 占用冲突如实上报，不自动重试
            logger.warning("CCD 帧源打开失败：{}", exc)
            self.signals.failed.emit(self._generation, f"CCD 打开失败：{exc}")
            return
        with self._lock:
            if not self._cancelled:
                self._opened = source
                self.signals.ready.emit(self._generation, source)
                return
        source.stop()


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
        self._refresh_after: float | None = None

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
        if self._source is not None or self._open_task is not None:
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
        if generation != self._open_gen:
            # 已取消的任务自行释放帧源，迟到信号不能覆盖新任务。
            return
        self._open_task = None
        self._source = source
        self._open_btn.setEnabled(False)
        self._close_btn.setEnabled(True)
        self._status.setText("CCD 已打开，等待首帧；SLM 下发后会自动刷新。")
        self._timer.start()
        self.poll_now()

    @Slot(int, str)
    def _on_open_failed(self, generation: int, message: str) -> None:
        if generation != self._open_gen:
            return
        self._open_task = None
        self._open_btn.setEnabled(True)
        self._status.setText(message)
        logger.warning("CCD 画面打开失败：{}", message)

    def stop(self) -> None:
        """停帧源并释放租约；幂等。"""
        self._timer.stop()
        self._refresh_after = None
        self._open_gen += 1  # 作废在飞的打开任务
        task, self._open_task = self._open_task, None
        if task is not None:
            task.cancel_open()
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
        if self._source is not None and self._source.is_running:
            # 相机以单调时钟标记接收时间，跳过下发前已缓存的帧。
            self._refresh_after = monotonic()
            self.poll_now()
        else:
            self._status.setText("SLM 已下发；CCD 未打开，无法确认光斑。")

    @Slot()
    def poll_now(self) -> None:
        """UI 线程取最新一帧；落后时丢掉中间帧，显示延迟有界。

        ``_refresh_after`` 是「下发完成后才刷新」的门槛：时间戳早于它的帧
        是下发前就已缓存的旧画面，必须丢弃，否则 CCD 显示停留在旧图案上，
        操作员会以为下发没生效。
        """
        source = self._source
        if source is None:
            return
        frame = source.drain_latest()
        if frame is None:
            if self._refresh_after is not None:
                self._status.setText("SLM 已下发，等待 CCD 下一帧…")
            return
        img, timestamp = frame
        refreshed = self._refresh_after is not None
        if refreshed:
            if timestamp < self._refresh_after:
                self._status.setText("SLM 已下发，等待 CCD 下一帧…")
                return
            self._refresh_after = None
        self._video.set_frame(img, fps=source.fps)
        self._frame_count += 1
        suffix = "（SLM 下发后刷新）" if refreshed else ""
        self._status.setText(
            f"CCD 实时：{self._frame_count} 帧 · {source.fps:.1f} fps{suffix}"
        )

    def closeEvent(self, event: Any) -> None:  # Qt 覆写点
        self.stop()
        super().closeEvent(event)


class OpenLoopShapingPage(QWidget):
    """开环整形操作页：左侧操作分组，右侧相位预览 + CCD 实时画面。"""

    _toggle_error = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        controller: OpenLoopSlmController | None = None,
        ccd_source_factory: Callable[[str, int, float], FrameSource] | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller or OpenLoopSlmController(slm_number=1)
        self._controller.on_toggle_error = self._toggle_error.emit
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._tasks: list[_Task] = []
        self._pending: dict[int, tuple[str, Callable[[Any], None] | None]] = {}
        self._next_task_id = 0
        self._release_generation = 0
        self._last_preview_gray: np.ndarray | None = None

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
        right_host = QWidget(self)
        right = QVBoxLayout(right_host)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(4)
        preview_row = QHBoxLayout()
        preview_row.addWidget(QLabel("预览色图"))
        self._colormap_combo = QComboBox()
        for label in PREVIEW_COLORMAP_LABELS:
            self._colormap_combo.addItem(label, label)
        if PREVIEW_COLORMAP_DEFAULT in PREVIEW_COLORMAP_LABELS:
            self._colormap_combo.setCurrentIndex(
                PREVIEW_COLORMAP_LABELS.index(PREVIEW_COLORMAP_DEFAULT)
            )
        self._colormap_combo.currentTextChanged.connect(self._on_colormap_changed)
        preview_row.addWidget(self._colormap_combo)
        self._preview_source = QLabel("当前显示来源：暂无")
        self._preview_source.setWordWrap(True)
        preview_row.addWidget(self._preview_source, 1)
        refresh_phase = QPushButton("刷新当前显示相位")
        refresh_phase.clicked.connect(self._on_refresh_phase)
        preview_row.addWidget(refresh_phase)
        right.addLayout(preview_row)
        right.addWidget(splitter)
        root.addWidget(right_host, 4)

        self._status = QLabel("未连接 SLM —— 先点「扫描设备」，再连接。")
        self._toggle_error.connect(self._status.setText, Qt.ConnectionType.QueuedConnection)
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
        disconnect.clicked.connect(self._on_disconnect)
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
        config_btn = QPushButton("刷新配置")
        config_btn.clicked.connect(self._on_refresh_config)
        btn_row = QWidget()
        btn_h = QHBoxLayout(btn_row)
        btn_h.setContentsMargins(0, 0, 0, 0)
        btn_h.addWidget(cam_btn)
        btn_h.addWidget(config_btn)
        g.addRow(btn_row)
        self._camera_status = QLabel("未探测相机")
        self._camera_status.setWordWrap(True)
        g.addRow("相机", self._camera_status)
        self._device_info = QLabel("未连接")
        self._device_info.setWordWrap(True)
        g.addRow("SLM 状态", self._device_info)

    def _update_wavelength_warning(self) -> None:
        device = self._device_wavelength
        value = self._wavelength_spin.value()
        self._wavelength_warning.setText(
            f"设定值 {value} nm ≠ 设备值 {device} nm" if device and value != device else ""
        )

    def _refresh_device_info(self) -> None:
        """连接/断开后刷新设备状态（复用控制器 snapshot，不读裸句柄）。"""
        snap = self._controller.snapshot()
        self._device_wavelength = snap["wavelength"] if snap.get("connected") else None
        self._update_wavelength_warning()
        if not snap.get("connected"):
            self._device_info.setText("未连接")
            return
        panel = snap.get("panel_size", (0, 0))
        slot = snap.get("displayed_memory")
        self._device_info.setText(
            f"SLM {snap.get('slm_number')} 已连接 | "
            f"波长 {snap.get('wavelength')} nm | "
            f"模式 {snap.get('mode')} | 面板 {panel[0]}×{panel[1]} | "
            f"显示槽 {slot if slot is not None else '未知'} | "
            f"矫正 {'开' if snap.get('correction_enabled') else '关'}"
        )

    def _refresh_base_phase_status(self) -> None:
        """底相位状态与 Streamlit 的 caption 同义：显示尺寸或未设置。"""
        meta = self._controller.snapshot().get("base_phase")
        if not meta:
            self._base_phase_status.setText("当前底相位：未设置")
            return
        shape = meta.get("shape", ())
        self._base_phase_status.setText(f"当前底相位：已保存，尺寸 {tuple(shape)}")

    def _on_connect(self) -> None:
        number = self._device_combo.currentData()
        generation = self._release_generation

        def work() -> str:
            if number is not None:
                self._controller.state.slm_number = int(number)
            message = self._controller.connect()
            if generation != self._release_generation:
                # 页面已隐藏/关闭：连接若恰好在清理后才完成，立即断开，
                # 防止后台任务把已释放的 SLM 句柄重新挂上。
                self._controller.disconnect()
                return f"{message}（页面已释放，立即断开）"
            return message

        self._run("连接 SLM", work, lambda _: self._refresh_device_info())

    def _on_disconnect(self) -> None:
        self._run(
            "断开 SLM", self._controller.disconnect, lambda _: self._refresh_device_info()
        )

    def _build_basic_group(self, form: QVBoxLayout) -> None:
        g = self._group("② 波长 / 模式 / Pattern Shift", form)
        self._wavelength_spin = QSpinBox()
        self._wavelength_spin.setRange(300, 1100)
        self._wavelength_spin.setValue(1064)
        g.addRow("波长 nm", self._wavelength_spin)
        self._wavelength_warning = QLabel()
        self._device_wavelength: int | None = None
        self._wavelength_spin.valueChanged.connect(self._update_wavelength_warning)
        g.addRow(self._wavelength_warning)
        wavelength_btn = QPushButton("设置波长")
        wavelength_btn.clicked.connect(self._on_set_wavelength)
        sync_wl = QPushButton("同步")
        sync_wl.setToolTip("把设备当前波长同步到界面（与 Streamlit 告警行的「同步」同义）")
        sync_wl.clicked.connect(self._on_sync_wavelength)
        wl_row = QWidget()
        wl_h = QHBoxLayout(wl_row)
        wl_h.setContentsMargins(0, 0, 0, 0)
        wl_h.addWidget(wavelength_btn)
        wl_h.addWidget(sync_wl)
        g.addRow(wl_row)
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("内存模式", "内存模式")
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
        self._run("设置波长", lambda: self._controller.set_wavelength(nm), lambda _: self._refresh_device_info())

    def _on_sync_wavelength(self) -> None:
        """同步设备波长到界面：与 Streamlit 告警行的「同步」同义。"""
        self._run(
            "同步波长", self._controller.refresh_config, self._after_wavelength_sync
        )

    def _after_wavelength_sync(self, _: Any) -> None:
        self._wavelength_spin.setValue(int(self._controller.snapshot()["wavelength"]))
        self._refresh_device_info()

    def _on_refresh_config(self) -> None:
        """刷新设备配置后更新设备状态栏；配置内容不伪造，只展示可读摘要。"""
        self._run("刷新配置", self._controller.refresh_config, self._after_config_read)

    def _after_config_read(self, config: Any) -> None:
        self._refresh_device_info()
        if isinstance(config, dict):
            keys = ", ".join(f"{k}={v}" for k, v in config.items())
            self._device_info.setText(
                f"{self._device_info.text()} | 配置字段: {keys or '空'}"
            )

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
        clear = QPushButton("清除矫正")
        clear.clicked.connect(self._on_clear_correction)
        corr_row = QWidget()
        corr_h = QHBoxLayout(corr_row)
        corr_h.setContentsMargins(0, 0, 0, 0)
        corr_h.addWidget(load)
        corr_h.addWidget(clear)
        g.addRow(corr_row)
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
            self._sync_correction,
        )

    def _on_clear_correction(self) -> None:
        self._run("清除矫正", self._controller.clear_correction, self._sync_correction)

    def _sync_correction(self, _: Any) -> None:
        enabled = self._controller.snapshot()["correction_enabled"]
        self._correction_check.blockSignals(True)
        self._correction_check.setChecked(enabled)
        self._correction_check.blockSignals(False)
        if not enabled:
            self._correction_edit.clear()
        self._refresh_device_info()

    def _build_overlay_group(self, form: QVBoxLayout) -> None:
        g = self._group("④ 相位叠加（底相位 / 载波 / 离焦）", form)
        self._base_edit = self._file_row(g, "底相位灰度 CSV", self._choose_base)
        self._base_check = QCheckBox("叠加底相位")
        g.addRow(self._base_check)
        base_row = QWidget()
        base_h = QHBoxLayout(base_row)
        base_h.setContentsMargins(0, 0, 0, 0)
        save_base = QPushButton("保存当前相位为底相位")
        save_base.clicked.connect(self._on_capture_base_phase)
        clear_base = QPushButton("清除底相位")
        clear_base.clicked.connect(self._on_clear_base_phase)
        base_h.addWidget(save_base)
        base_h.addWidget(clear_base)
        g.addRow(base_row)
        self._base_phase_status = QLabel("当前底相位：未设置")
        self._base_phase_status.setWordWrap(True)
        g.addRow(self._base_phase_status)
        self._defocus_check = QCheckBox("叠加离焦")
        g.addRow(self._defocus_check)
        self._focal_spin = QDoubleSpinBox()
        self._focal_spin.setRange(-9999.0, 10000.0)
        self._focal_spin.setValue(-9999.0)
        recommend = QPushButton("用推荐值")
        recommend.setToolTip("取最近一次聚焦探测推荐的焦距；无探测结果时保持自动")
        recommend.clicked.connect(self._on_recommend_focal)
        focal_row = QWidget()
        focal_h = QHBoxLayout(focal_row)
        focal_h.setContentsMargins(0, 0, 0, 0)
        focal_h.addWidget(self._focal_spin, 1)
        focal_h.addWidget(recommend)
        g.addRow("离焦焦距 mm（-9999=自动）", focal_row)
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
        for key in PATTERN_REGISTRY:
            self._pattern_combo.addItem(key, key)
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
                "读取相位", self._controller.read_displayed_phase, self._on_phase_read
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

    # ------------------------------------------------------------------ 预览
    def _on_colormap_changed(self, label: str) -> None:
        """配色切换只重画缓存灰度，不重新下发 SLM。"""
        if self._last_preview_gray is not None:
            self._preview.setPixmap(
                _phase_preview_pixmap(self._last_preview_gray, label)
            )

    def _show_phase_pixmap(self, gray: np.ndarray, source: str) -> None:
        arr = np.asarray(gray, dtype=np.uint16)
        self._last_preview_gray = arr
        self._preview.setPixmap(
            _phase_preview_pixmap(arr, self._colormap_combo.currentData())
        )
        self._preview_source.setText(f"当前显示来源：{source}")

    def _on_refresh_phase(self) -> None:
        """读取设备当前显示相位（与 Streamlit「刷新当前显示相位」同义）。"""
        self._run(
            "刷新当前显示相位",
            self._controller.read_displayed_phase,
            self._on_phase_read,
        )

    def _on_phase_read(self, result: tuple[np.ndarray | None, str]) -> None:
        gray, source = result
        if gray is None:
            self._last_preview_gray = None
            self._preview.setText("未获取到当前显示相位")
            self._preview_source.setText(f"当前显示来源：{source}")
            return
        self._show_phase_pixmap(gray, source)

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
        text = result if isinstance(result, str) else "已完成"
        self._status.setText(f"{label}：{text}")
        if label == "开始切换" and not self._controller.snapshot().get("toggle_active", True):
            self._status.setText("周期切换已停止，请检查设备与日志")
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

    def _show_camera_status(self, rows: list[dict[str, Any]]) -> None:
        holder = ccd_lease.current()
        if holder is not None:
            self._camera_status.setText(f"相机已占用，当前租约 {holder}")
            return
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

    def _on_recommend_focal(self) -> None:
        """读取探测推荐焦距；0 表示无可用结果，此时保持自动哨兵。"""
        self._run(
            "读取推荐离焦焦距",
            self._controller.recommended_defocus_focal,
            self._after_recommend_focal,
        )

    def _after_recommend_focal(self, focal_mm: Any) -> None:
        value = float(focal_mm)
        self._focal_spin.setValue(value if value != 0.0 else -9999.0)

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

        self._run("应用叠加", work, self._after_overlay_applied)

    def _after_overlay_applied(self, _: Any) -> None:
        self._base_check.setChecked(bool(self._controller.state.overlay_base))
        self._refresh_base_phase_status()

    def _after_base_phase_saved(self, _: Any) -> None:
        self._after_overlay_applied(None)
        self._base_edit.clear()  # 相位已进内存，避免下次「应用叠加」重复读旧文件

    def _on_capture_base_phase(self) -> None:
        self._run(
            "保存当前相位为底相位",
            self._controller.capture_base_phase,
            self._after_base_phase_saved,
        )

    def _on_clear_base_phase(self) -> None:
        self._run(
            "清除底相位",
            self._controller.clear_base_phase,
            self._after_base_phase_saved,
        )

    def _load_base_phase(self, path: Path) -> str:
        """底相位 CSV 是灰度域；这里只读进内存，由叠加层在发送时施加。"""
        snap = self._controller.snapshot()
        width, height = snap["panel_size"]
        with path.open(encoding="utf-8-sig") as stream:
            indexed = stream.readline().strip().startswith("Y/X")
        if indexed:
            raw = Santec.load_gray_from_csv(path, panel_resolution=(width, height))
        else:
            raw = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
            if raw.shape != (height, width):
                raise ValueError(f"底相位尺寸应为 {width}×{height}")
            maximum = (1 << snap.get("bits", _DEFAULT_BITS)) - 1
            if not np.all((raw >= 0) & (raw <= maximum) & (raw == np.floor(raw))):
                raise ValueError(f"底相位必须是 0 至 {maximum} 的整数灰度")
        self._controller.state.base_phase = np.asarray(raw, dtype=np.uint16)
        return f"底相位已读取：{path.name}，形状 {raw.shape}"

    @Slot(int)
    def _on_pattern_index_changed(self, index: int) -> None:
        self._on_pattern_changed(str(self._pattern_combo.itemData(index)))

    def _on_pattern_changed(self, key: str) -> None:
        while self._param_form.rowCount():
            self._param_form.removeRow(0)
        self._pattern_widgets.clear()
        control = PATTERN_REGISTRY.get(key)
        if control is None:
            return
        dummy = control(**self._pattern_kwargs())
        for name, default in dummy.defaults.items():
            if name in ("calc_pitch", "calc_wl", "angle_deg"):
                continue
            value_range = dummy.ranges.get(name)
            if isinstance(default, float):
                widget: QWidget = QDoubleSpinBox()
                spin = widget
                decimals = 6
                if (
                    (default != 0.0 and abs(default) < 1e-3)
                    or (value_range and 0 < float(value_range[0]) < 1e-3)
                ):
                    decimals = 18
                spin.setDecimals(decimals)
                if value_range:
                    spin.setRange(float(value_range[0]), float(value_range[1]))
                spin.setValue(float(default))
            elif isinstance(default, int):
                widget = QSpinBox()
                spin = widget
                if value_range:
                    spin.setRange(int(value_range[0]), int(value_range[1]))
                spin.setValue(int(default))
            elif name == "coefficients":
                editor = QLineEdit()
                editor.setPlaceholderText("例如：1 0=0.5；2 1=-0.3（留空即全零）")
                widget = editor
            elif name in ("direction", "blaze_direction"):
                widget = QComboBox()
                combo = widget
                combo.addItem("水平", "horizontal")
                combo.addItem("垂直", "vertical")
                index = combo.findData(str(default))
                combo.setCurrentIndex(index if index >= 0 else 0)
            elif name == "split_direction":
                widget = QComboBox()
                combo = widget
                combo.addItems(["左右", "上下"])
                combo.setCurrentText(str(default))
            else:
                continue
            self._pattern_widgets[name] = widget
            self._param_form.addRow(_PATTERN_PARAM_LABELS.get(name, name), widget)

    def _pattern_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for name, widget in self._pattern_widgets.items():
            if isinstance(widget, QLineEdit):
                params[name] = _parse_zernike_coefficients(widget.text())
            elif isinstance(widget, QComboBox):
                params[name] = str(widget.currentData() or widget.currentText())
            elif isinstance(widget, QDoubleSpinBox):
                params[name] = float(widget.value())
            else:
                params[name] = int(widget.value())
        return params

    def _pattern_kwargs(self) -> dict[str, Any]:
        snap = self._controller.snapshot()
        width, height = snap["panel_size"]
        return {
            "width": int(width),
            "height": int(height),
            "bits": int(snap.get("bits", _DEFAULT_BITS)),
            "wavelength": float(snap.get("wavelength", 1064)),
            "pixel_pitch_um": float(snap.get("pixel_pitch_um", 8.0)),
        }

    def _pattern_helper(self) -> PatternHelper:
        """按已连接设备的实际面板尺寸与位深构建图案生成 helper。"""
        snap = self._controller.snapshot()
        width, height = snap["panel_size"]
        return PatternHelper(
            resolution=(int(width), int(height)),
            bits=int(snap.get("bits", _DEFAULT_BITS)),
        )

    def _build_pattern_control(self, key: str, helper: PatternHelper) -> PatternControl:
        """把设备上下文注入图案控制，保证初始参数与实际 SLM 一致。"""
        snap = self._controller.snapshot()
        width, height = helper.resolution
        return PATTERN_REGISTRY[key](
            width=width,
            height=height,
            bits=helper.bits,
            wavelength=float(snap.get("wavelength", 1064)),
            pixel_pitch_um=float(snap.get("pixel_pitch_um", 8.0)),
            helper=helper,
        )

    def _sample_pattern(self) -> tuple[str, dict[str, Any]]:
        """在主线程采样图案类型与参数，工作线程只拿纯数据。"""
        return str(self._pattern_combo.currentData()), self._pattern_params()

    def _on_generate_preview(self) -> None:
        key, params = self._sample_pattern()

        def work() -> np.ndarray:
            helper = self._pattern_helper()
            control = self._build_pattern_control(key, helper)
            return helper.to_uint16(control.generate_phase_rad(params))

        self._run(
            "生成相位预览", work,
            lambda gray: self._show_phase_pixmap(gray, "生成原相位（未含叠加）"),
        )

    def _on_generate_send(self) -> None:
        """相位生成、预览编码和设备下发均在线程池执行。"""
        key, params = self._sample_pattern()

        def work() -> tuple[np.ndarray, str]:
            helper = self._pattern_helper()
            control = self._build_pattern_control(key, helper)
            phase = control.generate_phase_rad(params)
            return helper.to_uint16(phase), self._controller.send_phase(phase)

        self._run("生成并下发", work, self._on_sent)

    def _on_sent(self, result: tuple[np.ndarray, str]) -> None:
        gray, message = result
        self._ccd.request_refresh()
        self._show_phase_pixmap(gray, "生成原相位（未含叠加，刷新可查看设备回读）")
        self._status.setText(f"生成并下发：{message}")

    def _on_save_phase_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "保存当前相位 CSV", "", "CSV (*.csv)")
        if path:
            self._run(
                "保存相位 CSV",
                lambda: self._controller.save_phase_csv(Path(path)),
            )

    def _capture_toggle_phase(self, slot: str) -> str:
        phase, source = self._controller.read_displayed_phase()
        if phase is None:
            raise RuntimeError(f"无法捕获相位 {slot}：{source}")
        return self._controller.set_toggle_phase(slot, phase)

    def _capture_toggle_a(self) -> str:
        return self._capture_toggle_phase("A")

    def _capture_toggle_b(self) -> str:
        return self._capture_toggle_phase("B")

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
        self._last_preview_gray = None
        self._preview.setText("尚未生成或读取相位。")
        self._preview_source.setText("当前显示来源：暂无")
        self._release_generation += 1
        self._pool.clear()
        self._pending.clear()
        self._tasks.clear()
        self._device_wavelength = None
        self._update_wavelength_warning()
        self._device_info.setText("未连接")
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
