"""主窗口：加载原工程 mainwindow.ui，并复刻 mainwindow.cpp 的全部信号接线。

界面文件 ``mainwindow.ui`` 与本模块同目录，通过 QUiLoader 在运行时加载；
ImagePanel 与 Curve 两个自定义控件在加载前注册，保证界面与 C++ 编译生成的
``ui_mainwindow.h`` 完全一致。

与原 DualSpotFSM 工程的差异（本移植版）：
- 核心库 ``ao_shaping.tools.dual_spot_fsm`` 无 Qt，回调由后台线程触发，
  这里用 :class:`_SignalBridge`（QObject）把回调转成 Qt 信号，自动排队到
  界面线程，避免跨线程直接改控件。
- 采集配对 (a, b) 直接 ``processor.enqueue``（核心 :class:`Processor` 队列
  自带锁），与核心 ``__main__.py`` 的接线一致。
- 支持单相机模式（``camera_count=1``）：隐藏 B 相机面板与 Δy 曲线页，
  关闭 B 侧增益/阈值，标定按 ``single_camera=True`` 保存（B 行 = A 行）。
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger
from PySide6.QtCore import QFile, QIODevice, QObject, QPointF, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtSerialPort import QSerialPortInfo
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QFileDialog, QLabel, QMainWindow

from ao_shaping.drivers.tm.serial_port_fsm import SerialPortFSM
from ao_shaping.gui.dual_spot_fsm.widgets import Curve, ImagePanel
from ao_shaping.tools.dual_spot_fsm.acquisition import AcquisitionWorker
from ao_shaping.tools.dual_spot_fsm.camera import BaseCamera, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.control import ControlWorker, compute_error
from ao_shaping.tools.dual_spot_fsm.fsm import FakeSink, Fsm
from ao_shaping.tools.dual_spot_fsm.loop_limits import (
    LoopLimits,
    in_bounds,
    validate_loop_limits,
)
from ao_shaping.tools.dual_spot_fsm.processing import Processor
from ao_shaping.tools.dual_spot_fsm.storage import Storage
from ao_shaping.tools.dual_spot_fsm.types import (
    AcquisitionSettings,
    CameraFrame,
    PairResult,
    Point,
)


def _ui_path() -> Path:
    env = os.environ.get("DUAL_SPOT_FSM_UI")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "mainwindow.ui"


def _format_limit_value(value: float) -> str:
    """按原工程 ``QString::arg(double)`` 的 ``%g`` 口径格式化限位数值。"""
    return f"{value:g}"


def _simulated_cameras(count: int, width: int, height: int) -> list[SimulatedCamera]:
    """构造 1~2 台模拟相机：A 在画面中心，B 沿对角偏移，均带缓动。"""
    sims: list[SimulatedCamera] = []
    for i in range(count):
        cx = width / 2.0 + i * 40.0
        cy = height / 2.0 + i * 30.0
        sims.append(
            SimulatedCamera(
                i,
                width=width,
                height=height,
                spot=(cx, cy),
                motion=(0.6, 0.4),
                peak_intensity=220.0,
                noise_std=0.0,
                seed=0,
            )
        )
    return sims


def _simulated_fsm() -> Fsm:
    """构造离线快反：FakeSink 冒充串口，记录发送帧。"""
    sink = FakeSink()
    transport = SerialPortFSM(port="FAKE")
    transport.ser = sink
    fsm = Fsm(transport)
    fsm.fake_sink = sink  # type: ignore[attr-defined]  # 供界面开/关模拟端口
    return fsm


class _SignalBridge(QObject):
    """把核心库（无 Qt）的后台线程回调转成 Qt 信号，排队到界面线程。"""

    pairReady = Signal(object, object)
    acquiringChanged = Signal(bool, str, int)
    warning = Signal(str)
    resultReady = Signal(object)
    controlSampleReady = Signal(object)
    darkReady = Signal(object, object)
    portStateChanged = Signal(bool, str)
    commandSent = Signal(object)
    actualChanged = Signal(object)
    loopStopped = Signal(str)


class MainWindow(QMainWindow):
    """对应 mainwindow.h 的 MainWindow。

    Args:
        camera_count: 相机台数（1 单相机 / 2 双相机）；默认 2。
        cameras: 可选注入的 ``BaseCamera`` 序列（测试或自行接线用）；省略时
            按 ``simulate`` 构造模拟相机或交由核心按 ``camera_type`` 构造。
        simulate: 是否模拟运行；``None`` 时读环境变量
            ``DUAL_SPOT_FSM_SIMULATE == "1"``。
        camera_type: 非模拟模式下交给核心构造相机的注册表类型名。
        data_dir: 数据根目录；省略时核心按 ``DUAL_SPOT_FSM_DATA_DIR`` / CWD。
    """

    def __init__(
        self,
        camera_count: int = 2,
        cameras: Sequence[BaseCamera] | None = None,
        simulate: bool | None = None,
        camera_type: str | None = None,
        data_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self._camera_count = 1 if int(camera_count) <= 1 else 2
        self._single_camera = self._camera_count == 1
        if simulate is None:
            simulate = os.environ.get("DUAL_SPOT_FSM_SIMULATE") == "1"
        self._simulate = bool(simulate)
        self._injected_cameras = list(cameras) if cameras is not None else None
        self._camera_type = camera_type if self._injected_cameras is None else None
        logger.debug(
            "MainWindow 初始化 camera_count={} simulate={} camera_type={} data_dir={}",
            self._camera_count,
            self._simulate,
            self._camera_type,
            data_dir,
        )

        self._storage = Storage(base=data_dir)

        # 核心对象（无 Qt，运行在各自后台线程或界面线程上）。
        self._bridge = _SignalBridge()
        self._processor = Processor(
            on_result=self._bridge.resultReady.emit,
            on_control_sample=self._bridge.controlSampleReady.emit,
            on_dark=lambda a, b: self._bridge.darkReady.emit(a, b),
            on_warning=self._bridge.warning.emit,
        )
        self._acquisition = AcquisitionWorker(
            on_warning=self._bridge.warning.emit,
            on_pair_ready=self._on_pair_ready,
            on_acquiring_changed=self._bridge.acquiringChanged.emit,
            cameras=self._injected_cameras,
            camera_type=self._camera_type,
        )
        fsm = _simulated_fsm() if self._simulate else None
        self._fake_sink = getattr(fsm, "fake_sink", None) if fsm is not None else None
        self._control = ControlWorker(fsm=fsm, cameras=self._camera_count)
        self._control.on_port_state = self._bridge.portStateChanged.emit
        self._control.on_command_sent = self._bridge.commandSent.emit
        self._control.on_actual_changed = self._bridge.actualChanged.emit
        self._control.on_loop_stopped = self._bridge.loopStopped.emit

        # 快反软行程限制：原工程 MainWindow 与 ControlWorker 各持一份（同构），
        # 这里由界面持有并发给 worker；默认全行程，与原工程默认值一致。
        self._limits = LoopLimits()

        # 采集循环线程与停止事件（核心 AcquisitionWorker 用 threading）。
        self._acq_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None

        # ---- 界面状态（与 mainwindow.cpp 逐项对应）----
        self._acquiring = False
        self._closed_loop = False
        self._calibrate_next = False
        self._has_calibration = False
        self._have_command = False
        self._fsm_open = False
        self._have_actual = False
        self._gain_supported = True
        self._last_result = 0
        self._start_group = 0
        self._reference_a: Point = (0.0, 0.0)
        self._reference_b: Point = (0.0, 0.0)
        self._command: Point = (0.0, 0.0)
        self._actual_position: Point = (0.0, 0.0)
        self._last_manual_sent: Point | None = None
        self._position_file = None
        self._stored_frames = 0

        self._make_ui()
        self._apply_mode()
        self._wire_signals()
        self._wire_buttons()
        self._update_manual_controls()

        self.load_calibration()
        self.load_dark()

    # ---- 界面构建 -----------------------------------------------------
    def _make_ui(self) -> None:
        loader = QUiLoader()
        loader.registerCustomWidget(ImagePanel)
        loader.registerCustomWidget(Curve)
        ui_path = _ui_path()
        logger.debug("加载界面文件 {}", ui_path)
        if not ui_path.exists():
            raise FileNotFoundError(f"找不到界面文件：{ui_path}")
        loaded = loader.load(str(ui_path))
        if loaded is None:
            raise RuntimeError(f"界面文件加载失败：{ui_path}")
        title = loaded.windowTitle()  # 在 setCentralWidget 之前取标题
        self._ui = loaded
        self.setCentralWidget(self._ui.centralwidget)
        self.setWindowTitle(title)

        self._images = [self._ui.imageA, self._ui.imageB]
        self._curves = [self._ui.curveX, self._ui.curveY]
        self._delta = [self._ui.deltaX, self._ui.deltaY]
        self._roi_x = self._ui.roiX
        self._roi_y = self._ui.roiY
        self._offset_x = self._ui.offsetX
        self._offset_y = self._ui.offsetY
        self._exposure = self._ui.exposure
        self._auto_exposure = self._ui.autoExposure
        self._auto_exposure.setAutoExclusive(False)
        self._gain = [self._ui.gainA, self._ui.gainB]
        self._threshold = [self._ui.thresholdA, self._ui.thresholdB]
        self._open_camera = self._ui.openCameraButton
        self._close_camera = self._ui.closeCameraButton
        self._table = [
            [
                [self._ui.aRefX, self._ui.aRefY],
                [self._ui.aNowX, self._ui.aNowY],
                [self._ui.aShiftX, self._ui.aShiftY],
            ],
            [
                [self._ui.bRefX, self._ui.bRefY],
                [self._ui.bNowX, self._ui.bNowY],
                [self._ui.bShiftX, self._ui.bShiftY],
            ],
        ]
        self._rate = self._ui.processingRate
        self._stored_count = self._ui.storedCount
        self._store = self._ui.storeButton
        self._stop_store = self._ui.stopStoreButton
        self._port = self._ui.port
        self._baud = self._ui.baud
        if self._simulate:
            self._port.addItem("FAKE")
        for info in QSerialPortInfo.availablePorts():
            self._port.addItem(info.portName())
        self._baud.addItem("2000000")
        self._baud.addItem("115200")
        self._open_fsm = self._ui.openFsmButton
        self._close_fsm = self._ui.closeFsmButton
        self._manual_x = self._ui.manualX
        self._manual_y = self._ui.manualY
        self._actual_x = self._ui.actualX
        self._actual_y = self._ui.actualY
        self._p = self._ui.pSpin
        self._i = self._ui.iSpin
        self._d = self._ui.dSpin
        self._start_loop = self._ui.startLoopButton
        self._stop_loop = self._ui.stopLoopButton
        self._status_label = QLabel("待机")
        self.statusBar().addWidget(self._status_label, 1)

    def _apply_mode(self) -> None:
        """单相机模式：隐藏 B 相机面板与 Δy 曲线页，关闭 B 侧增益/阈值。"""
        if not self._single_camera:
            return
        self._ui.B相机图像Box.hide()
        self._ui.plotYBox.hide()
        self._gain[1].setEnabled(False)
        self._threshold[1].setEnabled(False)
        self.status("单相机模式：仅面板 A 与 Δx 曲线")

    # ---- 信号接线 -----------------------------------------------------
    def _wire_signals(self) -> None:
        b = self._bridge
        b.acquiringChanged.connect(self._on_acquiring_changed)
        b.warning.connect(self._on_warning)
        b.resultReady.connect(self._on_result)
        b.controlSampleReady.connect(self._on_control_sample)
        b.darkReady.connect(self._on_dark_ready)
        b.portStateChanged.connect(self._on_port_state_changed)
        b.commandSent.connect(self._on_command_sent)
        b.actualChanged.connect(self._on_actual_changed)
        b.loopStopped.connect(self._on_loop_stopped)

    def _on_pair_ready(self, a: CameraFrame, b: CameraFrame | None) -> None:
        """采集配对直接入队（Processor.enqueue 自带锁，可跨线程调用）。"""
        self._processor.enqueue(a, a if b is None else b)

    def _on_acquiring_changed(self, active: bool, message: str, group: int) -> None:
        logger.debug(
            "采集状态切换 active={} group={} message={}", active, group, message
        )
        self._acquiring = active
        if active:
            self._start_group = group
            self._last_result = group
            self.load_calibration()
            self.load_dark()
            self._update_gain_controls()
        else:
            self._control.inhibit()
            self._closed_loop = False
            self._control.stop_loop()
            self._update_manual_controls()
        for spin in (self._roi_x, self._roi_y, self._offset_x, self._offset_y):
            spin.setEnabled(not active)
        self.status(message)

    def _update_gain_controls(self) -> None:
        """增益控件仅在后端确有增益写入能力时打开。"""
        supported = False
        rig = self._acquisition.rig
        if rig is not None:
            supported = any(
                callable(getattr(camera, "set_gain", None))
                for camera in rig.cameras
            )
        self._gain[0].setEnabled(self._acquiring and supported)
        self._gain[1].setEnabled(
            self._acquiring and supported and not self._single_camera
        )
        if self._acquiring and not supported:
            logger.debug("后端不支持增益写入，增益控件已禁用")
            self.status("当前相机后端不支持增益写入，增益控件已禁用")

    def _update_manual_controls(self) -> None:
        """按快反连接与闭环状态集中启用或禁用手动位置输入框。

        闭环运行中 ``setEnabled(False)``：控件置灰且不可键入、不可回车下发；
        开环且快反已连接时可编辑（回车经 ``editingFinished`` 立即下发）；
        快反未连接时保持禁用，避免用户以为输入会生效。
        """
        editable = self._fsm_open and not self._closed_loop
        for spin in (self._manual_x, self._manual_y):
            spin.setEnabled(editable)
            spin.setReadOnly(not editable)
        logger.debug(
            "手动位置输入框 editable={} fsm_open={} closed_loop={}",
            editable,
            self._fsm_open,
            self._closed_loop,
        )

    def apply_loop_limits(self, limits: LoopLimits) -> bool:
        """更新快反软行程限制（对应原工程 ``MainWindow`` 的 ``applyLimits``）。

        限制非法或闭环运行中当前指令位置不在新边界内时拒绝应用，
        避免下一步被边界拉出大跳变；拒绝时状态栏给出中文原因，不抛异常。

        Args:
            limits: 新的软限制。

        Returns:
            是否已应用。
        """
        reason = self._control.set_loop_limits(limits)
        if reason is not None:
            self.status(f"快反限制未应用：{reason}")
            logger.warning("快反限制未应用 reason={} limits={}", reason, limits)
            return False
        self._limits = limits
        self.status("快反限制已更新")
        logger.debug("快反限制已更新 limits={}", limits)
        return True

    def _manual_send_allowed(self, position: Point) -> bool:
        """手动下发的行程守卫（对应原工程 ``LoopLimitGuard`` 的发送前判定）。

        先校验限制本身合法，再判位置是否落在软边界内。任一不满足即拒绝：
        **不发送**、状态栏中文提示、``logger.warning`` 记录请求值与限位值；
        调用方不得在返回 ``False`` 时写入 ``_last_manual_sent``。

        Args:
            position: 待下发的快反位置。

        Returns:
            ``True`` 可以下发；``False`` 已拒绝。
        """
        reason = validate_loop_limits(self._limits)
        if reason is not None:
            self.status("快反限制无效，已拒绝手动下发")
            logger.warning(
                "快反限制无效，已拒绝手动下发 reason={} limits={}",
                reason,
                self._limits,
            )
            return False
        if not in_bounds(position, self._limits):
            text = (
                f"手动位置 (X={_format_limit_value(position[0])}, "
                f"Y={_format_limit_value(position[1])}) 超出可移动边界 "
                f"X[{_format_limit_value(self._limits.min_x)},"
                f"{_format_limit_value(self._limits.max_x)}] "
                f"Y[{_format_limit_value(self._limits.min_y)},"
                f"{_format_limit_value(self._limits.max_y)}]，未发送"
            )
            self.status(text)
            logger.warning(
                "手动位置越界，未发送 x={} y={} limits x=[{},{}] y=[{},{}]",
                position[0],
                position[1],
                self._limits.min_x,
                self._limits.max_x,
                self._limits.min_y,
                self._limits.max_y,
            )
            return False
        return True

    def _on_warning(self, message: str) -> None:
        logger.debug("后端告警 message={}", message)
        self.status(message)

    def _on_control_sample(self, sample) -> None:
        self._control.process_sample(sample)

    def _on_port_state_changed(self, opened: bool, message: str) -> None:
        logger.debug("快反端口状态切换 opened={} message={}", opened, message)
        self._fsm_open = opened
        if not opened:
            self._closed_loop = False
            self._have_command = False
            self._last_manual_sent = None
        self._update_manual_controls()
        self.status(message)

    def _on_command_sent(self, position: Point) -> None:
        logger.debug("快反指令已发送 position={}", position)
        self._command = (float(position[0]), float(position[1]))
        self._have_command = True

    def _on_actual_changed(self, position: Point) -> None:
        self._actual_position = (float(position[0]), float(position[1]))
        self._have_actual = True
        self._actual_x.setValue(self._actual_position[0])
        self._actual_y.setValue(self._actual_position[1])

    def _on_loop_stopped(self, message: str) -> None:
        logger.debug("闭环停止回调 message={}", message)
        self._closed_loop = False
        self._last_manual_sent = None
        self._update_manual_controls()
        self.status(message)

    def _on_dark_ready(self, a: np.ndarray, b: np.ndarray) -> None:
        logger.debug(
            "暗场就绪 a_shape={} b_shape={}",
            a.shape,
            None if b is None else b.shape,
        )
        dark_b = None if self._single_camera else b
        try:
            ok = self._storage.save_dark(a, dark_b)
        except Exception:
            logger.exception(
                "保存暗场失败 a_shape={} single_camera={}",
                a.shape,
                self._single_camera,
            )
            raise
        self.status("暗场已加载并保存" if ok else "暗场已加载，但文件保存失败")

    # ---- 按钮接线 -----------------------------------------------------
    def _wire_buttons(self) -> None:
        for k, spin in enumerate(self._threshold):
            spin.valueChanged.connect(
                lambda value, k=k: self._processor.set_threshold(k, int(value))
            )
        for k, spin in enumerate(self._gain):
            spin.valueChanged.connect(
                lambda value, k=k: self._emit_gain(k, float(value))
            )
        self._exposure.valueChanged.connect(lambda v: self._emit_exposure(float(v)))
        self._auto_exposure.toggled.connect(self._emit_auto_exposure)

        self._open_camera.clicked.connect(self.open_cameras)
        self._close_camera.clicked.connect(self.close_cameras)

        self._ui.darkButton.clicked.connect(self._request_dark)
        self._ui.clearDarkButton.clicked.connect(self._clear_dark)
        self._ui.loadDarkButton.clicked.connect(self.load_dark)
        self._ui.calibrateButton.clicked.connect(self._calibrate_requested)
        self._ui.clearCalButton.clicked.connect(self._clear_calibration)
        self._ui.loadButton.clicked.connect(self.load_calibration)

        self._open_fsm.clicked.connect(self._open_fsm_clicked)
        self._close_fsm.clicked.connect(self._close_fsm_clicked)
        self._manual_x.editingFinished.connect(self.send_manual_position)
        self._manual_y.editingFinished.connect(self.send_manual_position)
        self._ui.zeroButton.clicked.connect(self._zero_requested)
        self._ui.fsmCalibrationButton.clicked.connect(self._fsm_calibration)
        self._ui.fsmLoadButton.clicked.connect(self._fsm_load)
        self._start_loop.clicked.connect(self._start_loop_clicked)
        self._stop_loop.clicked.connect(self._stop_loop_clicked)
        for spin in (self._p, self._i, self._d):
            spin.valueChanged.connect(
                lambda _value: self._control.set_pid(
                    self._p.value(), self._i.value(), self._d.value()
                )
            )
        self._store.clicked.connect(self._store_clicked)
        self._stop_store.clicked.connect(self._stop_store_clicked)

    # ---- 按钮行为（与 mainwindow.cpp 逐项对应） ------------------------
    def _emit_gain(self, k: int, value: float) -> None:
        if self._acquiring and self._gain[k].isEnabled():
            self._acquisition.set_gain(k, value)

    def _emit_exposure(self, value: float) -> None:
        if self._acquiring and not self._auto_exposure.isChecked():
            self._acquisition.set_exposure(value)

    def _emit_auto_exposure(self, enabled: bool) -> None:
        if self._acquiring:
            self._acquisition.set_auto_exposure(enabled, self._exposure.value())

    @logger.catch(reraise=True)
    def _run_acquisition(self, stop: threading.Event) -> None:
        """采集线程入口：异常经 loguru 留下完整 traceback 后再抛给线程。"""
        try:
            self._acquisition.run(stop=stop)
        finally:
            logger.debug("采集线程退出")

    # ---- 相机 ---------------------------------------------------------
    def open_cameras(self) -> None:
        logger.debug("按钮动作：打开相机")
        self._control.inhibit()
        self._closed_loop = False
        self._control.stop_loop()
        self._update_manual_controls()
        width, height = self._roi_x.value(), self._roi_y.value()
        settings = AcquisitionSettings(
            width=width,
            height=height,
            offset_x=self._offset_x.value(),
            offset_y=self._offset_y.value(),
            exposure_us=self._exposure.value(),
            gain_a=self._gain[0].value(),
            gain_b=self._gain[1].value(),
            auto_exposure=self._auto_exposure.isChecked(),
            simulate=self._simulate,
        )
        cameras = None
        if self._simulate and self._injected_cameras is None:
            cameras = _simulated_cameras(self._camera_count, width, height)
        elif self._injected_cameras is not None:
            cameras = self._injected_cameras
        logger.debug("打开相机参数 settings={} injected_cameras={}", settings, cameras is not None)
        try:
            self._acquisition.open_cameras(settings, cameras=cameras)
        except Exception:
            logger.exception("打开相机失败 width={} height={}", width, height)
            raise
        self._stop_event = threading.Event()
        self._acq_thread = threading.Thread(
            target=self._run_acquisition,
            args=(self._stop_event,),
            name="dual-spot-fsm-acquisition",
            daemon=True,
        )
        logger.debug("采集线程启动 name=dual-spot-fsm-acquisition")
        self._acq_thread.start()
        self.status("正在打开相机")

    def close_cameras(self) -> None:
        logger.debug("按钮动作：关闭相机")
        self._control.inhibit()
        self._control.stop_loop()
        self._closed_loop = False
        self._acquiring = False
        self._update_manual_controls()
        if self._stop_event is not None:
            self._stop_event.set()
        if self._acq_thread is not None and self._acq_thread.is_alive():
            logger.debug("等待采集线程退出 join timeout=3.0")
            self._acq_thread.join(timeout=3.0)
        self._acq_thread = None
        self._stop_event = None
        try:
            self._acquisition.close_cameras()
        except Exception:
            logger.exception("关闭相机失败")
            raise
        self.status("相机已关闭")

    def _open_fsm_clicked(self) -> None:
        baud = int(self._baud.currentText())
        logger.debug(
            "按钮动作：打开快反端口 port={} baud={} simulate={}",
            self._port.currentText(),
            baud,
            self._simulate,
        )
        if self._simulate:
            sink = getattr(self, "_fake_sink", None)
            if sink is not None:
                sink.open()
            self._bridge.portStateChanged.emit(True, "快反已连接（模拟）")
            return
        try:
            self._control.open_port(self._port.currentText(), baud)
        except Exception:
            logger.exception(
                "打开快反端口失败 port={} baud={}",
                self._port.currentText(),
                baud,
            )
            raise

    def _close_fsm_clicked(self) -> None:
        logger.debug("按钮动作：关闭快反端口 simulate={}", self._simulate)
        self._control.inhibit()
        self._closed_loop = False
        self._control.stop_loop()
        self._last_manual_sent = None
        self._update_manual_controls()
        if self._simulate:
            sink = getattr(self, "_fake_sink", None)
            if sink is not None:
                sink.close()
            self._bridge.portStateChanged.emit(False, "快反已断开（模拟）")
            return
        try:
            self._control.close_port()
        except Exception:
            logger.exception("关闭快反端口失败")
            raise

    # ---- 暗场 / 标定 / 位置 -------------------------------------------
    def _request_dark(self) -> None:
        logger.debug("按钮动作：请求暗场标定")
        self._processor.request_dark_calibration()

    def _clear_dark(self) -> None:
        logger.debug("按钮动作：清除暗场")
        self._processor.clear_dark()
        for name in ("DarkA.txt", "DarkB.txt"):
            path = self._storage.upc_path(name)
            if path.exists():
                try:
                    path.unlink()
                except FileNotFoundError as exc:
                    logger.opt(exception=exc).debug(
                        "暗场文件已不存在（可恢复） path={}", path
                    )
                except OSError:
                    logger.exception("删除暗场文件失败 path={}", path)
                    raise
        self.status("暗场已清零")

    def _calibrate_requested(self) -> None:
        logger.debug("按钮动作：请求质心标定")
        self._control.inhibit()
        self._closed_loop = False
        self._control.stop_loop()
        self._update_manual_controls()
        self._calibrate_next = True
        self.status("等待下一组有效同步帧标定质心")

    def _clear_calibration(self) -> None:
        logger.debug("按钮动作：清除质心标定")
        self._control.inhibit()
        self._closed_loop = False
        self._control.stop_loop()
        self._update_manual_controls()
        self._has_calibration = False
        path = self._storage.upc_path("Centroid.txt")
        if path.exists():
            try:
                path.unlink()
            except FileNotFoundError as exc:
                logger.opt(exception=exc).debug(
                    "质心标定文件已不存在（可恢复） path={}", path
                )
            except OSError:
                logger.exception("删除质心标定文件失败 path={}", path)
                raise
        self.status("质心标定已清零")

    def _zero_requested(self) -> None:
        logger.debug(
            "按钮动作：零位 closed_loop={} fsm_open={}", self._closed_loop, self._fsm_open
        )
        if self._closed_loop:
            return
        self._manual_x.setValue(0)
        self._manual_y.setValue(0)
        if self._fsm_open:
            # 与原工程一致：零位同样走 sendManualPosition 的行程守卫。
            self._last_manual_sent = None
            self.send_manual_position()
        self._update_manual_controls()

    def send_manual_position(self) -> None:
        if self._closed_loop or not self._fsm_open:
            return
        position: Point = (self._manual_x.value(), self._manual_y.value())
        # 行程守卫必须在判重之前：被拒绝的请求不得记为“已下发”。
        if not self._manual_send_allowed(position):
            return
        if position == self._last_manual_sent:
            logger.debug("手动位置与上次已下发值相同，跳过重复下发 position={}", position)
            return
        logger.debug(
            "按钮动作：手动发送位置 x={} y={} closed_loop={} fsm_open={}",
            position[0],
            position[1],
            self._closed_loop,
            self._fsm_open,
        )
        try:
            self._control.manual_send(position)
        except Exception:
            logger.exception(
                "手动发送位置失败 x={} y={}",
                position[0],
                position[1],
            )
            raise
        self._last_manual_sent = position
        self.status(f"手动位置已下发 (X={position[0]}, Y={position[1]})")

    def _fsm_calibration(self) -> None:
        logger.debug("按钮动作：保存快反位置")
        if not self._fsm_open or (not self._have_actual and not self._have_command):
            self.status("请先连接快反并设置位置")
            return
        position = self._actual_position if self._have_actual else self._command
        try:
            ok = self._storage.save_fsm(position)
        except Exception:
            logger.exception("保存快反位置失败 position={}", position)
            raise
        self.status("快反位置已保存" if ok else "快反位置保存失败")

    def _fsm_load(self) -> None:
        logger.debug("按钮动作：加载快反位置")
        if self._closed_loop:
            return
        file, _ = QFileDialog.getOpenFileName(
            self, "加载快反位置", str(self._storage.upc_path("")), "文本文件 (*.txt)"
        )
        if not file:
            return
        logger.debug("加载快反位置文件 {}", file)
        try:
            position = self._storage.load_fsm(file)
        except Exception:
            logger.exception("读取快反位置文件失败 file={}", file)
            raise
        if position is None:
            logger.debug("快反位置文件无效（可恢复） file={}", file)
            self.status("快反位置文件无效")
            return
        if not self._fsm_open:
            self.status("请先打开快反串口")
            return
        self._manual_x.setValue(position[0])
        self._manual_y.setValue(position[1])
        self._last_manual_sent = None
        # 与原工程一致：加载位置同样走 sendManualPosition 的行程守卫。
        self.send_manual_position()
        self._update_manual_controls()

    def _start_loop_clicked(self) -> None:
        logger.debug(
            "按钮动作：启动闭环 p={} i={} d={} ref_a={} ref_b={}",
            self._p.value(),
            self._i.value(),
            self._d.value(),
            self._reference_a,
            self._reference_b,
        )
        if not (
            self._acquiring
            and self._fsm_open
            and self._has_calibration
            and self._have_command
        ):
            self.status("闭环需要相机采集、快反连接、质心标定和初始快反位置")
            return
        self._closed_loop = True
        self._update_manual_controls()
        try:
            self._control.start_loop(
                self._reference_a,
                self._reference_b,
                self._p.value(),
                self._i.value(),
                self._d.value(),
            )
        except Exception:
            logger.exception("启动闭环失败")
            raise
        self.status("闭环运行")

    def _stop_loop_clicked(self) -> None:
        logger.debug("按钮动作：停止闭环")
        self._control.inhibit()
        self._closed_loop = False
        self._control.stop_loop()
        self._last_manual_sent = None
        self._update_manual_controls()
        self.status("闭环停止")

    def _store_clicked(self) -> None:
        logger.debug("按钮动作：开始位置存储")
        if self._position_file is not None and self._position_file.isOpen():
            return
        name = "Position_%s.txt" % datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self._storage.save_data_path(name)
        logger.debug("位置文件路径 {}", path)
        handle = QFile(str(path))
        if handle.open(
            QIODevice.OpenModeFlag.WriteOnly | QIODevice.OpenModeFlag.Text
        ):
            self._position_file = handle
            self._stored_frames = 0
            self._stored_count.setText("0")
            try:
                handle.write(b"group ax ay bx by dx dy valid\n")
            except Exception:
                logger.exception("写入位置文件表头失败 path={}", path)
                raise
            self.status("存储位置：" + str(path))
        else:
            logger.debug("位置文件创建失败 path={}", path)
            self.status("位置文件创建失败")

    def _stop_store_clicked(self) -> None:
        logger.debug("按钮动作：停止位置存储")
        if self._position_file is not None:
            self._position_file.close()
        self.status("位置存储已停止")

    def save_calibration(self) -> None:
        if not self._has_calibration:
            return
        size = (self._roi_x.value(), self._roi_y.value())
        logger.debug(
            "保存质心标定 size={} single_camera={} ref_a={} ref_b={}",
            size,
            self._single_camera,
            self._reference_a,
            self._reference_b,
        )
        try:
            ok = self._storage.save_centroid(
                self._reference_a,
                self._reference_b if not self._single_camera else self._reference_a,
                size,
                single_camera=self._single_camera,
            )
        except Exception:
            logger.exception("保存质心标定失败 size={}", size)
            raise
        self.status("质心标定已保存" if ok else "质心标定保存失败")

    def load_calibration(self) -> None:
        size = (self._roi_x.value(), self._roi_y.value())
        logger.debug("加载质心标定 size={}", size)
        try:
            loaded = self._storage.load_centroid(
                size, single_camera=self._single_camera
            )
        except Exception:
            logger.exception("读取质心标定失败 size={}", size)
            raise
        if loaded is None:
            logger.debug("质心标定缺失或尺寸不一致（可恢复） size={}", size)
            self._has_calibration = False
            self.status("质心标定文件缺失或图像尺寸不一致")
            return
        self._reference_a, self._reference_b = loaded
        self._has_calibration = True
        if self._closed_loop:
            self._control.inhibit()
            self._closed_loop = False
            self._control.stop_loop()
            self._update_manual_controls()
        self.status("质心标定已加载")

    def load_dark(self) -> None:
        size = (self._roi_x.value(), self._roi_y.value())
        logger.debug("加载暗场 size={}", size)
        try:
            loaded = self._storage.load_dark(size, single_camera=self._single_camera)
        except Exception:
            logger.exception("读取暗场失败 size={}", size)
            raise
        if loaded is None:
            logger.debug("暗场缺失或尺寸不一致（可恢复） size={}", size)
            self._processor.clear_dark()
            self.status("暗场文件缺失或图像尺寸不一致，未使用暗场")
            return
        self._processor.set_dark(*loaded)
        self.status("暗场已加载")

    # ---- 结果处理 -----------------------------------------------------
    def _on_result(self, result: PairResult) -> None:
        if (
            not self._acquiring
            or result.group <= self._last_result
            or result.group <= self._start_group
        ):
            return
        self._last_result = result.group
        valid_b = result.b.valid or self._single_camera
        if self._calibrate_next and result.a.valid and valid_b:
            self._reference_a = result.a.centroid
            self._reference_b = (
                result.a.centroid if self._single_camera else result.b.centroid
            )
            self._has_calibration = True
            self._calibrate_next = False
            self._control.inhibit()
            self._closed_loop = False
            self._control.stop_loop()
            self._update_manual_controls()
            self.save_calibration()
            logger.debug(
                "质心标定完成 group={} single_camera={}",
                result.group,
                self._single_camera,
            )
            self.status(
                "单相机质心标定完成"
                if self._single_camera
                else "双相机质心标定完成"
            )

        self._update_values(result)
        valid = result.a.valid and valid_b and self._has_calibration
        if valid:
            error = compute_error(
                result.a.centroid,
                result.b.centroid,
                self._reference_a,
                self._reference_b,
                dual=not self._single_camera,
            )
            self._delta[0].setText("Δx：%.2f px" % error[0])
            self._delta[1].setText("Δy：%.2f px" % error[1])
            self._curves[0].add(error[0])
            self._curves[1].add(error[1])
        else:
            error = (0.0, 0.0)
            self._delta[0].setText("Δx：—")
            self._delta[1].setText("Δy：—")
            if self._closed_loop:
                self.status("光斑丢失：跳过本组控制，快反保持当前指令")

        if self._position_file is not None and self._position_file.isOpen():
            line = "%d %f %f %f %f %f %f %d\n" % (
                result.group,
                result.a.centroid[0],
                result.a.centroid[1],
                result.b.centroid[0],
                result.b.centroid[1],
                error[0] if valid else 0.0,
                error[1] if valid else 0.0,
                1 if valid else 0,
            )
            try:
                written = self._position_file.write(line.encode("utf-8"))
            except Exception:
                logger.exception(
                    "位置文件写入失败 group={} path={}",
                    result.group,
                    self._position_file.fileName(),
                )
                raise
            if written > 0:
                self._stored_frames += 1
                self._stored_count.setText(str(self._stored_frames))
            else:
                self._position_file.close()
                self.status("位置文件写入失败，存储已停止")

    def _update_values(self, result: PairResult) -> None:
        spots = [result.a, result.b]
        refs = [self._reference_a, self._reference_b]
        for k in range(self._camera_count):
            self._images[k].set_frame(
                spots[k],
                QPointF(refs[k][0], refs[k][1]),
                self._has_calibration,
            )
            for axis in (0, 1):
                ref = refs[k][axis]
                live = spots[k].centroid[axis]
                self._table[k][0][axis].setValue(ref)
                self._table[k][1][axis].setValue(live if spots[k].valid else 0)
                self._table[k][2][axis].setValue(
                    live - ref if spots[k].valid and self._has_calibration else 0
                )
        self._rate.setText("%.1f fps" % result.processing_fps)

    # ---- 状态 / 析构 --------------------------------------------------
    def status(self, message: str) -> None:
        self._status_label.setText(message)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._shutdown()
        super().closeEvent(event)

    def shutdown(self) -> None:
        """公开清理入口（测试与嵌入场景可在 close 之外显式调用）。"""
        self._shutdown()

    def _shutdown(self) -> None:
        logger.debug("窗口关闭清理开始")
        try:
            self._control.inhibit()
            self._control.stop_loop()
        except Exception:
            logger.exception("停止控制线程失败")
            raise
        self._closed_loop = False
        self._last_manual_sent = None
        self._update_manual_controls()
        if self._stop_event is not None:
            self._stop_event.set()
        if self._acq_thread is not None and self._acq_thread.is_alive():
            logger.debug("等待采集线程退出 join timeout=3.0")
            self._acq_thread.join(timeout=3.0)
        self._acq_thread = None
        self._stop_event = None
        try:
            self._acquisition.shutdown()
            self._processor.shutdown()
            self._control.close_port()
        except Exception:
            logger.exception("关闭后台组件失败")
            raise
        if self._position_file is not None:
            self._position_file.close()
        logger.debug("窗口关闭清理完成")
