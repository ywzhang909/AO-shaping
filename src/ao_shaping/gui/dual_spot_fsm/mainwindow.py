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
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger
from PySide6.QtCore import (
    QFile,
    QIODevice,
    QObject,
    QPointF,
    QSignalBlocker,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QCloseEvent, QColor, QKeySequence, QShortcut
from PySide6.QtSerialPort import QSerialPortInfo
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QApplication,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from ao_shaping.drivers.ccd import common as ccd_common
from ao_shaping.drivers.tm.serial_port_fsm import SerialPortFSM
from ao_shaping.gui.dual_spot_fsm import theme
from ao_shaping.gui.dual_spot_fsm.roi_constraints import RoiConstraintSet
from ao_shaping.gui.dual_spot_fsm.widgets import Curve, ImagePanel
from ao_shaping.tools.dual_spot_fsm.acquisition import AcquisitionWorker
from ao_shaping.tools.dual_spot_fsm.axis_mapping import AxisMapping, map_to_fsm
from ao_shaping.tools.dual_spot_fsm.camera import BaseCamera, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.control import ControlWorker
from ao_shaping.tools.dual_spot_fsm.fsm import FakeSink, Fsm
from ao_shaping.tools.dual_spot_fsm.loop_limits import (
    LoopLimits,
    in_bounds,
    validate_loop_limits,
)
from ao_shaping.tools.dual_spot_fsm.processing import Processor
from ao_shaping.tools.dual_spot_fsm.spotmath import (
    DisplacementError,
    compute_spot_displacement,
)
from ao_shaping.tools.dual_spot_fsm.storage import CentroidRecord, Storage
from ao_shaping.tools.dual_spot_fsm.types import (
    AcquisitionSettings,
    CameraFrame,
    ControlSample,
    PairResult,
    Point,
    Window,
)


def _ui_path() -> Path:
    env = os.environ.get("DUAL_SPOT_FSM_UI")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "mainwindow.ui"


def _format_limit_value(value: float) -> str:
    """按原工程 ``QString::arg(double)`` 的 ``%g`` 口径格式化限位数值。"""
    return f"{value:g}"


def _make_section_label(text: str, parent: QWidget) -> QLabel:
    """相机卡片内的小标题（对应 ``makeSectionLabel``）。"""
    label = QLabel(text, parent)
    label.setObjectName("sectionLabel")
    return label


def _make_hairline(parent: QWidget) -> QFrame:
    """相机卡片内的分隔线（对应 ``makeHairline``）。"""
    line = QFrame(parent)
    line.setObjectName("divider")
    line.setFixedHeight(1)
    line.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    return line


def _repolish(widget: QWidget) -> None:
    """重新套用样式（设置动态属性后必须显式重算，否则样式不生效）。"""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _format_readout(spin: QDoubleSpinBox, decimals: int = 2) -> None:
    """只读读数：右对齐、固定小数位、去掉微调箭头。"""
    spin.setDecimals(decimals)
    spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    spin.setMinimumWidth(62)


def _format_value(spin: QDoubleSpinBox, decimals: int) -> None:
    """可编辑数值：右对齐与统一小数位，保留微调箭头。"""
    spin.setDecimals(decimals)
    spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    spin.setMinimumWidth(78)


def _format_integer(spin: QSpinBox) -> None:
    """整数输入：右对齐并统一最小宽度。"""
    spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    spin.setMinimumWidth(56)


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
    stopLoopRequested = Signal()
    loopStopped = Signal(str)
    exposureReadbackReady = Signal(object)


class MainWindow(QMainWindow):
    """对应 mainwindow.h 的 MainWindow。

    Args:
        camera_count: 相机台数（1 单相机 / 2 双相机）；默认 2。
        cameras: 可选注入的 ``BaseCamera`` 序列（测试或自行接线用）；省略时
            交由核心按 ``camera_type`` 构造真实相机。仿真不是用户功能：模拟
            相机仅通过本参数注入，界面下拉与入口均不提供仿真源。
        simulate: 仅供测试注入使用的离线开关（默认 ``False``，不再读取环境变量）。
        camera_type: A 相机的注册表类型名，兼作旧版共用类型。
        camera_type_b: B 相机的注册表类型名；省略时与 A 相同。
        cam_id_a: A 相机的**后端局部**设备索引（默认 0），填入 ``camIdA``。
        cam_id_b: B 相机的后端局部设备索引（默认 0），填入 ``camIdB``；
            同后端多台时由调用方显式设为 1、2…。
        data_dir: 数据根目录；省略时核心按 ``DUAL_SPOT_FSM_DATA_DIR`` / CWD。
    """

    def __init__(
        self,
        camera_count: int = 2,
        cameras: Sequence[BaseCamera] | None = None,
        simulate: bool = False,
        camera_type: str | None = None,
        camera_type_b: str | None = None,
        cam_id_a: int = 0,
        cam_id_b: int = 0,
        data_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self._camera_count = 1 if int(camera_count) <= 1 else 2
        self._single_camera = self._camera_count == 1
        self._simulate = bool(simulate)
        self._injected_cameras = list(cameras) if cameras is not None else None
        self._camera_type = camera_type if self._injected_cameras is None else None
        self._camera_type_b = (
            (camera_type_b or camera_type) if self._injected_cameras is None else None
        )
        #: 后台只读曝光回读：同时刻至多一个，避免与关闭/重开叠加排队。
        self._exposure_readback_pending = False
        self._exposure_readback_lock = threading.Lock()
        logger.debug(
            "MainWindow 初始化 camera_count={} simulate={} camera_type_a={} camera_type_b={} data_dir={}",
            self._camera_count,
            self._simulate,
            self._camera_type,
            self._camera_type_b,
            data_dir,
        )

        self._storage = Storage(base=data_dir)
        # 每相机坐标方向：缺失文件时恒等；损坏时保持恒等并锁住闭环启动。
        loaded_mappings, mappings_ok = self._storage.load_axis_mappings()
        self._axis_mappings: tuple[AxisMapping, AxisMapping] = loaded_mappings
        self._axis_mapping_invalid = not mappings_ok
        if not mappings_ok:
            logger.warning("坐标方向配置损坏，已按恒等映射处理并保持闭环停止")
            QTimer.singleShot(
                0,
                lambda: self.status(
                    "坐标方向配置损坏，已保持闭环停止；请在设置中重新确认"
                ),
            )
        #: 开窗约束：无相机时用保守默认，打开相机后由回调替换为设备实测值。
        self._roi_constraints = RoiConstraintSet.conservative()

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
            on_roi_constraints_ready=self._on_roi_constraints_ready,
            cameras=self._injected_cameras,
            camera_type=self._camera_type,
            camera_type_b=self._camera_type_b,
        )
        fsm = _simulated_fsm() if self._simulate else None
        self._fsm_obj = fsm
        self._fake_sink = getattr(fsm, "fake_sink", None) if fsm is not None else None
        self._control = ControlWorker(fsm=fsm, cameras=self._camera_count)
        self._wire_control_callbacks()

        # 快反软行程限制：原工程 MainWindow 与 ControlWorker 各持一份（同构），
        # 这里由界面持有并发给 worker；默认全行程，与原工程默认值一致。
        self._limits = LoopLimits()

        # 采集循环线程与停止事件（核心 AcquisitionWorker 用 threading）。
        self._acq_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._exposure_readback_timer = QTimer(self)
        self._exposure_readback_timer.setInterval(250)
        self._exposure_readback_timer.timeout.connect(
            self._request_exposure_readback
        )
        self._exposure_generation = 0

        # ---- 界面状态（与 mainwindow.cpp 逐项对应）----
        self._acquiring = False
        self._closed_loop = False
        self._calibrate_next = False
        self._has_calibration = False
        #: 是否已尝试按序列号回填质心配置；每次开始采集/切到单相机时重置。
        self._config_loaded = False
        self._have_command = False
        self._fsm_open = False
        self._have_actual = False
        self._gain_supported = True
        self._last_result = 0
        self._start_group = 0
        self._cam_id_a = int(cam_id_a)
        self._cam_id_b = int(cam_id_b)
        self._reference_a: Point = (0.0, 0.0)
        self._reference_b: Point = (0.0, 0.0)
        self._command: Point = (0.0, 0.0)
        self._actual_position: Point = (0.0, 0.0)
        self._last_manual_sent: Point | None = None
        self._position_file = None
        self._stored_frames = 0

        self._make_ui()
        self.apply_camera_mode()
        self._wire_signals()
        self._wire_buttons()
        self._update_manual_controls()

        self.load_calibration()
        self.load_dark()

    def _wire_control_callbacks(self) -> None:
        """把 ``ControlWorker`` 的回调接到 Qt 信号桥（重建 worker 时复用）。"""
        self._control.on_port_state = self._bridge.portStateChanged.emit
        self._control.on_command_sent = self._bridge.commandSent.emit
        self._control.on_actual_changed = self._bridge.actualChanged.emit
        self._control.on_loop_stopped = self._bridge.loopStopped.emit

    def _rebuild_control_worker(self) -> None:
        """按当前相机台数重建 ``ControlWorker`` 并恢复回调接线。

        ``ControlWorker`` 在构造时固定 ``_cameras``，切换 1/2 台相机只能重建；
        重建前必须先停闭环、关端口，调用方负责保证未采集（见
        ``_on_camera_count_changed``）。
        """
        try:
            self._control.inhibit()
            self._control.stop_loop()
        except Exception:
            logger.exception("重建控制线程前停止旧 worker 失败")
            raise
        self._control = ControlWorker(fsm=self._fsm_obj, cameras=self._camera_count)
        self._wire_control_callbacks()
        logger.debug("控制线程已按相机台数重建 cameras={}", self._camera_count)

    # ---- 界面构建 -----------------------------------------------------
    def _make_ui(self) -> None:
        app = QApplication.instance() or QApplication([])
        theme.apply_theme(app)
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
        self._exposures = (self._ui.exposureA, self._ui.exposureB)
        self._auto_exposures = (self._ui.autoExposureA, self._ui.autoExposureB)
        #: A/B 各自后端局部设备索引（cam_id），默认 0；独立设置，不用全局序号。
        self._cam_id_spins = (self._ui.camIdA, self._ui.camIdB)
        self._cam_id_labels = (self._ui.camIdALabel, self._ui.camIdBLabel)
        self._cam_id_spins[0].setValue(self._cam_id_a)
        self._cam_id_spins[1].setValue(self._cam_id_b)
        self._exposure_readbacks = (
            self._ui.exposureReadbackA,
            self._ui.exposureReadbackB,
        )
        #: 设备实际开窗只读显示（位于二级「开窗设置」，绝不回写配置控件）。
        self._window_status = (self._ui.windowStatusA, self._ui.windowStatusB)
        self._last_window_readback: list[Window | None] = []
        # 旧脚本仍可读 _exposure/_auto_exposure；它们始终指 A 侧配置控件。
        self._exposure = self._exposures[0]
        self._auto_exposure = self._auto_exposures[0]
        for checkbox in self._auto_exposures:
            checkbox.setAutoExclusive(False)
            checkbox.setToolTip(
                "勾选后该相机设备自动曝光生效，手动曝光输入保留但不写入设备"
            )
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
        self._baud.addItem("921600")  # 协议默认波特率（首选项）
        self._baud.addItem("2000000")  # 旧工程遗留值，仅在确认设备用此波特率时选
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
        self._status_label.setObjectName("statusLabel")
        self.statusBar().addWidget(self._status_label, 1)

        # 依次完成顶部命令条、相机卡片重排、快反卡片重排与版面节奏，
        # 与原工程 makeUi() 的构建顺序保持一致。
        self._build_top_bar()
        self._build_camera_card()
        self._build_fsm_card()
        self._apply_layout_rhythm()
        self._apply_delta_titles()
        self._select_initial_camera_type()

    def _build_top_bar(self) -> None:
        """顶部命令条：品牌 + 相机数量 + 相机类型 + 设置入口（对应 cpp:450-502）。"""
        top_bar = QFrame()
        top_bar.setObjectName("topBar")
        top_bar.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        bar = QHBoxLayout(top_bar)
        bar.setContentsMargins(14, 6, 10, 6)
        bar.setSpacing(10)

        mark = QLabel(top_bar)
        mark.setObjectName("brandMark")
        mark.setFixedSize(4, 20)
        brand = QLabel("双光斑快反闭环", top_bar)
        brand.setObjectName("brandTitle")
        tag = QLabel("DUAL·SPOT FSM", top_bar)
        tag.setObjectName("brandTag")

        toolbar_divider = QFrame(top_bar)
        toolbar_divider.setObjectName("toolbarDivider")
        toolbar_divider.setFrameShape(QFrame.Shape.VLine)
        toolbar_divider.setFixedWidth(1)
        toolbar_divider.setFixedHeight(18)

        count_label = QLabel("相机数量", top_bar)
        count_label.setObjectName("fieldLabel")
        self._camera_count_combo = QComboBox(top_bar)
        self._camera_count_combo.setObjectName("cameraCount")
        self._camera_count_combo.addItem("1 台相机（仅展示/质心）")
        self._camera_count_combo.addItem("2 台相机（原有流程）")
        self._camera_count_combo.setCurrentIndex(0 if self._single_camera else 1)
        self._camera_count_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )

        type_label = QLabel("相机类型", top_bar)
        type_label.setObjectName("fieldLabel")
        self._camera_type_combos = (self._ui.cameraTypeA, self._ui.cameraTypeB)
        for camera, combo in enumerate(self._camera_type_combos):
            combo.clear()
            combo.addItem("Daheng", "daheng")
            combo.addItem("MiiCam", "miicam")
            # 仿真不是用户功能：下拉只列真实后端；SimulatedCamera 仅作测试注入。
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            combo.setToolTip(f"相机 {'AB'[camera]} 类型；更改后重新打开相机生效")
        # 旧脚本别名：单相机类型操作始终落在 A。
        self._camera_type_combo = self._camera_type_combos[0]

        settings_button = QPushButton("设置…", top_bar)
        settings_button.setObjectName("settingsButton")
        settings_button.setProperty("variant", "secondary")
        settings_button.setCursor(Qt.CursorShape.PointingHandCursor)

        bar.addWidget(mark)
        bar.addWidget(brand)
        bar.addWidget(tag)
        bar.addSpacing(6)
        bar.addWidget(toolbar_divider)
        bar.addWidget(count_label)
        bar.addWidget(self._camera_count_combo)
        bar.addWidget(type_label)
        bar.addWidget(QLabel("A", top_bar))
        bar.addWidget(self._camera_type_combos[0])
        self._camera_type_b_label = QLabel("B", top_bar)
        bar.addWidget(self._camera_type_b_label)
        bar.addWidget(self._camera_type_combos[1])
        bar.addStretch(1)
        bar.addWidget(settings_button)

        self._ui.outerLayout.insertWidget(0, top_bar)
        # QUiLoader 通过 getattr(ui, name) 只解析加载时的控件；代码创建的控件
        # 必须手动挂上属性，供既有界面测试与逻辑按名称访问。
        self._ui.cameraCount = self._camera_count_combo
        self._ui.cameraType = self._camera_type_combo
        self._settings_button = settings_button

    def _build_camera_card(self) -> None:
        """相机卡片四段式重排（暗场 / 成像参数 / 相机开窗 / 底部按钮）。"""
        ui = self._ui
        grid: QGridLayout = ui.cameraGrid
        # 开窗 A 组（ui.roiX/roiY/offsetX/offsetY）改为在卡片中呈现，不再随旧控件隐藏；
        # 仍隐藏的是旧的一次性校准按钮（逻辑另有入口）。
        legacy = (
            ui.calibrateButton,
            ui.clearCalButton,
        )
        for widget in legacy:
            if widget is not None:
                widget.setVisible(False)
        while grid.count():
            item = grid.takeAt(0)
            del item
        for column in range(4):
            grid.setColumnStretch(column, 0)
        for row in range(24):
            grid.setRowStretch(row, 0)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        grid.addWidget(_make_section_label("暗场与背景", ui.cameraBox), 0, 0, 1, 4)
        grid.addWidget(ui.loadDarkButton, 1, 0, 1, 4)
        grid.addWidget(ui.darkButton, 2, 0, 1, 2)
        grid.addWidget(ui.clearDarkButton, 2, 2, 1, 2)
        grid.addWidget(_make_hairline(ui.cameraBox), 3, 0, 1, 4)
        grid.addWidget(_make_section_label("成像参数", ui.cameraBox), 4, 0, 1, 4)
        # 相机类型与设备索引（A 后端局部 cam_id / B 后端局部 cam_id）。
        # GUI 对开放真实后端的每台相机逐台按其 spinbox 值构造；daheng#0 +
        # miicam#0 是两台不同设备，合法；同后端同 id 由 open_cameras 拒绝。
        grid.addWidget(ui.typeALabel, 5, 0)
        grid.addWidget(self._camera_type_combos[0], 5, 1)
        grid.addWidget(ui.typeBLabel, 5, 2)
        grid.addWidget(self._camera_type_combos[1], 5, 3)
        grid.addWidget(self._cam_id_labels[0], 6, 0)
        grid.addWidget(self._cam_id_spins[0], 6, 1)
        grid.addWidget(self._cam_id_labels[1], 6, 2)
        grid.addWidget(self._cam_id_spins[1], 6, 3)
        self._camera_type_combos[0].setVisible(True)
        self._camera_type_combos[1].setVisible(True)
        self._cam_id_labels[0].setVisible(True)
        self._cam_id_labels[1].setVisible(True)
        grid.addWidget(ui.exposureALabel, 7, 0)
        grid.addWidget(self._exposures[0], 7, 1)
        grid.addWidget(ui.exposureBLabel, 7, 2)
        grid.addWidget(self._exposures[1], 7, 3)
        grid.addWidget(self._auto_exposures[0], 8, 0, 1, 2)
        grid.addWidget(self._auto_exposures[1], 8, 2, 1, 2)
        grid.addWidget(ui.readbackALabel, 9, 0)
        grid.addWidget(self._exposure_readbacks[0], 9, 1)
        grid.addWidget(ui.readbackBLabel, 9, 2)
        grid.addWidget(self._exposure_readbacks[1], 9, 3)
        grid.addWidget(ui.gainALabel, 10, 0)
        grid.addWidget(self._gain[0], 10, 1)
        grid.addWidget(ui.gainBLabel, 10, 2)
        grid.addWidget(self._gain[1], 10, 3)
        grid.addWidget(ui.thresholdALabel, 11, 0)
        grid.addWidget(self._threshold[0], 11, 1)
        grid.addWidget(ui.thresholdBLabel, 11, 2)
        grid.addWidget(self._threshold[1], 11, 3)
        # 开窗控件已从主界面移入二级「开窗设置」（ui.windowSettingsBox，默认隐藏）。
        # 此处只保留成像参数；打开相机仍沿用设备配置，不写入开窗/曝光。
        grid.addWidget(_make_hairline(ui.cameraBox), 13, 0, 1, 4)
        grid.setRowStretch(14, 1)
        grid.addWidget(_make_hairline(ui.cameraBox), 15, 0, 1, 4)
        grid.addWidget(ui.openCameraButton, 16, 0, 1, 4)
        ui.openCameraButton.setText("打开相机")
        ui.openCameraButton.setProperty("cameraState", "idle")
        ui.openCameraButton.setMinimumHeight(30)
        _repolish(ui.openCameraButton)
        ui.closeCameraButton.setVisible(False)

        # ---- 数值排版：统一小数位与右对齐（只改显示，不改范围/步进）----
        for k in range(2):
            for row in range(3):
                for axis in range(2):
                    _format_readout(self._table[k][row][axis])
            _format_value(self._gain[k], 2)
            _format_integer(self._threshold[k])
        for spin in self._exposures:
            _format_value(spin, 0)
        _format_value(self._manual_x, 2)
        _format_value(self._manual_y, 2)
        _format_readout(self._actual_x)
        _format_readout(self._actual_y)
        _format_value(self._p, 4)
        _format_value(self._i, 4)
        _format_value(self._d, 4)
        for heading in (ui.heading1, ui.heading2, ui.heading3):
            heading.setProperty("role", "columnHeader")
            heading.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            _repolish(heading)
        for label in (ui.labelAX, ui.labelAY, ui.labelBX, ui.labelBY):
            label.setProperty("role", "rowHeader")
            _repolish(label)
        ui.clearDarkButton.setProperty("variant", "danger")

    def _build_fsm_card(self) -> None:
        """快反卡片：状态行 + 单按钮开关（对应 cpp:610-656）。"""
        ui = self._ui
        grid: QGridLayout = ui.fsmGrid
        cells: list[tuple[QWidget, int, int, int, int]] = []
        for index in range(grid.count()):
            item = grid.itemAt(index)
            if item is None or item.widget() is None:
                continue
            row, column, row_span, column_span = grid.getItemPosition(index)
            cells.append((item.widget(), row, column, row_span, column_span))
        while grid.count():
            item = grid.takeAt(0)
            del item

        # 关闭按钮与停止按钮只保留对象、移出网格；开/关合并为占满整行的单按钮。
        for widget, row, column, row_span, column_span in cells:
            if widget is self._close_fsm or widget is self._stop_loop:
                continue
            if widget is self._open_fsm or widget is self._start_loop:
                grid.addWidget(widget, row, column, 1, 4)
            else:
                grid.addWidget(widget, row, column, row_span, column_span)
        self._open_fsm.setText("打开快反")
        self._open_fsm.setProperty("fsmOpenState", "idle")
        self._open_fsm.setMinimumHeight(30)
        _repolish(self._open_fsm)
        self._start_loop.setText("开启闭环")
        self._start_loop.setProperty("loopState", "idle")
        self._start_loop.setMinimumHeight(30)
        _repolish(self._start_loop)
        self._close_fsm.setVisible(False)
        self._stop_loop.setVisible(False)

        # Qt 的 QGridLayout 没有 insertRow：整体下移一行，首行放只读状态。
        shifted: list[tuple[QWidget, int, int, int, int]] = []
        for index in range(grid.count()):
            item = grid.itemAt(index)
            if item is None or item.widget() is None:
                continue
            row, column, row_span, column_span = grid.getItemPosition(index)
            shifted.append((item.widget(), row + 1, column, row_span, column_span))
        while grid.count():
            item = grid.takeAt(0)
            del item
        for widget, row, column, row_span, column_span in shifted:
            grid.addWidget(widget, row, column, row_span, column_span)

        self._fsm_state = QLabel(ui.fsmBox)
        self._fsm_state.setObjectName("fsmStateLabel")
        self._fsm_state.setTextFormat(Qt.TextFormat.PlainText)
        grid.addWidget(self._fsm_state, 0, 0, 1, 4)
        for row in range(16):
            grid.setRowStretch(row, 0)
        grid.setRowStretch(7, 1)
        self._update_fsm_state_label()

    def _apply_layout_rhythm(self) -> None:
        """统一外边距与间距，让图像/曲线/卡片在同一条基线起落（cpp:658-692）。"""
        outer = self._ui.outerLayout
        outer.setContentsMargins(14, 12, 14, 10)
        outer.setSpacing(10)
        outer.setStretch(0, 0)
        outer.setStretch(1, 3)
        outer.setStretch(2, 2)
        top = self._ui.topLayout
        top.setSpacing(10)
        for index in range(3):
            top.setStretch(index, 1)
        self._ui.bottomLayout.setSpacing(10)
        for box in self.findChildren(QGroupBox):
            layout = box.layout()
            if layout is not None:
                layout.setContentsMargins(10, 8, 10, 10)
                layout.setSpacing(8)
        for name in ("imageALayout", "imageBLayout"):
            layout = getattr(self._ui, name)
            layout.setContentsMargins(8, 6, 8, 8)
            layout.setSpacing(0)
        self._ui.plotsLayout.setSpacing(10)
        for name in ("plotXLayout", "plotYLayout"):
            layout = getattr(self._ui, name)
            layout.setContentsMargins(8, 10, 8, 8)
            layout.setSpacing(6)
            layout.setStretch(0, 1)
        for name in ("dataGrid", "fsmGrid"):
            layout = getattr(self._ui, name)
            layout.setContentsMargins(10, 8, 10, 10)
            layout.setSpacing(8)

    def _apply_delta_titles(self) -> None:
        """曲线标题移到分组框，画布内不再重复（cpp:503-509）。"""
        self._ui.plotXBox.setTitle("Δx 曲线  ·  B−A / px")
        self._ui.plotYBox.setTitle("Δy 曲线  ·  B−A / px")
        self._curves[0].setTitle("")
        self._curves[1].setTitle("")
        self._curves[0].setLineColor(QColor(theme.CURVE_X))
        self._curves[1].setLineColor(QColor(theme.CURVE_Y))

    def _initial_camera_key(self, camera: int = 0) -> str:
        """按构造参数推断对应相机的初始类型下拉项。"""
        camera_type = self._camera_type if camera == 0 else self._camera_type_b
        # 界面下拉只提供真实后端；注入的模拟相机不经下拉选择。
        return camera_type if camera_type in ("daheng", "miicam") else "daheng"

    def _select_initial_camera_type(self) -> None:
        for camera, combo in enumerate(self._camera_type_combos):
            key = self._initial_camera_key(camera)
            index = combo.findData(key)
            if index < 0:
                index = combo.count() - 1
            blocker = QSignalBlocker(combo)
            combo.setCurrentIndex(index)
            del blocker
            # 初始同步只做 UI/worker 类型对齐，不视为用户切换：
            # 不得清空构造期注入的相机（否则打开相机时会用新建模拟相机
            # 取代注入对象，自动曝光 / 曝光回读回归将打到错误设备上）。
            self.on_camera_type_changed(
                index, announce=False, camera=camera, preserve_injection=True
            )

    def on_camera_type_changed(
        self,
        index: int,
        announce: bool = True,
        camera: int = 0,
        preserve_injection: bool = False,
    ) -> None:
        """切换单台相机类型；采集中拒绝，重新打开后生效。

        ``preserve_injection=True`` 用于构造期的初始同步：只对齐 UI / worker
        侧类型，**不**清空构造期注入的相机序列（合法用户切换才会清空注入，
        表示打开相机时按新类型重建；采集中仍拒绝切换并回弹）。
        """
        combo = self._camera_type_combos[camera]
        key = combo.itemData(index)
        if key is None:
            return
        current = self._initial_camera_key(camera)
        if self._acquiring:
            previous = combo.findData(current)
            blocker = QSignalBlocker(combo)
            combo.setCurrentIndex(previous)
            del blocker
            logger.warning(
                "采集中，拒绝切换相机类型 camera={} requested={} current={}",
                camera,
                key,
                current,
            )
            self.status("请先关闭相机再切换相机类型")
            return
        if camera == 0:
            self._camera_type = str(key)
        else:
            self._camera_type_b = str(key)
        # ``_simulate`` 只是构造期注入的**测试专用**离线快反开关，与相机类型无关：
        # 界面下拉已不含仿真源，这里不再根据类型改写它，否则构造期传入的
        # ``simulate=True`` 会在初始类型同步时被静默清掉，测试失去假串口。
        if not preserve_injection:
            # 合法用户切换：清空注入，打开相机时按新类型重建。
            self._injected_cameras = None
        self._acquisition.set_camera_type(
            None if key == "sim" else str(key), camera
        )
        logger.debug(
            "相机类型切换 camera={} index={} type={} simulate={}",
            camera,
            index,
            key,
            self._simulate,
        )
        self._update_fsm_state_label()
        if announce:
            label = "仿真(离线)" if key == "sim" else str(key)
            self.status(f"相机 {'AB'[camera]} 类型：{label}")

    # ---- 界面模式 -----------------------------------------------------
    def _set_single_camera_ui(self, single: bool) -> None:
        """按单/双相机模式显示或隐藏 B 侧控件（对应 cpp:869-909）。

        Args:
            single: 是否为单相机模式。
        """
        show = not single
        self._ui.B相机图像Box.setVisible(show)
        self._ui.plotYBox.setVisible(show)
        self._ui.labelBX.setVisible(show)
        self._ui.labelBY.setVisible(show)
        for row in range(3):
            for axis in range(2):
                self._table[1][row][axis].setVisible(show)
        self._ui.gainBLabel.setVisible(show)
        self._ui.thresholdBLabel.setVisible(show)
        self._ui.exposureBLabel.setVisible(show)
        self._ui.readbackBLabel.setVisible(show)
        self._ui.typeBLabel.setVisible(show)
        self._camera_type_b_label.setVisible(show)
        self._camera_type_combos[1].setVisible(show)
        self._cam_id_spins[1].setVisible(show)
        self._cam_id_labels[1].setVisible(show)
        self._exposures[1].setVisible(show)
        self._auto_exposures[1].setVisible(show)
        self._exposure_readbacks[1].setVisible(show)
        self._gain[1].setVisible(show)
        self._threshold[1].setVisible(show)
        # 单相机时 B 侧开窗组与读取状态一并隐藏，A 组照常显示。
        self._ui.roiXLabelB.setVisible(show)
        self._ui.roiXB.setVisible(show)
        self._ui.roiYLabelB.setVisible(show)
        self._ui.roiYB.setVisible(show)
        self._ui.offsetXLabelB.setVisible(show)
        self._ui.offsetXB.setVisible(show)
        self._ui.offsetYLabelB.setVisible(show)
        self._ui.offsetYB.setVisible(show)
        self._ui.windowStatusB.setVisible(show)
        self._threshold[1].setEnabled(show)
        if not show:
            self._gain[1].setEnabled(False)
            # 单相机不再使用旧的 A/B 质心文件，改为首帧到达时按序列号加载。
            self._has_calibration = False
            self._config_loaded = False
            self.request_loop_stop()
        elif self._acquiring:
            self._update_gain_controls()
        else:
            self._gain[1].setEnabled(True)
        self._update_manual_controls()
        self._update_fsm_state_label()

    def apply_camera_mode(self) -> None:
        """按当前相机台数应用单/双相机版面（对应 cpp:869-909）。"""
        self._set_single_camera_ui(self._single_camera)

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
        b.exposureReadbackReady.connect(self._update_exposure_readbacks)

    def _request_exposure_readback(self) -> None:
        """在独立后台线程读设备曝光；Qt 主线程只接收结果并更新标签。"""
        if not self._acquiring:
            return
        with self._exposure_readback_lock:
            if self._exposure_readback_pending:
                return
            self._exposure_readback_pending = True
        generation = self._exposure_generation

        def read() -> None:
            try:
                values = self._acquisition.get_exposure_ms_all()
                windows = self._acquisition.get_window_all()
                self._bridge.exposureReadbackReady.emit(
                    (generation, values, windows)
                )
            except Exception:
                # 设备回读失败不能停采集；标签显示读取失败而非配置值。
                logger.exception("读取设备曝光/开窗失败")
                self._bridge.exposureReadbackReady.emit((generation, [], []))
            finally:
                with self._exposure_readback_lock:
                    self._exposure_readback_pending = False

        threading.Thread(
            target=read,
            name="dual-spot-fsm-exposure-readback",
            daemon=True,
        ).start()

    def _update_exposure_readbacks(self, payload: object) -> None:
        """仅接受当前采集会话的设备真值，绝不回写曝光配置控件。"""
        generation, values, windows = payload  # type: ignore[misc]
        if generation != self._exposure_generation or not self._acquiring:
            return
        for camera, label in enumerate(self._exposure_readbacks):
            if camera >= self._camera_count:
                label.setText("--")
                continue
            value = values[camera] if camera < len(values) else None
            label.setText(f"{value:.3f} ms" if value is not None else "读取失败")
        self._apply_window_readbacks(windows)

    def _on_pair_ready(self, a: CameraFrame, b: CameraFrame | None) -> None:
        """采集配对直接入队（Processor.enqueue 自带锁，可跨线程调用）。"""
        self._processor.enqueue(a, a if b is None else b)

    def _on_acquiring_changed(self, active: bool, message: str, group: int) -> None:
        logger.debug(
            "采集状态切换 active={} group={} message={}", active, group, message
        )
        self._acquiring = active
        self._exposure_generation += 1
        if active:
            self._start_group = group
            self._last_result = group
            self._config_loaded = False
            self.load_calibration()
            self.load_dark()
            self._update_gain_controls()
            self._exposure_readback_timer.start()
            self._request_exposure_readback()
        else:
            self._exposure_readback_timer.stop()
            for label in self._exposure_readbacks:
                label.setText("--")
            self._last_window_readback = []
            for label in self._window_status:
                label.setText("--")
            self._control.inhibit()
            self.set_closed_loop_state(False)
            self._control.stop_loop()
            self._update_manual_controls()
        self._camera_count_combo.setEnabled(not active)
        for combo in self._camera_type_combos:
            combo.setEnabled(not active)
        self._set_camera_open_state(active)
        for spin in (
            self._roi_x,
            self._roi_y,
            self._offset_x,
            self._offset_y,
            self._ui.roiXB,
            self._ui.roiYB,
            self._ui.offsetXB,
            self._ui.offsetYB,
        ):
            spin.setEnabled(not active)
        self._update_fsm_state_label()
        self.status(message)

    def _set_camera_open_state(self, opened: bool) -> None:
        """相机按钮文案与状态色（对应 cpp:969-975）。"""
        self._open_camera.setEnabled(True)
        self._open_camera.setText("关闭相机" if opened else "打开相机")
        self._open_camera.setProperty(
            "cameraState", "running" if opened else "idle"
        )
        _repolish(self._open_camera)

    def _set_fsm_open_state(self, opened: bool) -> None:
        """快反开关状态：文案、属性与手动输入可用性（对应 cpp:976-989）。"""
        self._fsm_open = opened
        if not opened:
            self._have_command = False
            self._have_actual = False
            self._last_manual_sent = None
            self.set_closed_loop_state(False)
        self._open_fsm.setText("关闭快反" if opened else "打开快反")
        self._open_fsm.setProperty(
            "fsmOpenState", "running" if opened else "idle"
        )
        _repolish(self._open_fsm)
        self._update_manual_controls()
        self._update_fsm_state_label()

    def set_closed_loop_state(self, running: bool) -> None:
        """闭环状态：单按钮文案与 loopState（对应 cpp:990-1000）。"""
        self._closed_loop = running
        self._start_loop.setText("停止闭环" if running else "开启闭环")
        self._start_loop.setProperty(
            "loopState", "running" if running else "idle"
        )
        _repolish(self._start_loop)
        if not running:
            self._last_manual_sent = None
        self._update_manual_controls()
        self._update_fsm_state_label()

    def _update_fsm_state_label(self) -> None:
        """只读快反状态行：色点由 severity 属性驱动（对应 cpp:1002-1029）。"""
        label = getattr(self, "_fsm_state", None)
        if label is None:
            return
        if not self._fsm_open:
            text = "●  快反：未打开"
            severity = "idle"
        elif self._closed_loop:
            text = "●  快反：闭环运行"
            severity = "success"
        else:
            text = "●  快反：开环（单相机）" if self._single_camera else "●  快反：开环"
            severity = "info"
        label.setText(text)
        if label.property("severity") != severity:
            label.setProperty("severity", severity)
            _repolish(label)

    def _toggle_camera_clicked(self) -> None:
        """相机开关单按钮：采集中点击即关闭，否则打开（对应 cpp:573-580）。"""
        if self._acquiring:
            self.close_cameras()
        else:
            self.open_cameras()

    def _toggle_fsm_clicked(self) -> None:
        """快反开关单按钮：已连接则关串口，未连接则按端口/波特率打开。"""
        if self._fsm_open:
            self._close_fsm_clicked()
        else:
            self._open_fsm_clicked()

    def _toggle_loop_clicked(self) -> None:
        """闭环单按钮：闭环中点击即停止，开环时校验前置条件后启动。"""
        if self._closed_loop:
            self._stop_loop_clicked()
        else:
            self._start_loop_clicked()

    def _on_camera_count_changed(self, index: int) -> None:
        """相机台数切换：重建 ``ControlWorker`` 并应用单/双相机版面。"""
        count = 1 if index == 0 else 2
        if count == self._camera_count:
            return
        if self._acquiring or self._fsm_open:
            previous = 0 if self._camera_count == 1 else 1
            blocker = QSignalBlocker(self._camera_count_combo)
            self._camera_count_combo.setCurrentIndex(previous)
            del blocker
            logger.warning(
                "采集中或快反已连接，拒绝切换相机台数 requested={} current={}",
                count,
                self._camera_count,
            )
            self.status("请先关闭相机与快反再切换相机数量")
            return
        self._camera_count = count
        self._single_camera = count == 1
        self._rebuild_control_worker()
        self.apply_camera_mode()
        self.status(
            "单相机模式：仅面板 A 与 Δx 曲线"
            if self._single_camera
            else "双相机模式：A/B 面板与 Δx/Δy 曲线"
        )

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

    def _on_control_sample(self, sample: ControlSample) -> None:
        """把质心按 A/B 各自方向映射后送入闭环；原始 sample 不被修改。"""
        mapped = replace(
            sample,
            a=map_to_fsm(sample.a, self._axis_mappings[0]),
            b=map_to_fsm(sample.b, self._axis_mappings[1]),
        )
        self._control.process_sample(mapped)

    def _on_port_state_changed(self, opened: bool, message: str) -> None:
        logger.debug("快反端口状态切换 opened={} message={}", opened, message)
        self._set_fsm_open_state(opened)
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
        self.set_closed_loop_state(False)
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
        for camera, spin in enumerate(self._exposures):
            spin.valueChanged.connect(
                lambda value, camera=camera: self._emit_exposure(
                    float(value), camera
                )
            )
        for camera, checkbox in enumerate(self._auto_exposures):
            checkbox.toggled.connect(
                lambda enabled, camera=camera: self._emit_auto_exposure(
                    enabled, camera
                )
            )

        self._open_camera.clicked.connect(self._toggle_camera_clicked)
        self._close_camera.clicked.connect(self.close_cameras)
        self._camera_count_combo.currentIndexChanged.connect(
            self._on_camera_count_changed
        )
        for camera, combo in enumerate(self._camera_type_combos):
            combo.currentIndexChanged.connect(
                lambda index, camera=camera: self.on_camera_type_changed(
                    index, camera=camera
                )
            )
        self._settings_button.clicked.connect(self.open_settings_dialog)

        self._ui.darkButton.clicked.connect(self._request_dark)
        self._ui.clearDarkButton.clicked.connect(self._clear_dark)
        self._ui.loadDarkButton.clicked.connect(self.load_dark)
        self._ui.calibrateButton.clicked.connect(self._calibrate_requested)
        self._ui.clearCalButton.clicked.connect(self._clear_calibration)
        self._ui.loadButton.clicked.connect(self.load_calibration)

        self._open_fsm.clicked.connect(self._toggle_fsm_clicked)
        self._close_fsm.clicked.connect(self._close_fsm_clicked)
        self._manual_x.editingFinished.connect(self.send_manual_position)
        self._manual_y.editingFinished.connect(self.send_manual_position)
        self._ui.zeroButton.clicked.connect(self._zero_requested)
        self._ui.fsmCalibrationButton.clicked.connect(self._fsm_calibration)
        self._ui.fsmLoadButton.clicked.connect(self._fsm_load)
        self._start_loop.clicked.connect(self._toggle_loop_clicked)
        self._stop_loop.clicked.connect(self._stop_loop_clicked)
        stop_shortcut = QShortcut(
            QKeySequence(Qt.Key.Key_Escape), self
        )
        stop_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        stop_shortcut.activated.connect(self.request_loop_stop)
        self._stop_shortcut = stop_shortcut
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

    def _emit_exposure(self, value: float, camera: int = 0) -> None:
        if self._acquiring and not self._auto_exposures[camera].isChecked():
            self._acquisition.set_exposure(value, camera)

    def _emit_auto_exposure(self, enabled: bool, camera: int = 0) -> None:
        if self._acquiring:
            self._acquisition.set_auto_exposure(
                enabled, self._exposures[camera].value(), camera
            )

    @logger.catch(reraise=True)
    def _run_acquisition(self, stop: threading.Event) -> None:
        """采集线程入口：异常经 loguru 留下完整 traceback 后再抛给线程。"""
        try:
            self._acquisition.run(stop=stop)
        finally:
            logger.debug("采集线程退出")

    # ---- 相机 ---------------------------------------------------------
    def _current_acquisition_settings(self, simulate: bool = False) -> AcquisitionSettings:
        """收集界面 A/B 各自的请求值（打开时不写入设备，只供显式操作使用）。"""
        return AcquisitionSettings(
            width=int(self._roi_x.value()),
            height=int(self._roi_y.value()),
            offset_x=int(self._offset_x.value()),
            offset_y=int(self._offset_y.value()),
            width_b=int(self._ui.roiXB.value()),
            height_b=int(self._ui.roiYB.value()),
            offset_x_b=int(self._ui.offsetXB.value()),
            offset_y_b=int(self._ui.offsetYB.value()),
            exposure_us=self._exposures[0].value(),
            exposure_us_b=self._exposures[1].value(),
            gain_a=self._gain[0].value(),
            gain_b=self._gain[1].value(),
            auto_exposure=self._auto_exposures[0].isChecked(),
            auto_exposure_b=self._auto_exposures[1].isChecked(),
            simulate=simulate,
        )

    def _apply_window_readbacks(self, windows: list[Window | None]) -> None:
        """把设备实际开窗显示到二级设置的状态标签；失败显示「读取失败」。"""
        self._last_window_readback = list(windows)
        for camera, label in enumerate(self._window_status):
            window = windows[camera] if camera < len(windows) else None
            if camera >= self._camera_count or window is None:
                label.setText("读取失败")
                continue
            (width, height), (cx, cy) = window
            label.setText(f"{width}×{height} @ 中心({cx},{cy})")

    def open_cameras(self) -> None:
        logger.debug("按钮动作：打开相机")
        self._control.inhibit()
        self._closed_loop = False
        self._control.stop_loop()
        self._update_manual_controls()
        # 重新打开前先收掉可能仍存活的旧采集线程，避免新旧两条线程同时取帧。
        if self._stop_event is not None:
            self._stop_event.set()
        if self._acq_thread is not None and self._acq_thread.is_alive():
            logger.debug("打开相机前等待旧采集线程退出 join timeout=3.0")
            self._acq_thread.join(timeout=3.0)
        self._acq_thread = None
        self._stop_event = None
        width, height = self._roi_x.value(), self._roi_y.value()
        camera_types = (self._camera_type, self._camera_type_b)
        active_types = camera_types[: self._camera_count]
        # 仿真只可能来自测试注入（构造期 simulate / cameras），界面下拉已无仿真源。
        all_simulated = self._simulate or all(key == "sim" for key in active_types)
        settings = self._current_acquisition_settings(simulate=all_simulated)
        cameras = None
        if self._injected_cameras is not None:
            cameras = self._injected_cameras
        elif all_simulated:
            cameras = _simulated_cameras(self._camera_count, width, height)
        logger.debug(
            "打开相机参数 settings={} types={} injected_cameras={}",
            settings,
            active_types,
            cameras is not None,
        )
        try:
            if cameras is None:
                # 至少一侧为真实后端（全仿真 / 注入已在上方处理）。
                # cam_id 是**后端局部索引**：逐台取各自 spinbox 值，而非 A/B
                # 全局序号——daheng#0 + miicam#0 是两台不同设备，合法。
                cam_ids = [self._cam_id_spins[k].value() for k in range(self._camera_count)]
                # 后端感知判重：仅「同后端类型 且 同 cam_id」（同一物理设备）才
                # 拒绝；异后端同 id 不拒。GUI 自行构造绕过了核心判重，这里补一道。
                if (
                    self._camera_count > 1
                    and active_types[0] == active_types[1]
                    and active_types[0] != "sim"
                    and cam_ids[0] == cam_ids[1]
                ):
                    self._bridge.warning.emit(
                        f"A/B 相机 cam_id 重复（{cam_ids[0]}），已拒绝打开"
                    )
                    self.status("相机 cam_id 重复，未打开")
                    return
                simulated = (
                    _simulated_cameras(self._camera_count, width, height)
                    if "sim" in active_types
                    else None
                )
                cameras = [
                    simulated[camera]
                    if key == "sim"
                    else ccd_common.create_camera(str(key), cam_id=cam_ids[camera])
                    for camera, key in enumerate(active_types)
                ]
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
        self._set_camera_open_state(False)
        self._update_fsm_state_label()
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
        if self._axis_mapping_invalid:
            self.status("坐标方向配置损坏，已阻止闭环启动；请在设置中重新确认")
            return
        if not (
            self._acquiring
            and self._fsm_open
            and self._has_calibration
            and self._have_command
        ):
            self.status("闭环需要相机采集、快反连接、质心标定和初始快反位置")
            return
        self.set_closed_loop_state(True)
        try:
            self._control.start_loop(
                map_to_fsm(self._reference_a, self._axis_mappings[0]),
                map_to_fsm(self._reference_b, self._axis_mappings[1]),
                self._p.value(),
                self._i.value(),
                self._d.value(),
            )
        except Exception:
            self.set_closed_loop_state(False)
            logger.exception("启动闭环失败")
            raise
        self.status("闭环运行")

    def _stop_loop_clicked(self) -> None:
        logger.debug("按钮动作：停止闭环")
        self._control.inhibit()
        self._control.stop_loop()
        self.set_closed_loop_state(False)
        self.status("闭环停止")

    def request_loop_stop(self) -> None:
        """强制停止闭环（Esc / 设置对话框前），对应 cpp:1031-1037。"""
        self._control.inhibit()
        was_looping = self._closed_loop
        self.set_closed_loop_state(False)
        self._bridge.stopLoopRequested.emit()
        self._control.stop_loop()
        if was_looping:
            self.status("闭环已停止，已切换为开环")

    def _on_roi_constraints_ready(self, constraints: RoiConstraintSet) -> None:
        """缓存相机打开后读到的开窗约束，供设置对话框校验使用。

        Args:
            constraints: 采集线程在 rig 打开后构造的约束集合（设备实测或保守默认）。
        """
        self._roi_constraints = constraints
        logger.debug(
            "开窗约束已更新 from_device={} float_roi={}",
            constraints.from_device,
            constraints.float_roi,
        )

    def open_settings_dialog(self) -> None:
        """打开「设置…」二级窗口并应用闭环/开窗参数（cpp:1048-1089）。"""
        from ao_shaping.gui.dual_spot_fsm.settingsdialog import (
            LoopSettings,
            SettingsDialog,
        )

        if self._closed_loop:
            self.request_loop_stop()
        current = LoopSettings(
            limits=self._limits,
            roi=(int(self._roi_x.value()), int(self._roi_y.value())),
            offset=(int(self._offset_x.value()), int(self._offset_y.value())),
            roi_b=(int(self._ui.roiXB.value()), int(self._ui.roiYB.value())),
            offset_b=(
                int(self._ui.offsetXB.value()),
                int(self._ui.offsetYB.value()),
            ),
            axis_mappings=self._axis_mappings,
        )
        dialog = SettingsDialog(
            current,
            self._roi_constraints,
            self,
            constraints_b=self._roi_constraints,
            single_camera=self._single_camera,
        )
        dialog.set_window_readback(
            self._last_window_readback[0]
            if len(self._last_window_readback) > 0
            else None,
            self._last_window_readback[1]
            if len(self._last_window_readback) > 1
            else None,
        )
        dialog.calibrate_requested.connect(self._calibrate_requested)
        dialog.clear_calibration_requested.connect(self._clear_calibration)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        result = dialog.values()
        axis_changed = (
            result.axis_mappings != self._axis_mappings or self._axis_mapping_invalid
        )
        self._axis_mappings = result.axis_mappings
        self._axis_mapping_invalid = False
        if not self.apply_loop_limits(result.limits):
            self.status("快反限制未应用，请检查输入值")
        before = (
            (int(self._roi_x.value()), int(self._roi_y.value())),
            (int(self._offset_x.value()), int(self._offset_y.value())),
            (int(self._ui.roiXB.value()), int(self._ui.roiYB.value())),
            (int(self._ui.offsetXB.value()), int(self._ui.offsetYB.value())),
        )
        after = (result.roi, result.offset, result.roi_b, result.offset_b)
        changed = [index // 2 for index in range(4) if before[index] != after[index]]
        self._roi_x.setValue(result.roi[0])
        self._roi_y.setValue(result.roi[1])
        self._offset_x.setValue(result.offset[0])
        self._offset_y.setValue(result.offset[1])
        self._ui.roiXB.setValue(result.roi_b[0])
        self._ui.roiYB.setValue(result.roi_b[1])
        self._ui.offsetXB.setValue(result.offset_b[0])
        self._ui.offsetYB.setValue(result.offset_b[1])
        changed = sorted(set(changed))
        if changed and self._acquiring:
            # 只有被用户显式改动的相机才下发；打开相机本身从不写开窗。
            settings = self._current_acquisition_settings()
            for camera in changed:
                if camera >= self._camera_count:
                    continue
                self._acquisition.set_window(settings.window_for(camera), camera=camera)
            self._request_exposure_readback()
            self.status("开窗参数已下发，设备回读见开窗设置")
        elif changed:
            self.status("开窗参数已更新，将在打开相机时生效")
        else:
            self.status("设置已应用")
        if axis_changed:
            if self._storage.save_axis_mappings(self._axis_mappings):
                self.status("坐标方向设置已保存并生效")
            else:
                self.status("坐标方向设置已生效，但配置文件保存失败")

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

    def save_centroids_for_serials(self, result: PairResult) -> None:
        """按相机序列号保存质心配置（对应 cpp:794-809）。

        只保存有序列号且本帧有效的光斑；``time`` 仅记录在内存，不写入文件。

        Args:
            result: 刚完成标定的配对结果。
        """
        records: dict[str, CentroidRecord] = {}
        self._storage.load_centroid_config(records)
        timestamp = datetime.now().isoformat()
        for spot in (result.a, result.b):
            serial = getattr(spot, "serial", "")
            image = spot.image
            if not serial or not spot.valid or image is None:
                continue
            records[serial] = CentroidRecord(
                centroid=spot.centroid,
                size=(int(image.shape[1]), int(image.shape[0])),
                time=timestamp,
            )
        if not self._storage.save_centroid_config(records):
            self.status("质心配置保存失败")

    def load_calibration(self) -> None:
        if self._single_camera:
            # 单相机没有 A/B 质心文件语义，等首帧按相机序列号回填。
            self._has_calibration = False
            self.status("单相机模式将在采集后按序列号加载质心配置")
            return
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
            self.request_loop_stop()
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
        single_mode = self._single_camera
        valid_b = result.b.valid or single_mode
        if self._calibrate_next and result.a.valid and valid_b:
            self._reference_a = result.a.centroid
            if not single_mode and result.b.valid:
                self._reference_b = result.b.centroid
            self._has_calibration = True
            self._calibrate_next = False
            self.request_loop_stop()
            # 本项目刻意保留单相机可用：storage 在 single_camera=True 时把 B 行写成
            # A 的值（见 storage.py 模块 docstring），因此两种模式都落 Centroid.txt。
            self.save_calibration()
            self.save_centroids_for_serials(result)
            logger.debug(
                "质心标定完成 group={} single_camera={}",
                result.group,
                single_mode,
            )
            self.status("单相机质心标定完成" if single_mode else "双相机质心标定完成")

        # 首帧到达时按相机序列号回填质心配置（单相机模式的主要标定来源）。
        serial = getattr(result.a, "serial", "")
        if not self._has_calibration and not self._config_loaded and serial:
            self._config_loaded = True
            records: dict[str, CentroidRecord] = {}
            if self._storage.load_centroid_config(records):
                record = records.get(serial)
                image = result.a.image
                if (
                    record is not None
                    and image is not None
                    and record.size == (int(image.shape[1]), int(image.shape[0]))
                ):
                    self._reference_a = record.centroid
                    self._has_calibration = True
                    self.status(f"已加载相机 {serial} 的质心配置")

        self._update_values(result)
        # 本项目刻意保留单相机可用（见 AGENTS.md 的刻意差异）：单相机时 B 帧由 A
        # 复制而来，不能套用「B 位移 − A 位移」公式，改为 A 相对自身参考的漂移。
        if single_mode:
            valid = result.a.valid and self._has_calibration
            displacement = DisplacementError(
                valid=valid,
                error=(
                    (
                        result.a.centroid[0] - self._reference_a[0],
                        result.a.centroid[1] - self._reference_a[1],
                    )
                    if valid
                    else (0.0, 0.0)
                ),
            )
        else:
            displacement = compute_spot_displacement(
                result.a,
                result.b,
                self._reference_a,
                self._reference_b,
                self._has_calibration,
            )
        if displacement.valid:
            error = displacement.error
            self._delta[0].setText("Δx：%.2f px" % error[0])
            self._delta[1].setText("Δy：%.2f px" % error[1])
            self._curves[0].add(error[0])
            self._curves[1].add(error[1])
        else:
            error = displacement.error
            self._delta[0].setText("Δx：—")
            self._delta[1].setText("Δy：—")
            # 无效帧（单相机/光斑丢失/未标定）在曲线上留断点，不补零、不伪造数据。
            self._curves[0].addGap()
            self._curves[1].addGap()
            if self._closed_loop:
                self.status("光斑丢失：跳过本组控制，快反保持当前指令")

        if self._position_file is not None and self._position_file.isOpen():
            line = "%d %f %f %f %f %f %f %d\n" % (
                result.group,
                result.a.centroid[0],
                result.a.centroid[1],
                result.b.centroid[0],
                result.b.centroid[1],
                error[0] if displacement.valid else 0.0,
                error[1] if displacement.valid else 0.0,
                1 if displacement.valid else 0,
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
        for k in range(2):
            self._images[k].set_frame(
                spots[k],
                QPointF(refs[k][0], refs[k][1]),
                self._has_calibration,
                result.processing_fps,
                axis_mapping=self._axis_mappings[k],
            )
            if k == 1 and result.b.image is None:
                # B 无帧（单相机）时清空 B 行读数，避免残留上一台相机的数值。
                for row in range(3):
                    for axis in (0, 1):
                        self._table[1][row][axis].setValue(0)
                continue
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
        """状态栏文本 + 按措辞推断严重程度（仅影响配色，文案不变）。"""
        self._status_label.setText(message)
        hard_errors = ("失败", "错误", "异常", "超时", "未应用", "无法", "未连接", "非法")
        cautions = ("请", "正在", "停止", "未", "等待")
        severity = "normal"
        if any(word in message for word in hard_errors):
            severity = "error"
        elif any(word in message for word in cautions):
            severity = "warning"
        elif "已" in message:
            severity = "success"
        if self._status_label.property("severity") != severity:
            self._status_label.setProperty("severity", severity)
            _repolish(self._status_label)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._shutdown()
        super().closeEvent(event)

    def shutdown(self) -> None:
        """公开清理入口（测试与嵌入场景可在 close 之外显式调用）。"""
        self._shutdown()

    def _shutdown(self) -> None:
        logger.debug("窗口关闭清理开始")
        self._exposure_readback_timer.stop()
        self._exposure_generation += 1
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
