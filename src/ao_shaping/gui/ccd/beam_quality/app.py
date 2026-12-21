"""光束质量分析主窗口 (PySide6 + QtCharts)。

布局:

* 左: 控制面板 (源选择 / cam_id / 打开关闭 / 曝光 (手动 + 自动) / 多帧平均 / 快照);
* 中: 视频 (上) + X/Y 剖面 (下), 竖向 ``QSplitter``;
* 右: 最大亮度趋势图 (主视图, 时间窗可切换)。

线程与背压: 帧由源在 SDK/仿真线程里推进容量 1 的信箱, UI 线程用 30 Hz
``QTimer`` 取"最新一帧" —— 处理不过来时丢中间帧而不是排队, 因此显示延迟有界。
分析在 UI 线程同步执行 (单帧 ~10 ms; 超过 1080p 的画面先 2x2 binning 再分析,
计算量降为 1/4, 坐标再用 ``FrameMetrics.rescaled(2.0)`` 还原)。
生命周期操作 (打开/关闭/改曝光) 是相机硬件的秒级阻塞 (大恒打开 ~0.6-3.6 s,
MiiCam 打开 ~10-16 s、改曝光 ~10 s), 一律下放到单线程 ``QThreadPool`` 串行执行,
UI 保持响应, 忙碌期间按钮禁用。

自动曝光是同一条通道上的闭环: 每 ``AUTO_EXPOSURE_INTERVAL_MS`` 取最新一帧原始画面
(不是多帧平均 —— 平均窗口里可能还是上一次曝光下的帧) 的一个统计量, 与目标灰度比较
后把曝光往目标推一步; 走的仍是 ``apply_exposure`` 这条后台作业, 因此不会阻塞 UI,
也不会和手动改曝光打架 (自动模式下手动曝光控件禁用)。

多帧平均 (1~10 帧) 只作用于显示与特征计算: 曝光一变就清空窗口, 免得把两个曝光下
的画面平均成一个不代表任何时刻的亮度。
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger
from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QFontDatabase, QIcon, QImage
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ao_shaping.drivers.ccd.common import full_scale
from ao_shaping.drivers.ccd.dark_frames import (
    delete_dark_capture,
    list_dark_serials,
    load_dark_frames,
    save_dark_capture,
)
from ao_shaping.gui.ccd.beam_quality.analyzer import (
    CENTER_METHODS,
    CENTER_SPREAD_TOLERANCE_PX,
    DEFAULT_CENTER_METHOD,
    FrameMetrics,
    analyze_frame,
    apply_orientation,
    bin_2x2,
)
from ao_shaping.gui.ccd.beam_quality.exposure_control import (
    AUTO_STATISTIC_KEYS,
    AUTO_STATISTICS,
    DEFAULT_TARGETS,
    FrameAverage,
    frame_statistic,
    is_converged,
    next_exposure,
    target_counts,
)
from ao_shaping.gui.ccd.beam_quality.frame_source import (
    FALLBACK_EXPOSURE_RANGE_MS,
    FrameSource,
    CameraFrameSource,
    SimBeamSource,
)
from ao_shaping.gui.ccd.beam_quality.profile_widget import ProfileWidget
from ao_shaping.gui.ccd.beam_quality.trend_buffer import TrendBuffer
from ao_shaping.gui.ccd.beam_quality.trend_widget import TrendWidget
from ao_shaping.gui.common.video_processing import to_uint8
from ao_shaping.gui.common.video_widget import VideoWidget
from ao_shaping.gui.dual_spot_fsm.roi_constraints import (
    RoiConstraintSet,
    RoiValues,
    valid as valid_roi,
)
from ao_shaping.utils.image.center_preference import (
    set_center_method,
    set_opened_camera,
)
from ao_shaping.utils.io import paths
from ao_shaping.utils.io.file import ROOT_DIR

# 源类型: (显示名, 内部键)
SOURCE_KINDS: tuple[tuple[str, str], ...] = (
    ("Daheng", "daheng"),
    ("MiiCam", "miicam"),
    ("仿真源 (离线)", "sim"),
)

#: 打开源之前的曝光控件占位值 (打开后按设备真实量程刷新, 关闭后恢复)
DEFAULT_EXPOSURE_MS = 20.0

#: 次要说明统一灰度 (与左栏既有提示色一致): 说明文字不抢读数的注意力
MUTED_STYLE = "color: #808088;"

#: 读数尚未产生时的占位符 —— 只占一个字符, 不再写 "分辨率: --" 这样的整行流水账
INFO_PLACEHOLDER = "—"

#: 左栏 "信息" 组的读数行: (键, 行首说明)。说明列由网格的左列承载, 数值列对齐。
INFO_ROWS: tuple[tuple[str, str], ...] = (
    ("resolution", "分辨率"),
    ("exposure", "曝光"),
    ("fps", "源帧率"),
    ("dropped", "丢弃帧"),
    ("center_spread", "四法定心差"),
)

CENTER_SPREAD_TOOLTIP = (
    "四种定心口径的最大两两欧氏距离。容差来源：2026-11-23 四法对账，"
    "两两最大差 3.0 px 恰等于既定容差，且 ellipse_centre_usable。"
)

#: "分析口径" 说明: 常驻四行文字会挤掉读数, 改挂在 ⓘ 图标的 tooltip /
#: accessibleDescription 上 (物理口径与页面边界仍需可查, 见
#: tests/ao_shaping/gui/ccd/test_beam_quality.py 中对应断言)。
SCOPE_HINT_TEXT = (
    "分析口径: 半高阈值包围椭圆 (二阶矩); >1080p 先 2x2 binning; 画面方向 (交换 X/Y、镜像) 先于分析\n"
    "饱和占比按帧的生效满量程统计 (在合并前的原生帧上统计; MONO12 为 4095; 帧未带位深注记时回退 dtype)\n"
    "物理预测与任意形状整形: 迁移学习闭环整形页"
)

ANALYSIS_MAX_WIDTH = 1920
ANALYSIS_MAX_HEIGHT = 1080


class _JobSignals(QObject):
    """QRunnable 无法自带信号, 用伴随 QObject 桥接完成事件。"""

    # (ok, result_or_error); 经 Qt 队列连接回到 UI 线程
    done = Signal(bool, object)


class _Job(QRunnable):
    """把阻塞调用 (相机 open/stop/改曝光) 挪出 UI 线程。

    MiiCam 的硬件操作是实验系统秒级阻塞 (open ~16s, 改曝光 ~10s),
    同步调在 UI 线程会把整个窗口冻住 (2026-10-31 实验系统实测)。
    """

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn
        self.signals = _JobSignals()

    def run(self) -> None:
        try:
            self.signals.done.emit(True, self._fn())
        except Exception as exc:  # policy: 结果统一回 UI 线程处理, 工作线程不碰界面
            self.signals.done.emit(False, exc)


class BeamQualityApp(QMainWindow):
    """光束质量分析主窗口。"""

    POLL_INTERVAL_MS = 33  # ~30 Hz 取帧
    HIDDEN_POLL_INTERVAL_MS = 1000  # 隐藏页 1 Hz 保底采样: 维持趋势连续性, 不烧 UI 线程
    TREND_INTERVAL_MS = 200  # ~5 Hz 重绘趋势
    TREND_SAMPLE_INTERVAL_S = 0.1  # 趋势采样 10 Hz (3600 点 ≈ 6 min)
    TREND_MAXLEN = 7200
    AUTO_EXPOSURE_INTERVAL_MS = 1200  # 自动曝光闭环周期 (改一次曝光 ~1s)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("光束质量分析")
        _icon = ROOT_DIR / "camera_rotate.ico"
        if _icon.exists():
            self.setWindowIcon(QIcon(str(_icon)))
        self.resize(1480, 900)

        self._source: FrameSource | None = None
        self._buffer = TrendBuffer(maxlen=self.TREND_MAXLEN)
        self._last_frame: np.ndarray | None = None
        #: 最新一帧的采集时刻 (源侧 monotonic 时钟), 自动曝光用它判断反馈是否够新
        self._last_frame_ts = 0.0
        #: 最近一次改曝光完成的时刻; 早于它的帧仍属旧曝光, 不能当闭环反馈
        self._exposure_applied_at = 0.0
        #: 最近一次喂给分析/显示的画面 (多帧平均后的; 1 帧模式下与 _last_frame 同一引用)
        self._last_view: np.ndarray | None = None
        self._averager = FrameAverage(1)
        self._auto_exposure = False
        #: 自动曝光最近一步的说明 (信息栏显示, 状态栏留给硬件操作的即时反馈)
        self._auto_hint = ""
        self._last_metrics: FrameMetrics | None = None
        #: 中心计算方法键 (见 analyzer.CENTER_METHODS); 变更后重析当前帧
        self._center_method = DEFAULT_CENTER_METHOD
        #: 画面方向纠正 (交换 X/Y、沿两轴镜像)。变换在分析之前做, 所以读数里的
        #: ``cx`` / ``cy`` 与剖面的 X / Y 还是按操作员看到的画面解释。
        self._swap_xy = False
        self._mirror_x = False
        self._mirror_y = False
        self._last_append_ts = 0.0
        self._processed = 0
        self._ui_fps = 0.0
        self._ui_fps_count = 0
        self._ui_fps_since = time.monotonic()
        #: 页面是否被外壳当前显示。切到整形页后停重绘, 只保留 1 Hz 趋势采样。
        self._render_active = True

        # 阻塞型硬件操作 (open/close/改曝光) 串行下到这个单线程池,
        # UI 线程只收发结果; _busy 期间相关按钮禁用, 防止并发操作同一相机。
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._busy = False
        # 在飞任务的强引用 —— QRunnable autoDelete 后 Python 侧信号对象若被
        # GC, 排队中的 done 信号会被 Qt 随发送者一并丢弃, 任务"永远不完成"。
        self._jobs: set[_Job] = set()

        self._build_ui()
        self._set_controls_enabled(True)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(self.POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self._on_poll)

        self._trend_timer = QTimer(self)
        self._trend_timer.setInterval(self.TREND_INTERVAL_MS)
        self._trend_timer.timeout.connect(self._on_trend_tick)

        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(self.AUTO_EXPOSURE_INTERVAL_MS)
        self._auto_timer.timeout.connect(self._on_auto_exposure_tick)

    # -------------------------------------------------------------- 可见性门控
    def set_render_active(self, active: bool) -> None:
        """切页/隐藏时降本: 分析从 30 Hz 降到 1 Hz, 停重绘与趋势刷新。

        外壳用 ``QStackedWidget`` 切页, 非当前页只被 ``hide()``, QTimer 照常触发;
        不显式降频的话, 操作员在整形页操作时页 0 仍在 UI 线程满速分析/重绘。
        隐藏页仍以 1 Hz 分析并写入趋势缓冲, 保住趋势连续性; 不更新视频/剖面/读数。
        恢复时补一次趋势刷新, 避免回到页 0 看到停更前的旧图。
        """
        want = bool(active)
        if want == self._render_active:
            return
        self._render_active = want
        self._poll_timer.setInterval(
            self.POLL_INTERVAL_MS if want else self.HIDDEN_POLL_INTERVAL_MS
        )
        if self._source is None:
            return
        if want:
            self._poll_timer.start()
            self._trend_timer.start()
            if self._auto_exposure and not self._busy:
                self._auto_timer.start()
            self._on_trend_tick()
        else:
            self._trend_timer.stop()
            self._auto_timer.stop()

    def hideEvent(self, event) -> None:
        self.set_render_active(False)
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        self.set_render_active(True)
        super().showEvent(event)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget(self)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        self._left_scroll = self._build_controls_scroll()
        outer.addWidget(self._left_scroll, 0)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self._video = VideoWidget(show_toolbar=True)
        self._profile = ProfileWidget()
        splitter.addWidget(self._video)
        splitter.addWidget(self._profile)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([560, 340])
        outer.addWidget(splitter, 1)

        self._trend = TrendWidget(self._buffer)
        self._trend.setMinimumWidth(430)
        outer.addWidget(self._trend, 0)

        self.setCentralWidget(central)

        self._stats_label = QLabel("已处理 0 帧 · UI — fps")
        self._stats_label.setToolTip("画面流是否正常就看这两个数: 帧数在涨才是真在出帧")
        self.statusBar().addPermanentWidget(self._stats_label)

    def _build_controls(self) -> QWidget:
        # 版面纪律: 组标题就是该组的字段名, 组内控件靠自身单位后缀 / 选项文字说明
        # 自己 —— 不再加 "类型" / "方法" / "平均帧数" 这类与标题重复的行标签;
        # 需要长期解释的内容 (为什么 / 代价是什么) 放 tooltip, 不占版面。
        panel = QWidget()
        panel.setFixedWidth(250)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        source_box = QGroupBox("相机源")
        form = QFormLayout(source_box)
        self._source_combo = QComboBox()
        for label, _key in SOURCE_KINDS:
            self._source_combo.addItem(label)
        self._source_combo.setToolTip(
            "信号源: 真实相机, 或不需要硬件的离线仿真源 (下拉项本身即类型说明)"
        )
        self._source_combo.setAccessibleName("信号源类型")
        self._cam_id_spin = QSpinBox()
        self._cam_id_spin.setRange(0, 15)
        self._cam_id_spin.setValue(0)
        self._cam_id_spin.setToolTip(
            "同型号多台相机时的设备序号: 驱动按下标取 dev_info_list"
        )
        form.addRow(self._source_combo)
        form.addRow("cam_id", self._cam_id_spin)

        # 采集设置: 一级菜单挂 QToolButton, 开窗大小做成二级子菜单。
        # 仅"相机关闭且非忙碌"时可配置 (由 _set_controls_enabled 统一门控)。
        # 关闭态无法查询设备 [min,max,inc], 保守校验整数范围 (inc=1),
        # 应用后由驱动回读生效值并在状态栏报告 —— 请求值绝不当生效值。
        self._capture_btn = QToolButton()
        self._capture_btn.setText("采集设置")
        self._capture_btn.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self._capture_btn.setToolTip(
            "开窗大小等采集参数; 仅相机关闭时可修改。设备真实 [min,max,inc] 只有"
            "打开后才能回读, 这里按保守整数范围校验, 打开后以设备回读值为准"
        )
        self._capture_menu = QMenu(self._capture_btn)
        self._capture_btn.setMenu(self._capture_menu)
        self._window_menu = self._capture_menu.addMenu("开窗大小")

        roi_widget = QWidget()
        roi_form = QFormLayout(roi_widget)
        roi_form.setContentsMargins(8, 6, 8, 6)
        self._roi_enable = QCheckBox("启用开窗 (关闭则全幅)")
        self._roi_enable.setToolTip(
            "勾选后按下面的尺寸/偏移打开相机; 不勾选则保持设备现有开窗"
        )
        roi_form.addRow(self._roi_enable)

        conservative = RoiConstraintSet.conservative()
        self._roi_width_spin = QSpinBox()
        self._roi_width_spin.setRange(
            conservative.width.min, conservative.width.max
        )
        self._roi_height_spin = QSpinBox()
        self._roi_height_spin.setRange(
            conservative.height.min, conservative.height.max
        )
        self._roi_offset_x_spin = QSpinBox()
        self._roi_offset_x_spin.setRange(
            conservative.offset_x.min, conservative.offset_x.max
        )
        self._roi_offset_y_spin = QSpinBox()
        self._roi_offset_y_spin.setRange(
            conservative.offset_y.min, conservative.offset_y.max
        )
        self._roi_width_spin.setValue(640)
        self._roi_height_spin.setValue(480)
        roi_form.addRow("宽度 px", self._roi_width_spin)
        roi_form.addRow("高度 px", self._roi_height_spin)
        roi_form.addRow("偏移 X", self._roi_offset_x_spin)
        roi_form.addRow("偏移 Y", self._roi_offset_y_spin)
        roi_hint = QLabel(
            "整数像素; 打开后设备可能按真实 inc 对齐, 实际值见状态栏"
        )
        roi_hint.setStyleSheet(MUTED_STYLE)
        roi_hint.setWordWrap(True)
        roi_form.addRow(roi_hint)

        roi_action = QWidgetAction(self._window_menu)
        roi_action.setDefaultWidget(roi_widget)
        self._window_menu.addAction(roi_action)
        form.addRow(self._capture_btn)
        layout.addWidget(source_box)

        self._open_btn = QPushButton("打开")
        self._close_btn = QPushButton("关闭")
        self._close_btn.setEnabled(False)
        row = QHBoxLayout()
        row.addWidget(self._open_btn)
        row.addWidget(self._close_btn)
        layout.addLayout(row)

        exposure_box = QGroupBox("曝光")
        exposure_layout = QVBoxLayout(exposure_box)
        exposure_layout.setSpacing(6)
        exposure_row = QHBoxLayout()
        exposure_row.setSpacing(4)
        self._exposure_spin = QDoubleSpinBox()
        self._exposure_spin.setRange(*FALLBACK_EXPOSURE_RANGE_MS)
        self._exposure_spin.setDecimals(3)
        self._exposure_spin.setSingleStep(1.0)
        self._exposure_spin.setValue(DEFAULT_EXPOSURE_MS)
        self._exposure_spin.setSuffix(" ms")
        exposure_row.addWidget(self._exposure_spin, 1)
        # "应用" 只作用于左边这个数: 对勾图标放进同一行, 不再单占一行文字按钮
        self._apply_btn = QPushButton()
        self._apply_btn.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton)
        )
        self._apply_btn.setToolTip(
            "把左侧曝光值写给当前源 (MiiCam 要重启拉流, 约 10 s)"
        )
        self._apply_btn.setAccessibleName("应用曝光")
        self._apply_btn.setFixedSize(30, 30)
        exposure_row.addWidget(self._apply_btn, 0)
        exposure_layout.addLayout(exposure_row)

        auto_row = QHBoxLayout()
        auto_row.setSpacing(4)
        self._auto_check = QCheckBox("自动曝光")
        self._auto_check.setToolTip(
            "闭环调整曝光时间, 使右侧选中的统计量逼近目标灰度"
        )
        auto_row.addWidget(self._auto_check, 0)
        self._auto_stat_combo = QComboBox()
        for label, _key in AUTO_STATISTICS:
            self._auto_stat_combo.addItem(label)
        auto_row.addWidget(self._auto_stat_combo, 1)
        exposure_layout.addLayout(auto_row)

        target_form = QFormLayout()
        target_form.setContentsMargins(0, 0, 0, 0)
        self._auto_target_spin = QDoubleSpinBox()
        self._auto_target_spin.setRange(1.0, 255.0)
        self._auto_target_spin.setDecimals(1)
        self._auto_target_spin.setSingleStep(5.0)
        self._auto_target_spin.setValue(DEFAULT_TARGETS[AUTO_STATISTIC_KEYS[0]])
        self._auto_target_spin.setToolTip(
            "自动曝光闭环的目标值 (MONO8 灰度 0-255); 按当前帧生效满量程自动换算"
        )
        target_form.addRow("目标灰度", self._auto_target_spin)
        exposure_layout.addLayout(target_form)
        layout.addWidget(exposure_box)

        average_box = QGroupBox("多帧平均")
        average_layout = QVBoxLayout(average_box)
        self._avg_spin = QSpinBox()
        self._avg_spin.setRange(1, 10)
        self._avg_spin.setValue(1)
        self._avg_spin.setSuffix(" 帧")
        # 原先常驻的两行代价说明并入 tooltip: 它只在调这个数时需要, 不是读数
        self._avg_spin.setToolTip(
            "特征计算前先对最近 N 帧求平均: 1 = 不平均; "
            "帧数越多噪声越低, UI 帧率随之下降"
        )
        average_layout.addWidget(self._avg_spin)
        layout.addWidget(average_box)

        calc_box = QGroupBox("中心计算")
        calc_layout = QVBoxLayout(calc_box)
        self._center_method_combo = QComboBox()
        for key, label in CENTER_METHODS:
            self._center_method_combo.addItem(label, userData=key)
        self._center_method_combo.setCurrentIndex(
            next(
                i
                for i, (key, _label) in enumerate(CENTER_METHODS)
                if key == DEFAULT_CENTER_METHOD
            )
        )
        self._center_method_combo.setToolTip(
            "过中心剖面与十字准线所用的 (cx, cy) 按所选口径计算"
        )
        self._center_method_combo.currentIndexChanged.connect(
            self._on_center_method_changed
        )
        calc_layout.addWidget(self._center_method_combo)
        layout.addWidget(calc_box)

        # 画面方向: 相机倒装 / 转了 90° 时在这里纠正。一行三个勾选框, 与
        # 中心计算同属"读数按什么口径算", 所以紧挨着它; 变换在分析之前做,
        # 读数与剖面的 X / Y 都按纠正后的画面解释。
        orient_box = QGroupBox("画面方向")
        orient_layout = QHBoxLayout(orient_box)
        orient_layout.setSpacing(6)
        self._swap_xy_check = QCheckBox("交换 X/Y")
        self._mirror_x_check = QCheckBox("X 镜像")
        self._mirror_y_check = QCheckBox("Y 镜像")
        orient_tip = (
            "在分析之前重排画面, 让读数与操作员看到的方向一致; 顺序为"
            "先交换 X/Y, 再对结果做 X / Y 镜像。只影响本页面显示与计算, "
            "不改相机驱动, 也不改快照存下的原始帧"
        )
        for check in (
            self._swap_xy_check,
            self._mirror_x_check,
            self._mirror_y_check,
        ):
            check.setToolTip(orient_tip)
            orient_layout.addWidget(check)
        self._swap_xy_check.setAccessibleName("交换 X/Y 轴")
        self._mirror_x_check.setAccessibleName("X 轴镜像")
        self._mirror_y_check.setAccessibleName("Y 轴镜像")
        self._swap_xy_check.toggled.connect(self._on_orientation_changed)
        self._mirror_x_check.toggled.connect(self._on_orientation_changed)
        self._mirror_y_check.toggled.connect(self._on_orientation_changed)
        layout.addWidget(orient_box)

        # 快照与 "分析口径" 共用一行: 说明收进 ⓘ; 点击或按空格也能打开,
        # 不让重要口径只依赖鼠标悬停。
        hint_row = QHBoxLayout()
        hint_row.setSpacing(4)
        self._snapshot_btn = QPushButton("快照")
        self._snapshot_btn.setToolTip("把最近一帧原始画面存成 PNG (不含叠加层)")
        self._snapshot_btn.setAccessibleName("保存快照 PNG")
        hint_row.addWidget(self._snapshot_btn, 1)
        self._scope_hint = QToolButton()
        self._scope_hint.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation)
        )
        self._scope_hint.setAutoRaise(True)
        self._scope_hint.setToolTip(SCOPE_HINT_TEXT)
        self._scope_hint.setToolTipDuration(15000)
        self._scope_hint.setAccessibleName("分析口径")
        self._scope_hint.setAccessibleDescription(SCOPE_HINT_TEXT)
        hint_row.addWidget(self._scope_hint, 0)
        layout.addLayout(hint_row)

        info_box = QGroupBox("信息")
        info_layout = QVBoxLayout(info_box)
        info_layout.setSpacing(4)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(2)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        #: 读数数值列 (键 -> QLabel); 说明列是静态文字, 由网格左列承载对齐
        self._info_values: dict[str, QLabel] = {}
        for info_row, (key, caption) in enumerate(INFO_ROWS):
            cap = QLabel(caption)
            cap.setStyleSheet(MUTED_STYLE)
            cap.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            value = QLabel(INFO_PLACEHOLDER)
            if key == "center_spread":
                value.setToolTip(CENTER_SPREAD_TOOLTIP)
            value.setFont(mono)
            value.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            grid.addWidget(cap, info_row, 0)
            grid.addWidget(value, info_row, 1)
            self._info_values[key] = value
        grid.setColumnStretch(1, 1)
        info_layout.addLayout(grid)
        # 补充说明行 (多帧平均进度 / 自动曝光闭环说明): 没有内容时整行收起,
        # 不再像原先那样用 "--" 占位撑着。
        self._info_label = QLabel("")
        self._info_label.setWordWrap(True)
        self._info_label.setStyleSheet(MUTED_STYLE)
        self._info_label.setVisible(False)
        info_layout.addWidget(self._info_label)
        layout.addWidget(info_box)
        layout.addStretch(1)

        self._open_btn.clicked.connect(self.open_source)
        self._close_btn.clicked.connect(self.close_source)
        self._apply_btn.clicked.connect(self.apply_exposure)
        self._auto_check.toggled.connect(self._set_auto_exposure)
        self._auto_stat_combo.currentIndexChanged.connect(self._on_auto_stat_changed)
        self._avg_spin.valueChanged.connect(self._on_average_changed)
        self._snapshot_btn.clicked.connect(self.save_snapshot)
        self._scope_hint.clicked.connect(self._show_scope_help)
        return panel

    def _show_scope_help(self) -> None:
        """显示完整分析口径; 点击与键盘激活走同一个入口。"""
        QMessageBox.information(self, "分析口径", SCOPE_HINT_TEXT)

    def _build_controls_scroll(self) -> QScrollArea:
        """把控制面板装进竖向滚动区 (左栏)。

        # policy: 左栏控制项只增不减 (自动曝光 / 多帧平均 / 信息读数), 窗口不够高时
        面板必须能滚动, 否则最下面的 信息 组会被窗口底边直接裁掉。
        滚动区宽度 = 面板宽度 + 竖向滚动条宽度: 滚动条出现时内容不被横向挤窄;
        横向滚动条关闭, 无边框且背景透明, 外观与直接把面板放进布局时一致。
        """
        panel = self._build_controls()
        area = QScrollArea()
        area.setWidget(panel)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # 让键盘用户能把焦点放到滚动区, 再用 PageUp/PageDown 查看完整控制面板。
        area.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        area.setAccessibleName("光束质量控制")
        bar_width = area.style().pixelMetric(
            QStyle.PixelMetric.PM_ScrollBarExtent, None, area
        )
        area.setFixedWidth(panel.minimumWidth() + bar_width)
        # 滚动区与视口都不画自己的底色, 否则会露出 QScrollArea 默认的 Base 色块
        area.setStyleSheet("QScrollArea { background: transparent; }")
        area.viewport().setAutoFillBackground(False)
        return area

    # -------------------------------------------------------------- 源控制
    def _set_controls_enabled(self, enabled: bool) -> None:
        """按"是否忙碌 + 是否有源 + 是否自动曝光"刷新控件可用态。"""
        has_source = self._source is not None
        manual_exposure = enabled and has_source and not self._auto_exposure
        self._open_btn.setEnabled(enabled and not has_source)
        self._close_btn.setEnabled(enabled and has_source)
        self._apply_btn.setEnabled(manual_exposure)
        self._exposure_spin.setEnabled(manual_exposure)
        self._auto_check.setEnabled(enabled and has_source)
        self._auto_stat_combo.setEnabled(enabled and has_source)
        self._auto_target_spin.setEnabled(enabled and has_source)
        self._avg_spin.setEnabled(enabled)
        # 只有真正收到一帧后才允许保存, 避免空状态按钮点了才报"还没有画面"。
        self._snapshot_btn.setEnabled(
            enabled and has_source and self._last_frame is not None
        )
        self._source_combo.setEnabled(enabled and not has_source)
        self._cam_id_spin.setEnabled(enabled and not has_source)
        # 采集设置 (开窗大小) 只在相机关闭且非忙碌时可配置
        self._capture_btn.setEnabled(enabled and not has_source)

    def _sync_exposure_range(self, source: FrameSource) -> None:
        """按源的设备真实量程刷新曝光控件, 并把值同步到当前生效曝光。"""
        lo, hi = source.exposure_range_ms
        self._exposure_spin.setRange(float(lo), float(hi))
        self._exposure_spin.setValue(float(source.exposure_ms))

    def _reset_exposure_range(self) -> None:
        """源关闭后把曝光控件退回占位量程与默认值。"""
        self._exposure_spin.setRange(*FALLBACK_EXPOSURE_RANGE_MS)
        self._exposure_spin.setValue(DEFAULT_EXPOSURE_MS)

    def _start_job(self, label: str, fn, on_done) -> bool:
        """把阻塞硬件操作下放到单线程池串行执行; 完成回调在 UI 线程。

        忙碌期间拒绝新任务 (按钮已禁用, 这里是第二道闸)。
        """
        if self._busy:
            self.statusBar().showMessage("正忙, 请稍候…", 3000)
            return False
        self._busy = True
        self._set_controls_enabled(False)
        self.statusBar().showMessage(label)
        job = _Job(fn)
        job.setAutoDelete(False)
        self._jobs.add(job)

        def _finish(ok: bool, payload: object) -> None:
            self._jobs.discard(job)
            self._busy = False
            self._set_controls_enabled(True)
            on_done(ok, payload)

        job.signals.done.connect(_finish)
        self._pool.start(job)
        return True

    def open_source(self) -> None:
        """按当前选择启动帧源 (相机硬件打开秒级阻塞, 后台线程执行)。"""
        if self._source is not None or self._busy:
            return
        index = self._source_combo.currentIndex()
        kind = SOURCE_KINDS[index][1] if 0 <= index < len(SOURCE_KINDS) else "daheng"
        exposure = float(self._exposure_spin.value())
        cam_id = int(self._cam_id_spin.value())

        # 开窗: 仅勾选时注入; 关闭态无设备约束可查, 用保守整数网格拒绝非法值,
        # 不截断、不静默 (非法直接拒绝打开并在状态栏给出原因)。
        window_size: tuple[int, int] | None = None
        window_center: tuple[int, int] | None = None
        roi_requested = self._roi_enable.isChecked()
        if roi_requested:
            roi = RoiValues(
                width=int(self._roi_width_spin.value()),
                height=int(self._roi_height_spin.value()),
                offset_x=int(self._roi_offset_x_spin.value()),
                offset_y=int(self._roi_offset_y_spin.value()),
            )
            errors: list[str] = []
            if not valid_roi(roi, RoiConstraintSet.conservative(), errors):
                self.statusBar().showMessage(
                    f"开窗参数非法: {'；'.join(errors)}", 8000
                )
                return
            # 驱动 reset_window 的中心 = offset + size//2, 与 get_window 约定互逆
            window_size = (roi.width, roi.height)
            window_center = (
                roi.offset_x + roi.width // 2,
                roi.offset_y + roi.height // 2,
            )

        def _work() -> FrameSource:
            source: FrameSource
            if kind == "sim":
                source = SimBeamSource(
                    exposure_ms=exposure,
                    width=window_size[0] if window_size else 640,
                    height=window_size[1] if window_size else 480,
                )
            else:
                source = CameraFrameSource(
                    camera_type=kind,
                    cam_id=cam_id,
                    exposure_ms=exposure,
                    window_size=window_size,
                    window_center=window_center,
                )
            source.start()
            return source

        def _done(ok: bool, payload: object) -> None:
            if not ok:
                # policy: 设备打不开是可预期状态 (未接相机/被占用), 状态栏报错, 不弹模态框
                logger.opt(exception=payload).error("打开帧源失败")
                self.statusBar().showMessage(f"打开失败: {payload}", 8000)
                return
            source = payload
            self._source = source
            self._last_append_ts = 0.0
            self._last_frame = None
            self._last_frame_ts = 0.0
            self._last_view = None
            self._averager.reset()
            self._poll_timer.start()  # interval 已按 _render_active 设好 (隐藏页 1 Hz)
            if self._render_active:
                self._trend_timer.start()
                if self._auto_exposure:
                    self._auto_timer.start()
            self._set_controls_enabled(True)
            # 打开后把曝光控件换成该设备的真实量程 (占位量程只用于打开前)
            self._sync_exposure_range(source)
            # 交接给整形链路: 操作员实际打开的帧源优先于任何默认
            set_opened_camera(kind, cam_id)
            window_note = ""
            if roi_requested:
                applied = getattr(source, "applied_window", None)
                if applied is not None:
                    (_aw, _ah), (_acx, _acy) = applied
                    window_note = (
                        f" | 生效开窗 {_aw}×{_ah} "
                        f"(中心 {_acx},{_acy})"
                    )
                else:
                    window_note = " | 开窗已请求, 设备未回读生效值"
            self.statusBar().showMessage(
                f"已启动 {SOURCE_KINDS[index][0]} (曝光 {source.exposure_ms:.3f} ms)"
                f"{window_note}",
                5000,
            )

        self._start_job(f"正在打开 {SOURCE_KINDS[index][0]}…", _work, _done)

    def close_source(self) -> None:
        """停止帧源并清画面 (停相机秒级阻塞, 后台执行); 可重复调用。"""
        if self._busy:
            return
        self._poll_timer.stop()
        self._trend_timer.stop()
        self._auto_timer.stop()
        source = self._source
        self._source = None
        self._last_frame = None
        self._last_frame_ts = 0.0
        self._last_view = None
        self._averager.reset()
        self._video.clear()
        self._profile.clear()
        self._reset_info()
        self._set_controls_enabled(True)
        # 源已摘掉, 曝光控件退回打开前的占位量程与默认值
        self._reset_exposure_range()
        if source is None:
            self.statusBar().showMessage("已关闭", 3000)
            return

        def _work() -> None:
            source.stop()

        def _done(ok: bool, payload: object) -> None:
            if not ok:
                # 界面已经断开, 但设备可能仍未释放; 不能用"已关闭"掩盖这一差别。
                logger.opt(exception=payload).warning("停止帧源失败")
                self.statusBar().showMessage(
                    f"界面已断开, 但停止帧源失败: {payload}。请检查设备状态", 10000
                )
                return
            self.statusBar().showMessage("已关闭", 3000)

        self._start_job("正在关闭…", _work, _done)

    def apply_exposure(self) -> None:
        """把界面上的曝光值写给当前源 (MiiCam 重启拉流实验系统 ~10s, 后台执行)。"""
        source = self._source
        if source is None:
            self.statusBar().showMessage("先打开帧源再改曝光", 4000)
            return
        request = float(self._exposure_spin.value())

        def _work() -> float:
            return source.set_exposure_ms(request)

        def _done(ok: bool, payload: object) -> None:
            if not ok:
                # policy: 改曝光失败时设备状态未知, 状态栏报错并提示重新打开, 不弹模态框
                logger.opt(exception=payload).error("设置曝光失败")
                self.statusBar().showMessage(f"设置曝光失败: {payload}", 8000)
                return
            applied = float(payload)
            self._exposure_spin.setValue(applied)
            # 曝光一变, 之前攒的画面就是另一个曝光下的了: 平均窗口清空,
            # 并记下切换时刻 —— 自动曝光只接受此后的新帧当反馈。
            self._exposure_applied_at = time.monotonic()
            self._averager.reset()
            self._last_view = None
            self.statusBar().showMessage(f"曝光已设为 {applied:.3f} ms", 4000)

        self._start_job(f"正在设置曝光 {request:.3f} ms…", _work, _done)

    # ---------------------------------------------------------------- 自动曝光
    def _set_auto_exposure(self, on: bool) -> None:
        """开关自动曝光闭环; 自动模式下手动曝光控件让位给闭环。"""
        self._auto_exposure = bool(on)
        self._auto_hint = ""
        if self._auto_exposure:
            if self._source is not None and not self._busy:
                self._auto_timer.start()
            self.statusBar().showMessage(
                f"自动曝光已开启: {self._auto_stat_combo.currentText()} "
                f"→ {self._auto_target_spin.value():.0f}",
                5000,
            )
        else:
            self._auto_timer.stop()
            self.statusBar().showMessage("自动曝光已关闭", 3000)
        self._set_controls_enabled(not self._busy)

    def _on_auto_stat_changed(self, index: int) -> None:
        """换反馈统计量时把目标灰度切到该统计量的常用值。"""
        if 0 <= index < len(AUTO_STATISTIC_KEYS):
            self._auto_target_spin.setValue(DEFAULT_TARGETS[AUTO_STATISTIC_KEYS[index]])

    def _on_average_changed(self, value: int) -> None:
        """换平均帧数: 重建滚动平均, 之前攒的历史作废。"""
        self._averager = FrameAverage(int(value))
        self._last_view = None

    def _on_auto_exposure_tick(self) -> None:
        """UI 线程: 把曝光往目标推一步 (改曝光本身仍走后台作业)。

        反馈只取**最新一帧原始画面**, 不取多帧平均: 平均窗口里的帧可能来自上一次
        曝光, 拿它们当反馈会让闭环对着旧画面一步步推, 实验系统上会把曝光一路推到上限
        (2026-11-01 实测: 4 帧平均 + 90 灰度 → 10 s 曝光)。同理, 一张比上次改曝光
        更早拍到的帧也不接受 —— 那还是旧曝光下的画面。

        收敛或已贴到曝光上下限时不再动作 —— 否则每过一个周期就关一次流,
        白白丢掉几帧。
        """
        if not self._auto_exposure or self._busy:
            return
        source = self._source
        frame = self._last_frame
        if source is None or frame is None:
            return
        if self._last_frame_ts <= self._exposure_applied_at:
            # 等一张新曝光下的帧 (长曝光时可能等好几秒, 定时器下次再看)
            return
        index = min(
            max(self._auto_stat_combo.currentIndex(), 0), len(AUTO_STATISTIC_KEYS) - 1
        )
        kind = AUTO_STATISTIC_KEYS[index]
        label = AUTO_STATISTICS[index][0]
        try:
            stat = frame_statistic(frame, kind)
        # policy: 统计量算不出来 (空帧/换分辨率) 不该停掉闭环定时器, 等下一帧即可
        except (TypeError, ValueError):
            return
        # 目标灰度按 MONO8 (0-255) 录入, 必须换算到当前帧的生效满量程: 直接拿
        # 200 去比 MONO12 的 raw counts 会把画面拉到 4.9% 相对亮度。
        frame_full_scale = full_scale(
            frame, getattr(source, "_cam", None)
        )
        try:
            target = target_counts(float(self._auto_target_spin.value()), frame_full_scale)
        # policy: 满量程读不出来时本周期不动相机, 等下一帧
        except ValueError:
            return
        wanted = next_exposure(
            stat,
            target,
            float(source.exposure_ms),
            min_ms=self._exposure_spin.minimum(),
            max_ms=self._exposure_spin.maximum(),
        )
        what = f"{label}={stat:.1f} (目标 {target:.0f}/{frame_full_scale:.0f})"
        if wanted is None:
            state = "已收敛" if is_converged(stat, target) else "已到曝光极限"
            self._auto_hint = f"自动曝光{state}: {what}"
            return
        self._auto_hint = f"自动曝光: {what} → {wanted:.3f} ms"
        self._exposure_spin.setValue(wanted)
        self.apply_exposure()

    def save_snapshot(self) -> None:
        """把最近一帧原始画面存成 PNG。"""
        frame = self._last_frame
        if frame is None:
            self.statusBar().showMessage("还没有画面可保存", 4000)
            return
        default_dir = paths.data_subdir("snapshots")
        default = default_dir / f"beam_{datetime.now():%Y%m%d_%H%M%S}.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "保存快照", str(default), "PNG 图像 (*.png)"
        )
        if not path:
            return
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        gray = to_uint8(frame)
        height, width = int(gray.shape[0]), int(gray.shape[1])
        image = QImage(
            gray.data,
            width,
            height,
            int(gray.strides[0]),
            QImage.Format.Format_Grayscale8,
        )
        if image.save(str(target), "PNG"):
            self.statusBar().showMessage(f"快照已保存: {target}", 5000)
        else:
            self.statusBar().showMessage(f"保存失败: {target}", 8000)

    # -------------------------------------------------------------- 周期任务
    def _on_poll(self) -> None:
        """UI 线程: 处理最新一帧 → 分析 → 可见时刷新视频/剖面, 始终写趋势缓冲。"""
        source = self._source
        if source is None:
            return
        drained = source.drain_latest()
        if drained is None:
            return
        img, timestamp = drained
        self._last_frame = img
        # 首帧到达时即时解锁快照; 不必等下一次源状态切换。
        self._snapshot_btn.setEnabled(not self._busy)
        self._last_frame_ts = float(timestamp)
        # 多帧平均: 1 帧时 push 原样返回 (不含拷贝), N>1 时返回最近 N 帧均值
        self._last_view = self._averager.push(img)

        # 方向纠正先于分析: 读数/剖面/准线都落在操作员看到的方向上
        oriented = self._orient(self._last_view)
        metrics = self._analyze(oriented)
        if metrics is not None:
            self._last_metrics = metrics
            if self._render_active:
                self._update_center_spread(metrics)
                self._video.set_frame(oriented, metrics, source.fps)
                self._profile.update_metrics(metrics)
            # 隐藏页仍以 1 Hz 写趋势缓冲, 不重绘任何控件。
            now = time.time()
            if now - self._last_append_ts >= self.TREND_SAMPLE_INTERVAL_S:
                self._buffer.append(now, metrics)
                self._last_append_ts = now

        self._processed += 1
        self._ui_fps_count += 1
        elapsed = time.monotonic() - self._ui_fps_since
        if elapsed >= 1.0:
            self._ui_fps = self._ui_fps_count / elapsed
            self._ui_fps_count = 0
            self._ui_fps_since = time.monotonic()
            if self._render_active:
                self._update_stats(img)

    def _orient(self, img: np.ndarray) -> np.ndarray:
        """按「画面方向」三个开关重排一帧; 三者全关时原样返回 (不拷贝)。"""
        return apply_orientation(img, self._swap_xy, self._mirror_x, self._mirror_y)

    def _on_orientation_changed(self, _checked: bool = False) -> None:
        """方向开关变更: 记下状态, 用最新一帧重析并重绘; 趋势缓冲保留旧点。"""
        self._swap_xy = self._swap_xy_check.isChecked()
        self._mirror_x = self._mirror_x_check.isChecked()
        self._mirror_y = self._mirror_y_check.isChecked()
        if self._last_view is None or not self._render_active:
            return
        oriented = self._orient(self._last_view)
        metrics = self._analyze(oriented)
        if metrics is None:
            return
        self._last_metrics = metrics
        self._update_center_spread(metrics)
        source = self._source
        self._video.set_frame(
            oriented, metrics, source.fps if source is not None else 0.0
        )
        self._profile.update_metrics(metrics)

    def _analyze(self, img: np.ndarray) -> FrameMetrics | None:
        """分析一帧; 超大靶面先 2x2 binning, 再把坐标换算回原始像素。"""
        try:
            source = self._source
            camera = getattr(source, "_cam", None) if source is not None else None
            effective_full_scale = (
                full_scale(img, camera) if camera is not None else full_scale(img)
            )
            arr = np.asarray(img)
            scale = 1.0
            if arr.shape[0] > ANALYSIS_MAX_HEIGHT or arr.shape[1] > ANALYSIS_MAX_WIDTH:
                arr = bin_2x2(arr)
                scale = 2.0
            metrics = analyze_frame(
                arr,
                center_method=self._center_method,
                full_scale=effective_full_scale,
                # 饱和必须在合并前的原生帧上统计, 否则 4 像素均值会把单个饱和
                # 像素稀释到阈值以下 (「饱和 0 px」假通过)。
                saturation_img=np.asarray(img),
            )
            return metrics.rescaled(scale) if scale != 1.0 else metrics
        # policy: 分析异常不该杀掉 30 Hz 定时器; 记录并让界面继续显示上一帧的结果
        except Exception:  # policy: 逐帧分析横跨 numpy/scipy, 异常类型不可枚举
            logger.exception("帧分析失败, 跳过该帧")
            return None

    def _on_center_method_changed(self, index: int) -> None:
        """中心计算方法变更: 记下键并立即用最新一帧重析, 刷新准线/剖面。"""
        key = self._center_method_combo.itemData(index)
        if key is None:
            return
        self._center_method = str(key)
        # 交接给整形链路: 操作员点过的口径优先于椭圆中心默认
        set_center_method(str(key))
        if self._last_view is None or self._source is None:
            return
        metrics = self._analyze(self._last_view)
        if metrics is None:
            return
        self._last_metrics = metrics
        self._video.set_frame(self._last_view, metrics, self._source.fps)
        self._profile.update_metrics(metrics)

    def _on_trend_tick(self) -> None:
        if self._source is None:
            return
        self._trend.update_buffer()
        self._trend.refresh()

    def _update_center_spread(self, metrics: FrameMetrics) -> None:
        """每帧刷新四法定心最大偏差及容差提示。"""
        spread = metrics.center_spread_px
        label = self._info_values["center_spread"]
        if spread is None:
            label.setText(INFO_PLACEHOLDER)
            return
        text = f"{spread:.1f} px / 容差 {CENTER_SPREAD_TOLERANCE_PX:.1f} px"
        if spread > CENTER_SPREAD_TOLERANCE_PX:
            text += " ⚠ 超过容差"
        label.setText(text)

    def _reset_info(self) -> None:
        """读数退回占位符并收起补充说明 (源未打开 / 已关闭时)。"""
        for label in self._info_values.values():
            label.setText(INFO_PLACEHOLDER)
        self._info_label.clear()
        self._info_label.setVisible(False)

    def _update_stats(self, img: np.ndarray) -> None:
        source = self._source
        height, width = int(img.shape[0]), int(img.shape[1])
        exposure = source.exposure_ms if source is not None else float("nan")
        source_fps = source.fps if source is not None else 0.0
        dropped = getattr(source, "dropped_frames", None)
        # 数值进网格的右列 (说明在左列的静态标签里); 处理量 (已处理 N 帧 / UI fps)
        # 只在状态栏出现一次, 不在这里重复。
        self._info_values["resolution"].setText(f"{width} x {height}")
        self._info_values["exposure"].setText(f"{exposure:.3f} ms")
        self._info_values["fps"].setText(f"{source_fps:.1f} fps")
        self._info_values["dropped"].setText(
            INFO_PLACEHOLDER if dropped is None else str(dropped)
        )
        notes: list[str] = []
        if self._averager.size > 1:
            notes.append(
                f"多帧平均 {self._averager.size} 帧 (已攒 {self._averager.filled})"
            )
        if self._auto_exposure:
            notes.append(self._auto_hint or "自动曝光: 等待画面…")
        self._info_label.setText(" · ".join(notes))
        self._info_label.setVisible(bool(notes))
        self._stats_label.setText(
            f"已处理 {self._processed} 帧 · UI {self._ui_fps:.1f} fps"
        )

    # ------------------------------------------------------------------ 退出
    def closeEvent(self, event) -> None:  # Qt 覆写点 (驼峰命名由 Qt 决定)
        """关窗: 停定时器 → 停源 (退出 SDK 回调线程/仿真线程) → 再放行。"""
        try:
            self._close_source_for_exit()
        # policy: 退出路径上的任何异常都不能阻止窗口关闭, 否则进程挂住
        except Exception:  # policy: 见上
            logger.exception("窗口关闭时停止帧源出错")
        super().closeEvent(event)

    def _close_source_for_exit(self) -> None:
        self._poll_timer.stop()
        self._trend_timer.stop()
        self._auto_timer.stop()
        # 先等在飞的后台任务 (open/改曝光) 落地, 再停源 —— 否则停源与工作线程
        # 会并发操作同一相机。done 回调排在 UI 事件队列里 (它负责赋值
        # ``self._source``), 干等 waitForDone 会拿不到源, 必须 processEvents 驱动。
        deadline = time.monotonic() + 30.0
        while self._busy and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.02)
        source = self._source
        self._source = None
        if source is not None:
            source.stop()


def main(argv: list[str] | None = None) -> int:
    """启动光束质量分析界面 (``python -m ao_shaping.gui.ccd.beam_quality``)。"""
    app = QApplication.instance()
    if app is None:
        app = QApplication(list(sys.argv) if argv is None else list(argv))
    app.setApplicationName("ao-beam-quality")
    window = BeamQualityApp()
    window.show()
    return int(app.exec())
