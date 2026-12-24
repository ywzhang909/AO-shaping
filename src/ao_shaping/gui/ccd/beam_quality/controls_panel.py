"""光束质量分析主窗口左侧控制面板构建。

将控制栏控件布局从 :mod:`ao_shaping.gui.ccd.beam_quality.app` 拆出,
保持主窗口模块聚焦于生命周期、轮询与业务逻辑编排。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.ccd.beam_quality.analyzer import (
    CENTER_METHODS,
    DEFAULT_CENTER_METHOD,
)
from ao_shaping.gui.ccd.beam_quality.exposure_control import (
    AUTO_STATISTIC_KEYS,
    AUTO_STATISTICS,
    DEFAULT_TARGETS,
)
from ao_shaping.gui.ccd.beam_quality.frame_source import FALLBACK_EXPOSURE_RANGE_MS
from ao_shaping.gui.ccd.beam_quality.status_helpers import (
    CENTER_SPREAD_TOOLTIP,
    INFO_PLACEHOLDER,
    INFO_ROWS,
    MUTED_STYLE,
    SCOPE_HINT_TEXT,
    build_capture_roi_controls,
)

if TYPE_CHECKING:
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp


def build_controls_panel(
    owner: BeamQualityApp,
    *,
    source_kinds: tuple[tuple[str, str], ...],
    default_exposure_ms: float,
) -> QWidget:
    """构造左侧控制面板并把控件引用与信号连接到 ``owner``。"""
    panel = QWidget()
    panel.setFixedWidth(250)
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    source_box = QGroupBox("相机源")
    form = QFormLayout(source_box)
    owner._source_combo = QComboBox()
    for label, _key in source_kinds:
        owner._source_combo.addItem(label)
    owner._source_combo.setToolTip(
        "信号源: 真实相机, 或不需要硬件的离线仿真源 (下拉项本身即类型说明)"
    )
    owner._source_combo.setAccessibleName("信号源类型")
    owner._cam_id_spin = QSpinBox()
    owner._cam_id_spin.setRange(0, 15)
    owner._cam_id_spin.setValue(0)
    owner._cam_id_spin.setToolTip(
        "同型号多台相机时的设备序号: 驱动按下标取 dev_info_list"
    )
    form.addRow(owner._source_combo)
    form.addRow("cam_id", owner._cam_id_spin)

    form.addRow(build_capture_roi_controls(owner))
    layout.addWidget(source_box)

    owner._open_btn = QPushButton("打开")
    owner._open_btn.setToolTip("打开后相机操作在后台执行, 界面保持响应")
    owner._open_btn.setAccessibleName("打开帧源")
    owner._close_btn = QPushButton("关闭")
    owner._close_btn.setEnabled(False)
    owner._close_btn.setToolTip("停止取帧并释放设备; 最后一帧会保留并标注为非实时")
    owner._close_btn.setAccessibleName("关闭帧源")
    row = QHBoxLayout()
    row.addWidget(owner._open_btn)
    row.addWidget(owner._close_btn)
    layout.addLayout(row)

    exposure_box = QGroupBox("曝光")
    exposure_layout = QVBoxLayout(exposure_box)
    exposure_layout.setSpacing(6)
    exposure_row = QHBoxLayout()
    exposure_row.setSpacing(4)
    owner._exposure_spin = QDoubleSpinBox()
    owner._exposure_spin.setRange(*FALLBACK_EXPOSURE_RANGE_MS)
    owner._exposure_spin.setDecimals(3)
    owner._exposure_spin.setSingleStep(1.0)
    owner._exposure_spin.setValue(default_exposure_ms)
    owner._exposure_spin.setSuffix(" ms")
    exposure_row.addWidget(owner._exposure_spin, 1)
    owner._apply_btn = QPushButton()
    owner._apply_btn.setIcon(
        owner.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton)
    )
    owner._apply_btn.setToolTip("把左侧曝光值写给当前源 (MiiCam 要重启拉流, 约 10 s)")
    owner._apply_btn.setAccessibleName("应用曝光")
    owner._apply_btn.setFixedSize(30, 30)
    exposure_row.addWidget(owner._apply_btn, 0)
    exposure_layout.addLayout(exposure_row)

    # 请求值与生效值分开显示: 输入框里的数是"想设多少", 这行是"相机回读多少"
    owner._exposure_state = QLabel("生效曝光: —（未连接）")
    owner._exposure_state.setWordWrap(True)
    owner._exposure_state.setStyleSheet(MUTED_STYLE)
    owner._exposure_state.setAccessibleName("曝光生效值")
    exposure_layout.addWidget(owner._exposure_state)

    auto_row = QHBoxLayout()
    auto_row.setSpacing(4)
    owner._auto_check = QCheckBox("自动曝光")
    owner._auto_check.setToolTip("闭环调整曝光时间, 使右侧选中的统计量逼近目标灰度")
    auto_row.addWidget(owner._auto_check, 0)
    owner._auto_stat_combo = QComboBox()
    for label, _key in AUTO_STATISTICS:
        owner._auto_stat_combo.addItem(label)
    auto_row.addWidget(owner._auto_stat_combo, 1)
    exposure_layout.addLayout(auto_row)

    target_form = QFormLayout()
    target_form.setContentsMargins(0, 0, 0, 0)
    owner._auto_target_spin = QDoubleSpinBox()
    owner._auto_target_spin.setRange(1.0, 255.0)
    owner._auto_target_spin.setDecimals(1)
    owner._auto_target_spin.setSingleStep(5.0)
    owner._auto_target_spin.setValue(DEFAULT_TARGETS[AUTO_STATISTIC_KEYS[0]])
    owner._auto_target_spin.setToolTip(
        "自动曝光闭环的目标值 (MONO8 灰度 0-255); 按当前帧生效满量程自动换算"
    )
    target_form.addRow("目标灰度", owner._auto_target_spin)
    exposure_layout.addLayout(target_form)
    layout.addWidget(exposure_box)

    average_box = QGroupBox("多帧平均")
    average_layout = QVBoxLayout(average_box)
    owner._avg_spin = QSpinBox()
    owner._avg_spin.setRange(1, 10)
    owner._avg_spin.setValue(1)
    owner._avg_spin.setSuffix(" 帧")
    owner._avg_spin.setToolTip(
        "特征计算前先对最近 N 帧求平均: 1 = 不平均; 帧数越多噪声越低, UI 帧率随之下降"
    )
    average_layout.addWidget(owner._avg_spin)
    layout.addWidget(average_box)

    calc_box = QGroupBox("中心计算")
    calc_layout = QVBoxLayout(calc_box)
    owner._center_method_combo = QComboBox()
    for key, label in CENTER_METHODS:
        owner._center_method_combo.addItem(label, userData=key)
    owner._center_method_combo.setCurrentIndex(
        next(
            i
            for i, (key, _label) in enumerate(CENTER_METHODS)
            if key == DEFAULT_CENTER_METHOD
        )
    )
    owner._center_method_combo.setToolTip(
        "过中心剖面与十字准线所用的 (cx, cy) 按所选口径计算"
    )
    owner._center_method_combo.currentIndexChanged.connect(
        owner._on_center_method_changed
    )
    calc_layout.addWidget(owner._center_method_combo)
    layout.addWidget(calc_box)

    orient_box = QGroupBox("画面方向")
    orient_layout = QHBoxLayout(orient_box)
    orient_layout.setSpacing(6)
    owner._swap_xy_check = QCheckBox("交换 X/Y")
    owner._mirror_x_check = QCheckBox("X 镜像")
    owner._mirror_y_check = QCheckBox("Y 镜像")
    orient_tip = (
        "在分析之前重排画面, 让读数与操作员看到的方向一致; 顺序为"
        "先交换 X/Y, 再对结果做 X / Y 镜像。只影响本页面显示与计算, "
        "不改相机驱动, 也不改快照存下的原始帧"
    )
    for check in (
        owner._swap_xy_check,
        owner._mirror_x_check,
        owner._mirror_y_check,
    ):
        check.setToolTip(orient_tip)
        orient_layout.addWidget(check)
    owner._swap_xy_check.setAccessibleName("交换 X/Y 轴")
    owner._mirror_x_check.setAccessibleName("X 轴镜像")
    owner._mirror_y_check.setAccessibleName("Y 轴镜像")
    owner._swap_xy_check.toggled.connect(owner._on_orientation_changed)
    owner._mirror_x_check.toggled.connect(owner._on_orientation_changed)
    owner._mirror_y_check.toggled.connect(owner._on_orientation_changed)
    layout.addWidget(orient_box)

    measure_box = QGroupBox("离线测量与导出")
    measure_layout = QVBoxLayout(measure_box)
    measure_layout.setSpacing(4)
    owner._offline_btn = QPushButton("载入离线图像…")
    owner._offline_btn.setToolTip(
        "从文件载入单帧图像做离线分析; 不打开/关闭相机。"
        "暗帧与像元节距由只读测量配置决定, 默认与实时分析口径一致"
    )
    owner._offline_btn.setAccessibleName("载入离线图像")
    owner._export_result_btn = QPushButton("导出当前结果…")
    owner._export_result_btn.setToolTip(
        "把当前帧的指标、半高椭圆、剖面高斯拟合与口径/曝光/时间戳导出为 JSON 或 CSV"
    )
    owner._export_result_btn.setAccessibleName("导出当前分析结果")
    owner._radial_btn = QPushButton("径向/圆环剖线")
    owner._radial_btn.setCheckable(True)
    owner._radial_btn.setToolTip(
        "打开独立窗口显示径向环能量剖线与圆环方位角分布 (不影响既有 X/Y 剖面)"
    )
    owner._radial_btn.setAccessibleName("径向圆环剖线窗口")
    for btn in (owner._offline_btn, owner._export_result_btn, owner._radial_btn):
        measure_layout.addWidget(btn)
    layout.addWidget(measure_box)

    hint_row = QHBoxLayout()
    hint_row.setSpacing(4)
    owner._snapshot_btn = QPushButton("快照")
    owner._snapshot_btn.setToolTip("把最近一帧原始画面存成 PNG (不含叠加层)")
    owner._snapshot_btn.setAccessibleName("保存快照 PNG")
    hint_row.addWidget(owner._snapshot_btn, 1)
    owner._scope_hint = QToolButton()
    owner._scope_hint.setIcon(
        owner.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation)
    )
    owner._scope_hint.setAutoRaise(True)
    owner._scope_hint.setToolTip(SCOPE_HINT_TEXT)
    owner._scope_hint.setToolTipDuration(15000)
    owner._scope_hint.setAccessibleName("分析口径")
    owner._scope_hint.setAccessibleDescription(SCOPE_HINT_TEXT)
    hint_row.addWidget(owner._scope_hint, 0)
    layout.addLayout(hint_row)

    info_box = QGroupBox("信息")
    info_layout = QVBoxLayout(info_box)
    info_layout.setSpacing(4)
    grid = QGridLayout()
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(2)
    mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    owner._info_values = {}
    for info_row, (key, caption) in enumerate(INFO_ROWS):
        cap = QLabel(caption)
        cap.setStyleSheet(MUTED_STYLE)
        cap.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        value = QLabel(INFO_PLACEHOLDER)
        if key == "center_spread":
            value.setToolTip(CENTER_SPREAD_TOOLTIP)
        value.setFont(mono)
        value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        grid.addWidget(cap, info_row, 0)
        grid.addWidget(value, info_row, 1)
        owner._info_values[key] = value
    grid.setColumnStretch(1, 1)
    info_layout.addLayout(grid)

    owner._confidence_label = QLabel("测量可信度：—")
    owner._confidence_label.setWordWrap(True)
    owner._confidence_label.setStyleSheet(MUTED_STYLE)
    owner._confidence_label.setAccessibleName("测量可信度")
    owner._confidence_label.setToolTip(
        "按当前帧已有的指标汇总: 饱和占比、四法定心差容差、"
        "X/Y 剖面拟合是否成功、拟合 R² 是否低于提示阈值"
    )
    info_layout.addWidget(owner._confidence_label)

    owner._info_label = QLabel("")
    owner._info_label.setWordWrap(True)
    owner._info_label.setStyleSheet(MUTED_STYLE)
    owner._info_label.setVisible(False)
    info_layout.addWidget(owner._info_label)
    layout.addWidget(info_box)
    layout.addStretch(1)

    owner._open_btn.clicked.connect(owner.open_source)
    owner._close_btn.clicked.connect(owner.close_source)
    owner._apply_btn.clicked.connect(owner.apply_exposure)
    owner._auto_check.toggled.connect(owner._set_auto_exposure)
    owner._auto_stat_combo.currentIndexChanged.connect(owner._on_auto_stat_changed)
    owner._avg_spin.valueChanged.connect(owner._on_average_changed)
    owner._snapshot_btn.clicked.connect(owner.save_snapshot)
    # clicked 带 checked 参数, 用 lambda 丢掉, 避免被当成路径
    owner._offline_btn.clicked.connect(lambda: owner.load_offline_image())
    owner._export_result_btn.clicked.connect(lambda: owner.export_result())
    owner._radial_btn.toggled.connect(owner._toggle_radial_window)
    owner._scope_hint.clicked.connect(owner._show_scope_help)
    return panel


def build_controls_scroll(
    owner: BeamQualityApp,
    *,
    source_kinds: tuple[tuple[str, str], ...],
    default_exposure_ms: float,
) -> QScrollArea:
    """把控制面板装进竖向滚动区 (左栏)。"""
    panel = build_controls_panel(
        owner,
        source_kinds=source_kinds,
        default_exposure_ms=default_exposure_ms,
    )
    area = QScrollArea()
    area.setWidget(panel)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    area.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    area.setAccessibleName("光束质量控制")
    bar_width = area.style().pixelMetric(
        QStyle.PixelMetric.PM_ScrollBarExtent, None, area
    )
    area.setFixedWidth(panel.minimumWidth() + bar_width)
    area.setStyleSheet("QScrollArea { background: transparent; }")
    area.viewport().setAutoFillBackground(False)
    return area
