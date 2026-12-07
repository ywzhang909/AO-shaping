"""二级设置对话框：A/B 两侧 CCD 开窗、质心标定与快反软限制。

对应原工程 ``DualSpotFSM/settingsdialog.cpp`` / ``settingsdialog.h``：纯 UI 与
数值校验层，**不访问相机 / 串口，也不读写配置文件**。开窗约束由调用方注入
（通常是主界面缓存的已连接相机约束；无相机时用保守默认），校验则复用
:mod:`ao_shaping.gui.dual_spot_fsm.roi_constraints`（开窗）与
:mod:`ao_shaping.tools.dual_spot_fsm.loop_limits`（快反软限制）两份判定逻辑。

A/B 两台相机各自设置开窗：打开对话框只把设备现值以只读标签显示
（:meth:`SettingsDialog.set_window_readback`），不写设备；只有点击「确定」后
才由调用方按 :meth:`SettingsDialog.values` 下发。非法取值不会被接受：
``accept()`` 再次校验，无效时保持窗口打开并给出原因。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from loguru import logger
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.dual_spot_fsm import roi_constraints
from ao_shaping.tools.dual_spot_fsm.axis_mapping import (
    IDENTITY_MAPPING,
    AxisMapping,
)
from ao_shaping.tools.dual_spot_fsm.loop_limits import (
    FSM_HARD_MAX,
    FSM_HARD_MIN,
    LoopLimits,
    validate_loop_limits,
)
from ao_shaping.tools.dual_spot_fsm.types import Window

#: 无相机连接时的保守开窗（宽/高）范围，对应原工程 ``roiconstraints.cpp``。
_CONSERVATIVE_SIZE_RANGE = (1, 10000)
#: 无相机连接时的保守偏移范围。
_CONSERVATIVE_OFFSET_RANGE = (0, 10000)
#: 「每步最大增量」上界（全行程 48000，即不额外限步）。
_MAX_STEP_LIMIT = 48000.0
#: 「每步最大增量」下界（协议分辨率 1 urad/LSB）。
_MIN_STEP_LIMIT = 1.0


@dataclass
class LoopSettings:
    """二级设置对话框收集的数值：A/B 两侧 CCD 开窗（整数像素）+ 快反软限制 + 坐标方向。

    Attributes:
        limits: 快反软限制（每步最大增量 + X/Y 软边界）。
        roi: A 侧开窗宽高（像素，整数）。
        offset: A 侧开窗偏移（像素，整数）。
        roi_b: B 侧开窗宽高（像素，整数）；单相机时忽略。
        offset_b: B 侧开窗偏移（像素，整数）；单相机时忽略。
        axis_mappings: A/B 每相机独立的坐标方向；A/B 顺序固定。
    """

    limits: LoopLimits = field(default_factory=LoopLimits)
    roi: tuple[int, int] = (400, 400)
    offset: tuple[int, int] = (0, 0)
    roi_b: tuple[int, int] = (400, 400)
    offset_b: tuple[int, int] = (0, 0)
    axis_mappings: tuple[AxisMapping, AxisMapping] = (
        IDENTITY_MAPPING,
        IDENTITY_MAPPING,
    )


@dataclass(frozen=True)
class WindowSide:
    """单侧（A/B）开窗卡片所需的全部输入。"""

    label: str
    index: str
    suffix: str
    roi: tuple[int, int]
    offset: tuple[int, int]
    constraints: roi_constraints.RoiConstraintSet
    visible: bool = True
    axis_mapping: AxisMapping = IDENTITY_MAPPING


@dataclass
class WindowEditor:
    """单侧开窗编辑控件组：四个整数输入框、只读读回标签与三个方向开关。"""

    label: str
    constraints: roi_constraints.RoiConstraintSet
    width: QSpinBox
    height: QSpinBox
    offset_x: QSpinBox
    offset_y: QSpinBox
    readback: QLabel
    swap_xy: QCheckBox
    flip_x: QCheckBox
    flip_y: QCheckBox

    def spins(self) -> tuple[QSpinBox, ...]:
        """该侧四个输入框（按宽/高/偏移 X/偏移 Y 顺序）。"""
        return (self.width, self.height, self.offset_x, self.offset_y)

    def roi(self) -> tuple[int, int]:
        """该侧当前开窗宽高。"""
        return (int(self.width.value()), int(self.height.value()))

    def offset(self) -> tuple[int, int]:
        """该侧当前开窗偏移。"""
        return (int(self.offset_x.value()), int(self.offset_y.value()))

    def axis_mapping(self) -> AxisMapping:
        """该侧当前坐标方向（三个开关的组合）。"""
        return AxisMapping(
            swap_xy=self.swap_xy.isChecked(),
            flip_x=self.flip_x.isChecked(),
            flip_y=self.flip_y.isChecked(),
        )


def _format_window(window: Window | None) -> str:
    """把设备读回的开窗渲染成只读文本（``None`` 表示读取失败）。"""
    if window is None:
        return "读取失败"
    (width, height), (center_x, center_y) = window
    return f"{int(width)}×{int(height)} @ 中心({int(center_x)},{int(center_y)})"


def _repolish(widget: QWidget) -> None:
    """重新套用样式（设置动态属性后必须显式重算，否则样式不生效）。"""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _make_card(index: str, title: str, tag: str, parent: QWidget) -> tuple[QFrame, QVBoxLayout]:
    """自绘分组卡片：序号色块 + 组名 + 右侧标签。

    Args:
        index: 序号文本（如 ``"01"``）。
        title: 卡片标题。
        tag: 右侧标签文本（空串则不显示）。
        parent: 父控件。

    Returns:
        ``(卡片框架, 卡片内部布局)``。
    """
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


def _make_field_cell(caption: str, editor: QWidget, parent: QWidget) -> QWidget:
    """字段单元：小标题在上、输入框在下。

    Args:
        caption: 字段名。
        editor: 输入控件。
        parent: 父控件。

    Returns:
        组合好的单元控件。
    """
    cell = QWidget(parent)
    layout = QVBoxLayout(cell)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    label = QLabel(caption, cell)
    label.setObjectName("fieldLabel")
    label.setBuddy(editor)
    layout.addWidget(label)
    layout.addWidget(editor)
    return cell


def _make_hint(text: str, parent: QWidget) -> QLabel:
    """灰色提示文字。"""
    label = QLabel(text, parent)
    label.setObjectName("hintLabel")
    label.setWordWrap(True)
    return label


def _make_divider(parent: QWidget) -> QFrame:
    """1 px 分隔线。"""
    line = QFrame(parent)
    line.setObjectName("divider")
    line.setFrameShape(QFrame.Shape.NoFrame)
    line.setFixedHeight(1)
    return line


class SettingsDialog(QDialog):
    """「闭环与成像参数」二级设置对话框。

    A/B 两台相机各有一张「相机开窗」卡片（单相机时隐藏 B 侧），两侧独立设置、
    独立校验；「设备当前开窗」只读标签展示设备现值，不在本对话框内写设备。

    校验规则：

    - 开窗：:func:`ao_shaping.gui.dual_spot_fsm.roi_constraints.valid`
      （范围 + 步进网格，非法值原样拒绝，不截断）。
    - 快反软限制：
      :func:`ao_shaping.tools.dual_spot_fsm.loop_limits.validate_loop_limits`
      （有限正增量、边界有序、软边界须为驱动硬范围 ±24000 的子集）。
    """

    calibrate_requested = Signal()
    clear_calibration_requested = Signal()

    def __init__(
        self,
        current: LoopSettings,
        constraints: roi_constraints.RoiConstraintSet,
        parent: QWidget | None = None,
        constraints_b: roi_constraints.RoiConstraintSet | None = None,
        single_camera: bool = False,
    ) -> None:
        """
        Args:
            current: 当前设置（A/B 两侧开窗 + 快反软限制）。
            constraints: A 侧设备开窗约束。
            parent: 父控件。
            constraints_b: B 侧设备开窗约束；``None`` 时复用 ``constraints``。
            single_camera: 单相机模式，隐藏并跳过 B 侧校验。
        """
        super().__init__(parent)
        self._current = current
        self._constraints = constraints
        self._constraints_b = constraints if constraints_b is None else constraints_b
        self._single_camera = bool(single_camera)
        #: 已构建的编辑器，按侧别 ``"A"`` / ``"B"`` 索引。
        self._editors: dict[str, WindowEditor] = {}
        self._sides = (
            WindowSide(
                "A",
                "01",
                "",
                current.roi,
                current.offset,
                self._constraints,
                axis_mapping=current.axis_mappings[0],
            ),
            WindowSide(
                "B",
                "02",
                "_b",
                current.roi_b,
                current.offset_b,
                self._constraints_b,
                not self._single_camera,
                axis_mapping=current.axis_mappings[1],
            ),
        )

        self.setWindowTitle("闭环与成像参数")
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumSize(600, 420)
        self.resize(680, 760)
        logger.debug(
            "构建设置对话框：roi={} offset={} roi_b={} offset_b={} "
            "设备约束A={} 设备约束B={} 浮点开窗={} 单相机={}",
            current.roi,
            current.offset,
            current.roi_b,
            current.offset_b,
            self._constraints.from_device,
            self._constraints_b.from_device,
            self._constraints.float_roi or self._constraints_b.float_roi,
            self._single_camera,
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._scroll = self._build_scroll_content()
        self._footer = self._build_footer()
        root.addWidget(self._scroll, 1)
        root.addWidget(self._footer)

        # 兼容既有调用与测试：A 侧四项仍以旧属性名暴露。
        editor_a = self._editors["A"]
        self._roi_width, self._roi_height = editor_a.width, editor_a.height
        self._offset_x, self._offset_y = editor_a.offset_x, editor_a.offset_y

        self._wire_live_validation()
        self.validate_now()
        self._fit_to_screen()

    # ---- 界面结构 -----------------------------------------------------
    def _build_scroll_content(self) -> QScrollArea:
        """构建可滚动的参数区（小屏只滚动参数，底部按钮保持可见）。"""
        scroll = QScrollArea(self)
        scroll.setObjectName("settingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget(scroll)
        content.setObjectName("scrollContent")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(20, 18, 20, 16)
        content_layout.setSpacing(14)

        title = QLabel("闭环与成像参数", content)
        title.setObjectName("titleLabel")
        # 单相机模式只显示 A 卡片，副标题同步收窄口径。
        scope = "A 相机" if self._single_camera else "A/B 相机"
        subtitle = QLabel(
            f"{scope}开窗、质心标定与快反限制；打开时只读显示设备当前开窗，"
            "改动在点击「确定」后生效。",
            content,
        )
        subtitle.setObjectName("subtitleLabel")
        subtitle.setWordWrap(True)
        content_layout.addWidget(title)
        content_layout.addWidget(subtitle)

        for side in self._sides:
            card = self._build_window_card(content, side)
            card.setVisible(side.visible)
            content_layout.addWidget(card)
        content_layout.addWidget(
            self._build_limits_card(content, "02" if self._single_camera else "03")
        )
        content_layout.addStretch(1)

        scroll.setWidget(content)
        return scroll

    def _build_window_card(self, parent: QWidget, side: WindowSide) -> QFrame:
        """构建单侧「相机开窗」卡片（A/B 各自独立设置）。"""
        tag = "设备约束" if side.constraints.from_device else "保守默认"
        frame, body = _make_card(side.index, f"{side.label} 相机开窗", tag, parent)

        body.addWidget(
            _make_hint(self._window_summary(side.label, side.constraints), frame)
        )

        width = QSpinBox(frame)
        self._configure_roi_spin(
            width,
            side.constraints.width,
            _CONSERVATIVE_SIZE_RANGE,
            max(int(side.roi[0]), 1),
            f"roiWidthSpin{side.suffix}",
            f"{side.label} 相机开窗宽度（像素）",
        )
        height = QSpinBox(frame)
        self._configure_roi_spin(
            height,
            side.constraints.height,
            _CONSERVATIVE_SIZE_RANGE,
            max(int(side.roi[1]), 1),
            f"roiHeightSpin{side.suffix}",
            f"{side.label} 相机开窗高度（像素）",
        )
        offset_x = QSpinBox(frame)
        self._configure_roi_spin(
            offset_x,
            side.constraints.offset_x,
            _CONSERVATIVE_OFFSET_RANGE,
            int(side.offset[0]),
            f"offsetXSpin{side.suffix}",
            f"{side.label} 相机开窗水平偏移（像素）",
        )
        offset_y = QSpinBox(frame)
        self._configure_roi_spin(
            offset_y,
            side.constraints.offset_y,
            _CONSERVATIVE_OFFSET_RANGE,
            int(side.offset[1]),
            f"offsetYSpin{side.suffix}",
            f"{side.label} 相机开窗垂直偏移（像素）",
        )

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(0)
        grid.addWidget(_make_field_cell("宽度", width, frame), 0, 0)
        grid.addWidget(_make_field_cell("高度", height, frame), 0, 1)
        grid.addWidget(_make_field_cell("偏移 X", offset_x, frame), 0, 2)
        grid.addWidget(_make_field_cell("偏移 Y", offset_y, frame), 0, 3)
        for column in range(4):
            grid.setColumnStretch(column, 1)
        body.addLayout(grid)

        readback = QLabel("—", frame)
        readback.setObjectName(f"windowReadback{side.label}")
        readback.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        readback.setWordWrap(True)
        readback.setToolTip(
            "打开对话框时从设备读回，本窗口不写设备；"
            "第二项为传感器绝对中心坐标，不是偏移。"
        )
        readback_row = QHBoxLayout()
        readback_row.setContentsMargins(0, 2, 0, 0)
        readback_row.setSpacing(8)
        readback_caption = QLabel("设备当前开窗", frame)
        readback_caption.setObjectName("fieldLabel")
        readback_row.addWidget(readback_caption)
        readback_row.addWidget(readback, 1)
        body.addLayout(readback_row)

        body.addWidget(
            _make_hint(
                "合法值 = 设备最小值 + k×步进，越界或不在网格上的值会被拒绝；"
                "改尺寸会使已保存的质心/暗场文件失效。",
                frame,
            )
        )

        body.addWidget(_make_divider(frame))
        axis_hint = QLabel(
            "坐标方向（本相机独立）：交换 X/Y 只改闭环误差；翻转同时镜像画面与闭环方向。",
            frame,
        )
        axis_hint.setObjectName("hintLabel")
        axis_hint.setWordWrap(True)
        body.addWidget(axis_hint)
        swap_xy = QCheckBox("交换 X/Y", frame)
        swap_xy.setObjectName(f"swapXy{side.label}")
        swap_xy.setToolTip("闭环质心误差分量交换；界面画幅不转置")
        swap_xy.setChecked(side.axis_mapping.swap_xy)
        flip_x = QCheckBox("左右翻转 X", frame)
        flip_x.setObjectName(f"flipX{side.label}")
        flip_x.setToolTip("闭环质心 X 取反；界面画幅按开窗宽度镜像")
        flip_x.setChecked(side.axis_mapping.flip_x)
        flip_y = QCheckBox("上下翻转 Y", frame)
        flip_y.setObjectName(f"flipY{side.label}")
        flip_y.setToolTip("闭环质心 Y 取反；界面画幅按开窗高度镜像")
        flip_y.setChecked(side.axis_mapping.flip_y)
        axis_row = QHBoxLayout()
        axis_row.setContentsMargins(0, 0, 0, 0)
        axis_row.setSpacing(10)
        for checkbox in (swap_xy, flip_x, flip_y):
            axis_row.addWidget(checkbox)
        body.addLayout(axis_row)

        self._editors[side.label] = WindowEditor(
            label=side.label,
            constraints=side.constraints,
            width=width,
            height=height,
            offset_x=offset_x,
            offset_y=offset_y,
            readback=readback,
            swap_xy=swap_xy,
            flip_x=flip_x,
            flip_y=flip_y,
        )
        return frame

    def _build_limits_card(self, parent: QWidget, index: str = "02") -> QFrame:
        """构建「快反软限制」卡片（序号随 A/B 开窗卡片的数量变化）。"""
        frame, body = _make_card(index, "快反软限制", "±24000 · 1", parent)

        limits = self._current.limits
        self._max_step = self._make_number_spin(
            _MIN_STEP_LIMIT,
            _MAX_STEP_LIMIT,
            5.0,
            limits.max_step,
            "每轴每次闭环迭代允许的最大增量",
            "maxStepSpin",
        )
        step_row = QHBoxLayout()
        step_row.setContentsMargins(0, 0, 0, 0)
        step_row.setSpacing(10)
        step_label = QLabel("每步最大增量", frame)
        step_label.setObjectName("fieldLabel")
        step_label.setBuddy(self._max_step)
        step_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        step_label.setMinimumWidth(88)
        step_row.addWidget(step_label)
        step_row.addWidget(self._max_step)
        step_hint = QLabel("48000 = 全行程，等价不限步", frame)
        step_hint.setObjectName("inlineHint")
        step_row.addWidget(step_hint)
        step_row.addStretch(1)
        body.addLayout(step_row)
        body.addWidget(_make_divider(frame))

        self._min_x = self._make_number_spin(
            FSM_HARD_MIN,
            FSM_HARD_MAX,
            1.0,
            limits.min_x,
            "闭环允许到达的 X 下界（硬范围 ±24000）",
            "minXSpin",
        )
        self._max_x = self._make_number_spin(
            FSM_HARD_MIN,
            FSM_HARD_MAX,
            1.0,
            limits.max_x,
            "闭环允许到达的 X 上界（硬范围 ±24000）",
            "maxXSpin",
        )
        self._min_y = self._make_number_spin(
            FSM_HARD_MIN,
            FSM_HARD_MAX,
            1.0,
            limits.min_y,
            "闭环允许到达的 Y 下界（硬范围 ±24000）",
            "minYSpin",
        )
        self._max_y = self._make_number_spin(
            FSM_HARD_MIN,
            FSM_HARD_MAX,
            1.0,
            limits.max_y,
            "闭环允许到达的 Y 上界（硬范围 ±24000）",
            "maxYSpin",
        )

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(0)
        grid.addWidget(_make_field_cell("X 下界", self._min_x, frame), 0, 0)
        grid.addWidget(_make_field_cell("X 上界", self._max_x, frame), 0, 1)
        grid.addWidget(_make_field_cell("Y 下界", self._min_y, frame), 0, 2)
        grid.addWidget(_make_field_cell("Y 上界", self._max_y, frame), 0, 3)
        for column in range(4):
            grid.setColumnStretch(column, 1)
        body.addLayout(grid)

        body.addWidget(
            _make_hint(
                "边界须为硬范围 ±24000 内的子集，且下界不得大于上界；数值分辨率为 1 urad/LSB。",
                frame,
            )
        )
        return frame

    def _build_footer(self) -> QFrame:
        """构建底部区：错误提示 + 质心标定操作 + 「确定」/「取消」。"""
        footer = QFrame(self)
        footer.setObjectName("footer")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(16, 10, 16, 12)
        footer_layout.setSpacing(8)

        # 错误汇总使用主题的 errorLabel 样式（danger 配色、加粗）；始终占位，
        # 出错时窗口高度不跳动（对应 settingsdialog.cpp:311-315）。
        self._error = QLabel("", footer)
        self._error.setObjectName("errorLabel")
        self._error.setWordWrap(True)
        self._error.setMinimumHeight(18)
        footer_layout.addWidget(self._error)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            footer,
        )
        ok_button = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        cancel_button = self._buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if ok_button is None or cancel_button is None:
            raise RuntimeError("未能取得「确定」/「取消」按钮")
        self._ok_button = ok_button
        ok_button.setText("确定")
        ok_button.setProperty("variant", "primary")
        cancel_button.setText("取消")
        cancel_button.setProperty("variant", "secondary")
        for button in (ok_button, cancel_button):
            _repolish(button)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)

        calibrate = QPushButton("标定质心", footer)
        calibrate.setObjectName("calibrateButton")
        calibrate.setProperty("variant", "primary")
        calibrate.setToolTip("用下一组有效同步帧重新计算质心基准")
        calibrate.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_calibration = QPushButton("清除标定", footer)
        clear_calibration.setObjectName("clearCalibrationButton")
        clear_calibration.setProperty("variant", "danger")
        clear_calibration.setToolTip("删除已保存的质心文件")
        clear_calibration.setCursor(Qt.CursorShape.PointingHandCursor)
        calibrate.clicked.connect(lambda _checked=False: self.calibrate_requested.emit())
        clear_calibration.clicked.connect(
            lambda _checked=False: self.clear_calibration_requested.emit()
        )
        for button in (calibrate, clear_calibration):
            _repolish(button)

        button_row = QHBoxLayout()
        button_row.setContentsMargins(0, 0, 0, 0)
        button_row.setSpacing(10)
        button_row.addWidget(calibrate)
        button_row.addWidget(clear_calibration)
        calibration_hint = QLabel("标定取下一组有效同步帧；闭环运行中不能更换测量基准。", footer)
        calibration_hint.setObjectName("inlineHint")
        button_row.addWidget(calibration_hint)
        button_row.addStretch(1)
        button_row.addWidget(self._buttons)
        footer_layout.addLayout(button_row)
        return footer

    # ---- 控件构造 -----------------------------------------------------
    def _configure_roi_spin(
        self,
        spin: QSpinBox,
        constraint: roi_constraints.RoiFeatureConstraint,
        fallback_range: tuple[int, int],
        value: int,
        object_name: str,
        caption: str,
    ) -> None:
        """按设备约束配置开窗输入框的范围与步进。

        设备约束有效时取设备真实的 Min/Max/Inc；否则退回保守默认范围。
        控件本身无法表示越界值，因此越界只做收敛并记录告警（校验层仍按设备
        步进网格原样拒绝非法值）。

        Args:
            spin: 待配置的输入框。
            constraint: 该字段的设备约束。
            fallback_range: 无设备约束时的保守范围。
            value: 初始值。
            object_name: 控件 objectName。
            caption: 字段名（写入提示文本）。
        """
        spin.setObjectName(object_name)
        if constraint.valid:
            minimum = int(constraint.min)
            maximum = int(constraint.max)
            step = max(1, int(constraint.inc))
        else:
            minimum, maximum = fallback_range
            step = 1
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setSuffix(" px")
        spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        spin.setAccelerated(True)
        spin.setMinimumWidth(104)
        spin.setMaximumWidth(220)
        spin.setToolTip(f"{caption}；{roi_constraints.describe(constraint)}")
        clamped = min(max(int(value), minimum), maximum)
        if clamped != int(value):
            logger.warning(
                "开窗参数超出控件范围，已收敛：字段={} 原值={} 收敛值={}",
                object_name,
                value,
                clamped,
            )
        spin.setValue(clamped)

    def _make_number_spin(
        self,
        minimum: float,
        maximum: float,
        step: float,
        value: float,
        tooltip: str,
        object_name: str,
    ) -> QDoubleSpinBox:
        """构造快反软限制用的双精度输入框。"""
        spin = QDoubleSpinBox(self)
        spin.setObjectName(object_name)
        spin.setDecimals(2)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        spin.setAccelerated(True)
        spin.setMinimumWidth(104)
        spin.setMaximumWidth(220)
        spin.setToolTip(tooltip)
        return spin

    def _window_summary(
        self, label: str, constraints: roi_constraints.RoiConstraintSet
    ) -> str:
        """单侧开窗约束摘要（浮点 ROI 单独提示，设备约束逐项列出范围与步进）。"""
        if constraints.float_roi:
            return (
                f"{label} 相机以浮点特征暴露 ROI：当前仅支持整数像素，暂不能在此设置。"
            )
        if constraints.from_device:
            # 用「·」分行罗列，比一整句更易扫读，也少占两行高度。
            fields = (
                ("宽", constraints.width),
                ("高", constraints.height),
                ("偏移 X", constraints.offset_x),
                ("偏移 Y", constraints.offset_y),
            )
            return " · ".join(
                f"{name} [{item.min}, {item.max}] / 步进 {item.inc}"
                for name, item in fields
            )
        return (
            f"{label} 相机未连接：暂用保守范围，打开相机后按设备真实 "
            "Min/Max/Inc 校验。"
        )

    # ---- 取值与校验 ---------------------------------------------------
    def set_window_readback(
        self,
        window_a: Window | None,
        window_b: Window | None = None,
    ) -> None:
        """只读显示设备当前开窗（本方法不访问相机，也不写设备）。

        Args:
            window_a: A 侧 :data:`ao_shaping.tools.dual_spot_fsm.types.Window`，
                即 ``((宽, 高), (传感器绝对中心 x, 传感器绝对中心 y))``；
                ``None`` 显示「读取失败」。
            window_b: B 侧同格式；单相机时 B 侧卡片隐藏，但同样写入。
        """
        self._editors["A"].readback.setText(_format_window(window_a))
        self._editors["B"].readback.setText(_format_window(window_b))

    def values(self) -> LoopSettings:
        """返回当前控件中的取值（A/B 两侧开窗 + 快反软限制）。"""
        editor_a = self._editors["A"]
        editor_b = self._editors["B"]
        return LoopSettings(
            limits=replace(
                self._current.limits,
                max_step=self._max_step.value(),
                min_x=self._min_x.value(),
                max_x=self._max_x.value(),
                min_y=self._min_y.value(),
                max_y=self._max_y.value(),
            ),
            roi=editor_a.roi(),
            offset=editor_a.offset(),
            roi_b=editor_b.roi(),
            offset_b=editor_b.offset(),
            axis_mappings=(editor_a.axis_mapping(), editor_b.axis_mapping()),
        )

    def _active_editors(self) -> tuple[WindowEditor, ...]:
        """参与校验的编辑器（单相机时只有 A 侧）。"""
        if self._single_camera:
            return (self._editors["A"],)
        return (self._editors["A"], self._editors["B"])

    def validate_now(self) -> bool:
        """校验当前控件值并刷新错误提示与「确定」按钮可用性。

        Returns:
            ``True`` 表示参与校验的开窗（单相机仅 A 侧）与快反软限制均合法。
        """
        draft = self.values()
        errors: list[str] = []

        limit_error = validate_loop_limits(draft.limits)
        if limit_error:
            errors.append(limit_error)

        editors = self._active_editors()
        for editor in editors:
            roi = editor.roi()
            offset = editor.offset()
            roi_errors: list[str] = []
            roi_values = roi_constraints.RoiValues(
                width=roi[0],
                height=roi[1],
                offset_x=offset[0],
                offset_y=offset[1],
            )
            if roi_constraints.valid(roi_values, editor.constraints, roi_errors):
                continue
            # 双侧时标明出错的是哪台相机；单相机保持旧版纯原因文本。
            prefix = f"{editor.label} 相机：" if len(editors) > 1 else ""
            errors.extend(
                f"{prefix}{reason}" for reason in (roi_errors or ["开窗参数不合法"])
            )

        ok = not errors
        message = "；".join(errors)
        self._error.setText(message)
        self._error.setToolTip(message)
        self._ok_button.setEnabled(ok)
        return ok

    # ---- 交互 ---------------------------------------------------------
    def accept(self) -> None:
        """再次校验；非法则保持窗口打开，不关闭。"""
        if not self.validate_now():
            logger.debug("设置对话框校验未通过，保持打开")
            return
        super().accept()

    def _wire_live_validation(self) -> None:
        """接入实时校验（控件初始化完成后再连，避免构造期反复刷新）。"""
        for spin in (self._max_step, self._min_x, self._max_x, self._min_y, self._max_y):
            spin.valueChanged.connect(lambda _value: self.validate_now())
        for editor in self._editors.values():
            for spin in editor.spins():
                spin.valueChanged.connect(lambda _value: self.validate_now())

    def _fit_to_screen(self) -> None:
        """按屏幕可用区域收紧初始尺寸，避免超出可视范围。

        单相机模式隐藏 B 卡片后参数区实际更矮，这里按内容尺寸提示收紧高度，
        避免底部留下大片空白；双相机模式保持固定高度行为不变。
        """
        screen = self.screen()
        available = None if screen is None else screen.availableGeometry().size()
        width = 680
        height = 760
        if self._single_camera:
            height = min(height, self._content_height())
        if available is not None:
            width = min(width, available.width() - 48)
            height = min(height, available.height() - 72)
        self.resize(max(320, width), max(240, height))

    def _content_height(self) -> int:
        """参数区 + 底栏的实际内容高度（不含窗口装饰），供单相机收紧高度用。

        按对话框可用宽度计算参数区的 ``heightForWidth``：``QScrollArea`` 的
        ``sizeHint`` 不含换行文本的真实高度，直接用会让内容被裁掉。
        """
        layout = self.layout()
        if layout is not None:
            layout.activate()
        footer_height = self._footer.sizeHint().height()
        content = self._scroll.widget()
        if content is None:
            return self._scroll.sizeHint().height() + footer_height
        width = 680 - self._scroll.verticalScrollBar().sizeHint().width()
        height = content.heightForWidth(width)
        if height < 0:
            height = content.sizeHint().height()
        return height + footer_height
