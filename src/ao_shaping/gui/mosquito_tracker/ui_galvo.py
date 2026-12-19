"""振镜调试对话框：仅驱动 X/Y 运动，不控制激光。

- 非模态：打开只读取 controller 当前配置与状态，**绝不自动连接、自动发命令或运动**。
- 保存限位/模式/步进/驻留后先写配置文件，成功后才替换 controller 生效配置；
  非法输入保持对话框打开并在状态区提示。
- ``QTimer`` 轮询 :meth:`GalvoController.status_snapshot` 显示状态、当前点与最近回复。
- 对话框关闭时停止扫描并停表；主窗口持有的 controller 不被销毁或关闭。
- 视觉沿用 ``dual_spot_fsm`` 主题：纸白 ``card``、``fieldLabel``/``sectionLabel``、
  ``indexChip`` 与按钮 variant。
"""

from __future__ import annotations

from collections.abc import Callable

from loguru import logger
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.dual_spot_fsm.theme import (
    make_field_label,
    make_hairline,
    make_section_label,
    repolish,
    set_button_variant,
)
from ao_shaping.gui.mosquito_tracker.galvo import (
    AxisLimit,
    GalvoConfig,
    GalvoController,
    GalvoMode,
    list_serial_ports,
)

#: 默认状态轮询周期（ms）。
_DEFAULT_POLL_INTERVAL_MS = 100
#: 数值输入框可接受范围（只提供宽范围，合法性仍由 GalvoConfig/AxisLimit 判定）。
_SPIN_LIMIT = 1e9


def _format_value(value: float) -> str:
    """界面显示用数值格式：去尾零、避免 ``-0``。"""
    if value == 0.0:
        return "0"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    if text in {"", "-0"}:
        return "0"
    return text


def _make_spin(
    parent: QWidget,
    *,
    minimum: float,
    maximum: float,
    decimals: int,
    single_step: float,
) -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent)
    spin.setDecimals(decimals)
    spin.setRange(minimum, maximum)
    spin.setSingleStep(single_step)
    spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return spin


class GalvoDebugDialog(QDialog):
    """振镜调试对话框（非模态、仅运动，不控制激光）。"""

    def __init__(
        self,
        controller: GalvoController,
        parent: QWidget | None = None,
        *,
        poll_interval_ms: int = _DEFAULT_POLL_INTERVAL_MS,
        port_lister: Callable[[], list[str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._port_lister = port_lister
        self._notice: str | None = None
        self._notice_is_error = False
        self._shutdown_done = False

        self.setWindowTitle("振镜调试（仅运动，不控制激光）")
        self.setModal(False)
        self.setMinimumWidth(440)

        self._build_ui()
        self._apply_config_to_form(self._controller.config)
        self._refresh_status()
        self._timer = QTimer(self)
        self._timer.setInterval(max(10, int(poll_interval_ms)))
        self._timer.timeout.connect(self._refresh_status)
        self._timer.start()
        self.finished.connect(self._on_finished)

    @property
    def controller(self) -> GalvoController:
        """当前控制器（由主窗口持有，对话框不负责销毁）。"""
        return self._controller

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("振镜调试", self)
        title.setObjectName("titleLabel")
        chip = QLabel("仅运动 · 不控制激光", self)
        chip.setObjectName("indexChip")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(chip)
        root.addLayout(header)

        subtitle = QLabel("串口命令只驱动 X/Y 振镜运动，不包含任何激光指令。", self)
        subtitle.setObjectName("subtitleLabel")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        card = QFrame(self)
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 12, 12, 12)
        card_layout.setSpacing(8)

        card_layout.addWidget(make_section_label("串口与模式", card))

        serial_row = QHBoxLayout()
        serial_row.setSpacing(8)
        serial_row.addWidget(make_field_label("串口", card))
        self.port_combo = QComboBox(card)
        self.port_combo.setEditable(True)
        if self.port_combo.lineEdit() is not None:
            self.port_combo.lineEdit().setPlaceholderText("选择或输入串口，如 COM3")
        self.port_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.port_combo.setMinimumContentsLength(12)
        serial_row.addWidget(self.port_combo, 1)
        self.refresh_ports_button = QPushButton("刷新", card)
        set_button_variant(self.refresh_ports_button, "secondary")
        serial_row.addWidget(self.refresh_ports_button)
        card_layout.addLayout(serial_row)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        mode_row.addWidget(make_field_label("模式", card))
        self.mode_combo = QComboBox(card)
        self.mode_combo.addItem("电压", GalvoMode.VOLTAGE.value)
        self.mode_combo.addItem("角度", GalvoMode.ANGLE.value)
        mode_row.addWidget(self.mode_combo)
        mode_row.addStretch(1)
        card_layout.addLayout(mode_row)

        card_layout.addWidget(make_hairline(card))
        card_layout.addWidget(make_section_label("限位与扫描参数", card))

        limits_grid = QGridLayout()
        limits_grid.setHorizontalSpacing(8)
        limits_grid.setVerticalSpacing(6)
        self.x_min_spin = _make_spin(
            card, minimum=-_SPIN_LIMIT, maximum=_SPIN_LIMIT, decimals=4, single_step=0.05
        )
        self.x_max_spin = _make_spin(
            card, minimum=-_SPIN_LIMIT, maximum=_SPIN_LIMIT, decimals=4, single_step=0.05
        )
        self.y_min_spin = _make_spin(
            card, minimum=-_SPIN_LIMIT, maximum=_SPIN_LIMIT, decimals=4, single_step=0.05
        )
        self.y_max_spin = _make_spin(
            card, minimum=-_SPIN_LIMIT, maximum=_SPIN_LIMIT, decimals=4, single_step=0.05
        )
        limits_grid.addWidget(make_field_label("X 最小", card), 0, 0)
        limits_grid.addWidget(self.x_min_spin, 0, 1)
        limits_grid.addWidget(make_field_label("X 最大", card), 0, 2)
        limits_grid.addWidget(self.x_max_spin, 0, 3)
        limits_grid.addWidget(make_field_label("Y 最小", card), 1, 0)
        limits_grid.addWidget(self.y_min_spin, 1, 1)
        limits_grid.addWidget(make_field_label("Y 最大", card), 1, 2)
        limits_grid.addWidget(self.y_max_spin, 1, 3)
        card_layout.addLayout(limits_grid)

        params_row = QHBoxLayout()
        params_row.setSpacing(8)
        self.step_spin = _make_spin(
            card, minimum=0.0, maximum=_SPIN_LIMIT, decimals=4, single_step=0.01
        )
        self.dwell_spin = _make_spin(
            card, minimum=0.0, maximum=_SPIN_LIMIT, decimals=2, single_step=10.0
        )
        params_row.addWidget(make_field_label("步进", card))
        params_row.addWidget(self.step_spin, 1)
        params_row.addWidget(make_field_label("驻留 (ms)", card))
        params_row.addWidget(self.dwell_spin, 1)
        card_layout.addLayout(params_row)

        self.save_button = QPushButton("保存并应用", card)
        set_button_variant(self.save_button, "primary")
        card_layout.addWidget(self.save_button)

        card_layout.addWidget(make_hairline(card))
        card_layout.addWidget(make_section_label("单点与扫描", card))

        manual_row = QHBoxLayout()
        manual_row.setSpacing(8)
        self.manual_x_spin = _make_spin(
            card, minimum=-_SPIN_LIMIT, maximum=_SPIN_LIMIT, decimals=4, single_step=0.01
        )
        self.manual_y_spin = _make_spin(
            card, minimum=-_SPIN_LIMIT, maximum=_SPIN_LIMIT, decimals=4, single_step=0.01
        )
        manual_row.addWidget(make_field_label("X", card))
        manual_row.addWidget(self.manual_x_spin, 1)
        manual_row.addWidget(make_field_label("Y", card))
        manual_row.addWidget(self.manual_y_spin, 1)
        self.set_point_button = QPushButton("单点设置", card)
        set_button_variant(self.set_point_button, "secondary")
        manual_row.addWidget(self.set_point_button)
        card_layout.addLayout(manual_row)

        scan_row = QHBoxLayout()
        scan_row.setSpacing(8)
        self.start_button = QPushButton("开始扫描", card)
        set_button_variant(self.start_button, "primary")
        self.stop_button = QPushButton("停止扫描", card)
        set_button_variant(self.stop_button, "danger")
        scan_row.addWidget(self.start_button)
        scan_row.addWidget(self.stop_button)
        card_layout.addLayout(scan_row)

        card_layout.addWidget(make_hairline(card))

        status_grid = QGridLayout()
        status_grid.setHorizontalSpacing(8)
        status_grid.setVerticalSpacing(6)
        self.status_label = QLabel("就绪", card)
        self.status_label.setObjectName("statusLabel")
        self.status_label.setProperty("severity", "normal")
        self.status_label.setWordWrap(True)
        self.current_label = QLabel("—", card)
        self.current_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.last_reply_label = QLabel("—", card)
        self.last_reply_label.setWordWrap(True)
        self.last_reply_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        status_grid.addWidget(make_field_label("状态", card), 0, 0)
        status_grid.addWidget(self.status_label, 0, 1)
        status_grid.addWidget(make_field_label("当前点", card), 1, 0)
        status_grid.addWidget(self.current_label, 1, 1)
        status_grid.addWidget(make_field_label("最近回复", card), 2, 0)
        status_grid.addWidget(self.last_reply_label, 2, 1)
        status_grid.setColumnStretch(1, 1)
        card_layout.addLayout(status_grid)

        root.addWidget(card)

        self.refresh_ports_button.clicked.connect(self.refresh_ports)
        self.save_button.clicked.connect(self.save_and_apply)
        self.set_point_button.clicked.connect(self.set_single_point)
        self.start_button.clicked.connect(self.start_scan)
        self.stop_button.clicked.connect(self.stop_scan)

    # --------------------------------------------------------------- config
    def _apply_config_to_form(self, config: GalvoConfig) -> None:
        self.port_combo.setCurrentText(config.port)
        mode_index = self.mode_combo.findData(config.mode.value)
        if mode_index >= 0:
            self.mode_combo.setCurrentIndex(mode_index)
        self.x_min_spin.setValue(config.x_limit.minimum)
        self.x_max_spin.setValue(config.x_limit.maximum)
        self.y_min_spin.setValue(config.y_limit.minimum)
        self.y_max_spin.setValue(config.y_limit.maximum)
        self.step_spin.setValue(config.step)
        self.dwell_spin.setValue(config.dwell_ms)

    def _config_from_form(self) -> GalvoConfig:
        mode_raw = self.mode_combo.currentData()
        try:
            mode = GalvoMode(str(mode_raw))
        except ValueError as exc:
            raise ValueError(f"未知模式：{mode_raw}") from exc
        base = self._controller.config
        return GalvoConfig(
            port=self.port_combo.currentText().strip(),
            baudrate=base.baudrate,
            mode=mode,
            x_limit=AxisLimit(self.x_min_spin.value(), self.x_max_spin.value()),
            y_limit=AxisLimit(self.y_min_spin.value(), self.y_max_spin.value()),
            step=self.step_spin.value(),
            dwell_ms=self.dwell_spin.value(),
            timeout_s=base.timeout_s,
        )

    # -------------------------------------------------------------- actions
    def refresh_ports(self) -> list[str]:
        """枚举串口并填入可编辑下拉框；只刷新列表，不连接也不发送命令。"""
        current = self.port_combo.currentText().strip()
        lister = self._port_lister if self._port_lister is not None else list_serial_ports
        try:
            ports = [str(port) for port in lister()]
        except Exception as exc:
            logger.warning("刷新串口列表失败: error={}", exc)
            self._set_notice(f"刷新串口失败：{exc}", error=True)
            self._refresh_status()
            return []
        self.port_combo.clear()
        entries = list(ports)
        if current and current not in entries:
            entries.insert(0, current)
        self.port_combo.addItems(entries)
        if current:
            self.port_combo.setCurrentText(current)
        elif entries:
            self.port_combo.setCurrentIndex(0)
        self._clear_notice()
        self._refresh_status()
        return entries

    def save_and_apply(self) -> bool:
        """校验表单并保存配置；成功后才替换生效配置，非法输入保持对话框。"""
        self._clear_notice()
        try:
            config = self._config_from_form()
            applied = self._controller.update_and_save(config)
        except Exception as exc:
            self._set_notice(f"配置无效或保存失败：{exc}", error=True)
            self._refresh_status()
            return False
        self._apply_config_to_form(applied)
        self._refresh_status()
        return True

    def set_single_point(self) -> bool:
        """按 controller 当前生效限位发送单个 X/Y 点。"""
        self._clear_notice()
        try:
            self._controller.set_point(
                self.manual_x_spin.value(),
                self.manual_y_spin.value(),
            )
        except Exception as exc:
            self._set_notice(f"单点设置失败：{exc}", error=True)
            self._refresh_status()
            return False
        self._refresh_status()
        return True

    def start_scan(self) -> bool:
        """按已保存配置启动蛇形扫描。"""
        self._clear_notice()
        try:
            self._controller.start_scan()
        except Exception as exc:
            self._set_notice(f"启动扫描失败：{exc}", error=True)
            self._refresh_status()
            return False
        self._refresh_status()
        return True

    def stop_scan(self) -> bool:
        """请求停止扫描并刷新状态。"""
        self._clear_notice()
        try:
            self._controller.stop_scan()
        except Exception as exc:
            self._set_notice(f"停止扫描失败：{exc}", error=True)
            self._refresh_status()
            return False
        self._refresh_status()
        return True

    # --------------------------------------------------------------- status
    def _set_notice(self, message: str, *, error: bool) -> None:
        self._notice = message
        self._notice_is_error = error

    def _clear_notice(self) -> None:
        self._notice = None
        self._notice_is_error = False

    def _refresh_status(self) -> None:
        status = self._controller.status_snapshot()
        if self._notice is not None:
            self.status_label.setText(self._notice)
            severity = "error" if self._notice_is_error else "normal"
        elif status.error:
            self.status_label.setText(f"错误：{status.error}")
            severity = "error"
        else:
            text = status.message or ("扫描中" if status.scanning else "就绪")
            self.status_label.setText(text)
            severity = "success" if (not status.scanning and "完成" in text) else "normal"
        self.status_label.setProperty("severity", severity)
        repolish(self.status_label)

        if status.current is None:
            self.current_label.setText("—")
        else:
            x_value, y_value = status.current
            self.current_label.setText(
                f"X={_format_value(x_value)}, Y={_format_value(y_value)}"
            )
        self.last_reply_label.setText(status.last_reply or "—")

    # -------------------------------------------------------------- closing
    def _shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._timer.stop()
        try:
            self._controller.stop_scan()
        except Exception as exc:
            logger.warning("关闭振镜调试对话框时停止扫描失败: error={}", exc)

    def _on_finished(self, _result: int) -> None:
        self._shutdown()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._shutdown()
        super().closeEvent(event)
