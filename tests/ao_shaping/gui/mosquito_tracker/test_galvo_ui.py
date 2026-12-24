"""振镜调试对话框离屏测试：不自动发送、配置保存、手动下发与关闭停扫。"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.mosquito_tracker.galvo import (
    AxisLimit,
    GalvoConfig,
    GalvoController,
    GalvoMode,
    GalvoStatus,
    format_axis_command,
)
from ao_shaping.gui.mosquito_tracker.ui_galvo import GalvoDebugDialog


class FakeTransport:
    """线程安全的假串口，只记录命令，不接触真实硬件。"""

    def __init__(self, *, reply: str = "OK") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str, int, float]] = []
        self._lock = threading.Lock()

    def send_command(
        self,
        command: str,
        port: str,
        baudrate: int,
        timeout_s: float,
    ) -> str:
        with self._lock:
            self.calls.append((command, port, baudrate, timeout_s))
        return self.reply

    def commands(self) -> list[str]:
        with self._lock:
            return [call[0] for call in self.calls]


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_qt(app: QApplication, predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    app.processEvents()
    return bool(predicate())


def _config(**overrides: object) -> GalvoConfig:
    base = GalvoConfig(
        port="COM_TEST",
        mode=GalvoMode.VOLTAGE,
        x_limit=AxisLimit(-0.1, 0.1),
        y_limit=AxisLimit(-0.1, 0.1),
        step=0.1,
        dwell_ms=1.0,
        timeout_s=0.5,
    )
    return replace(base, **overrides) if overrides else base


def _make_dialog(
    qapp: QApplication,
    tmp_path: Path,
    *,
    config: GalvoConfig | None = None,
    transport: FakeTransport | None = None,
    port_lister=None,
) -> tuple[GalvoDebugDialog, GalvoController, FakeTransport]:
    fake = transport if transport is not None else FakeTransport()
    controller = GalvoController(
        transport=fake,
        config_path=tmp_path / "galvo.json",
        config=config if config is not None else _config(),
    )
    dialog = GalvoDebugDialog(
        controller,
        poll_interval_ms=10,
        port_lister=port_lister,
    )
    return dialog, controller, fake


def test_dialog_open_does_not_send_and_title_is_exact(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    config = _config(port="COM7", mode=GalvoMode.ANGLE)
    dialog, controller, transport = _make_dialog(qapp, tmp_path, config=config)
    dialog.show()
    assert _wait_qt(qapp, lambda: True)
    time.sleep(0.03)
    qapp.processEvents()
    assert transport.commands() == []
    assert dialog.windowTitle() == "振镜调试（仅运动，不控制激光）"
    assert dialog.isModal() is False
    assert dialog.port_combo.currentText() == "COM7"
    assert dialog.mode_combo.currentData() == GalvoMode.ANGLE.value
    assert dialog.x_min_spin.value() == pytest.approx(-0.1)
    assert dialog.x_max_spin.value() == pytest.approx(0.1)

    dialog.close()
    qapp.processEvents()
    assert dialog._timer.isActive() is False
    assert transport.commands() == []
    assert controller.status_snapshot().current is None


def test_dialog_refresh_ports_lists_serial_ports(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    dialog, _controller, transport = _make_dialog(
        qapp,
        tmp_path,
        config=_config(port=""),
        port_lister=lambda: ["COM4", "COM3"],
    )
    dialog.show()
    dialog.refresh_ports_button.click()
    qapp.processEvents()
    items = [dialog.port_combo.itemText(i) for i in range(dialog.port_combo.count())]
    assert items == ["COM4", "COM3"]
    assert transport.commands() == []
    dialog.close()
    qapp.processEvents()


def test_invalid_config_keeps_dialog_and_prompts(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    dialog, controller, transport = _make_dialog(qapp, tmp_path)
    original = controller.config
    dialog.show()
    dialog.x_min_spin.setValue(0.5)
    dialog.x_max_spin.setValue(0.2)
    dialog.save_button.click()
    qapp.processEvents()

    assert dialog.isVisible() is True
    assert dialog.result() == 0
    assert controller.config == original
    assert not (tmp_path / "galvo.json").exists()
    assert transport.commands() == []
    text = dialog.status_label.text()
    assert "配置" in text
    assert "最小" in text
    assert dialog.status_label.property("severity") == "error"
    dialog.close()
    qapp.processEvents()


def test_save_and_apply_persists_before_use(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    dialog, controller, transport = _make_dialog(qapp, tmp_path)
    dialog.show()
    dialog.port_combo.setCurrentText("COM9")
    mode_index = dialog.mode_combo.findData(GalvoMode.ANGLE.value)
    assert mode_index >= 0
    dialog.mode_combo.setCurrentIndex(mode_index)
    dialog.x_min_spin.setValue(-2.0)
    dialog.x_max_spin.setValue(2.0)
    dialog.y_min_spin.setValue(-3.0)
    dialog.y_max_spin.setValue(3.0)
    dialog.step_spin.setValue(0.25)
    dialog.dwell_spin.setValue(25.0)
    dialog.save_button.click()
    qapp.processEvents()

    expected = replace(
        controller.config,
        port="COM9",
        mode=GalvoMode.ANGLE,
        x_limit=AxisLimit(-2.0, 2.0),
        y_limit=AxisLimit(-3.0, 3.0),
        step=0.25,
        dwell_ms=25.0,
    )
    assert controller.config == expected
    assert (tmp_path / "galvo.json").exists()
    assert transport.commands() == []
    assert dialog.isVisible() is True
    text = dialog.status_label.text()
    assert "保存" in text
    dialog.close()
    qapp.processEvents()


def test_manual_set_point_buttons_and_rejection(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    dialog, controller, transport = _make_dialog(
        qapp,
        tmp_path,
        config=_config(port="COM_TEST", x_limit=AxisLimit(-1.0, 1.0), y_limit=AxisLimit(-1.0, 1.0)),
    )
    dialog.show()
    dialog.manual_x_spin.setValue(0.25)
    dialog.manual_y_spin.setValue(-0.5)
    dialog.set_point_button.click()
    qapp.processEvents()

    expected = [
        format_axis_command(GalvoMode.VOLTAGE, "x", 0.25),
        format_axis_command(GalvoMode.VOLTAGE, "y", -0.5),
    ]
    assert transport.commands() == expected
    assert "0.25" in dialog.current_label.text()
    assert "-0.5" in dialog.current_label.text()
    assert dialog.last_reply_label.text() == "OK"
    assert "已设置" in dialog.status_label.text()
    assert dialog.status_label.property("severity") == "normal"

    dialog.manual_x_spin.setValue(5.0)
    dialog.manual_y_spin.setValue(0.0)
    dialog.set_point_button.click()
    qapp.processEvents()
    assert transport.commands() == expected
    assert dialog.isVisible() is True
    assert "失败" in dialog.status_label.text()
    assert dialog.status_label.property("severity") == "error"
    assert controller.status_snapshot().error is None
    dialog.close()
    qapp.processEvents()


def test_limits_apply_only_after_save(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    config = _config(
        x_limit=AxisLimit(-1.0, 1.0),
        y_limit=AxisLimit(-1.0, 1.0),
    )
    dialog, controller, transport = _make_dialog(qapp, tmp_path, config=config)
    dialog.show()
    # 修改表单但不保存：手动点仍应按 controller 旧限位拒绝。
    dialog.x_min_spin.setValue(-5.0)
    dialog.x_max_spin.setValue(5.0)
    dialog.manual_x_spin.setValue(2.0)
    dialog.manual_y_spin.setValue(0.0)
    dialog.set_point_button.click()
    qapp.processEvents()
    assert transport.commands() == []
    assert "失败" in dialog.status_label.text()

    dialog.save_button.click()
    qapp.processEvents()
    assert controller.config.x_limit == AxisLimit(-5.0, 5.0)
    dialog.set_point_button.click()
    qapp.processEvents()
    assert transport.commands() == [
        format_axis_command(GalvoMode.VOLTAGE, "x", 2.0),
        format_axis_command(GalvoMode.VOLTAGE, "y", 0.0),
    ]
    dialog.close()
    qapp.processEvents()


def test_close_stops_scan_and_timer_without_destroying_controller(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    config = _config(dwell_ms=50.0)
    dialog, controller, transport = _make_dialog(qapp, tmp_path, config=config)
    dialog.show()
    qapp.processEvents()
    dialog.start_button.click()
    qapp.processEvents()
    assert controller.status_snapshot().scanning is True
    assert "扫描" in dialog.status_label.text()
    assert _wait_qt(qapp, lambda: len(transport.commands()) >= 2)

    dialog.close()
    qapp.processEvents()
    assert controller.status_snapshot().scanning is False
    assert dialog._timer.isActive() is False
    count_at_close = len(transport.commands())
    time.sleep(0.03)
    qapp.processEvents()
    assert len(transport.commands()) == count_at_close
    assert all("set galvanous-" in cmd for cmd in transport.commands())

    # 关闭对话框不销毁/关闭 controller：主窗口仍可手动下发。
    controller.set_point(0.0, 0.0)
    assert len(transport.commands()) == count_at_close + 2


def test_shutdown_is_idempotent(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog, controller, _transport = _make_dialog(qapp, tmp_path)
    calls: list[int] = []
    original_stop_scan = controller.stop_scan

    def counting_stop_scan(timeout_s: float | None = None) -> GalvoStatus:
        calls.append(1)
        return original_stop_scan(timeout_s)

    monkeypatch.setattr(controller, "stop_scan", counting_stop_scan)
    dialog.show()
    qapp.processEvents()
    dialog._shutdown()
    dialog._shutdown()
    assert calls == [1]
    assert dialog._timer.isActive() is False
    dialog.close()
    qapp.processEvents()
    assert calls == [1]


def test_stop_button_halts_scan_and_keeps_timer(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    config = _config(dwell_ms=50.0)
    dialog, controller, transport = _make_dialog(qapp, tmp_path, config=config)
    dialog.show()
    qapp.processEvents()
    dialog.start_button.click()
    assert _wait_qt(qapp, lambda: len(transport.commands()) >= 2)
    dialog.stop_button.click()
    qapp.processEvents()
    assert controller.status_snapshot().scanning is False
    assert dialog._timer.isActive() is True
    assert "停止" in controller.status_snapshot().message
    count = len(transport.commands())
    time.sleep(0.03)
    qapp.processEvents()
    assert len(transport.commands()) == count
    dialog.close()
    qapp.processEvents()
