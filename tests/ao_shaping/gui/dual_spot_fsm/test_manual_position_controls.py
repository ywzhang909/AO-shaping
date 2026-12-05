"""主界面手动位置输入框的启用状态与回车下发行为测试。

全部使用模拟相机与假串口，不访问任何真实硬件。覆盖用户硬性要求：

- 开环（快反已连接、未闭环）时 ``manualX`` / ``manualY`` 可编辑，回车立刻下发；
- 闭环运行中两个输入框 ``setEnabled(False)``，且手动下发被拒绝；
- 停止闭环后恢复可编辑；
- 回车只下发一次，同值重复回车不重复下发；
- 快反未连接时输入框禁用。
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# GUI 冒烟测试不需要 cuBLAS 固定，且须在 ao_shaping 首次导入前设置。
os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6.QtUiTools")
pytest.importorskip("PySide6.QtCore")

from loguru import logger
from PySide6.QtCore import QLibraryInfo, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.dual_spot_fsm import MainWindow
from ao_shaping.tools.dual_spot_fsm.loop_limits import LoopLimits

# Qt 平台插件缺失时 QApplication 构造会硬终止进程，无法用 try/except 拦；
# 因此在导入期主动探测 offscreen 插件文件，缺失则带原因跳过。
def _offscreen_plugin_available() -> bool:
    plugin_root = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    for candidate in (
        plugin_root / "platforms" / "qoffscreen.dll",
        plugin_root / "platforms" / "libqoffscreen.so",
        plugin_root / "platforms" / "libqoffscreen.dylib",
    ):
        if candidate.exists():
            return True
    return False


if not _offscreen_plugin_available():
    pytest.skip(
        "Qt 平台插件缺失（未找到 qoffscreen），离屏 GUI 测试无法执行", allow_module_level=True
    )


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _pump(app: QApplication, seconds: float = 0.02) -> None:
    app.processEvents()
    time.sleep(seconds)
    app.processEvents()


def _open_loop_window(app: QApplication, tmp_path: Path) -> MainWindow:
    """构造一个「快反已连接、处于开环」的主窗口（模拟串口）。"""
    # ``simulate=True`` 是构造期的测试专用离线快反开关：不加它 ``_open_fsm_clicked``
    # 会去打开真实串口并抛 DeviceNotFoundError。
    window = MainWindow(camera_count=2, simulate=True, data_dir=tmp_path)
    window.show()
    _pump(app)
    window._open_fsm_clicked()
    _pump(app)
    assert window._fsm_open
    assert not window._closed_loop
    return window


def test_manual_inputs_enabled_in_open_loop(
    app: QApplication, tmp_path: Path
) -> None:
    """开环且快反已连接：两个手动位置输入框可编辑。"""
    window = _open_loop_window(app, tmp_path)
    assert window._manual_x.isEnabled() is True
    assert window._manual_y.isEnabled() is True
    window.shutdown()
    _pump(app)


def test_manual_inputs_disabled_while_closed_loop(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """闭环运行：输入框禁用，且手动下发（回车或程序调用）都不产生发送。"""
    window = _open_loop_window(app, tmp_path)
    # 造出闭环前置条件：已有快反指令、质心标定与采集，然后走真实启动闭环路径。
    window._control.manual_send((10.0, 20.0))
    _pump(app)
    assert window._have_command
    window._acquiring = True
    window._has_calibration = True
    window._start_loop_clicked()
    _pump(app)

    assert window._closed_loop
    assert window._manual_x.isEnabled() is False
    assert window._manual_y.isEnabled() is False

    sent: list[tuple[float, float]] = []
    monkeypatch.setattr(
        window._control, "manual_send", lambda pos: sent.append((pos[0], pos[1]))
    )
    # 闭环中程序化调用被守卫拒绝。
    window.send_manual_position()
    _pump(app)
    # 禁用控件收不到回车；即便强行派发也不应下发。
    QTest.keyClick(window._manual_x, Qt.Key_Return)
    _pump(app)
    assert sent == []

    window.shutdown()
    _pump(app)


def test_manual_inputs_reenabled_after_stop_loop(
    app: QApplication, tmp_path: Path
) -> None:
    """停止闭环后：手动位置输入框恢复可编辑。"""
    window = _open_loop_window(app, tmp_path)
    window._control.manual_send((10.0, 20.0))
    _pump(app)
    window._acquiring = True
    window._has_calibration = True
    window._start_loop_clicked()
    _pump(app)
    assert not window._manual_x.isEnabled()

    window._stop_loop_clicked()
    _pump(app)
    assert not window._closed_loop
    assert window._manual_x.isEnabled() is True
    assert window._manual_y.isEnabled() is True
    window.shutdown()
    _pump(app)


def test_enter_sends_manual_position_once(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """开环下输入值按回车立刻下发，且同值回车不重复下发。"""
    window = _open_loop_window(app, tmp_path)
    sent: list[tuple[float, float]] = []
    monkeypatch.setattr(
        window._control, "manual_send", lambda pos: sent.append((pos[0], pos[1]))
    )

    window._manual_x.setValue(12.5)
    window._manual_y.setValue(-3.25)
    window._manual_x.setFocus()
    _pump(app)

    QTest.keyClick(window._manual_x, Qt.Key_Return)
    _pump(app)
    assert sent == [(12.5, -3.25)]

    # 值未变再回车：编辑完成信号仍会发出，但判重后不重复下发。
    QTest.keyClick(window._manual_x, Qt.Key_Return)
    _pump(app)
    assert len(sent) == 1

    # 改值再回车：正常下发新值。
    window._manual_x.setValue(20.0)
    QTest.keyClick(window._manual_x, Qt.Key_Return)
    _pump(app)
    assert sent == [(12.5, -3.25), (20.0, -3.25)]

    window.shutdown()
    _pump(app)


def test_manual_inputs_disabled_when_fsm_not_connected(
    app: QApplication, tmp_path: Path
) -> None:
    """快反未连接：手动位置输入框禁用。"""
    window = MainWindow(camera_count=2, data_dir=tmp_path)
    window.show()
    _pump(app)
    assert not window._fsm_open
    assert window._manual_x.isEnabled() is False
    assert window._manual_y.isEnabled() is False
    window.shutdown()
    _pump(app)


# ---- 快反行程安全检查（对齐原工程 LoopLimitGuard）-------------------------
@contextmanager
def _capture_warnings() -> Iterator[list[str]]:
    """把 loguru 的 WARNING 及以上级别收集到列表，便于断言守卫日志。"""
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink_id)


def _record_manual_sends(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[float, float]]:
    """替换 ``manual_send`` 为记录器，返回已下发位置列表。"""
    sent: list[tuple[float, float]] = []
    monkeypatch.setattr(
        window._control, "manual_send", lambda pos: sent.append((pos[0], pos[1]))
    )
    return sent


def test_out_of_bounds_manual_position_rejected(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """越界手动位置：不下发、状态栏提示、日志 warning 含请求值与限位值。"""
    window = _open_loop_window(app, tmp_path)
    assert window.apply_loop_limits(
        LoopLimits(min_x=-50.0, max_x=50.0, min_y=-50.0, max_y=50.0)
    )
    sent = _record_manual_sends(window, monkeypatch)

    with _capture_warnings() as warnings:
        window._manual_x.setValue(80.0)
        window._manual_y.setValue(10.0)
        window.send_manual_position()
        _pump(app)

    assert sent == []
    text = window._status_label.text()
    assert "超出可移动边界" in text
    assert "未发送" in text
    assert any(
        "手动位置越界" in message and "80" in message and "50" in message
        for message in warnings
    )
    assert window._last_manual_sent is None
    window.shutdown()
    _pump(app)


def test_rejected_value_does_not_poison_last_sent(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """被拒绝的请求不记为已下发：改回界内值回车仍能正常发送。"""
    window = _open_loop_window(app, tmp_path)
    assert window.apply_loop_limits(
        LoopLimits(min_x=-50.0, max_x=50.0, min_y=-50.0, max_y=50.0)
    )
    sent = _record_manual_sends(window, monkeypatch)

    window._manual_x.setValue(80.0)
    window._manual_y.setValue(10.0)
    window.send_manual_position()
    _pump(app)
    assert sent == []

    window._manual_x.setValue(10.0)
    window.send_manual_position()
    _pump(app)
    assert sent == [(10.0, 10.0)]

    # 同值再回车：判重生效，不重复下发。
    window.send_manual_position()
    _pump(app)
    assert sent == [(10.0, 10.0)]
    window.shutdown()
    _pump(app)


def test_manual_guard_rejects_invalid_limits(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """限制本身非法时手动下发被拒绝（对应原工程 ``LoopLimitGuard::valid`` 分支）。"""
    window = _open_loop_window(app, tmp_path)
    sent = _record_manual_sends(window, monkeypatch)
    window._limits = LoopLimits(max_step=0.0)

    with _capture_warnings() as warnings:
        window.send_manual_position()
        _pump(app)

    assert sent == []
    assert window._status_label.text() == "快反限制无效，已拒绝手动下发"
    assert any("快反限制无效，已拒绝手动下发" in message for message in warnings)
    window.shutdown()
    _pump(app)


def test_apply_loop_limits_rejects_invalid(
    app: QApplication, tmp_path: Path
) -> None:
    """应用非法限制：返回 False、状态栏给出原因、原限制保持不变。"""
    window = _open_loop_window(app, tmp_path)
    original = window._limits

    with _capture_warnings() as warnings:
        assert window.apply_loop_limits(LoopLimits(max_step=0.0)) is False

    assert window._limits == original
    assert "快反限制未应用" in window._status_label.text()
    assert any("快反限制未应用" in message for message in warnings)
    window.shutdown()
    _pump(app)


def test_zero_requested_is_guarded(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """零位同样走行程守卫：0 不在边界内时不下发，界内时正常下发。"""
    window = _open_loop_window(app, tmp_path)
    sent = _record_manual_sends(window, monkeypatch)
    # 软下界移到 1，零位落在边界外。
    assert window.apply_loop_limits(
        LoopLimits(min_x=1.0, max_x=50.0, min_y=-50.0, max_y=50.0)
    )
    window._zero_requested()
    _pump(app)
    assert sent == []
    assert "超出可移动边界" in window._status_label.text()
    assert window._manual_x.value() == 0.0

    assert window.apply_loop_limits(LoopLimits())
    window._zero_requested()
    _pump(app)
    assert sent == [(0.0, 0.0)]
    assert window._status_label.text() == "手动位置已下发 (X=0.0, Y=0.0)"
    window.shutdown()
    _pump(app)


def test_fsm_load_is_guarded(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """加载快反位置同样走行程守卫：越界文件位置不下发，恢复界内后正常下发。"""
    window = _open_loop_window(app, tmp_path)
    sent = _record_manual_sends(window, monkeypatch)
    assert window._storage.save_fsm((80.0, 10.0))
    saved = window._storage.upc_path("FSMPosition.txt")
    monkeypatch.setattr(
        "ao_shaping.gui.dual_spot_fsm.mainwindow.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (str(saved), ""),
    )

    assert window.apply_loop_limits(
        LoopLimits(min_x=-50.0, max_x=50.0, min_y=-50.0, max_y=50.0)
    )
    window._fsm_load()
    _pump(app)
    assert sent == []
    assert "超出可移动边界" in window._status_label.text()
    assert window._last_manual_sent is None

    assert window.apply_loop_limits(LoopLimits())
    window._fsm_load()
    _pump(app)
    assert sent == [(80.0, 10.0)]
    assert window._last_manual_sent == (80.0, 10.0)
    window.shutdown()
    _pump(app)
