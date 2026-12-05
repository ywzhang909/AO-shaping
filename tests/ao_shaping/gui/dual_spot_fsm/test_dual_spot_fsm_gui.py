"""双光斑快反 GUI 的离屏冒烟测试。

全部使用模拟相机与假串口，不访问硬件。逐项验证单/双相机主窗口构造、
采 N 组帧后的面板 / 曲线 / 标定文件，以及入口 ``--frames`` 的启停收尾。
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# GUI 冒烟测试不需要 cuBLAS 固定（本机 _cublas_preload 偶发 0xc0000139），
# 且该环境变量须在 ao_shaping 首次导入前设置。
os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6.QtUiTools")
pytest.importorskip("PySide6.QtCore")

from PySide6.QtCore import QLibraryInfo
from PySide6.QtWidgets import QApplication, QPushButton

from ao_shaping.gui.dual_spot_fsm import MainWindow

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


def _wait_for(app: QApplication, condition, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _pump(app)
        if condition():
            return True
    return False


def _click(button: QPushButton) -> None:
    button.click()


@pytest.mark.parametrize("camera_count", [1, 2])
def test_construct_and_mode(app: QApplication, tmp_path: Path, camera_count: int) -> None:
    window = MainWindow(camera_count=camera_count, data_dir=tmp_path)
    window.show()
    _pump(app)
    assert window.windowTitle() == "双光斑快反闭环"
    assert window._ui.imageA is not None
    assert window._ui.curveX is not None
    if camera_count == 1:
        assert not window._ui.B相机图像Box.isVisible()
        assert not window._ui.plotYBox.isVisible()
        assert not window._gain[1].isEnabled()
    else:
        assert window._ui.B相机图像Box.isVisible()
        assert window._ui.plotYBox.isVisible()
    window.shutdown()
    _pump(app)


@pytest.mark.parametrize("camera_count", [1, 2])
def test_simulated_workflow(
    app: QApplication, tmp_path: Path, camera_count: int
) -> None:
    """launch → 注入模拟相机 → open camera → dark → calibrate → run N frames → stop。"""
    from ao_shaping.tools.dual_spot_fsm.camera import SimulatedCamera

    cameras = [
        SimulatedCamera(cam_id=k, motion=(0.6, 0.4)) for k in range(camera_count)
    ]
    # ``simulate=True`` 只提供离线快反（假串口）；相机仍走注入的模拟实例。
    window = MainWindow(
        camera_count=camera_count,
        cameras=cameras,
        simulate=True,
        data_dir=tmp_path,
    )
    window.show()
    _pump(app)
    _click(window._open_fsm)
    assert window._fsm_open
    window.open_cameras()
    assert _wait_for(app, lambda: window._acquiring)
    assert window._acquisition.camera_count == camera_count

    _click(window._ui.darkButton)
    assert _wait_for(app, lambda: (tmp_path / "UPC" / "DarkA.txt").exists())
    if camera_count == 2:
        assert (tmp_path / "UPC" / "DarkB.txt").exists()
    else:
        assert not (tmp_path / "UPC" / "DarkB.txt").exists()

    _click(window._ui.calibrateButton)
    assert _wait_for(app, lambda: window._has_calibration)
    assert (tmp_path / "UPC" / "Centroid.txt").exists()

    _click(window._store)
    frames = 6
    assert _wait_for(
        app, lambda: window._stored_frames >= frames, timeout_s=10.0
    )

    assert window._images[0]._qimage is not None
    assert len(window._curves[0]._values) >= frames
    if camera_count == 2:
        assert window._images[1]._qimage is not None
        assert len(window._curves[1]._values) >= frames

    # 位置文件在 QFile 缓冲中，须在 _stop_store 关闭文件后才可读。
    _click(window._stop_store)
    position_files = sorted((tmp_path / "Savedata").glob("Position_*.txt"))
    assert len(position_files) == 1
    lines = position_files[0].read_text(encoding="utf-8").splitlines()
    assert lines[0] == "group ax ay bx by dx dy valid"
    assert len(lines) >= frames + 1
    assert lines[-1].split()[-1] == "1"

    window.close_cameras()
    window.shutdown()
    assert window._acq_thread is None
    _pump(app)


@pytest.mark.parametrize("camera_count", [1, 2])
def test_entry_frames_shutdown(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    camera_count: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """入口默认真实后端；离线自检经测试注入 seam 提供模拟相机。"""
    import ao_shaping.gui.dual_spot_fsm.__main__ as entry
    from ao_shaping.tools.dual_spot_fsm.camera import SimulatedCamera

    created: list[MainWindow] = []

    def window_factory(*args: object, **kwargs: object) -> MainWindow:
        kwargs.pop("simulate", None)
        count = int(kwargs.get("camera_count", 2))
        kwargs["cameras"] = [
            SimulatedCamera(cam_id=k, motion=(0.6, 0.4)) for k in range(count)
        ]
        window = MainWindow(*args, **kwargs)  # type: ignore[arg-type]
        created.append(window)
        return window

    monkeypatch.setattr(entry, "MainWindow", window_factory)
    monkeypatch.setenv("DUAL_SPOT_FSM_CAMERAS", str(camera_count))
    monkeypatch.setenv("DUAL_SPOT_FSM_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DUAL_SPOT_FSM_SIMULATE", raising=False)
    result = entry.main(["--frames", "4"])
    assert result == 0
    assert "自动停止" in capsys.readouterr().out
    assert created[0]._last_result >= created[0]._start_group + 4
