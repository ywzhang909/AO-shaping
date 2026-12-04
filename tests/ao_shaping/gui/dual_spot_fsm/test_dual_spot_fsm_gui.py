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

import subprocess
import sys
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
    window = MainWindow(
        camera_count=camera_count,
        simulate=True,
        data_dir=tmp_path,
    )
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
    """launch → open camera → dark → calibrate → run N frames → stop。"""
    window = MainWindow(
        camera_count=camera_count,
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
def test_entry_frames_shutdown(camera_count: int, tmp_path: Path) -> None:
    env = dict(os.environ)
    env.update(
        {
            "QT_QPA_PLATFORM": "offscreen",
            "DUAL_SPOT_FSM_SIMULATE": "1",
            "DUAL_SPOT_FSM_CAMERAS": str(camera_count),
            "DUAL_SPOT_FSM_DATA_DIR": str(tmp_path),
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ao_shaping.gui.dual_spot_fsm",
            "--frames",
            "4",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "自动停止" in result.stderr + result.stdout
