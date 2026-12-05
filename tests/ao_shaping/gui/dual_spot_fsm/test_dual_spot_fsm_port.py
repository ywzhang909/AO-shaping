"""dual_spot_fsm 移植版的三条关键回归：出帧、相机类型、采集线程生命周期。

这三条覆盖的是移植版相对原工程 ``mainwindow.cpp`` 的行为约定：

1. 选择「仿真(离线)」后点击相机按钮，必须真的出帧（图像与处理帧率都刷新）。
2. 「相机类型」下拉必须真正到达 ``AcquisitionWorker``（真实类型走注册表，
   切换回仿真后重新走本模块的注入路径）。
3. 重复打开相机时，旧的采集线程必须先退出，不能出现两条线程同时取帧。

全部离屏运行，不访问真实硬件。
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# GUI 测试不需要 cuBLAS 固定，且该变量须在 ao_shaping 首次导入前设置。
os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6.QtUiTools")
pytest.importorskip("PySide6.QtCore")

from PySide6.QtCore import QLibraryInfo
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.dual_spot_fsm import MainWindow
from ao_shaping.tools.dual_spot_fsm.camera import SimulatedCamera

#: 采集线程名（``MainWindow.open_cameras`` 中固定），用于统计存活线程。
_ACQ_THREAD_NAME = "dual-spot-fsm-acquisition"


def _offscreen_plugin_available() -> bool:
    """探测 Qt offscreen 平台插件，缺失时跳过而不是让进程硬退出。"""
    plugin_root = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    return any(
        (plugin_root / "platforms" / name).exists()
        for name in ("qoffscreen.dll", "libqoffscreen.so", "libqoffscreen.dylib")
    )


if not _offscreen_plugin_available():
    pytest.skip(
        "Qt 平台插件缺失（未找到 qoffscreen），离屏 GUI 测试无法执行",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def app() -> QApplication:
    """模块级 QApplication（离屏）。"""
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _pump(app: QApplication, seconds: float = 0.02) -> None:
    """处理一次 Qt 事件循环。"""
    app.processEvents()
    time.sleep(seconds)
    app.processEvents()


def _wait_for(app: QApplication, condition, timeout_s: float = 10.0) -> bool:
    """在超时前反复泵事件，等待条件成立。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _pump(app)
        if condition():
            return True
    return False


def _alive_acquisition_threads() -> list[threading.Thread]:
    """当前存活的采集线程列表。"""
    return [
        thread
        for thread in threading.enumerate()
        if thread.name == _ACQ_THREAD_NAME and thread.is_alive()
    ]


def _assert_shutdown(window: MainWindow, app: QApplication) -> None:
    """收尾：关窗口并把残留事件泵掉，避免模块级 QApplication 累积对象。"""
    window.shutdown()
    _pump(app)


def test_simulated_source_produces_frames(app: QApplication, tmp_path: Path) -> None:
    """注入的模拟相机打开后必须真实出帧：图像缓存非空且处理帧率大于 0。"""
    injected = [
        SimulatedCamera(cam_id=0, spot=(180.0, 200.0), motion=(0.6, 0.4)),
        SimulatedCamera(cam_id=1, spot=(220.0, 200.0), motion=(0.6, 0.4)),
    ]
    window = MainWindow(cameras=injected, data_dir=tmp_path)
    messages: list[str] = []
    original_status = window.status

    def collect(message: str) -> None:
        messages.append(message)
        original_status(message)

    window.status = collect  # type: ignore[method-assign]
    frames: list[object] = []
    window._bridge.resultReady.connect(frames.append)
    try:
        window.show()
        _pump(app)
        assert [window._ui.cameraTypeA.itemData(i) for i in range(window._ui.cameraTypeA.count())] == [
            "daheng",
            "miicam",
        ]
        window._open_camera.click()
        # 处理器每满 1 秒才刷新一次处理帧率，因此这里等「帧 + 非零 fps」同时成立。
        assert _wait_for(
            app,
            lambda: len(frames) >= 2
            and window._images[0]._qimage is not None
            and window._images[0]._fps > 0.0,
        ), messages
        assert not any(
            "CameraError" in message
            or "打开相机失败" in message
            or "相机打开失败" in message
            for message in messages
        ), messages
        assert window._images[0]._qimage is not None
        assert window._images[0]._fps > 0.0
        assert window._images[1]._qimage is not None
    finally:
        _assert_shutdown(window, app)


def test_camera_type_reaches_acquisition_worker(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """下拉只列真实后端；A/B 独立切换后核心按各自类型构造相机。"""
    import ao_shaping.drivers.ccd.common as ccd_common

    calls: list[str] = []

    def fake_create_camera(
        camera_type: str | None = None, **kwargs: object
    ) -> SimulatedCamera:
        calls.append(str(camera_type))
        cam_id = int(kwargs.get("cam_id", 0))
        return SimulatedCamera(cam_id=cam_id)

    monkeypatch.setattr(ccd_common, "create_camera", fake_create_camera)

    window = MainWindow(camera_count=2, data_dir=tmp_path)
    frames: list[object] = []
    window._bridge.resultReady.connect(frames.append)
    try:
        window.show()
        _pump(app)
        for combo in (window._ui.cameraTypeA, window._ui.cameraTypeB):
            assert [combo.itemData(i) for i in range(combo.count())] == [
                "daheng",
                "miicam",
            ]
        assert window._camera_type == "daheng"
        assert window._simulate is False

        # A/B 各自切换：异后端同 cam_id=0 合法。
        window._ui.cameraTypeA.setCurrentIndex(0)
        window._ui.cameraTypeB.setCurrentIndex(1)
        _pump(app)
        assert window._camera_type == "daheng"
        assert window._camera_type_b == "miicam"
        assert window._simulate is False
        window._open_camera.click()
        assert _wait_for(app, lambda: len(frames) >= 2)
        assert calls == ["daheng", "miicam"], calls
        window.close_cameras()
        _pump(app)

        # 内部注入 seam 仍可用：不经下拉直接注入模拟相机，注册表不再被调用。
        window._injected_cameras = [
            SimulatedCamera(cam_id=0, motion=(0.6, 0.4)),
            SimulatedCamera(cam_id=1, motion=(0.6, 0.4)),
        ]
        calls_before = len(calls)
        frames.clear()
        window._open_camera.click()
        assert _wait_for(app, lambda: len(frames) >= 2)
        assert len(calls) == calls_before, calls
    finally:
        _assert_shutdown(window, app)


def test_reopening_cameras_joins_old_acquisition_thread(
    app: QApplication, tmp_path: Path
) -> None:
    """重复打开相机：旧采集线程先退出，任一时刻只有一条采集线程。"""
    window = MainWindow(
        cameras=[
            SimulatedCamera(cam_id=0, motion=(0.6, 0.4)),
            SimulatedCamera(cam_id=1, motion=(0.6, 0.4)),
        ],
        data_dir=tmp_path,
    )
    frames: list[object] = []
    window._bridge.resultReady.connect(frames.append)
    try:
        window.show()
        _pump(app)
        window._open_camera.click()
        assert _wait_for(app, lambda: len(frames) >= 2)
        first_thread = window._acq_thread
        assert first_thread is not None
        assert len(_alive_acquisition_threads()) == 1

        # 不经过关闭按钮直接重开：open_cameras() 自己必须先收掉旧线程。
        window.open_cameras()
        _pump(app)
        assert first_thread.is_alive() is False
        assert window._acq_thread is not None
        assert window._acq_thread is not first_thread
        assert len(_alive_acquisition_threads()) == 1
        frames.clear()
        assert _wait_for(app, lambda: len(frames) >= 2)
    finally:
        _assert_shutdown(window, app)
