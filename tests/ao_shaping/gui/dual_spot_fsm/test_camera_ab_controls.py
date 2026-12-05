"""A/B 相机类型、曝光、自动曝光与设备回读的离屏回归。"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6.QtUiTools")
pytest.importorskip("PySide6.QtCore")

from PySide6.QtCore import QLibraryInfo
from PySide6.QtWidgets import QApplication

from ao_shaping.drivers.ccd import common as ccd_common
from ao_shaping.gui.dual_spot_fsm import MainWindow
from ao_shaping.tools.dual_spot_fsm.camera import SimulatedCamera


def _offscreen_plugin_available() -> bool:
    plugin_root = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    return any(
        (plugin_root / "platforms" / name).exists()
        for name in ("qoffscreen.dll", "libqoffscreen.so", "libqoffscreen.dylib")
    )


if not _offscreen_plugin_available():
    pytest.skip("Qt offscreen 平台插件缺失", allow_module_level=True)


@pytest.fixture(scope="module")
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _wait_for(app: QApplication, condition, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
        app.processEvents()
        if condition():
            return True
    return False


def _set_data(combo, key: str) -> None:
    index = combo.findData(key)
    assert index >= 0, f"相机类型 {key} 未出现在 {combo.objectName()}"
    combo.setCurrentIndex(index)


def test_ab_exposure_and_auto_exposure_are_independent_and_read_back_device(
    app: QApplication, tmp_path: Path
) -> None:
    cameras = [SimulatedCamera(cam_id=0), SimulatedCamera(cam_id=1)]
    window = MainWindow(cameras=cameras, data_dir=tmp_path)
    try:
        # 根因回归点：构造期初始相机类型同步不得清空注入相机。
        # 修复前 _select_initial_camera_type 会以“用户切换”清空 _injected_cameras，
        # 打开时改用新建模拟相机，AE/回读断言打到错误设备上。
        # 构造器以 list(cameras) 复制序列，因此按元素身份校验注入保留。
        assert window._injected_cameras is not None
        assert window._injected_cameras[0] is cameras[0]
        assert window._injected_cameras[1] is cameras[1]
        # 界面预先写下与设备不同的请求值：打开相机不得把它们写进设备。
        window._ui.exposureA.setValue(2000.0)
        window._ui.exposureB.setValue(7000.0)
        window._ui.autoExposureA.setChecked(True)
        window._ui.autoExposureB.setChecked(False)
        window.show()
        window._open_camera.click()
        assert _wait_for(app, lambda: window._last_result >= 1)

        # ---- 阶段一：打开沿用设备现有配置，界面值未下发 ----
        assert cameras[0].get_exposure_time_ms() == pytest.approx(1.0)
        assert cameras[1].get_exposure_time_ms() == pytest.approx(1.0)
        # 界面把 A 的 AE 勾成 True，但打开不写配置，两台设备 AE 仍是 False。
        assert cameras[0].get_auto_exposure_state()["enabled"] is False
        assert cameras[1].get_auto_exposure_state()["enabled"] is False
        # 回读标签显示设备真值 1.000 ms，而不是界面请求的 2.000 / 7.000 ms。
        assert _wait_for(
            app,
            lambda: (
                window._ui.exposureReadbackA.text() == "1.000 ms"
                and window._ui.exposureReadbackB.text() == "1.000 ms"
            ),
        )
        assert window._ui.exposureReadbackA.text() != "2.000 ms"
        assert window._ui.exposureReadbackB.text() != "7.000 ms"

        # ---- 阶段二：显式修改只落到被改的那台注入相机 ----
        window._ui.autoExposureB.setChecked(True)
        assert _wait_for(
            app,
            lambda: cameras[1].get_auto_exposure_state()["enabled"] is True,
        )
        assert cameras[0].get_auto_exposure_state()["enabled"] is False
        # AE 关掉时会回落写入该相机的手动曝光，同样只影响 B。
        window._ui.autoExposureB.setChecked(False)
        assert _wait_for(
            app,
            lambda: cameras[1].get_auto_exposure_state()["enabled"] is False,
        )
        assert cameras[0].get_auto_exposure_state()["enabled"] is False

        window._ui.exposureB.setValue(5500.0)
        assert _wait_for(
            app, lambda: cameras[1].get_exposure_time_ms() == pytest.approx(5.5)
        )
        assert cameras[0].get_exposure_time_ms() == pytest.approx(1.0)
        assert _wait_for(app, lambda: window._ui.exposureReadbackB.text() == "5.500 ms")
        # A 的回读仍是它自己的设备真值，未被 B 的修改污染。
        assert window._ui.exposureReadbackA.text() == "1.000 ms"
        # 控件保留用户请求值，不被设备回读反向改写。
        assert window._ui.exposureA.value() == 2000.0
        assert window._ui.exposureB.value() == 5500.0
    finally:
        window.shutdown()
        app.processEvents()


def test_ab_types_reach_respective_camera_constructors(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created: list[tuple[str, int]] = []

    def fake_create(camera_type: str, cam_id: int = 0, **kwargs) -> SimulatedCamera:
        created.append((camera_type, cam_id))
        return SimulatedCamera(cam_id=cam_id)

    monkeypatch.setattr(ccd_common, "create_camera", fake_create)
    window = MainWindow(simulate=False, data_dir=tmp_path)
    try:
        _set_data(window._ui.cameraTypeA, "daheng")
        _set_data(window._ui.cameraTypeB, "miicam")
        window.show()
        window._open_camera.click()
        assert _wait_for(app, lambda: window._last_result >= 1)
        # daheng 与 miicam 是不同后端：cam_id 均为 0（后端局部索引）合法。
        assert created == [("daheng", 0), ("miicam", 0)]
    finally:
        window.shutdown()
        app.processEvents()


def test_exposure_readback_uses_device_value_not_requested_value(
    app: QApplication, tmp_path: Path
) -> None:
    class QuantizedCamera(SimulatedCamera):
        def reset_exposure_time(self, time_ms: float) -> float:
            super().reset_exposure_time(time_ms)
            self.exposure_time_ms = round(float(time_ms) * 8.0) / 8.0
            return self.exposure_time_ms

    cameras = [QuantizedCamera(cam_id=0), QuantizedCamera(cam_id=1)]
    window = MainWindow(cameras=cameras, data_dir=tmp_path)
    try:
        # 打开前界面请求值与设备默认 1 ms 不同：打开不得写入设备。
        window._ui.exposureA.setValue(1800.0)
        window._ui.exposureB.setValue(6200.0)
        window._open_camera.click()
        assert _wait_for(app, lambda: window._last_result >= 1)
        assert cameras[0].get_exposure_time_ms() == pytest.approx(1.0)
        assert cameras[1].get_exposure_time_ms() == pytest.approx(1.0)
        assert _wait_for(
            app,
            lambda: (
                window._ui.exposureReadbackA.text() == "1.000 ms"
                and window._ui.exposureReadbackB.text() == "1.000 ms"
            ),
        )

        # 显式修改后才下发：设备把请求量化到 1/8 ms（2100us→2.125ms，
        # 6900us→6.875ms），回读必须显示量化后的设备真值。
        window._ui.exposureA.setValue(2100.0)
        window._ui.exposureB.setValue(6900.0)
        assert _wait_for(
            app,
            lambda: (
                cameras[0].get_exposure_time_ms() == pytest.approx(2.125)
                and cameras[1].get_exposure_time_ms() == pytest.approx(6.875)
            ),
        )
        assert cameras[0].get_exposure_time_ms() != pytest.approx(2.1)
        assert cameras[1].get_exposure_time_ms() != pytest.approx(6.9)
        assert _wait_for(
            app,
            lambda: (
                window._ui.exposureReadbackA.text() == "2.125 ms"
                and window._ui.exposureReadbackB.text() == "6.875 ms"
            ),
        )
        # 回读是设备真值而非请求值。
        assert window._ui.exposureReadbackA.text() != "2.100 ms"
        assert window._ui.exposureReadbackB.text() != "6.900 ms"
        # 回读只更新标签，不反向改写配置控件，避免 valueChanged 写回循环。
        assert window._ui.exposureA.value() == 2100.0
        assert window._ui.exposureB.value() == 6900.0
    finally:
        window.shutdown()
        app.processEvents()


def test_open_cameras_writes_no_device_configuration(
    app: QApplication, tmp_path: Path
) -> None:
    """打开相机不得下发曝光 / 开窗 / 自动曝光；显式修改只写被改的那台。"""

    class SpyCamera(SimulatedCamera):
        """统计设备配置写入次数的最小子类（方法名以 SimulatedCamera 源码为准）。"""

        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self.exposure_writes = 0
            self.window_writes = 0
            self.auto_exposure_writes = 0

        def reset_exposure_time(self, time_ms: float) -> float:
            self.exposure_writes += 1
            return super().reset_exposure_time(time_ms)

        def reset_window(
            self,
            center: tuple[int, int],
            size: tuple[int, int],
        ) -> tuple[tuple[int, int], tuple[int, int]]:
            self.window_writes += 1
            return super().reset_window(center, size)

        def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
            self.auto_exposure_writes += 1
            return super().enable_auto_exposure(enable, mode)

    spy_a = SpyCamera(cam_id=0)
    spy_b = SpyCamera(cam_id=1)
    window = MainWindow(cameras=[spy_a, spy_b], data_dir=tmp_path)
    try:
        # 把界面曝光 / 开窗 / 自动曝光都改成与设备默认（1 ms / 全幅 / AE 关）不同。
        window._ui.exposureA.setValue(2400.0)
        window._ui.exposureB.setValue(3300.0)
        window._ui.autoExposureA.setChecked(True)
        window._ui.roiX.setValue(300)
        window._ui.roiY.setValue(260)
        window.show()
        window._open_camera.click()
        assert _wait_for(app, lambda: window._last_result >= 1)
        assert window._acquiring

        # 打开阶段零写入：只走 open_existing_configuration + 触发模式归一化。
        for spy in (spy_a, spy_b):
            assert spy.exposure_writes == 0
            assert spy.window_writes == 0
            assert spy.auto_exposure_writes == 0

        # 显式改 B 曝光：只有 B 的曝光写入计数 +1，A 保持 0。
        window._ui.exposureB.setValue(3600.0)
        assert _wait_for(app, lambda: spy_b.exposure_writes == 1)
        assert spy_a.exposure_writes == 0
        assert spy_b.window_writes == 0
        assert spy_b.auto_exposure_writes == 0
    finally:
        window.shutdown()
        app.processEvents()
