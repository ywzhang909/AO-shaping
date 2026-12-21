"""开环整形页的离屏契约（假 SLM + 假相机，不碰真硬件）。

钉住四件事：
* 页面在 QT_QPA_PLATFORM=offscreen 下能建出来，且各操作都有可见控件；
* ShapingPage 的第三 tab 惰性创建并能释放设备；
* CCD 面板后台取帧、UI 定时上屏，下发后主动刷新；
* 生成并下发走 fake 句柄，且不会在 UI 线程直接调用 SDK。
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from ao_shaping.gui.ccd.beam_quality.frame_source import ExposureRange
from ao_shaping.gui.slm.open_loop_shaping_page import (
    CcdLivePanel,
    OpenLoopShapingPage,
)

_REQUIRED_BUTTONS = (
    "扫描设备",
    "连接",
    "断开",
    "刷新相机状态",
    "刷新配置",
    "同步",
    "设置波长",
    "设置模式（不提供 DVI）",
    "应用平移",
    "加载矫正 CSV",
    "清除矫正",
    "保存当前相位为底相位",
    "清除底相位",
    "用推荐值",
    "刷新当前显示相位",
    "应用叠加到 SLM",
    "生成相位预览",
    "生成并下发到 SLM",
    "从 CSV 加载并显示相位",
    "读取当前显示相位",
    "保存 SLM 配置",
    "保存当前相位 CSV…",
    "设为相位 A",
    "设为相位 B",
    "A 置全 0",
    "B 置全 0",
    "开始切换",
    "停止切换",
    "打开画面",
    "关闭画面",
)


class FakeHandle:
    """记录调用的假 SLM 句柄。"""

    def __init__(self) -> None:
        self.displayed: list[np.ndarray] = []
        self.phase_overlay_seen: list[Any] = []
        self.closed = False

    def display_data(self, gray: np.ndarray, *args: Any, **kwargs: Any) -> None:
        self.displayed.append(np.asarray(gray).copy())

    def set_phase_overlay(self, overlay: Any) -> None:
        self.phase_overlay_seen.append(overlay)

    def close(self) -> None:
        self.closed = True


class FakeState:
    def __init__(self) -> None:
        self.slm_number = 1
        self.handle: Any = None
        self.connected = False
        self.wavelength = 1064
        self.panel_size = (1920, 1200)
        self.bits = 10
        self.correction_enabled = True
        self.toggle_freq_hz = 1.0
        self.overlay_base = False
        self.base_phase: np.ndarray | None = None
        self.defocus_enabled = False
        self.defocus_focal_mm = -9999.0
        self.defocus_amount = 0.0
        self.blaze_enabled = False
        self.blaze_period_px = -1
        self.blaze_direction = "vertical"
        self.pupil_center = "960,690"


class FakeController:
    """只实现页面用到的接口，所有硬件动作记账。"""

    def __init__(self) -> None:
        self.state = FakeState()
        self.calls: list[str] = []

    def snapshot(self) -> dict[str, Any]:
        return {
            "slm_number": self.state.slm_number,
            "connected": self.state.connected,
            "wavelength": self.state.wavelength,
            "mode": "内存模式",
            "panel_size": self.state.panel_size,
            "bits": self.state.bits,
            "correction_enabled": self.state.correction_enabled,
            "displayed_memory": None,
            "base_phase": (
                {"shape": self.state.base_phase.shape}
                if self.state.base_phase is not None
                else None
            ),
            "overlay_base": self.state.overlay_base,
        }

    def scan_devices(self) -> list[Any]:
        self.calls.append("scan_devices")
        return []

    def scan_camera_status(self) -> list[dict[str, Any]]:
        self.calls.append("scan_camera_status")
        return [{"name": "假相机", "status": "空闲"}]

    def connect(self) -> str:
        self.calls.append("connect")
        self.state.connected = True
        self.state.handle = FakeHandle()
        return "已连接"

    def disconnect(self) -> str:
        self.calls.append("disconnect")
        self.state.connected = False
        return "已断开"

    def set_wavelength(self, nm: int) -> str:
        self.calls.append(f"wavelength:{nm}")
        return "波长已设置"

    def set_mode(self, label: str) -> str:
        self.calls.append(f"mode:{label}")
        return "模式已设置"

    def apply_shift(self, x: int, y: int) -> str:
        self.calls.append(f"shift:{x},{y}")
        return "平移已应用"

    def load_correction_csv(self, path: str) -> str:
        self.calls.append(f"correction:{path}")
        return "矫正已加载"

    def set_correction(self, enabled: bool) -> str:
        self.calls.append(f"correction_enabled:{enabled}")
        return "矫正开关已更新"

    def clear_correction(self) -> str:
        self.calls.append("clear_correction")
        self.state.correction_enabled = False
        return "矫正已清除"

    def refresh_config(self) -> dict[str, Any]:
        self.calls.append("refresh_config")
        self.state.wavelength = 532
        return {"serial": "FAKE", "wavelength": 532}

    def recommended_defocus_focal(self) -> float:
        self.calls.append("recommended_defocus_focal")
        return 152.0

    def capture_base_phase(self) -> str:
        self.calls.append("capture_base_phase")
        self.state.base_phase = np.zeros((8, 8), dtype=np.uint16)
        self.state.overlay_base = True
        return "底相位已保存"

    def clear_base_phase(self) -> str:
        self.calls.append("clear_base_phase")
        self.state.base_phase = None
        self.state.overlay_base = False
        return "底相位已清除"

    def apply_overlays(self) -> str:
        self.calls.append("apply_overlays")
        return "叠加已应用"

    def send_phase(self, phase: np.ndarray) -> str:
        """假控制器与真实控制器同序：锁内叠加 + 转灰度 + 下发。"""
        self.calls.append("send_phase")
        handle = self.state.handle
        if handle is None or not self.state.connected:
            raise RuntimeError("SLM 1 未连接，无法下发相位；请先连接设备")
        self.apply_overlays()
        arr = np.mod(np.asarray(phase, dtype=np.float64) / (2.0 * np.pi), 1.0)
        handle.display_data(np.round(arr * 1023.0).astype(np.uint16))
        return "相位已生成并下发到 SLM"

    def load_csv_phase(self, path: str) -> str:
        self.calls.append(f"load_csv_phase:{path}")
        return "CSV 相位已加载"

    def save_config(self) -> str:
        self.calls.append("save_config")
        return "配置已保存"

    def save_phase_csv(self, path: Any) -> str:
        self.calls.append(f"save_phase_csv:{path}")
        return "相位已保存"

    def read_displayed_phase(self) -> tuple[np.ndarray | None, str]:
        self.calls.append("read_displayed_phase")
        return np.zeros((8, 8), dtype=np.uint16), "相位已回读"

    def set_toggle_phase(self, slot: str, phase: np.ndarray | None) -> str:
        self.calls.append(f"toggle_{slot}:{phase is None}")
        return f"相位 {slot} 已设置"

    def start_toggle(self) -> str:
        self.calls.append(f"start_toggle:{self.state.toggle_freq_hz}")
        return "周期切换已开始"

    def stop_toggle(self) -> str:
        self.calls.append("stop_toggle")
        return "周期切换已停止"


class FakeSource:
    """同步产出固定帧的假帧源；接口与 FrameSource 一致。"""

    def __init__(self) -> None:
        self._frame = np.full((32, 32), 42, dtype=np.uint16)
        self._stopped = False
        self._running = True

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def fps(self) -> float:
        return 30.0

    @property
    def exposure_ms(self) -> float:
        return 0.5

    @property
    def exposure_range_ms(self) -> ExposureRange:
        return ExposureRange(0.01, 100.0)

    @property
    def serial(self) -> str | None:
        return None

    @property
    def readback_exposure_ms(self) -> float | None:
        return 0.5

    def require_dark_frame(self, *args: Any, **kwargs: Any) -> None:
        return None

    def start(self, on_frame: Any = None) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False
        self._stopped = True

    def drain_latest(self) -> tuple[np.ndarray, float] | None:
        return (self._frame.copy(), time.monotonic()) if self._running else None

    def set_exposure_ms(self, ms: float) -> float:
        return ms


def _drain_events(app: QApplication, ms: int = 400) -> None:
    """让 QRunnable / QTimer 的跨线程信号落地。"""
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        app.processEvents()
        QTest.qWait(10)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _make_page(app: QApplication) -> tuple[OpenLoopShapingPage, FakeController, FakeSource]:
    controller = FakeController()
    source = FakeSource()
    page = OpenLoopShapingPage(
        controller=controller,  # type: ignore[arg-type]
        ccd_source_factory=lambda _kind, _cam_id, _exposure: source,
    )
    page.show()
    app.processEvents()
    return page, controller, source


def test_page_builds_offscreen_with_all_operations(app: QApplication) -> None:
    page, _controller, _source = _make_page(app)
    try:
        assert page.isVisible()
        labels = {btn.text(): btn for btn in page.findChildren(QPushButton)}
        missing = [label for label in _REQUIRED_BUTTONS if label not in labels]
        assert not missing, f"缺失操作控件：{missing}"
        assert "未连接 SLM" in page._status.text()
        assert "CCD 未打开" in page._ccd._status.text()
    finally:
        page.close()
        app.processEvents()


def test_generate_send_uses_fake_handle_and_refreshes_ccd(app: QApplication) -> None:
    page, controller, source = _make_page(app)
    try:
        labels = {btn.text(): btn for btn in page.findChildren(QPushButton)}
        labels["连接"].click()
        _drain_events(app)
        assert controller.state.connected
        labels["打开画面"].click()
        _drain_events(app)
        assert page._ccd.frame_count > 0
        before = page._ccd.frame_count
        refreshed: list[bool] = []
        page._ccd.request_refresh = lambda: refreshed.append(True)  # type: ignore[method-assign]
        labels["生成并下发到 SLM"].click()
        _drain_events(app, 800)
        handle = controller.state.handle
        assert len(handle.displayed) == 1
        assert handle.displayed[0].shape == (1200, 1920)
        assert refreshed == [True]
        assert "send_phase" in controller.calls
        assert "apply_overlays" in controller.calls
        assert page._ccd.frame_count >= before
    finally:
        page.close()
        app.processEvents()


def test_basic_controls_dispatch_to_controller(app: QApplication) -> None:
    page, controller, _source = _make_page(app)
    try:
        labels = {btn.text(): btn for btn in page.findChildren(QPushButton)}
        labels["扫描设备"].click()
        labels["设置波长"].click()
        labels["设置模式（不提供 DVI）"].click()
        labels["应用平移"].click()
        labels["刷新相机状态"].click()
        labels["设为相位 A"].click()
        labels["开始切换"].click()
        labels["停止切换"].click()
        _drain_events(app, 1000)
        for token in (
            "scan_devices",
            "wavelength:1064",
            "mode:内存模式",
            "shift:0,0",
            "scan_camera_status",
            "toggle_A:False",
            "start_toggle:1.0",
            "stop_toggle",
        ):
            assert token in controller.calls, token
    finally:
        page.close()
        app.processEvents()


def test_overlay_and_csv_actions_dispatch(app: QApplication, tmp_path: Any) -> None:
    """叠加层与 CSV 路径都写到控制器状态，不自己重写叠加逻辑。"""
    page, controller, _source = _make_page(app)
    try:
        labels = {btn.text(): btn for btn in page.findChildren(QPushButton)}
        controller.state.panel_size = (2, 2)
        csv = tmp_path / "phase.csv"
        csv.write_text("0,1\n2,3\n", encoding="utf-8")
        page._base_edit.setText(str(csv))
        page._phase_csv_edit.setText(str(csv))
        page._defocus_check.setChecked(True)
        page._blaze_check.setChecked(True)
        page._blaze_period.setValue(48)
        page._pupil_center.setText("1000,700")
        labels["应用叠加到 SLM"].click()
        labels["从 CSV 加载并显示相位"].click()
        _drain_events(app, 1000)
        assert controller.state.defocus_enabled
        assert controller.state.blaze_enabled
        assert controller.state.blaze_period_px == 48
        assert controller.state.pupil_center == "1000,700"
        assert controller.state.base_phase is not None
        assert "apply_overlays" in controller.calls
        assert f"load_csv_phase:{csv}" in controller.calls
    finally:
        page.close()
        app.processEvents()


def test_release_devices_closes_slm_and_ccd(app: QApplication) -> None:
    page, controller, source = _make_page(app)
    try:
        labels = {btn.text(): btn for btn in page.findChildren(QPushButton)}
        labels["连接"].click()
        labels["打开画面"].click()
        _drain_events(app)
        page.release_devices()
        assert "disconnect" in controller.calls
        assert "stop_toggle" in controller.calls
        assert source._stopped
        assert not source.is_running
    finally:
        page.close()
        app.processEvents()


def test_supporting_operations_dispatch(app: QApplication) -> None:
    """Streamlit 的辅助操作在 Qt 页都有对应入口，且不绕开控制器。"""
    page, controller, _source = _make_page(app)
    try:
        labels = {btn.text(): btn for btn in page.findChildren(QPushButton)}
        labels["同步"].click()
        _drain_events(app)
        assert page._wavelength_spin.value() == 532
        assert "refresh_config" in controller.calls

        labels["用推荐值"].click()
        _drain_events(app)
        assert page._focal_spin.value() == 152.0

        labels["清除矫正"].click()
        _drain_events(app)
        assert "clear_correction" in controller.calls

        page._base_edit.setText("ignored.csv")
        labels["保存当前相位为底相位"].click()
        _drain_events(app)
        assert controller.state.base_phase is not None
        assert page._base_edit.text() == ""
        assert "已保存" in page._base_phase_status.text()

        labels["清除底相位"].click()
        _drain_events(app)
        assert controller.state.base_phase is None
        assert "未设置" in page._base_phase_status.text()

        labels["刷新当前显示相位"].click()
        _drain_events(app)
        assert "当前显示来源：相位已回读" in page._preview_source.text()
    finally:
        page.close()
        app.processEvents()


def test_ccd_refresh_discards_frames_cached_before_send(app: QApplication) -> None:
    """下发后只显示新到达的帧，不能把旧缓存误标成刷新成功。"""
    page, _controller, source = _make_page(app)
    try:
        labels = {btn.text(): btn for btn in page.findChildren(QPushButton)}
        labels["打开画面"].click()
        _drain_events(app)
        before = page._ccd.frame_count
        source.drain_latest = lambda: (source._frame.copy(), 0.0)  # type: ignore[method-assign]
        page._ccd.request_refresh()
        assert page._ccd.frame_count == before
        assert "等待 CCD 下一帧" in page._ccd._status.text()
        source.drain_latest = lambda: (source._frame.copy(), time.monotonic())  # type: ignore[method-assign]
        page._ccd.poll_now()
        assert page._ccd.frame_count == before + 1
    finally:
        page.close()
        app.processEvents()


def test_shaping_page_open_loop_tab_is_lazy(app: QApplication) -> None:
    """页 2 的第三 tab 首次切到才建；切走释放设备。"""
    from ao_shaping.gui.slm.dynamic_shaping_page import ShapingPage

    page = ShapingPage()
    page.show()
    app.processEvents()
    try:
        assert page.tabs.count() == 3
        assert page._open_loop_page is None
        page.tabs.setCurrentIndex(2)
        _drain_events(app)
        assert page._open_loop_page is not None
        assert page.tabs.tabText(2) == "开环整形"
        released: list[bool] = []
        page._open_loop_page.release_devices = lambda: released.append(True)  # type: ignore[method-assign]
        page.tabs.setCurrentIndex(0)
        assert released == [True]
    finally:
        page.close()
        app.processEvents()


def test_ccd_panel_stop_is_idempotent(app: QApplication) -> None:
    panel = CcdLivePanel(source_factory=lambda *_args: FakeSource())
    panel.show()
    app.processEvents()
    try:
        panel.stop()
        panel.stop()
        assert panel.source is None
        assert panel.frame_count == 0
    finally:
        panel.close()
        app.processEvents()
