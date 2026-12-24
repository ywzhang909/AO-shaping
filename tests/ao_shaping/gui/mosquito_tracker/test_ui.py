"""离屏 GUI 冒烟测试：读数、过期帧过滤、连接表单、录像控制与关闭释放。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from loguru import logger
from PySide6.QtCore import QPoint, QRectF
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QScrollArea

from ao_shaping.gui.mosquito_tracker.channels import (
    ChannelWeightConfig,
    default_channel_config_path,
)
from ao_shaping.gui.mosquito_tracker.detector import (
    CONTINUITY_CONFIG,
    DEFAULT_CONFIG,
    JITTER_CONFIG,
    DetectionConfig,
    FrameAnalysis,
    Observation,
)
from ao_shaping.gui.mosquito_tracker.recorder import RecorderStatus
from ao_shaping.gui.mosquito_tracker.preroll_calibration import (
    CalibrationProgress,
    CalibrationResult,
)
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    SIM_BASE_EXPOSURE_MS,
)
from ao_shaping.gui.mosquito_tracker.ui import (
    SENSITIVITY_PRESETS,
    MosquitoImagePanel,
    MosquitoMonitorWindow,
)
from ao_shaping.gui.mosquito_tracker.preview_channel import shrink
from ao_shaping.gui.mosquito_tracker.worker import MonitorFrame, MonitorStatus

#: 06 卡片里直接写在控件构造处的界面默认值（不是 DetectionConfig 字段）：
#: 这些控件不随 DEFAULT_CONFIG 变化，断言必须引用界面自身的常量，
#: 以免把界面本意（如 240 px/s 显示为 px/帧）误当成配置漂移。
UI_MAX_DISPLACEMENT_PX = 4.0
UI_MIN_DISPLACEMENT_PX = 0.0
UI_MIN_SPEED_PX_S = 0.0
UI_MAX_SPEED_PX_S = 240.0
UI_STATIC_DISPLACEMENT_PX = 0.5
UI_STATIC_SECONDS = 0.25
UI_EXPOSURE_STABLE_MEAN_ABS = 1.0
UI_EXPOSURE_STABLE_SECONDS = 1.0

#: 空白帧：叠加层画出的标记在本底色上与背景明显不同。
_FRAME = np.full((17, 25), 100, dtype=np.uint8)


class FakeWorker:
    """只记录调用、不启动线程的界面替身（含录像接口，与真实 worker 同签名）。"""

    def __init__(self) -> None:
        self.status_snapshot = MonitorStatus(
            state="running",
            message="运行中",
            source="usb:0",
            background_frames=3,
            # 预卷目标的真实量级（DetectionConfig.bg_frames=360，合法区间 20–1000）；
            # 改成比常规下限还小的值时，旧用例会在 QSpinBox 下限夹取上失真。
            background_target=360,
            exposure_ms=10.0,
            fps=30.0,
            frames_processed=12,
            generation=0,
            observations=5,
            confirmed_targets=2,
            detected_frames=3,
            confirmed_frames=2,
        )
        self.frame: MonitorFrame | None = None
        self.connect_calls: list[CameraSourceSpec] = []
        self.disconnect_calls = 0
        self.rebuild_calls: list[int | None] = []
        self.shutdown_calls = 0
        self.recording_snapshot = RecorderStatus()
        self.configure_calls: list[tuple[bool, float, float]] = []
        self.configure_error: Exception | None = None
        self.detection_calls: list[dict[str, object]] = []
        self.detection_error: Exception | None = None
        self.exposure_calls: list[float] = []
        self.preroll_calibration_calls: list[bool] = []
        self.channel_calls: list[ChannelWeightConfig] = []
        self.channel_error: Exception | None = None
        self.diagnostic_processed_calls: list[bool] = []

    def set_diagnostic_processed(self, enabled: bool) -> None:
        self.diagnostic_processed_calls.append(bool(enabled))

    def set_exposure_ms(self, exposure_ms: float) -> None:
        self.exposure_calls.append(float(exposure_ms))

    def last_exposure_result(self) -> tuple[float, float | None, str | None] | None:
        return None

    def request_preroll_calibration(
        self,
        *,
        do_dark: bool = False,
    ) -> None:
        self.preroll_calibration_calls.append(bool(do_dark))

    def preroll_progress(self) -> CalibrationProgress:
        return CalibrationProgress()

    def last_preroll_result(self) -> CalibrationResult | None:
        return None

    def configure_channel_weights(self, config: ChannelWeightConfig) -> None:
        if self.channel_error is not None:
            raise self.channel_error
        self.channel_calls.append(config)

    def status(self) -> MonitorStatus:
        return self.status_snapshot

    def latest(self) -> MonitorFrame | None:
        return self.frame

    def take_preview(self) -> MonitorFrame | None:
        """取走即空：模拟真实 worker 的覆盖式预览槽；界面靠 _last_shown_frame 保持画面。"""
        frame = self.frame
        return frame

    def connect(self, spec: CameraSourceSpec) -> None:
        self.connect_calls.append(spec)

    def disconnect(self) -> None:
        self.disconnect_calls += 1

    def rebuild_background(self, bg_frames: int | None = None) -> None:
        self.rebuild_calls.append(bg_frames)

    def configure_recording(
        self, enabled: bool, pre_roll_s: float = 1.5, post_roll_s: float = 3.0
    ) -> None:
        if self.configure_error is not None:
            raise self.configure_error
        self.configure_calls.append((enabled, pre_roll_s, post_roll_s))
        self.recording_snapshot = replace(
            self.recording_snapshot, enabled=enabled, error=""
        )

    def configure_detection(self, **changes: object) -> None:
        if self.detection_error is not None:
            raise self.detection_error
        self.detection_calls.append(dict(changes))

    def recording_status(self) -> RecorderStatus:
        return self.recording_snapshot

    def shutdown(self, timeout: float = 8.0) -> None:
        self.shutdown_calls += 1


def _analysis(
    *,
    target: Observation | None,
    delta: tuple[float, float] | None,
    confirmed: tuple[Observation, ...] | None = None,
    frame_index: int = 2,
) -> FrameAnalysis:
    return FrameAnalysis(
        frame_index=frame_index,
        valid=True,
        invalid_reason="",
        detections=(),
        confirmed=() if confirmed is None else confirmed,
        target=target,
        center=(12.0, 8.0),
        delta=delta,
    )


def _frame(analysis: FrameAnalysis, generation: int = 0) -> MonitorFrame:
    return MonitorFrame(
        frame=_FRAME,
        analysis=analysis,
        fps=30.0,
        exposure_ms=10.0,
        generation=generation,
        sequence=1,
    )


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    # offscreen 平台默认无字体；显式加载中文字体，让截图文字可读。
    for font_path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    ):
        if QFontDatabase.addApplicationFont(font_path) >= 0:
            break
    app.setFont(QFont("Microsoft YaHei", 9))
    return app


@pytest.fixture
def fake_worker() -> FakeWorker:
    return FakeWorker()


@pytest.fixture
def window(qapp: QApplication, fake_worker: FakeWorker):
    widget = MosquitoMonitorWindow(worker=fake_worker)
    yield widget
    widget.close()


@pytest.mark.parametrize(
    ("width", "height"),
    [(1280, 800), (1366, 768), (1440, 900), (1920, 1080)],
)
def test_sidebar_has_no_horizontal_overflow(
    qapp: QApplication, fake_worker: FakeWorker, width: int, height: int
) -> None:
    """侧栏在常见分辨率下不出现水平滚动条、卡片不超宽。

    回归依据：改前 07 卡片把 8 个通道权重排成一整行，1280×800 下侧栏内容宽超出
    视口，底部出现水平滚动条并截断右侧控件。改为从 360 起自适应、07 卡片三行排布后，
    要求在 1280×800 及以上内容宽都不超过视口宽（允许 1 px 取整误差）。
    """
    widget = MosquitoMonitorWindow(worker=fake_worker)
    try:
        widget.resize(width, height)
        widget.show()
        qapp.processEvents()
        scroll = widget.findChild(QScrollArea, "sidebarScroll")
        assert scroll is not None
        viewport = scroll.viewport().width()
        content = scroll.widget()
        assert content is not None
        assert scroll.horizontalScrollBar().maximum() == 0
        assert content.minimumSizeHint().width() <= viewport + 1
    finally:
        widget.close()


def test_window_constructs_with_expected_controls(window: MosquitoMonitorWindow) -> None:
    assert not hasattr(window, "source_combo")  # 相机类型下拉已移除，按文本/表格推断
    assert window.target_caption.text() == "来源索引 / 地址 / 视频路径"
    assert window.bg_frames_spin.value() >= 20
    assert window.status_value.text() == "运行中"
    assert "运行中" in window.status_message.text()
    assert "obs=5" in window.status_message.text()
    assert "targets=2" in window.status_message.text()
    assert "detF=3" in window.status_message.text()
    assert "confF=2" in window.status_message.text()
    assert window.detected_frames_value.text() == "3"
    assert window.confirmed_frames_value.text() == "2"
    assert window.center_value.text() == "--"


def test_galvo_debug_button_opens_modeless_dialog(
    window: MosquitoMonitorWindow,
) -> None:
    """主窗口入口只创建对话框，不在打开时连接串口或下发运动。"""
    assert window.galvo_button.text() == "振镜调试"
    assert window._galvo_dialog is None

    window.galvo_button.click()

    dialog = window._galvo_dialog
    assert dialog is not None
    assert dialog.isVisible()
    assert not dialog.isModal()
    dialog.close()


def test_window_close_stops_injected_galvo_controller(
    qapp: QApplication, fake_worker: FakeWorker
) -> None:
    """振镜扫描与相机采集一样属于窗口持有的后台资源，关闭时必须停止。"""

    class _ClosableGalvo:
        closed = False

        def close(self) -> None:
            self.closed = True

    controller = _ClosableGalvo()
    widget = MosquitoMonitorWindow(
        worker=fake_worker,
        galvo_controller=controller,  # type: ignore[arg-type]
    )
    widget.close()
    assert controller.closed


def test_algorithm_card_removed_and_detection_params_collapsed(
    window: MosquitoMonitorWindow,
) -> None:
    """卡片 04「算法口径」已删除；06 具体参数默认收进二级菜单且不占版面。"""
    texts = [label.text() for label in window.findChildren(QLabel)]
    assert not any("算法口径" in text for text in texts)
    assert not any("归一　R = D/(255-B)" in text for text in texts)

    # 细参数收在模态对话框里；预设与应用按钮留在侧栏。
    assert window.advanced_params_button.isVisibleTo(window)
    assert window.advanced_dialog.isHidden() is True
    assert window.detection_preset_combo.isVisibleTo(window)
    assert window.apply_detection_params_button.isVisibleTo(window)


def test_advanced_dialog_open_and_cancel_do_not_change_values_or_apply(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """打开/取消对话框只切可见性：不改数值、不调用 configure_detection。"""
    before = {
        "thr": window.thr_spin.value(),
        "raw_floor": window.raw_floor_spin.value(),
        "min_area": window.min_area_spin.value(),
    }
    dialog = _open_advanced(window)
    assert dialog.isHidden() is False
    dialog.cancel_button.click()
    assert dialog.isHidden() is True
    after = {
        "thr": window.thr_spin.value(),
        "raw_floor": window.raw_floor_spin.value(),
        "min_area": window.min_area_spin.value(),
    }
    assert after == before
    assert fake_worker.detection_calls == []


def test_display_mode_switches_to_processed_mask(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """显示模式切到「处理后」：面板改画判定掩膜，并通知 worker 附带诊断图。"""
    mask = np.zeros_like(_FRAME)
    mask[3:6, 4:9] = 255
    fake_worker.frame = _frame(
        replace(_analysis(target=None, delta=None), processed=mask)
    )
    window.refresh_from_worker()
    assert window.panel.view_mode == "original"
    assert fake_worker.diagnostic_processed_calls == []

    index = window.display_mode_combo.findData("processed")
    window.display_mode_combo.setCurrentIndex(index)
    assert window.panel.view_mode == "processed"
    assert window.display_mode_hint.isVisibleTo(window)
    assert fake_worker.diagnostic_processed_calls == [True]

    window.display_mode_combo.setCurrentIndex(
        window.display_mode_combo.findData("original")
    )
    assert window.panel.view_mode == "original"
    assert fake_worker.diagnostic_processed_calls == [True, False]


def test_processed_view_falls_back_when_frame_has_no_mask(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """「处理后」模式下，不带掩膜的帧不退回原始图，避免与所选口径不符。"""
    fake_worker.frame = _frame(_analysis(target=None, delta=None))
    window.display_mode_combo.setCurrentIndex(
        window.display_mode_combo.findData("processed")
    )
    window.refresh_from_worker()
    assert window.panel.view_mode == "processed"
    # 该帧没带掩膜时画占位而不是原始图，避免与所选口径不符。
    assert window.panel.has_frame is False

def test_fps_reads_throttled_status_not_single_frame_hint(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """界面 FPS 来自 worker 低频推送的真实帧间隔，回放源固定帧率不得冒充。"""
    from dataclasses import replace

    fake_worker.frame = _frame(_analysis(target=None, delta=None))
    assert fake_worker.frame.fps == 30.0
    fake_worker.status_snapshot = replace(fake_worker.status_snapshot, fps=999.0)
    window.refresh_from_worker()
    assert window.fps_value.text() == "999.0 fps"

    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot, fps=0.0, state="disconnected"
    )
    window.refresh_from_worker()
    assert window.fps_value.text() == "--"


def test_refresh_shows_center_target_and_pixel_delta(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    target = Observation(7, 2, 15.0, 6.0, 14, 5, 2, 2, 4, 0.8)
    fake_worker.frame = _frame(_analysis(target=target, delta=(3.0, -2.0)))
    window.refresh_from_worker()

    assert window.center_value.text() == "(12.0, 8.0)"
    assert window.target_value.text() == "#7 · (15.0, 6.0)"
    assert window.delta_x_value.text() == "3.0"
    assert window.delta_y_value.text() == "-2.0"
    assert window.panel.has_frame is True


def test_rebuild_generation_with_no_frame_clears_readouts(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """重建期间 worker.latest() 为 None 且 generation 递增 → UI 立即清屏。"""
    target = Observation(7, 2, 15.0, 6.0, 14, 5, 2, 2, 4, 0.8)
    fake_worker.frame = _frame(_analysis(target=target, delta=(3.0, -2.0)))
    window.refresh_from_worker()
    assert window.delta_x_value.text() == "3.0"

    fake_worker.frame = None
    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot, generation=9, background_frames=0
    )
    window.refresh_from_worker()
    assert window.target_value.text() == "--"
    assert window.delta_x_value.text() == "--"
    assert window.delta_y_value.text() == "--"
    assert window.panel.has_frame is False


def test_no_detection_clears_target_and_delta(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    target = Observation(7, 2, 15.0, 6.0, 14, 5, 2, 2, 4, 0.8)
    fake_worker.frame = _frame(_analysis(target=target, delta=(3.0, -2.0)))
    window.refresh_from_worker()
    assert window.delta_x_value.text() == "3.0"

    fake_worker.frame = _frame(_analysis(target=None, delta=None))
    window.refresh_from_worker()
    assert window.target_value.text() == "--"
    assert window.target_state.text() == "未检出"
    assert window.delta_x_value.text() == "--"
    assert window.delta_y_value.text() == "--"


def test_stale_generation_is_not_displayed(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    target = Observation(7, 2, 15.0, 6.0, 14, 5, 2, 2, 4, 0.8)
    fake_worker.frame = _frame(_analysis(target=target, delta=(3.0, -2.0)))
    window.refresh_from_worker()
    assert window.delta_x_value.text() == "3.0"

    fake_worker.frame = _frame(
        _analysis(target=target, delta=(99.0, 99.0)), generation=1
    )
    window.refresh_from_worker()
    assert window.delta_x_value.text() == "--"
    assert window.panel.has_frame is False


def test_connect_form_validates_before_issuing_request(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    # 不再有类型下拉：空 RTSP 用显式的 rtsp: 前缀模拟（空目标应被拦截）。
    window.target_edit.setText("rtsp:")
    window.request_connect()
    assert fake_worker.connect_calls == []
    assert "rtsp" in window.hint_label.text()

    window.target_edit.setText("rtsp://127.0.0.1/live")
    window.request_connect()
    assert fake_worker.connect_calls == [
        CameraSourceSpec("rtsp", "rtsp://127.0.0.1/live")
    ]

    window.target_edit.setText("usb:abc")
    window.request_connect()
    assert len(fake_worker.connect_calls) == 1

    window.target_edit.setText("usb:2")
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec(kind="usb", target="2")


def test_source_kind_inference_from_text_and_table(window: MosquitoMonitorWindow) -> None:
    """无类型下拉：显式前缀 / 流地址 / 视频路径 / 表格选中项都要正确推断。"""
    from ao_shaping.gui.mosquito_tracker.sources import CameraEntry
    from ao_shaping.gui.mosquito_tracker.ui_cameras import infer_source_target

    assert infer_source_target("daheng:0") == ("daheng", "0")
    assert infer_source_target("miicam:0") == ("miicam", "0")
    assert infer_source_target("usb:1") == ("usb", "1")
    assert infer_source_target("rtsp://127.0.0.1/live")[0] == "rtsp"
    assert infer_source_target("scene.avi") == ("sim", "scene.avi")
    assert infer_source_target("0") == ("daheng", "0")
    entry = CameraEntry("FHD Webcam", "usb", "0")
    assert infer_source_target("1", selected=entry) == ("usb", "1")
    # 浏览本地视频时即使表格仍选中相机，也必须推断为 sim。
    assert infer_source_target("scene.avi", selected=entry) == ("sim", "scene.avi")


def test_manual_source_entry_keeps_url_video_prefix_and_unenumerated_index_paths(
    window: MosquitoMonitorWindow,
    fake_worker: FakeWorker,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """手工来源框不是冗余：相机列表只枚举本机设备，其余入口仍须可用。"""
    import ao_shaping.gui.mosquito_tracker.ui_cameras as ui_cameras
    from ao_shaping.gui.mosquito_tracker.sources import CameraEntry

    # 本地视频路径（即使表格选中相机也按 sim 处理）。
    window.set_camera_entries([CameraEntry("SN001", "daheng", "0")])
    window.camera_table.selectRow(0)
    video = tmp_path / "scene.avi"
    video.write_bytes(b"\x00")
    window.target_edit.setText(str(video))
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec("sim", str(video))

    # RTSP/流地址。
    window.target_edit.setText("rtsp://127.0.0.1/live")
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec(
        "rtsp", "rtsp://127.0.0.1/live"
    )

    # 显式 kind:target 前缀（未在列表中出现的类型/索引）。
    window.target_edit.setText("miicam:3")
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec("miicam", "3")

    # 大恒历史 SDK 1 基编号归一化：单相机 daheng:1 → daheng:0。
    window.target_edit.setText("daheng:1")
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec("daheng", "0")

    # 裸整数且设备列表不可用（未枚举索引）时仍按大恒索引入口下发。
    monkeypatch.setattr(ui_cameras, "_daheng_available_ids", lambda: [])
    window.set_camera_entries([])
    window.target_edit.setText("7")
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec("daheng", "7")


def test_camera_table_selection_infers_kind_without_dropdown(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    from ao_shaping.gui.mosquito_tracker.sources import CameraEntry

    window.set_camera_entries([CameraEntry("SN001", "daheng", "0")])
    window.camera_table.selectRow(0)
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec("daheng", "0")
    assert not window.browse_button.isVisible()


def test_camera_table_selects_mii_cam_without_type_dropdown(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    from ao_shaping.gui.mosquito_tracker.sources import CameraEntry

    window.set_camera_entries([CameraEntry("IUA4100KPA · VID_0547&PID_13F6", "miicam", "0")])
    window.camera_table.selectRow(0)
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec("miicam", "0")
    assert not window.browse_button.isVisible()
    assert not window.resolution_combo.isVisible()


def test_disconnect_click_does_not_reconnect(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """回归：已连接（按钮显示「断开」）时点击只断开，不发起连接。"""
    window.refresh_from_worker()
    assert window.connect_button.text() == "断开"
    before = list(fake_worker.connect_calls)
    window.connect_button.click()
    assert fake_worker.connect_calls == before


def test_camera_list_selection_fills_form(window: MosquitoMonitorWindow) -> None:
    from ao_shaping.gui.mosquito_tracker.sources import CameraEntry

    window.set_camera_entries(
        [CameraEntry("DirectShow #0", "usb", "0"), CameraEntry("DirectShow #1", "usb", "1")]
    )
    assert window.camera_table.rowCount() == 2
    assert window.camera_table.item(1, 0).text() == "DirectShow #1"
    window.camera_table.selectRow(1)
    assert window._infer_source() == ("usb", "1")
    assert window.target_edit.text() == "1"


def test_resolution_modes_default_to_highest_and_flow_into_spec(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """档位下拉首项为「最高（自动）」，选中档位随连接请求下发。"""
    assert CameraSourceSpec("usb", "0").resolution is None
    window.set_resolution_modes([(1920, 1080), (1280, 720), (640, 480)])
    assert window.resolution_combo.itemText(0) == "最高（自动）"
    assert window._current_resolution() is None

    window.target_edit.setText("usb:1")
    window.request_connect()
    assert fake_worker.connect_calls[-1].resolution is None

    window.resolution_combo.setCurrentIndex(2)  # 1280×720
    window.request_connect()
    assert fake_worker.connect_calls[-1].resolution == (1280, 720)


def test_rebuild_and_close_delegate_to_worker(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    window.bg_frames_spin.setValue(120)
    window.request_rebuild_background()
    assert fake_worker.rebuild_calls == [120]

    window.close()
    assert window._timer.isActive() is False
    assert fake_worker.shutdown_calls == 1


def test_close_still_shuts_worker_when_galvo_close_raises(
    qapp: QApplication, fake_worker: FakeWorker
) -> None:
    """振镜释放抛错不得截断关闭流程：采集线程仍要停，关闭事件照常接受。"""

    class _BrokenGalvo:
        closed = 0

        def close(self) -> None:
            self.closed += 1
            raise RuntimeError("振镜释放失败")

    controller = _BrokenGalvo()
    widget = MosquitoMonitorWindow(
        worker=fake_worker,
        galvo_controller=controller,  # type: ignore[arg-type]
    )
    widget.close()
    assert controller.closed == 1
    assert fake_worker.shutdown_calls == 1
    assert widget._timer.isActive() is False


def test_shutdown_resources_is_idempotent(
    qapp: QApplication, fake_worker: FakeWorker
) -> None:
    """窗口关闭与 ``aboutToQuit`` 共用同一收尾函数：重复调用只释放一次。"""
    widget = MosquitoMonitorWindow(worker=fake_worker)
    widget.shutdown_resources()
    widget.shutdown_resources()
    widget.close()
    assert fake_worker.shutdown_calls == 1


def test_refresh_render_failure_keeps_frame_and_does_not_raise(
    qapp: QApplication, fake_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """渲染步骤抛错时：帧不丢、异常不外泄、其余步骤继续、同一步骤不重复刷日志。"""
    widget = MosquitoMonitorWindow(worker=fake_worker)
    try:
        fake_worker.frame = _frame(_analysis(target=None, delta=None))
        rendered: list[object] = []

        def _explode(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("渲染失败")

        monkeypatch.setattr(widget, "_apply_target", _explode)
        monkeypatch.setattr(widget, "_apply_status", _explode)
        # 后续步骤仍须执行：用录像刷新作为探针。
        monkeypatch.setattr(
            widget,
            "_refresh_recording",
            lambda: rendered.append("recording"),
        )
        warnings: list[str] = []

        def _advise(step: str, exc: BaseException) -> None:
            warnings.append(step)

        monkeypatch.setattr(widget, "_on_render_failure", _advise)

        widget.refresh_from_worker()
        widget.refresh_from_worker()

        assert rendered == ["recording", "recording"]
        assert warnings == ["状态", "画面", "状态", "画面"]
        # 新帧已从预览槽取走并留在界面持有的「上一帧」里，下一拍还能继续画。
        assert fake_worker.frame is not None
        assert widget._last_shown_frame is not None
    finally:
        widget.close()


def test_refresh_failure_hint_does_not_flood(
    qapp: QApplication, fake_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同一步骤连续失败只记一次日志（提示文案每拍更新但不刷 traceback）。"""
    widget = MosquitoMonitorWindow(worker=fake_worker)
    try:
        logged: list[str] = []
        sink_id = logger.add(lambda message: logged.append(message.record["message"]), level="WARNING")

        def _explode(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("渲染失败")

        monkeypatch.setattr(widget, "_apply_target", _explode)
        monkeypatch.setattr(widget, "_show_hint", lambda *_a, **_k: None)
        widget.refresh_from_worker()
        widget.refresh_from_worker()
        logger.remove(sink_id)

        failures = [m for m in logged if "界面渲染步骤失败" in m]
        assert failures == ["界面渲染步骤失败：画面"]
    finally:
        widget.close()


def test_bg_frames_editable_before_connect_and_applied_on_connect(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """未连接时预卷帧数可编辑；连接前先把界面值下发给工作线程，再发起连接。"""
    fake_worker.status_snapshot = MonitorStatus(
        state="disconnected", message="未连接", source="", generation=0
    )
    window._apply_controls(fake_worker.status())
    assert window.bg_frames_spin.isEnabled() is True
    assert window.rebuild_button.isEnabled() is False  # 重建仍需真实连接

    window.bg_frames_spin.setValue(240)
    assert fake_worker.detection_calls == []  # 未连接不盲发

    window.target_edit.setText("rtsp://127.0.0.1/live")
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec(
        "rtsp", "rtsp://127.0.0.1/live"
    )
    # FakeWorker 的 background_target=360，界面 240 → 连接前先配置成 240。
    assert fake_worker.detection_calls == [{"bg_frames": 240}]
    assert fake_worker.rebuild_calls == []


def test_connect_with_unchanged_bg_frames_does_not_reconfigure(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """界面值与工作线程目标一致时不下发多余配置。"""
    window.bg_frames_spin.setValue(int(fake_worker.status().background_target))
    window.target_edit.setText("rtsp://127.0.0.1/live")
    window.request_connect()
    assert len(fake_worker.connect_calls) == 1
    assert fake_worker.detection_calls == []
    assert fake_worker.rebuild_calls == []


def test_initial_bg_frames_follows_worker_target(
    qapp: QApplication, fake_worker: FakeWorker
) -> None:
    """初值照抄工作线程的 background_target；与连接前下发值必须是同一口径。

    回归依据：旧实现初值读的是 DetectionConfig.bg_frames（360），而连接前下发比较
    用的是 status().background_target（滑块 20–1000 裁剪后的目标）。旧用例把工作线程
    目标 3 塞进滑块会被 QSpinBox 夹到 20，于是"值没改"也触发一次多余的下发。改成
    同口径后，未改动的界面值等于工作线程目标，连接前不再下发多余配置。
    """
    widget = MosquitoMonitorWindow(worker=fake_worker)
    try:
        assert widget.bg_frames_spin.value() == int(fake_worker.status().background_target)
    finally:
        widget.close()


# --------------------------------------------------------------------- 录像控制
def test_recording_controls_default_to_1_5_and_3_seconds(
    window: MosquitoMonitorWindow,
) -> None:
    """默认预卷 1.5 s、录后 3 s，开关默认关闭，未产生任何下发调用。"""
    assert window.record_enabled_check.isChecked() is False
    assert window.pre_roll_spin.value() == pytest.approx(1.5)
    assert window.post_roll_spin.value() == pytest.approx(3.0)
    assert window.pre_roll_spin.suffix() == " s"
    assert window.record_state.text() == "未启用"
    assert window.recording_pill.isHidden() is True
    assert window.clip_path_value.text() == "--"
    assert window.copy_clip_button.isEnabled() is False


def test_enabling_recording_sends_full_configuration(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """勾选开关与改秒数都各下发一次完整 (enabled, pre, post) 配置。"""
    window.pre_roll_spin.setValue(2.0)
    window.post_roll_spin.setValue(4.5)
    window.record_enabled_check.setChecked(True)
    fake_worker.configure_calls.clear()

    window.refresh_from_worker()
    assert fake_worker.recording_snapshot.enabled is True
    # 启用后胶囊立即出现「录像就绪」，状态行同步。
    assert window.recording_pill.isHidden() is False
    assert "录像就绪" in window.recording_pill.text()
    assert window.record_state.text() == "录像就绪"

    # 再调秒数：只差一个开关，仍带完整画面值一起下发。
    window.post_roll_spin.setValue(5.0)
    assert fake_worker.configure_calls[-1] == (True, 2.0, 5.0)

    window.record_enabled_check.setChecked(False)
    assert fake_worker.configure_calls[-1] == (False, 2.0, 5.0)
    assert window.recording_pill.isHidden() is True
    assert window.record_state.text() == "未启用"


def test_recording_status_renders_clip_count_path_and_dropped_frames(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """状态快照里的片段数、丢帧数与最近路径（长路径中间省略、tooltip 给全）。"""
    long_path = (
        "artifacts/mosquito_clips/20261209_015500_t7_f180_001.mp4"
    )
    fake_worker.recording_snapshot = RecorderStatus(
        enabled=True,
        recording=False,
        clip_count=3,
        last_path=long_path,
        dropped_frames=2,
    )
    window.refresh_from_worker()

    assert window.record_clips_value.text() == "3 段"
    assert window.record_dropped_value.text() == "2 帧"
    shown = window.clip_path_value.text()
    assert shown != long_path and shown.endswith(".mp4")
    assert window.clip_path_value.toolTip() == long_path
    assert window.copy_clip_button.isEnabled() is True

    # 复制按钮只写剪贴板，不改任何录像状态。
    calls_before = list(fake_worker.configure_calls)
    window.request_copy_clip_path()
    assert QApplication.clipboard().text() == long_path
    assert fake_worker.configure_calls == calls_before


def test_recording_in_progress_marks_pill_and_locks_roll_spins(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    fake_worker.recording_snapshot = RecorderStatus(
        enabled=True, recording=True, recording_track_id=7
    )
    window.refresh_from_worker()
    assert window.recording_pill.text() == "● 录像中"
    assert window.recording_pill.property("severity") == "error"
    assert window.record_state.text() == "录像中"
    # 运行中锁住秒数：改值不生效，避免误以为立刻作用于进行中的片段。
    assert window.pre_roll_spin.isReadOnly() is True
    assert window.post_roll_spin.isReadOnly() is True

    fake_worker.recording_snapshot = RecorderStatus(
        enabled=True, recording=False, clip_count=1, last_path="a/b/clip.mp4"
    )
    window.refresh_from_worker()
    assert window.recording_pill.text() == "● 录像就绪"
    assert window.pre_roll_spin.isReadOnly() is False
    assert window.clip_path_value.text() == "a/b/clip.mp4"


def test_recording_error_is_surfaced_without_losing_controls(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    fake_worker.recording_snapshot = RecorderStatus(
        enabled=True, error="本机无可用编码器"
    )
    window.refresh_from_worker()
    assert window.recording_pill.text() == "● 录像异常"
    assert window.record_state.text() == "录像异常"
    assert window.record_hint.text() == "本机无可用编码器"
    assert "color:" in window.record_hint.styleSheet()


def test_configure_recording_failure_shows_hint_and_keeps_window(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    fake_worker.configure_error = RuntimeError("录像模块未就绪")
    window.record_enabled_check.setChecked(True)  # 不抛异常
    assert "录像模块未就绪" in window.hint_label.text()
    assert window._timer.isActive() is True


# --------------------------------------------------------------- 检测参数
def test_detection_controls_defaults_and_apply_dispatch(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """卡片 06 默认值与 DetectionConfig 一致；按钮下发全部字段。"""
    assert window.detection_preset_combo.currentData() == "default"
    assert window.target_lock_check.isChecked() is True
    assert window.thr_spin.value() == pytest.approx(DEFAULT_CONFIG.thr)
    assert window.raw_floor_spin.value() == pytest.approx(DEFAULT_CONFIG.raw_floor)
    assert window.noise_floor_k_spin.value() == pytest.approx(
        DEFAULT_CONFIG.noise_floor_k
    )
    assert window.noise_area_k_spin.value() == pytest.approx(
        DEFAULT_CONFIG.noise_area_k
    )
    assert window.min_area_spin.value() == DEFAULT_CONFIG.min_area
    assert window.max_dim_spin.value() == DEFAULT_CONFIG.max_dim
    assert window.seed_gate_spin.value() == pytest.approx(DEFAULT_CONFIG.seed_gate_px)
    assert window.gate_px_spin.value() == pytest.approx(DEFAULT_CONFIG.gate_px)
    assert window.gate_speed_spin.value() == pytest.approx(DEFAULT_CONFIG.gate_speed_px)
    assert window.max_misses_spin.value() == DEFAULT_CONFIG.max_misses
    assert window.static_enabled_check.isChecked() is True
    assert window.min_displacement_spin.value() == pytest.approx(UI_MIN_DISPLACEMENT_PX)
    assert window.max_displacement_spin.value() == pytest.approx(UI_MAX_DISPLACEMENT_PX)
    assert window.min_displacement_spin.decimals() == 2
    assert window.min_displacement_spin.suffix() == " px/帧"
    assert window.max_displacement_spin.suffix() == " px/帧"
    assert window.min_speed_spin.value() == pytest.approx(UI_MIN_SPEED_PX_S)
    assert window.exposure_stable_mean_abs_spin.value() == pytest.approx(UI_EXPOSURE_STABLE_MEAN_ABS)
    assert window.exposure_stable_mean_abs_spin.suffix() == " 灰度"
    assert window.exposure_stable_seconds_spin.value() == pytest.approx(UI_EXPOSURE_STABLE_SECONDS)
    assert window.exposure_stable_seconds_spin.suffix() == " s"
    assert window.exposure_stable_frames_spin.value() == DEFAULT_CONFIG.exposure_stable_frames
    assert window.exposure_stable_frames_spin.suffix() == " 帧"
    assert window.max_speed_spin.value() == pytest.approx(UI_MAX_SPEED_PX_S)
    assert window.min_speed_spin.suffix() == " px/s"
    assert window.max_speed_spin.suffix() == " px/s"
    assert window.static_displacement_spin.value() == pytest.approx(UI_STATIC_DISPLACEMENT_PX)
    assert window.static_seconds_spin.value() == pytest.approx(UI_STATIC_SECONDS)
    assert window.static_seconds_spin.decimals() == 2
    assert window.static_frames_spin.value() == 15
    assert window.dynamic_background_check.text() == "动态建立背景"
    assert window.dynamic_background_check.isChecked() is False
    assert window.dynamic_background_hint.text() == "关闭后仅在打开相机时建立背景。"
    assert window.dynamic_bg_frames_spin.isEnabled() is False
    assert window.dynamic_bg_frames_spin.value() == DEFAULT_CONFIG.dynamic_bg_frames
    assert window.dynamic_bg_frames_spin.suffix() == " 帧"
    assert window.dynamic_bg_frames_spin.minimum() == 5
    assert window.dynamic_bg_frames_spin.maximum() == 360
    assert fake_worker.detection_calls == []

    window.target_lock_check.setChecked(False)
    window.thr_spin.setValue(0.45)
    window.raw_floor_spin.setValue(12.5)
    window.noise_floor_k_spin.setValue(9.5)
    window.noise_area_k_spin.setValue(4.5)
    window.min_area_spin.setValue(6)
    window.max_dim_spin.setValue(32)
    window.seed_gate_spin.setValue(20.0)
    window.gate_px_spin.setValue(24.0)
    window.gate_speed_spin.setValue(0.75)
    window.max_misses_spin.setValue(12)
    window.static_enabled_check.setChecked(False)
    window.min_displacement_spin.setValue(0.5)
    window.max_displacement_spin.setValue(6.25)
    window.min_speed_spin.setValue(12.5)
    window.max_speed_spin.setValue(320.0)
    window.static_displacement_spin.setValue(0.75)
    window.static_seconds_spin.setValue(0.5)
    window.static_frames_spin.setValue(24)
    window.exposure_stable_mean_abs_spin.setValue(1.5)
    window.exposure_stable_seconds_spin.setValue(0.75)
    window.exposure_stable_frames_spin.setValue(18)
    window.dynamic_background_check.setChecked(True)
    assert window.dynamic_bg_frames_spin.isEnabled() is True
    window.dynamic_bg_frames_spin.setValue(45)
    window.apply_detection_params_button.click()

    assert fake_worker.detection_calls == [
        {
            "compute_backend": "cpu",
            "thresholds_enabled": True,
            "size_constraints_enabled": True,
            "exposure_gain_limits_enabled": True,
            "association_gates_enabled": True,
            "motion_limits_enabled": True,
            "exposure_guard_limits_enabled": True,
            "debug_log_every_enabled": True,
            "thr": 0.45,
            "raw_floor": 12.5,
            "noise_floor_k": 9.5,
            "noise_area_k": 4.5,
            "noise_floor_enabled": True,
            "min_area": 6,
            "max_dim": 32,
            "core_frac": 1.0,
            "core_relocate_enabled": True,
            "seed_gate_px": 20.0,
            "gate_px": 24.0,
            "gate_speed_px": 0.75,
            "max_misses": 12,
            "target_lock": False,
            "min_displacement_px": 0.5,
            "max_displacement_px": 6.25,
            "min_speed_px_s": 12.5,
            "max_speed_px_s": 320.0,
            "velocity_alpha": 0.5,
            "static_enabled": False,
            "static_displacement_px": 0.75,
            "static_seconds": 0.5,
            "static_frames": 24,
            "exposure_stable_mean_abs": 1.5,
            "exposure_stable_seconds": 0.75,
            "exposure_stable_frames": 18,
            "exposure_jump_recovery_enabled": True,
            "exposure_jump_mean_abs": 5.0,
            "dynamic_background": True,
            "dynamic_bg_frames": 45,
            "exposure_normalize": True,
            "exposure_gain_min": 0.35,
            "exposure_gain_max": 2.5,
            "exposure_guard_mean_abs": 6.0,
            "residual_sigma_enabled": True,
            "residual_sigma_window": 30,
            "residual_sigma_min": 0.5,
            "residual_median": False,
            "residual_blur": False,
            "gain_rate_enabled": True,
            "gain_rate_k": 60.0,
            "gain_rate_alpha": 0.2,
            "anomaly_floor_enabled": True,
            "anomaly_k": 8.0,
            "anomaly_threshold": 12.0,
            "bg_bright_enabled": True,
            "bg_bright_max": 240,
            "texture_gate_enabled": True,
            "texture_min_ratio": 3.0,
            "texture_pad": 7,
            "frame_bright_enabled": True,
            "frame_saturated_enabled": True,
            "frame_bright_max": 200,
            "saturated_gray": 250,
            "frame_saturated_frac": 0.25,
            "highlight_mask_enabled": True,
            "highlight_gray": 240,
            "highlight_frame_frac": 0.0,
            "highlight_dilate": 2,
            "enhance_contrast": False,
            "enhance_tile_grid": 16,
            "enhance_clip_limit": 4.0,
            "enhance_recenter": True,
            "debug_log": False,
            "debug_log_every": 1,
            "gamma": 0.55,
            "headroom_min": 8,
            "bg_min_frames": 20,
            "spot_detector_enabled": False,
            "scene_background_mode": "legacy",
            "scene_analysis_enabled": False,
            "association_mode": "greedy",
            "foreign_tracker_enabled": False,
        }
    ]
    assert window.hint_label.text() == "检测参数已应用，背景已保留"


def test_jitter_preset_fills_controls_and_updates_readout(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """快速抖动预设只改控件，点应用才把完整参数下发。"""
    window.detection_preset_combo.setCurrentIndex(
        window.detection_preset_combo.findData("jitter")
    )
    assert window.thr_spin.value() == pytest.approx(JITTER_CONFIG.thr)
    assert window.min_area_spin.value() == JITTER_CONFIG.min_area
    assert window.max_dim_spin.value() == JITTER_CONFIG.max_dim
    assert window.seed_gate_spin.value() == pytest.approx(JITTER_CONFIG.seed_gate_px)
    assert window.gate_px_spin.value() == pytest.approx(JITTER_CONFIG.gate_px)
    assert window.gate_speed_spin.value() == pytest.approx(
        JITTER_CONFIG.gate_speed_px
    )
    assert window.max_misses_spin.value() == JITTER_CONFIG.max_misses
    assert window.max_displacement_spin.value() == pytest.approx(
        JITTER_CONFIG.max_displacement_px
    )
    assert window.max_speed_spin.value() == pytest.approx(
        JITTER_CONFIG.max_speed_px_s
    )
    assert window.target_lock_check.isChecked() == JITTER_CONFIG.target_lock
    assert window.dynamic_background_check.isChecked() == JITTER_CONFIG.dynamic_background
    assert window.dynamic_bg_frames_spin.isEnabled() is False
    assert window.dynamic_bg_frames_spin.value() == DEFAULT_CONFIG.dynamic_bg_frames
    assert fake_worker.detection_calls == []

    window.apply_detection_params_button.click()
    assert len(fake_worker.detection_calls) == 1
    call = fake_worker.detection_calls[0]
    assert call["thr"] == pytest.approx(JITTER_CONFIG.thr)
    assert call["min_area"] == JITTER_CONFIG.min_area
    assert call["max_dim"] == JITTER_CONFIG.max_dim
    assert call["gate_px"] == pytest.approx(JITTER_CONFIG.gate_px)
    assert call["seed_gate_px"] == pytest.approx(JITTER_CONFIG.seed_gate_px)
    assert call["max_displacement_px"] == pytest.approx(
        JITTER_CONFIG.max_displacement_px
    )
    assert call["max_speed_px_s"] == pytest.approx(JITTER_CONFIG.max_speed_px_s)
    assert call["max_misses"] == JITTER_CONFIG.max_misses
    assert call["target_lock"] is True

    # 切回默认预设恢复默认值，仍不自动下发。
    window.detection_preset_combo.setCurrentIndex(
        window.detection_preset_combo.findData("default")
    )
    assert window.thr_spin.value() == pytest.approx(DEFAULT_CONFIG.thr)
    assert window.gate_px_spin.value() == pytest.approx(DEFAULT_CONFIG.gate_px)
    assert window.core_frac_spin.value() == pytest.approx(DEFAULT_CONFIG.core_frac)
    assert len(fake_worker.detection_calls) == 1


def test_detection_branch_combos_and_switches_dispatch(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """分支选择框与显式开关按映射下发，且互不串扰。"""
    for combo, data in (
        (window.residual_mode_combo, "median_blur"),
        (window.exposure_mode_combo, "raw"),
        (window.frame_gate_combo, "off"),
        (window.core_mode_combo, "off"),
    ):
        combo.setCurrentIndex(combo.findData(data))
    window.dynamic_background_check.setChecked(True)
    window.noise_floor_check.setChecked(False)
    window.residual_sigma_check.setChecked(False)
    window.gain_rate_check.setChecked(False)
    window.anomaly_floor_check.setChecked(False)
    window.bg_bright_check.setChecked(False)
    window.exposure_jump_recovery_check.setChecked(False)
    window.enhance_contrast_check.setChecked(True)
    window.enhance_recenter_check.setChecked(False)
    window.debug_log_check.setChecked(True)

    window.apply_detection_params_button.click()
    call = fake_worker.detection_calls[-1]
    assert call["residual_median"] is True
    assert call["residual_blur"] is True
    assert call["exposure_normalize"] is False
    assert call["frame_bright_enabled"] is False
    assert call["frame_saturated_enabled"] is False
    assert call["dynamic_background"] is True
    assert call["core_relocate_enabled"] is False
    for key in (
        "noise_floor_enabled",
        "residual_sigma_enabled",
        "gain_rate_enabled",
        "anomaly_floor_enabled",
        "bg_bright_enabled",
        "exposure_jump_recovery_enabled",
        "enhance_recenter",
    ):
        assert call[key] is False
    assert call["enhance_contrast"] is True
    assert call["debug_log"] is True

    # 残差只模糊、帧门控只饱和：两种分支都独立映射。
    window.residual_mode_combo.setCurrentIndex(
        window.residual_mode_combo.findData("blur")
    )
    window.frame_gate_combo.setCurrentIndex(
        window.frame_gate_combo.findData("saturated")
    )
    window.apply_detection_params_button.click()
    call = fake_worker.detection_calls[-1]
    assert call["residual_median"] is False
    assert call["residual_blur"] is True
    assert call["frame_bright_enabled"] is False
    assert call["frame_saturated_enabled"] is True


def test_detection_config_round_trip_fills_controls_and_dispatches(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """任意配置回填控件后再应用，开关/分支字段保持逐项一致。"""
    cfg: DetectionConfig = replace(
        DEFAULT_CONFIG,
        residual_median=False,
        residual_blur=True,
        exposure_normalize=False,
        frame_bright_enabled=False,
        frame_saturated_enabled=True,
        core_relocate_enabled=False,
        noise_floor_enabled=False,
        enhance_contrast=True,
        enhance_recenter=False,
        debug_log=True,
    )
    window._load_detection_config(cfg)
    assert window.residual_mode_combo.currentData() == "blur"
    assert window.exposure_mode_combo.currentData() == "raw"
    assert window.frame_gate_combo.currentData() == "saturated"
    assert window.core_mode_combo.currentData() == "off"
    assert window.dynamic_background_check.isChecked() is False
    assert window.dynamic_bg_frames_spin.isEnabled() is False
    assert window.noise_floor_check.isChecked() is False
    assert window.enhance_contrast_check.isChecked() is True
    assert window.debug_log_check.isChecked() is True

    window.apply_detection_params_button.click()
    call = fake_worker.detection_calls[-1]
    for key in (
        "residual_median",
        "residual_blur",
        "exposure_normalize",
        "frame_bright_enabled",
        "frame_saturated_enabled",
        "core_relocate_enabled",
        "noise_floor_enabled",
        "enhance_contrast",
        "enhance_recenter",
        "debug_log",
    ):
        assert call[key] == getattr(cfg, key)


def test_continuity_preset_fills_controls_and_updates_readout(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """抖动·优先连续预设只改控件，点应用才把完整参数下发。"""
    window.detection_preset_combo.setCurrentIndex(
        window.detection_preset_combo.findData("continuity")
    )
    assert window.core_frac_spin.value() == pytest.approx(CONTINUITY_CONFIG.core_frac)
    assert window.core_mode_combo.currentData() == "on"
    assert window.min_area_spin.value() == CONTINUITY_CONFIG.min_area
    assert window.max_misses_spin.value() == CONTINUITY_CONFIG.max_misses
    assert window.thr_spin.value() == pytest.approx(CONTINUITY_CONFIG.thr)
    assert window.max_dim_spin.value() == CONTINUITY_CONFIG.max_dim
    assert fake_worker.detection_calls == []

    window.apply_detection_params_button.click()
    assert len(fake_worker.detection_calls) == 1
    call = fake_worker.detection_calls[0]
    assert call["core_frac"] == pytest.approx(CONTINUITY_CONFIG.core_frac)
    assert call["core_relocate_enabled"] is CONTINUITY_CONFIG.core_relocate_enabled
    assert call["min_area"] == CONTINUITY_CONFIG.min_area
    assert call["max_misses"] == CONTINUITY_CONFIG.max_misses
    assert window.detection_preset_combo.currentData() == "continuity"


def test_apply_detection_params_failure_shows_error_hint(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    fake_worker.detection_error = ValueError("max_speed_px_s 必须 >= min_speed_px_s")
    window.apply_detection_params_button.click()

    assert "必须" in window.hint_label.text()
    assert "检测参数应用失败" in window.hint_label.text()
    assert "color:" in window.hint_label.styleSheet()
    assert fake_worker.detection_calls == []
    assert window._timer.isActive() is True


def test_status_card_shows_static_rejection_readouts(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot,
        static_rejections=7,
        static_track_ends=3,
    )
    window.refresh_from_worker()
    assert window.static_rejections_value.text() == "7"
    assert window.static_track_ends_value.text() == "3"

    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot,
        static_rejections=0,
        static_track_ends=0,
    )
    window.refresh_from_worker()
    assert window.static_rejections_value.text() == "0"
    assert window.static_track_ends_value.text() == "0"


def test_status_card_shows_frame_level_detection_counts(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """「有几帧识别到目标」有独立读数，且区别于 obs 行数/唯一轨迹数。"""
    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot,
        detected_frames=11,
        confirmed_frames=7,
        observations=21,
        confirmed_targets=2,
    )
    window.refresh_from_worker()
    assert window.detected_frames_value.text() == "11"
    assert window.confirmed_frames_value.text() == "7"
    message = window.status_message.text()
    assert "detF=11" in message and "confF=7" in message
    assert "obs=21" in message and "targets=2" in message

    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot,
        state="disconnected",
        detected_frames=0,
        confirmed_frames=0,
    )
    window.refresh_from_worker()
    assert window.detected_frames_value.text() == "0"
    assert window.confirmed_frames_value.text() == "0"


# ------------------------------------------------- 叠加层当帧锁定（渲染回归）
def _image_mapping(
    panel: MosquitoImagePanel,
) -> tuple[QRectF, float]:
    """复刻面板的绘制几何：返回 (图像矩形, 缩放)，与 ``_paint_frame`` 的
    ``target``/``to_point`` 一致（图像居中并留白，不是贴满内区）。"""
    _, inner, scale = panel._geometry()
    assert scale > 0.0
    width = panel._image.width() * scale  # type: ignore[union-attr]
    height = panel._image.height() * scale  # type: ignore[union-attr]
    rect = QRectF(
        inner.center().x() - width / 2.0,
        inner.center().y() - height / 2.0,
        width,
        height,
    )
    return rect, scale


def _to_canvas(rect: QRectF, scale: float, cx: float, cy: float) -> tuple[float, float]:
    """图像坐标 → 画布像素，与面板 ``to_point`` 的 ``+0.5`` 像素中心一致。"""
    return (
        rect.left() + (float(cx) + 0.5) * scale,
        rect.top() + (float(cy) + 0.5) * scale,
    )


def _render_panel(panel: MosquitoImagePanel) -> QImage:
    """把面板真实渲染到离屏图，按像素断言叠加层（不用 fake painter）。"""
    image = QImage(800, 600, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    painter = QPainter(image)
    try:
        panel.render(painter, QPoint(0, 0))
    finally:
        painter.end()
    return image


def _count_overlay_pixels(
    image: QImage, point: tuple[float, float], *, cool: bool = True
) -> int:
    """统计 ``point`` 周围 30×30 内冷色标定环（或暖绿目标环）的像素数。

    历史种子观测的圆圈用 ``OVERLAY_CALIBRATION``（``#6ea8ff``，色相约 0.60、
    饱和度高），最近目标用 ``OVERLAY_GOOD``（``#7ee0a0``，色相约 0.39）；两者
    与深色井底、灰色图像、图例底片在色相/饱和度上都分得开，因此按 HSV 判定，
    不依赖具体贴图内容。
    """
    px = int(round(point[0]))
    py = int(round(point[1]))
    box = image.copy(max(0, px - 15), max(0, py - 15), 30, 30)
    box = box.convertToFormat(QImage.Format.Format_RGB32)
    hue_range = (0.53, 0.66) if cool else (0.32, 0.46)
    count = 0
    for y in range(box.height()):
        for x in range(box.width()):
            color = box.pixelColor(x, y)
            hue, sat, value = color.hsvHueF(), color.hsvSaturationF(), color.valueF()
            if hue < 0.0:  # 无彩色（灰/黑/白）
                continue
            if hue_range[0] <= hue <= hue_range[1] and sat >= 0.30 and value >= 0.35:
                count += 1
    return count


@pytest.fixture
def panel(qapp: QApplication) -> MosquitoImagePanel:
    # 刻意不 show()：离屏平台下 show()+processEvents() 与同一进程里先跑过的其它
    # Qt 测试（如 test_sources.py 的预览着色）组合时会偶发原生 Access Violation
    # （指针落在 qapp.processEvents() 内）。QWidget.render() 不要求窗口已显示；
    # 这里额外 polish/unpolish 一遍让样式与布局生效。
    widget = MosquitoImagePanel()
    widget.resize(800, 600)
    widget.ensurePolished()
    yield widget
    widget.close()


def test_paint_confirmed_skips_historical_seed_observation(
    panel: MosquitoImagePanel,
) -> None:
    """确认帧里夹带的上一帧种子观测：就算框到当帧，渲染层也不画。

    两个观测都落在图像内（``to_point`` 命中观察井），只有 ``frame_index`` 不同。
    若渲染按 ``confirmed`` 整份照画，旧种子位置会出现冷色标定环；锁住后该位置
    只剩图像像素。正对照把旧种子的帧号改成本帧，同一位置必须出现标定环，
    用来证明「像素探测有效」而不是把断言放松成恒真。
    """
    current = Observation(4, 2, 12.0, 10.0, 11, 9, 2, 2, 4, 0.8)  # 本帧，中心旁
    historical = Observation(9, 1, 6.0, 14.0, 5, 13, 2, 2, 4, 0.7)  # 上一帧种子
    assert current.frame_index == 2 and historical.frame_index == 1

    qapp = QApplication.instance()
    assert qapp is not None

    panel.set_frame(
        _frame(_analysis(
            target=current,
            delta=(0.0, 2.0),
            confirmed=(current, historical),
            frame_index=2,
        ))
    )
    image = _render_panel(panel)
    rect, scale = _image_mapping(panel)

    # 正对照：同样的两张观测，但旧种子帧号被改成本帧 → 会被画出来。
    panel.set_frame(
        _frame(_analysis(
            target=current,
            delta=(0.0, 2.0),
            confirmed=(current, replace(historical, frame_index=2)),
            frame_index=2,
        ))
    )
    control = _render_panel(panel)

    stale_point = _to_canvas(rect, scale, historical.cx, historical.cy)
    current_point = _to_canvas(rect, scale, current.cx, current.cy)
    stale_pixels = _count_overlay_pixels(image, stale_point)
    control_stale_pixels = _count_overlay_pixels(control, stale_point)

    # 正对照必须先成立：否则像素探测失效，下面的「没有像素」不算证据。
    assert control_stale_pixels > 10
    assert stale_pixels <= 2
    assert control_stale_pixels > stale_pixels + 10
    # 本帧观测位置必须被画出（锁只丢旧帧，不丢当帧）。
    assert _count_overlay_pixels(image, current_point, cool=False) > 10


def test_paint_confirmed_falls_back_to_frame_index_filter_without_property(
    panel: MosquitoImagePanel,
) -> None:
    """即使对象没有 ``current_confirmations``，也按 frame_index 过滤而非整份照画。"""

    class _BareAnalysis:
        frame_index = 2
        valid = True
        invalid_reason = ""
        target = Observation(4, 2, 12.0, 10.0, 11, 9, 2, 2, 4, 0.8)
        center = (12.0, 8.0)
        delta = (0.0, 2.0)
        confirmed = (
            target,
            Observation(9, 1, 6.0, 14.0, 5, 13, 2, 2, 4, 0.7),  # frame_index=1
        )

    assert not hasattr(_BareAnalysis, "current_confirmations")
    bare = _frame(_analysis(target=_BareAnalysis.target, delta=(0.0, 2.0)))
    panel.set_frame(replace(bare, analysis=_BareAnalysis()))  # type: ignore[arg-type]
    image = _render_panel(panel)

    rect, scale = _image_mapping(panel)
    stale_point = _to_canvas(
        rect,
        scale,
        _BareAnalysis.confirmed[1].cx,
        _BareAnalysis.confirmed[1].cy,
    )
    assert _count_overlay_pixels(image, stale_point) <= 2

def _set_kind_text(window: MosquitoMonitorWindow, kind: str) -> None:
    """类型下拉移除后，用输入框文本模拟选中的来源类型。"""
    text = {
        "sim": "scene.avi",
        "daheng": "0",
        "usb": "usb:0",
        "rtsp": "rtsp://127.0.0.1/live",
    }[kind]
    window.target_edit.setText(text)


def test_sim_source_shows_path_browse_and_gain_controls(
    window: MosquitoMonitorWindow,
) -> None:
    _set_kind_text(window, "sim")
    assert window.target_caption.text() == "来源索引 / 地址 / 视频路径"
    assert ".avi" in window.target_edit.placeholderText()
    assert not window.browse_button.isHidden()
    assert not window.sim_gain_caption.isHidden()
    assert not window.sim_gain_spin.isHidden()
    assert window.sim_gain_spin.value() == 1.0


def test_sim_gain_change_dispatches_exposure_to_worker(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    _set_kind_text(window, "sim")
    window.sim_gain_spin.setValue(2.0)
    assert fake_worker.exposure_calls[-1] == pytest.approx(2.0 * SIM_BASE_EXPOSURE_MS)


def test_auto_exposure_controls_removed(
    window: MosquitoMonitorWindow,
) -> None:
    """自动曝光入口已移除：界面只保留手动曝光与预卷标定。"""
    assert not hasattr(window, "auto_exposure_button")
    assert not hasattr(window, "auto_target_spin")
    assert not hasattr(window, "auto_tolerance_spin")
    assert not hasattr(window, "auto_exposure_log_label")
    assert not hasattr(window, "apply_auto_exposure_report")
    assert hasattr(window, "preroll_calibration_button")


def test_switching_away_from_sim_hides_controls_without_touching_connect_button(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    _set_kind_text(window, "sim")
    assert not window.browse_button.isHidden()
    enabled_before = window.connect_button.isEnabled()
    text_before = window.connect_button.text()

    _set_kind_text(window, "daheng")
    assert window.browse_button.isHidden()
    assert window.sim_gain_caption.isHidden()
    assert window.sim_gain_spin.isHidden()
    assert window.target_caption.text() == "来源索引 / 地址 / 视频路径"
    assert window.target_edit.placeholderText() == "0 或 daheng:0 / miicam:0 / usb:1"
    # 切来源不改变连接按钮本身的状态与可用性
    assert window.connect_button.isEnabled() == enabled_before
    assert window.connect_button.text() == text_before


def test_sim_connect_validates_path_and_requests_connect(
    window: MosquitoMonitorWindow,
    fake_worker: FakeWorker,
    tmp_path,
) -> None:
    window.target_edit.setText("sim:")
    window.request_connect()
    assert fake_worker.connect_calls == []
    assert "视频" in window.hint_label.text()

    missing = tmp_path / "nope.avi"
    window.target_edit.setText(str(missing))
    window.request_connect()
    assert fake_worker.connect_calls == []
    assert "不存在" in window.hint_label.text()

    video = tmp_path / "scene.avi"
    video.write_bytes(b"\x00")
    window.target_edit.setText(str(video))
    window.request_connect()
    assert fake_worker.connect_calls == [CameraSourceSpec("sim", str(video))]
    assert fake_worker.exposure_calls[-1] == pytest.approx(SIM_BASE_EXPOSURE_MS)


def test_set_sim_gain_blocks_signals(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    _set_kind_text(window, "sim")
    before = len(fake_worker.exposure_calls)
    window.set_sim_gain(3.0)
    assert window.sim_gain_spin.value() == pytest.approx(3.0)
    # set_sim_gain 不触发 valueChanged，不下发曝光
    assert len(fake_worker.exposure_calls) == before


# ------------------------------------------------------------------ 通道加权
def test_window_has_channel_card_controls(window: MosquitoMonitorWindow) -> None:
    assert window.channel_mode_combo is not None
    assert window.channel_w_b_spin is not None
    assert window.channel_w_g_spin is not None
    assert window.channel_w_r_spin is not None
    assert hasattr(window, "channel_card_value")
    # 默认回显：未连接时按请求配置推断（原始灰度）。
    assert window.channel_value.text() == "原始灰度"
    assert window.channel_card_value.text() == "原始灰度"


def test_apply_status_updates_channel_readouts(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot, channel_label="R1.00"
    )
    window._apply_status(fake_worker.status(), fake_worker.latest())
    assert window.channel_value.text() == "R1.00"
    assert window.channel_card_value.text() == "R1.00"


def test_apply_channel_weights_manual_calls_worker_and_saves(
    window: MosquitoMonitorWindow,
    fake_worker: FakeWorker,
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("MOSQUITO_TRACKER_CONFIG_DIR", str(tmp_path))
    # 选择 R 通道预设并应用。
    index = window.channel_mode_combo.findData("r")
    window.channel_mode_combo.setCurrentIndex(index)
    window.apply_channel_weights()
    assert len(fake_worker.channel_calls) == 1
    config = fake_worker.channel_calls[-1]
    assert config.mode == "manual"
    assert config.normalized_weights() == pytest.approx((0.0, 0.0, 1.0))
    # 持久化到重定向的配置目录。
    from ao_shaping.gui.mosquito_tracker.channels import load_channel_config

    saved = load_channel_config(default_channel_config_path())
    assert saved.mode == "manual"
    assert saved.normalized_weights() == pytest.approx((0.0, 0.0, 1.0))


def test_apply_channel_weights_invalid_does_not_save(
    window: MosquitoMonitorWindow,
    fake_worker: FakeWorker,
    tmp_path,
    monkeypatch,
) -> None:
    """全零权重：worker 校验抛错 → 界面提示失败，不写配置、不落盘。"""
    monkeypatch.setenv("MOSQUITO_TRACKER_CONFIG_DIR", str(tmp_path))
    fake_worker.channel_error = ValueError("非法通道权重")
    index = window.channel_mode_combo.findData("custom")
    window.channel_mode_combo.setCurrentIndex(index)
    window.channel_w_b_spin.setValue(0.0)
    window.channel_w_g_spin.setValue(0.0)
    window.channel_w_r_spin.setValue(0.0)
    window.apply_channel_weights()
    assert fake_worker.channel_calls == []
    assert "失败" in window.hint_label.text()
    from ao_shaping.gui.mosquito_tracker.channels import load_channel_config

    assert load_channel_config(default_channel_config_path()).mode == "gray"


def test_optional_branch_controls_defaults_and_hints(
    window: MosquitoMonitorWindow,
) -> None:
    """新增可选分支默认选中原路径，中文标签与提示均已挂上。"""
    assert window.spot_detector_check.isChecked() is False
    assert window.scene_background_combo.currentData() == "legacy"
    assert window.scene_analysis_check.isChecked() is False
    assert window.association_combo.currentData() == "greedy"
    assert window.foreign_tracker_check.isChecked() is False
    for control in (
        window.spot_detector_check,
        window.scene_background_combo,
        window.scene_analysis_check,
        window.association_combo,
        window.foreign_tracker_check,
    ):
        assert control.toolTip(), "可选分支控件必须有中文提示"
    assert window.spot_detector_check.text().endswith("（默认关闭）")


def test_optional_branch_controls_load_and_dispatch(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """回填与下发覆盖全部新增分支；关闭复位也必须显式下发。"""
    cfg = replace(
        DEFAULT_CONFIG,
        spot_detector_enabled=True,
        scene_background_mode="mog2",
        scene_analysis_enabled=True,
        association_mode="shake",
        foreign_tracker_enabled=True,
    )
    window._load_detection_config(cfg)
    assert window.spot_detector_check.isChecked() is True
    assert window.scene_background_combo.currentData() == "mog2"
    assert window.scene_analysis_check.isChecked() is True
    assert window.association_combo.currentData() == "shake"
    assert window.foreign_tracker_check.isChecked() is True

    window.apply_detection_params()
    sent = fake_worker.detection_calls[-1]
    assert sent["spot_detector_enabled"] is True
    assert sent["scene_background_mode"] == "mog2"
    assert sent["scene_analysis_enabled"] is True
    assert sent["association_mode"] == "shake"
    assert sent["foreign_tracker_enabled"] is True

    window._load_detection_config(DEFAULT_CONFIG)
    window.apply_detection_params()
    sent = fake_worker.detection_calls[-1]
    assert sent["spot_detector_enabled"] is False
    assert sent["scene_background_mode"] == "legacy"
    assert sent["scene_analysis_enabled"] is False
    assert sent["association_mode"] == "greedy"
    assert sent["foreign_tracker_enabled"] is False
    assert sent["compute_backend"] == "cpu"
    assert sent["texture_gate_enabled"] is True
    assert sent["exposure_guard_mean_abs"] == pytest.approx(
        DEFAULT_CONFIG.exposure_guard_mean_abs
    )


def test_numeric_switch_controls_load_and_dispatch(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """7 个数值约束开关的回填、下发与恢复默认全部走声明式行表。"""
    fields = (
        "thresholds_enabled",
        "size_constraints_enabled",
        "exposure_gain_limits_enabled",
        "association_gates_enabled",
        "motion_limits_enabled",
        "exposure_guard_limits_enabled",
        "debug_log_every_enabled",
    )
    checks = (
        "thresholds_check",
        "size_constraints_check",
        "exposure_gain_limits_check",
        "association_gates_check",
        "motion_limits_check",
        "exposure_guard_limits_check",
        "debug_log_every_check",
    )
    # 默认值回填：复选框全勾选。
    window._load_detection_config(DEFAULT_CONFIG)
    for check in checks:
        assert getattr(window, check).isChecked() is True

    # 关闭态回填 + 下发。
    cfg_off = replace(DEFAULT_CONFIG, **{field: False for field in fields})
    window._load_detection_config(cfg_off)
    for check in checks:
        assert getattr(window, check).isChecked() is False
    window.apply_detection_params()
    sent = fake_worker.detection_calls[-1]
    for field in fields:
        assert sent[field] is False

    # 恢复默认：回填勾选 + 下发 True。
    window._load_detection_config(DEFAULT_CONFIG)
    for check in checks:
        assert getattr(window, check).isChecked() is True
    window.apply_detection_params()
    sent = fake_worker.detection_calls[-1]
    for field in fields:
        assert sent[field] is True


def test_legacy_config_missing_numeric_switch_fields_falls_back_to_defaults(
    window: MosquitoMonitorWindow,
) -> None:
    """旧预设缺 7 个数值开关字段时按 DetectionConfig 默认值（True）回填。"""
    new_fields = {
        "thresholds_enabled",
        "size_constraints_enabled",
        "exposure_gain_limits_enabled",
        "association_gates_enabled",
        "motion_limits_enabled",
        "exposure_guard_limits_enabled",
        "debug_log_every_enabled",
    }
    legacy = SimpleNamespace(
        **{
            key: value
            for key, value in vars(DEFAULT_CONFIG).items()
            if key not in new_fields
        }
    )
    window._load_detection_config(legacy)
    for check in (
        "thresholds_check",
        "size_constraints_check",
        "exposure_gain_limits_check",
        "association_gates_check",
        "motion_limits_check",
        "exposure_guard_limits_check",
        "debug_log_every_check",
    ):
        assert getattr(window, check).isChecked() is True


def test_legacy_config_missing_branch_fields_falls_back_to_defaults(
    window: MosquitoMonitorWindow,
) -> None:
    """旧配置缺新增字段时按默认值回填，不抛 AttributeError。"""
    new_fields = {
        "spot_detector_enabled",
        "scene_background_mode",
        "scene_analysis_enabled",
        "association_mode",
        "foreign_tracker_enabled",
    }
    legacy = SimpleNamespace(
        **{
            key: value
            for key, value in vars(DEFAULT_CONFIG).items()
            if key not in new_fields
        }
    )
    window._load_detection_config(legacy)
    assert window.spot_detector_check.isChecked() is False
    assert window.scene_background_combo.currentData() == "legacy"
    assert window.scene_analysis_check.isChecked() is False
    assert window.association_combo.currentData() == "greedy"
    assert window.foreign_tracker_check.isChecked() is False


def test_channel_mode_combo_maps_presets(window: MosquitoMonitorWindow) -> None:
    # 每个预设 key 都在下拉里，且 gray/auto 直接映射。
    for key in ("gray", "equal", "b", "g", "r", "warm_red", "cool_blue", "auto", "custom"):
        assert window.channel_mode_combo.findData(key) >= 0
    window._sync_channel_controls(ChannelWeightConfig(mode="auto"))
    assert window.channel_mode_combo.currentData() == "auto"
    window._sync_channel_controls(ChannelWeightConfig(mode="gray"))
    assert window.channel_mode_combo.currentData() == "gray"


# ------------------------------------------------------------- 高级参数对话框
def _open_advanced(window: MosquitoMonitorWindow):
    """非阻塞打开模态对话框，并返回对话框供断言访问。"""
    dialog = window.request_advanced_params()
    # 已规避：不再调用 processEvents（见 panel 夹具同型注释）
    # 若后续断言有需确保渲染可直接 dialog.ensurePolished()，不 show。
    return dialog


def test_advanced_dialog_syncs_current_values_and_accept_dispatches(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    cfg = replace(DEFAULT_CONFIG, thr=0.41, raw_floor=13.0)
    window._load_detection_config(cfg)
    dialog = _open_advanced(window)
    assert dialog.tabs.count() == 4
    assert dialog._value("thr_spin") == pytest.approx(0.41)
    assert dialog._value("raw_floor_spin") == pytest.approx(13.0)
    assert window.thr_spin.isVisible() is True
    assert fake_worker.detection_calls == []

    window.thr_spin.setValue(0.77)
    assert fake_worker.detection_calls == []
    dialog.ok_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert fake_worker.detection_calls[-1]["thr"] == pytest.approx(0.77)


def test_advanced_dialog_cancel_restores_values(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    window._load_detection_config(replace(DEFAULT_CONFIG, thr=0.4, gate_px=33.0))
    dialog = _open_advanced(window)
    window.thr_spin.setValue(0.9)
    window.noise_floor_check.setChecked(False)
    window.gate_px_spin.setValue(77.0)
    dialog.cancel_button.click()
    assert dialog.result() == QDialog.DialogCode.Rejected
    assert window.thr_spin.value() == pytest.approx(0.4)
    assert window.noise_floor_check.isChecked() is True
    assert window.gate_px_spin.value() == pytest.approx(33.0)
    assert fake_worker.detection_calls == []


def test_advanced_dialog_reset_current_page_only(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    window._load_detection_config(replace(DEFAULT_CONFIG, thr=0.44, gate_px=91.0))
    dialog = _open_advanced(window)
    dialog.tabs.setCurrentIndex(0)
    dialog.reset_button.click()
    assert window.thr_spin.value() == pytest.approx(DEFAULT_CONFIG.thr)
    assert window.noise_floor_k_spin.value() == pytest.approx(DEFAULT_CONFIG.noise_floor_k)
    assert window.gate_px_spin.value() == pytest.approx(91.0)
    assert fake_worker.detection_calls == []
    dialog.cancel_button.click()
    assert window.thr_spin.value() == pytest.approx(0.44)


@pytest.mark.parametrize("key", ("low", "standard", "high"))
def test_sensitivity_preset_maps_fields_without_touching_others(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker, key: str
) -> None:
    mapping = next(item[2] for item in SENSITIVITY_PRESETS if item[0] == key)
    min_area_before = window.min_area_spin.value()
    gate_before = window.gate_px_spin.value()
    index = window.sensitivity_combo.findData(key)
    assert index >= 0
    window.sensitivity_combo.setCurrentIndex(index)
    for field, value in mapping.items():
        assert getattr(window, f"{field}_spin").value() == pytest.approx(value)
    assert window.min_area_spin.value() == min_area_before
    assert window.gate_px_spin.value() == gate_before
    assert fake_worker.detection_calls == []

    window.apply_detection_params()
    sent = fake_worker.detection_calls[-1]
    for field, value in mapping.items():
        assert sent[field] == pytest.approx(value)


def test_advanced_dialog_fits_1280x800_without_horizontal_scrollbar(
    window: MosquitoMonitorWindow,
) -> None:
    window.resize(1280, 800)
    window.show()
    QApplication.processEvents()
    dialog = _open_advanced(window)
    assert dialog.width() <= 1280
    assert dialog.height() <= 800
    for index in range(dialog.tabs.count()):
        dialog.tabs.setCurrentIndex(index)
        QApplication.processEvents()
        scroll = dialog.tabs.widget(index)
        assert isinstance(scroll, QScrollArea)
        assert scroll.horizontalScrollBar().maximum() == 0
    sidebar = window.findChild(QScrollArea, "sidebarScroll")
    assert sidebar is not None
    assert sidebar.horizontalScrollBar().maximum() == 0
    dialog.cancel_button.click()


def test_offscreen_screenshots_are_saved(window: MosquitoMonitorWindow, tmp_path: Path) -> None:
    """截图按测试运行隔离，避免覆盖历史界面验证记录。"""
    output = tmp_path
    window.resize(1280, 800)
    window.show()
    QApplication.processEvents()
    assert window.grab().save(str(output / "main_window_1280x800.png"))
    sidebar = window.findChild(QScrollArea, "sidebarScroll")
    anchor = window.sensitivity_combo.mapTo(sidebar.widget(), QPoint(0, 0))
    sidebar.verticalScrollBar().setValue(max(0, anchor.y() - 20))
    QApplication.processEvents()
    assert window.grab().save(str(output / "main_detection_card_1280x800.png"))
    dialog = _open_advanced(window)
    for index, name in enumerate(("threshold", "gate", "exposure", "enhance")):
        dialog.tabs.setCurrentIndex(index)
        QApplication.processEvents()
        assert dialog.grab().save(
            str(output / f"advanced_tab_{index + 1}_{name}.png")
        )
    dialog.cancel_button.click()


def test_highlight_mask_controls_load_and_dispatch(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """近过曝掩膜参数在界面回填与下发中保持完整，不被默认值覆盖。"""
    cfg = replace(
        DEFAULT_CONFIG,
        highlight_mask_enabled=False,
        highlight_gray=235,
        highlight_frame_frac=0.4,
        highlight_dilate=4,
    )
    window._load_detection_config(cfg)
    assert window.highlight_mask_check.isChecked() is False
    assert window.highlight_gray_spin.value() == 235
    assert window.highlight_frame_frac_spin.value() == pytest.approx(0.4)
    assert window.highlight_dilate_spin.value() == 4
    window.apply_detection_params()
    sent = fake_worker.detection_calls[-1]
    assert sent["highlight_mask_enabled"] is False
    assert sent["highlight_gray"] == 235
    assert sent["highlight_frame_frac"] == pytest.approx(0.4)
    assert sent["highlight_dilate"] == 4


# ----------------------------- 预览缩小后两视图框位一致（坐标空间回归）
def _analysis_with_target(
    *,
    target: Observation,
    processed: np.ndarray | None = None,
    frame_index: int = 2,
) -> FrameAnalysis:
    """带确认目标的判定结果；``processed`` 缺省时视为未开诊断。"""
    return FrameAnalysis(
        frame_index=frame_index,
        valid=True,
        invalid_reason="",
        detections=(),
        confirmed=(target,),
        target=target,
        center=(12.0, 8.0),
        delta=(1.0, 1.0),
        processed=processed,
    )


def _analysis_to_canvas(
    panel: MosquitoImagePanel,
    x: float,
    y: float,
    *,
    analysis_shape: tuple[int, int] | None,
) -> tuple[float, float]:
    """分析坐标 → 画布像素，复刻 ``_paint_frame`` 的 sx/sy 折算与像素中心口径。"""
    rect, scale = _image_mapping(panel)
    image = panel._image
    assert image is not None
    if analysis_shape is None:
        sx = sy = 1.0
    else:
        sx = image.width() / float(analysis_shape[1])
        sy = image.height() / float(analysis_shape[0])
    return (
        rect.left() + (float(x) * sx + 0.5) * scale,
        rect.top() + (float(y) * sy + 0.5) * scale,
    )


@pytest.mark.parametrize("size", [(800, 600), (900, 700)])
def test_original_and_processed_views_align_after_preview_shrink(
    panel: MosquitoImagePanel,
    size: tuple[int, int],
) -> None:
    """预览按 preview_max_width 缩小、识别在全分辨率做时，两视图框位一致。

    修复前：原始视图按缩小图的 ``scale`` 直接画全分辨率框（1920→1280 宽约 1.5 倍
    放大/右移），处理后视图是全分辨率掩膜所以框位正确 → 两视图框对不上。修复后
    显示层把分析坐标按 ``analysis_shape`` 折回画面像素，两个视图落在同一画布位置。
    ``size`` 参数覆盖 letterbox：面板宽高比与画面不同时图像居中留白。
    """
    panel.resize(*size)
    full_h, full_w = 1080, 1920
    shown = shrink(np.zeros((full_h, full_w), dtype=np.uint8), 1280)
    shown_h, shown_w = shown.shape
    assert shown_w < full_w  # 确认真触发了等比缩小
    target = Observation(1, 2, 960.5, 540.5, 2, 2, 2, 2, 4, 0.8)
    processed = np.zeros((full_h, full_w), dtype=np.uint8)
    panel.set_frame(MonitorFrame(
        frame=shown,
        analysis=_analysis_with_target(target=target, processed=processed),
        fps=30.0,
        exposure_ms=10.0,
        generation=0,
        sequence=1,
        analysis_shape=(full_h, full_w),
    ))
    image_orig = _render_panel(panel)
    correct = _analysis_to_canvas(
        panel, target.cx, target.cy, analysis_shape=(full_h, full_w)
    )
    buggy = _analysis_to_canvas(
        panel, target.cx, target.cy, analysis_shape=None
    )

    # 处理后视图：全分辨率掩膜 + 同一分析坐标；画面尺寸不同但宽高比相同，letterbox
    # 下两视图画布几何一致，目标圈必须落在同一位置。
    panel.set_view_mode("processed")
    image_proc = _render_panel(panel)
    assert panel._image is not None and panel._image.width() == full_w
    correct_proc = _analysis_to_canvas(
        panel, target.cx, target.cy, analysis_shape=(full_h, full_w)
    )

    # 像素中心/像素角口径在两个视图像素密度不同时残留 ≤1 画布像素的偏差；
    # 修复要消灭的是整体 1.5 倍放大偏移（由下方 buggy 位置断言兜底）。
    assert correct[0] == pytest.approx(correct_proc[0], abs=2.0)
    assert correct[1] == pytest.approx(correct_proc[1], abs=2.0)
    assert _count_overlay_pixels(image_orig, correct, cool=False) > 10
    assert _count_overlay_pixels(image_proc, correct_proc, cool=False) > 10
    # 旧口径（analysis_shape=None，不折算）框位会放大/右移约 1.5 倍，该位置不得有圈。
    assert _count_overlay_pixels(image_orig, buggy, cool=False) <= 2


def test_panel_maps_analysis_coords_without_mirror(
    panel: MosquitoImagePanel,
) -> None:
    """同帧左右两个目标按分析坐标直投画布：左→左、右→右，绝不翻转/镜像。"""
    full = (1080, 1920)
    shown = shrink(np.zeros(full, dtype=np.uint8), 1280)
    left = Observation(2, 2, 160.0, 540.0, 2, 2, 2, 2, 4, 0.7)
    right = Observation(3, 2, 1760.0, 540.0, 2, 2, 2, 2, 4, 0.7)
    for target in (left, right):
        panel.set_frame(MonitorFrame(
            frame=shown,
            analysis=_analysis_with_target(target=target, frame_index=2),
            fps=30.0,
            exposure_ms=10.0,
            generation=0,
            sequence=1,
            analysis_shape=full,
        ))
        image = _render_panel(panel)
        point = _analysis_to_canvas(panel, target.cx, target.cy, analysis_shape=full)
        assert _count_overlay_pixels(image, point, cool=False) > 10
    left_point = _analysis_to_canvas(panel, left.cx, left.cy, analysis_shape=full)
    right_point = _analysis_to_canvas(panel, right.cx, right.cy, analysis_shape=full)
    # 左目标落在左半、右目标落在右半：水平方向没有被翻转。
    assert left_point[0] < panel.width() / 2.0 < right_point[0]
