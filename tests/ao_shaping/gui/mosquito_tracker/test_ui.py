"""离屏 GUI 冒烟测试：读数、过期帧过滤、连接表单、录像控制与关闭释放。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRectF
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.mosquito_tracker.detector import FrameAnalysis, Observation
from ao_shaping.gui.mosquito_tracker.recorder import RecorderStatus
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    SIM_BASE_EXPOSURE_MS,
)
from ao_shaping.gui.mosquito_tracker.ui import (
    MosquitoImagePanel,
    MosquitoMonitorWindow,
)
from ao_shaping.gui.mosquito_tracker.worker import MonitorFrame, MonitorStatus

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
            background_target=3,
            exposure_ms=10.0,
            fps=30.0,
            frames_processed=12,
            generation=0,
        )
        self.frame: MonitorFrame | None = None
        self.connect_calls: list[CameraSourceSpec] = []
        self.disconnect_calls = 0
        self.rebuild_calls: list[int | None] = []
        self.shutdown_calls = 0
        self.recording_snapshot = RecorderStatus()
        self.configure_calls: list[tuple[bool, float, float]] = []
        self.configure_error: Exception | None = None
        self.exposure_calls: list[float] = []

    def set_exposure_ms(self, exposure_ms: float) -> None:
        self.exposure_calls.append(float(exposure_ms))

    def status(self) -> MonitorStatus:
        return self.status_snapshot

    def latest(self) -> MonitorFrame | None:
        return self.frame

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
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fake_worker() -> FakeWorker:
    return FakeWorker()


@pytest.fixture
def window(qapp: QApplication, fake_worker: FakeWorker):
    widget = MosquitoMonitorWindow(worker=fake_worker)
    yield widget
    widget.close()


def test_window_constructs_with_expected_controls(window: MosquitoMonitorWindow) -> None:
    assert window.source_combo.count() == 5
    assert window.bg_frames_spin.value() >= 20
    assert window.status_value.text() == "运行中"
    assert window.status_message.text() == "运行中"
    assert window.center_value.text() == "--"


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
    rtsp_index = window.source_combo.findData("rtsp")
    assert rtsp_index >= 0
    window.source_combo.setCurrentIndex(rtsp_index)
    window.target_edit.clear()
    window.request_connect()
    assert fake_worker.connect_calls == []
    assert "rtsp" in window.hint_label.text()

    window.target_edit.setText("rtsp://127.0.0.1/live")
    window.request_connect()
    assert fake_worker.connect_calls == [
        CameraSourceSpec("rtsp", "rtsp://127.0.0.1/live")
    ]

    usb_index = window.source_combo.findData("usb")
    window.source_combo.setCurrentIndex(usb_index)
    window.target_edit.setText("abc")
    window.request_connect()
    assert len(fake_worker.connect_calls) == 1

    window.target_edit.setText("2")
    window.request_connect()
    assert fake_worker.connect_calls[-1] == CameraSourceSpec(kind="usb", target="2")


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
    assert window.source_combo.currentData() == "usb"
    assert window.target_edit.text() == "1"


def test_resolution_modes_default_to_highest_and_flow_into_spec(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """档位下拉首项为「最高（自动）」，选中档位随连接请求下发。"""
    assert CameraSourceSpec("usb", "0").resolution is None
    window.set_resolution_modes([(1920, 1080), (1280, 720), (640, 480)])
    assert window.resolution_combo.itemText(0) == "最高（自动）"
    assert window._current_resolution() is None

    index = window.source_combo.findData("usb")
    window.source_combo.setCurrentIndex(index)
    window.target_edit.setText("1")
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
    widget = MosquitoImagePanel()
    widget.resize(800, 600)
    widget.show()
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
    qapp.processEvents()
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
    qapp.processEvents()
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

def _select_kind(window: MosquitoMonitorWindow, kind: str) -> None:
    index = window.source_combo.findData(kind)
    assert index >= 0
    window.source_combo.setCurrentIndex(index)


def test_sim_source_shows_path_browse_and_gain_controls(
    window: MosquitoMonitorWindow,
) -> None:
    _select_kind(window, "sim")
    assert window.target_caption.text() == "仿真视频路径"
    assert ".avi" in window.target_edit.placeholderText()
    assert not window.browse_button.isHidden()
    assert not window.sim_gain_caption.isHidden()
    assert not window.sim_gain_spin.isHidden()
    assert window.sim_gain_spin.value() == 1.0


def test_sim_gain_change_dispatches_exposure_to_worker(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    _select_kind(window, "sim")
    window.sim_gain_spin.setValue(2.0)
    assert fake_worker.exposure_calls[-1] == pytest.approx(2.0 * SIM_BASE_EXPOSURE_MS)


def test_switching_away_from_sim_hides_controls_without_touching_connect_button(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    _select_kind(window, "sim")
    assert not window.browse_button.isHidden()
    enabled_before = window.connect_button.isEnabled()
    text_before = window.connect_button.text()

    _select_kind(window, "daheng")
    assert window.browse_button.isHidden()
    assert window.sim_gain_caption.isHidden()
    assert window.sim_gain_spin.isHidden()
    assert window.target_caption.text() == "设备索引 / RTSP 地址"
    assert window.target_edit.placeholderText() == "0"
    # 切来源不改变连接按钮本身的状态与可用性
    assert window.connect_button.isEnabled() == enabled_before
    assert window.connect_button.text() == text_before


def test_sim_connect_validates_path_and_requests_connect(
    window: MosquitoMonitorWindow,
    fake_worker: FakeWorker,
    tmp_path,
) -> None:
    _select_kind(window, "sim")
    window.target_edit.clear()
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
    _select_kind(window, "sim")
    before = len(fake_worker.exposure_calls)
    window.set_sim_gain(3.0)
    assert window.sim_gain_spin.value() == pytest.approx(3.0)
    # set_sim_gain 不触发 valueChanged，不下发曝光
    assert len(fake_worker.exposure_calls) == before
