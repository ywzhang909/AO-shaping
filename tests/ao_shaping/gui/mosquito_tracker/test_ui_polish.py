"""蚊虫识别界面易用性补全的定向测试：七项改动各自可复核，并留存离屏截图。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from ao_shaping.gui.mosquito_tracker.channels import ChannelWeightConfig
from ao_shaping.gui.mosquito_tracker.detector import FrameAnalysis, Observation
from ao_shaping.gui.mosquito_tracker.preroll_calibration import (
    CalibrationProgress,
    CalibrationResult,
)
from ao_shaping.gui.mosquito_tracker.recorder import RecorderStatus
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.ui import MosquitoMonitorWindow
from ao_shaping.gui.mosquito_tracker.worker import MonitorFrame, MonitorStatus


class FakeWorker:
    """只记录调用、不启动线程的界面替身（与 test_ui.py 的 FakeWorker 同签名）。"""

    def __init__(self) -> None:
        self.status_snapshot = MonitorStatus(
            state="running",
            message="运行中",
            source="usb:0",
            background_frames=3,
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

    def request_preroll_calibration(self, *, do_dark: bool = False) -> None:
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

    def configure_detection(self, **changes: object) -> None:
        if self.detection_error is not None:
            raise self.detection_error
        self.detection_calls.append(dict(changes))

    def recording_status(self) -> RecorderStatus:
        return self.recording_snapshot

    def shutdown(self, timeout: float = 8.0) -> None:
        self.shutdown_calls += 1


_FRAME = np.full((17, 25), 100, dtype=np.uint8)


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


def test_galvo_scan_row_shows_limits_and_safety(
    window: MosquitoMonitorWindow,
) -> None:
    """扫描按钮旁常显限位、停止不回中、操作前关激光三条提示。"""
    window.request_galvo_debug()
    dialog = window._galvo_dialog
    assert dialog is not None
    label = dialog.findChild(QLabel, "galvoSafetyLabel")
    assert label is not None
    text = label.text()
    assert "限位" in text and "X[" in text and "Y[" in text
    assert "不会自动回中" in text
    assert "关闭激光" in text
    before = label.text()
    dialog.x_max_spin.setValue(dialog.x_max_spin.value() + 0.25)
    assert label.text() != before


def test_background_pre_roll_overlay_shows_and_hides(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """预卷期间显示进度与稳定提示，状态离开 background 后自动隐藏。"""
    overlay = window.findChild(QLabel, "backgroundOverlay")
    assert overlay is not None
    assert overlay.isHidden()
    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot,
        state="background",
        background_frames=120,
        background_target=360,
    )
    window.refresh_from_worker()
    assert not overlay.isHidden()
    assert "120/360" in overlay.text()
    assert "保持画面稳定" in overlay.text()
    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot, state="running"
    )
    window.refresh_from_worker()
    assert overlay.isHidden()


def test_target_advice_for_no_target_exposure_jump_and_failure(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """无目标、曝光突变、处理失败三种情况在目标读数旁给出原因与下一步。"""
    fake_worker.frame = _frame(_analysis(target=None, delta=None))
    window.refresh_from_worker()
    assert "未发现目标" in window.target_advice.text()
    assert "下一步" in window.target_advice.text() or "可检查" in window.target_advice.text()

    invalid = replace(
        _analysis(target=None, delta=None),
        valid=False,
        invalid_reason="曝光突变",
    )
    fake_worker.frame = _frame(invalid)
    window.refresh_from_worker()
    assert "原因：曝光突变" in window.target_advice.text()
    assert "下一步" in window.target_advice.text()

    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot, state="error", message="相机断开"
    )
    fake_worker.frame = None
    window.refresh_from_worker()
    assert "处理失败" in window.target_advice.text()
    assert "相机断开" in window.target_advice.text()


def test_pending_markers_detect_changes_and_clear_after_apply(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """检测、通道、录像三类设置改动后标注未应用，下发成功后清除。"""
    assert window.detection_pending_label.isHidden()
    assert window.channel_pending_label.isHidden()
    assert window.recording_pending_label.isHidden()

    window.thr_spin.setValue(window.thr_spin.value() + 1.0)
    window.refresh_from_worker()
    assert not window.detection_pending_label.isHidden()
    window.apply_detection_params()
    window.refresh_from_worker()
    assert window.detection_pending_label.isHidden()

    window.channel_w_b_spin.setValue(window.channel_w_b_spin.value() + 0.1)
    window.refresh_from_worker()
    assert not window.channel_pending_label.isHidden()
    window.apply_channel_weights()
    window.refresh_from_worker()
    assert window.channel_pending_label.isHidden()

    fake_worker.configure_error = RuntimeError("录像模块未就绪")
    window.pre_roll_spin.setValue(2.5)
    window.refresh_from_worker()
    assert not window.recording_pending_label.isHidden()
    fake_worker.configure_error = None
    window.request_configure_recording()
    window.refresh_from_worker()
    assert window.recording_pending_label.isHidden()


def test_bare_index_preview_next_to_connect_button(
    window: MosquitoMonitorWindow,
) -> None:
    """裸索引连接时预览设备类型与索引，显式 kind/流地址时隐藏。"""
    label = window.findChild(QLabel, "sourcePreviewLabel")
    assert label is not None
    window.target_edit.setText("0")
    assert not label.isHidden()
    assert "大恒" in label.text() and "0" in label.text()

    window.target_edit.setText("rtsp://192.168.1.5/live")
    assert label.isHidden() or label.text() == ""


def test_preset_change_lists_items_and_can_undo(
    window: MosquitoMonitorWindow,
) -> None:
    """整组预设告知改变了哪些项目，并提供撤销入口。"""
    default_thr = window.thr_spin.value()
    window.detection_preset_combo.setCurrentIndex(
        window.detection_preset_combo.findData("jitter")
    )
    assert window._preset_change_dialogs
    dialog = window._preset_change_dialogs[-1]
    intro = dialog.findChild(QLabel, "presetChangeIntro")
    detail = dialog.findChild(QLabel, "presetChangeDetail")
    assert intro is not None and "被改变" in intro.text()
    assert detail is not None and "检测阈值" in detail.text()
    dialog.undo_button.click()
    assert window.thr_spin.value() == pytest.approx(default_thr)


def test_open_clip_folder_button_opens_parent(
    window: MosquitoMonitorWindow,
    fake_worker: FakeWorker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """最近片段路径旁可直接打开所在文件夹。"""
    folder = tmp_path / "clips"
    folder.mkdir()
    clip = folder / "clip.avi"
    clip.write_bytes(b"")
    fake_worker.recording_snapshot = replace(
        fake_worker.recording_snapshot,
        enabled=True,
        last_path=str(clip),
    )
    window.refresh_from_worker()
    button = window.findChild(QPushButton, "openClipFolderButton")
    assert button is not None and button.isEnabled()

    opened: list[str] = []

    def _fake_open(url: QUrl) -> bool:
        opened.append(url.toString())
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(_fake_open))
    button.click()
    expected = QUrl.fromLocalFile(str(folder)).toString()
    assert opened == [expected]


def test_polish_screenshots_are_saved(
    window: MosquitoMonitorWindow, fake_worker: FakeWorker
) -> None:
    """七项改动各留一张离屏截图，供人工复核。"""
    output = Path(__file__).resolve().parents[4] / "data" / "debug" / "mosquito_ui_polish_20261220"
    output.mkdir(parents=True, exist_ok=True)
    window.resize(1280, 800)
    window.show()
    QApplication.processEvents()

    def _save(widget: object, name: str) -> None:
        assert widget.grab().save(str(output / name))  # type: ignore[attr-defined]

    # 1 振镜安全提示
    window.request_galvo_debug()
    assert window._galvo_dialog is not None
    _save(window._galvo_dialog, "galvo_safety.png")
    window._galvo_dialog.hide()

    # 2 背景预卷进度
    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot,
        state="background",
        background_frames=120,
        background_target=360,
    )
    window.refresh_from_worker()
    _save(window, "background_pre_roll.png")
    fake_worker.status_snapshot = replace(
        fake_worker.status_snapshot, state="running"
    )
    window.refresh_from_worker()

    # 3 目标原因与下一步
    fake_worker.frame = _frame(_analysis(target=None, delta=None))
    window.refresh_from_worker()
    _save(window, "target_advice.png")

    # 4 待生效标记
    window.thr_spin.setValue(window.thr_spin.value() + 1.0)
    window.channel_w_b_spin.setValue(window.channel_w_b_spin.value() + 0.1)
    window.refresh_from_worker()
    _save(window, "pending_markers.png")

    # 5 预设变更告知与撤销
    window.detection_preset_combo.setCurrentIndex(
        window.detection_preset_combo.findData("jitter")
    )
    dialog = window._preset_change_dialogs[-1]
    dialog.show()
    _save(dialog, "preset_change.png")
    dialog.hide()

    # 6 裸索引预览
    window.target_edit.setText("0")
    _save(window, "source_preview.png")

    # 7 打开所在文件夹
    clip = output / "sample_clip.avi"
    clip.write_bytes(b"")
    fake_worker.recording_snapshot = replace(
        fake_worker.recording_snapshot, enabled=True, last_path=str(clip)
    )
    window.refresh_from_worker()
    _save(window, "open_clip_folder.png")
