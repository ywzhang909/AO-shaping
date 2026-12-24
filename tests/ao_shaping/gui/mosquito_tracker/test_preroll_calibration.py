"""预卷标定状态机与采集线程集成的离线测试（全部 stub，不打开物理相机）。

锁定三件事：
1. 全流程「预卷背景（从当前工作曝光直接开始）→ 多曝光暗场 → 恢复曝光」在
   stub 源上可跑通，末态曝光与进入暗场前的工作曝光一致；
2. 进度快照带「第几步 / 共几步」与「第 i / total 帧」；
3. 标定期间预览持续投递（暗场阶段按 chunk 短步推进，不阻塞预览槽）。
"""

from __future__ import annotations

import math
import threading
import time
from typing import Callable

import numpy as np
import pytest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from ao_shaping.gui.mosquito_tracker.detector import DEFAULT_CONFIG, with_bg_frames
from ao_shaping.gui.mosquito_tracker.preroll_calibration import (
    CALIBRATION_STEP_DARK,
    CALIBRATION_STEP_DONE,
    CALIBRATION_STEP_FAILED,
    CALIBRATION_STEP_IDLE,
    CALIBRATION_STEP_PREROLL,
    CalibrationProgress,
    CalibrationResult,
    PrerollCalibration,
)
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.ui_cameras import CameraControlsMixin
from ao_shaping.gui.mosquito_tracker.worker import MonitorStatus, TrackerWorker

_TIMEOUT_S = 10.0
_BG_FRAMES = 3
_WORKING_EXPOSURE_MS = 10.0
_LINEAR_K = 2.0  # 工作曝光 10ms → 峰值 20（预卷标定不改工作曝光）


class _StubCalibrationSource:
    """线性亮度 + 可运行时改曝光的 stub 来源（帧内带轻微列差避免零方差）。"""

    def __init__(
        self,
        *,
        exposure_ms: float = _WORKING_EXPOSURE_MS,
        k: float = _LINEAR_K,
        read_delay_s: float = 0.002,
    ) -> None:
        self._lock = threading.Lock()
        self._exposure_ms = float(exposure_ms)
        self._k = float(k)
        self._read_delay_s = float(read_delay_s)
        self._initial_exposure_ms = float(exposure_ms)
        self.open_count = 0
        self.close_count = 0
        self.read_count = 0
        self.set_count = 0
        self.exposure_history: list[float] = [float(exposure_ms)]

    @property
    def initial_exposure_ms(self) -> float:
        return self._initial_exposure_ms

    def open(self) -> None:
        self.open_count += 1

    def close(self) -> None:
        self.close_count += 1

    def read(self) -> np.ndarray:
        self.read_count += 1
        time.sleep(self._read_delay_s)
        with self._lock:
            exposure = self._exposure_ms
        peak = int(max(0.0, min(254.0, exposure * self._k)))
        frame = np.full((16, 24), peak, np.uint8)
        frame[:, 1::2] = np.minimum(255, peak + 1)
        return frame

    def exposure_ms(self) -> float:
        with self._lock:
            return self._exposure_ms

    def set_exposure_ms(self, value: float) -> float:
        applied = float(value)
        if not math.isfinite(applied) or applied <= 0.0:
            raise ValueError(f"曝光必须为正: {value!r}")
        with self._lock:
            self._exposure_ms = applied
            self.set_count += 1
            self.exposure_history.append(applied)
        return applied


class _RecordingWorker(TrackerWorker):
    """记录每步进度时刻与每次预览投递（采集线程内同步 append）。"""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.progress_events: list[tuple[float, CalibrationProgress]] = []
        self.preview_events: list[tuple[float, str, int, int, float | None]] = []
        self._record_lock = threading.Lock()
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    def _on_preroll_progress(self, progress: CalibrationProgress) -> None:
        with self._record_lock:
            self.progress_events.append((time.perf_counter(), progress))
        super()._on_preroll_progress(progress)

    def _publish_preview(
        self,
        frame: np.ndarray,
        *,
        exposure_ms: float | None,
        fps: float,
        sequence: int,
    ) -> None:
        snapshot = self._preroll_progress
        with self._record_lock:
            self.preview_events.append(
                (
                    time.perf_counter(),
                    snapshot.step,
                    snapshot.frame_index,
                    sequence,
                    exposure_ms,
                )
            )
        super()._publish_preview(
            frame, exposure_ms=exposure_ms, fps=fps, sequence=sequence
        )

    def snapshot_events(
        self,
    ) -> tuple[list[tuple[float, CalibrationProgress]], list[tuple[float, str, int, int, float | None]]]:
        with self._record_lock:
            return list(self.progress_events), list(self.preview_events)


def _wait(
    predicate: Callable[[], bool],
    *,
    what: str,
    timeout: float = _TIMEOUT_S,
) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    pytest.fail(f"等待超时: {what}")


def _make_worker(source: _StubCalibrationSource) -> _RecordingWorker:
    return _RecordingWorker(
        with_bg_frames(DEFAULT_CONFIG, _BG_FRAMES),
        source_factory=lambda _spec: source,
    )


def _connect(worker: _RecordingWorker, source: _StubCalibrationSource) -> None:
    worker.connect(CameraSourceSpec("stub", "0"))
    _wait(
        lambda: worker.status().state == "running" and worker.latest() is not None,
        what="连接后进入运行状态",
    )
    # 初始曝光由来源提供；确认工作点已在 10ms。
    assert source.exposure_ms() == pytest.approx(_WORKING_EXPOSURE_MS)


def _run_until_result(
    worker: _RecordingWorker,
    *,
    timeout: float = _TIMEOUT_S,
) -> tuple[CalibrationResult | None, list[tuple[int, float | None]]]:
    """轮询界面侧公开接口：直到拿到结果，同时记录 take_preview 取到的预览。"""
    ui_previews: list[tuple[int, float | None]] = []
    deadline = time.perf_counter() + timeout
    result = None
    while time.perf_counter() < deadline:
        item = worker.take_preview()
        if item is not None:
            ui_previews.append((int(item.sequence), item.exposure_ms))
        result = worker.last_preroll_result()
        if result is not None:
            break
        time.sleep(0.001)
    return result, ui_previews


def test_preroll_default_skips_dark_and_finishes_after_preroll() -> None:
    """默认一键只跑预卷背景（从当前工作曝光直接开始）；一步进度、末态曝光不变。"""
    source = _StubCalibrationSource()
    worker = _make_worker(source)
    try:
        _connect(worker, source)
        worker.request_preroll_calibration(bg_frames=_BG_FRAMES)
        result, _ = _run_until_result(worker)
        assert result is not None
        assert result.ok, result.message
        assert result.dark is None
        assert result.background_frames == _BG_FRAMES
        assert result.exposure_ms == pytest.approx(_WORKING_EXPOSURE_MS)
        assert source.exposure_ms() == pytest.approx(source.initial_exposure_ms)

        progress_events, preview_events = worker.snapshot_events()
        steps = [progress.step for _, progress in progress_events]
        assert steps[0] == CALIBRATION_STEP_PREROLL
        assert CALIBRATION_STEP_DONE == steps[-1]
        assert CALIBRATION_STEP_DARK not in steps
        active = [p for _, p in progress_events if p.step == CALIBRATION_STEP_PREROLL]
        assert {p.step_count for p in active} == {1}
        assert {p.step_index for p in active} == {1}
        # 预览在每个阶段都持续投递
        preview_steps = {step for _, step, _, _, _ in preview_events}
        assert CALIBRATION_STEP_PREROLL in preview_steps
    finally:
        worker.shutdown()


def test_preroll_full_flow_with_dark_restores_working_exposure_and_keeps_preview() -> None:
    """stub 全流程：预卷 → 多曝光暗场 → 恢复工作曝光；逐帧预览不被暗场阻塞。"""
    source = _StubCalibrationSource()
    worker = _make_worker(source)
    dark_exposures = (1.0, 2.0, 4.0)
    frames_per_level = 2
    chunk_frames = 1
    try:
        _connect(worker, source)
        initial_exposure = source.exposure_ms()
        worker.request_preroll_calibration(
            bg_frames=_BG_FRAMES,
            do_dark=True,
            dark_exposures_ms=dark_exposures,
            dark_frames_per_level=frames_per_level,
            dark_chunk_frames=chunk_frames,
        )
        result, ui_previews = _run_until_result(worker)
        assert result is not None, "预卷标定未在超时内产出结果"
        assert result.ok, result.message
        assert result.background_frames == _BG_FRAMES
        assert result.exposure_ms == pytest.approx(initial_exposure)
        dark = result.dark
        assert dark is not None
        assert dark.exposure_ms == pytest.approx(dark_exposures)
        # 恢复曝光：暗场结束后来源回到进入暗场前的工作曝光（= 初始工作曝光）
        assert source.exposure_ms() == pytest.approx(initial_exposure)
        assert source.exposure_history[-1] == pytest.approx(initial_exposure)
        for exposure in dark_exposures:
            assert any(
                value == pytest.approx(exposure)
                for value in source.exposure_history
            )

        progress_events, preview_events = worker.snapshot_events()
        progress_list = [progress for _, progress in progress_events]
        steps = [p.step for p in progress_list]
        # 阶段顺序：preroll → dark → done
        ordered = [
            s
            for i, s in enumerate(steps)
            if i == 0 or steps[i - 1] != s
        ]
        assert ordered == [
            CALIBRATION_STEP_PREROLL,
            CALIBRATION_STEP_DARK,
            CALIBRATION_STEP_DONE,
        ], ordered
        active = [p for p in progress_list if p.step in (
            CALIBRATION_STEP_PREROLL,
            CALIBRATION_STEP_DARK,
        )]
        assert {p.step_count for p in active} == {2}
        assert {p.step_index for p in active} == {1, 2}

        # 每步内部「第 i/total 帧」字段
        preroll_progress = [p for p in progress_list if p.step == CALIBRATION_STEP_PREROLL]
        assert [p.frame_index for p in preroll_progress if p.frame_total == _BG_FRAMES] == sorted(
            p.frame_index for p in preroll_progress if p.frame_total == _BG_FRAMES
        )
        dark_progress = [p for p in progress_list if p.step == CALIBRATION_STEP_DARK]
        dark_total = len(dark_exposures) * frames_per_level
        dark_values = [p.frame_index for p in dark_progress if p.frame_total == dark_total]
        assert dark_values, "暗场阶段应上报逐帧进度"
        assert dark_values == sorted(dark_values)
        assert dark_values[-1] >= dark_total - chunk_frames
        assert max(dark_values) <= dark_total

        # 每步标定耗时（由进度回调时间戳记录）
        step_timing: dict[str, float] = {}
        for step in (
            CALIBRATION_STEP_PREROLL,
            CALIBRATION_STEP_DARK,
        ):
            stamps = [t for t, p in progress_events if p.step == step]
            assert stamps, f"{step} 未记录耗时"
            step_timing[step] = max(stamps) - min(stamps)
        assert all(value >= 0.0 for value in step_timing.values())
        # 暗场跨多个短步，耗时必然覆盖多次取帧
        assert step_timing[CALIBRATION_STEP_DARK] > 0.0

        # 预览持续投递：暗场阶段仍有多帧预览，且暗场推进过程中预览序号递增
        dark_previews = [
            event
            for event in preview_events
            if event[1] == CALIBRATION_STEP_DARK
        ]
        assert len(dark_previews) >= len(dark_exposures), (
            f"暗场阶段预览投递不足: {len(dark_previews)}"
        )
        sequences = [event[3] for event in dark_previews]
        assert sequences == sorted(sequences)
        assert len(set(sequences)) == len(sequences)
        intermediate = [
            event
            for event in dark_previews
            if 0 < event[2] < dark_total
        ]
        assert intermediate, "暗场中途应有预览帧投递（短步分片证据）"
        # 界面侧取预览通道在标定期间也能持续拿到帧
        ui_sequences = [seq for seq, _ in ui_previews]
        assert len(ui_previews) >= 2
        assert len(set(ui_sequences)) >= 2
    finally:
        worker.shutdown()


def test_preroll_request_validates_parameters_before_enqueue() -> None:
    source = _StubCalibrationSource()
    worker = _make_worker(source)
    try:
        with pytest.raises(ValueError, match="至少需要 2 个曝光档"):
            worker.request_preroll_calibration(
                do_dark=True,
                dark_exposures_ms=(1.0,),
            )
        with pytest.raises(ValueError, match="预卷背景帧数"):
            worker.request_preroll_calibration(bg_frames=0)
        with pytest.raises(ValueError, match="每档暗场至少 2 帧"):
            worker.request_preroll_calibration(do_dark=True, dark_frames_per_level=1)
        with pytest.raises(RuntimeError, match="相机未连接"):
            worker.request_preroll_calibration()
    finally:
        worker.shutdown()


def test_preroll_state_machine_starts_directly_at_working_exposure() -> None:
    """状态机 start 直接进入预卷背景（一步），不经过自动曝光探测。"""
    events: list[CalibrationProgress] = []
    calibration = PrerollCalibration(
        bg_frames=_BG_FRAMES, on_progress=events.append
    )
    assert calibration.progress().step == CALIBRATION_STEP_IDLE
    calibration.start(exposure_ms=_WORKING_EXPOSURE_MS)
    first = calibration.progress()
    assert first.step == CALIBRATION_STEP_PREROLL
    assert first.running is True
    assert (first.step_index, first.step_count) == (1, 1)
    assert (first.frame_index, first.frame_total) == (0, _BG_FRAMES)
    assert "预卷背景建立中" in first.message
    assert f"{_WORKING_EXPOSURE_MS:g} ms" in first.message
    assert "自动曝光" not in first.message

    calibration.report_preroll_progress(1)
    assert calibration.progress().frame_index == 1
    # 进行中重复 start 被忽略，不重置进度
    calibration.start(exposure_ms=5.0)
    assert calibration.progress().frame_index == 1

    calibration.notify_preroll_done(_BG_FRAMES)
    result = calibration.result()
    assert result is not None and result.ok
    assert result.exposure_ms == pytest.approx(_WORKING_EXPOSURE_MS)
    assert result.background_frames == _BG_FRAMES
    assert calibration.progress().step == CALIBRATION_STEP_DONE


def test_preroll_state_machine_dark_stage_is_step_two_of_two() -> None:
    """勾选暗场时总步数为 2，暗场紧接着预卷背景作为第 2 步。"""
    calibration = PrerollCalibration(bg_frames=_BG_FRAMES, do_dark=True)
    calibration.start(exposure_ms=_WORKING_EXPOSURE_MS)
    first = calibration.progress()
    assert (first.step, first.step_index, first.step_count) == (
        CALIBRATION_STEP_PREROLL,
        1,
        2,
    )
    calibration.notify_preroll_done(_BG_FRAMES)
    dark = calibration.progress()
    assert dark.step == CALIBRATION_STEP_DARK
    assert (dark.step_index, dark.step_count) == (2, 2)


# ---------------------------------------------------------------------------
# 界面动作（ui_cameras 的预卷标定按钮与进度渲染，全部 stub，不打开物理相机）
# ---------------------------------------------------------------------------


class _StubUiWorker:
    """只记录请求与状态的界面侧桩：线程侧能力由真实 worker 测试覆盖。"""

    def __init__(self, status: MonitorStatus) -> None:
        self._status = status
        self.requests: list[dict[str, object]] = []

    def status(self) -> MonitorStatus:
        return self._status

    def request_preroll_calibration(self, **kwargs: object) -> None:
        self.requests.append(kwargs)


class _PrerollUiProbe(QWidget, CameraControlsMixin):
    """最小宿主：只带预卷相关控件，够调用 mixin 的按钮逻辑与渲染方法。"""

    def __init__(self, worker: _StubUiWorker) -> None:
        super().__init__()
        self.worker = worker
        self.preroll_include_dark_check = QCheckBox()
        self.preroll_calibration_button = QPushButton()
        self.preroll_progress_label = QLabel()
        self.exposure_edit = QLineEdit()
        self.exposure_feedback_label = QLabel()


@pytest.fixture(scope="module")
def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_preroll_ui_button_queues_request_and_renders_progress_then_result(
    _qapp: QApplication,
) -> None:
    worker = _StubUiWorker(MonitorStatus(state="running", source="stub", message="运行中"))
    probe = _PrerollUiProbe(worker)

    probe._run_preroll_calibration()
    assert len(worker.requests) == 1
    request = worker.requests[0]
    assert "target_max" not in request and "tolerance" not in request
    assert request["do_dark"] is False
    assert probe.preroll_calibration_button.isEnabled() is False
    assert "进行中" in probe.preroll_progress_label.text()

    # 勾选暗场时请求带 do_dark=True
    worker.requests.clear()
    probe._preroll_calibration_pending = False
    probe.preroll_calibration_button.setEnabled(True)
    probe.preroll_include_dark_check.setChecked(True)
    probe._run_preroll_calibration()
    assert worker.requests[0]["do_dark"] is True

    # 进行中进度：第几步 / 共几步 + 第 i/total 帧
    progress = CalibrationProgress(
        step=CALIBRATION_STEP_PREROLL,
        step_index=1,
        step_count=1,
        frame_index=1,
        frame_total=_BG_FRAMES,
        message="预卷背景建立中",
    )
    probe.apply_preroll_calibration(progress, None)
    text = probe.preroll_progress_label.text()
    assert "第 1/1 步" in text
    assert f"1/{_BG_FRAMES} 帧" in text
    assert probe.preroll_calibration_button.isEnabled() is False

    # 收尾结果渲染一次；同一份结果重复提交不再改文案、不再写输入框
    result = CalibrationResult(
        ok=True,
        exposure_ms=_WORKING_EXPOSURE_MS,
        background_frames=_BG_FRAMES,
        message="预卷标定完成",
    )
    probe.apply_preroll_calibration(CalibrationProgress(), result)
    assert probe.preroll_progress_label.text() == "预卷标定完成"
    assert probe.preroll_calibration_button.isEnabled() is True
    assert probe.exposure_edit.text() == f"{_WORKING_EXPOSURE_MS:g}"
    probe.exposure_edit.setText("99")
    probe.apply_preroll_calibration(CalibrationProgress(), result)
    assert probe.exposure_edit.text() == "99"


def test_preroll_ui_button_rejects_request_when_disconnected(
    _qapp: QApplication,
) -> None:
    worker = _StubUiWorker(MonitorStatus(state="disconnected", source="", message="未连接"))
    probe = _PrerollUiProbe(worker)

    probe._run_preroll_calibration()
    assert worker.requests == []
    assert "未连接" in probe.exposure_feedback_label.text()
    assert probe.preroll_calibration_button.isEnabled() is True


def test_preroll_ui_result_reports_failure_with_error_styling(
    _qapp: QApplication,
) -> None:
    worker = _StubUiWorker(MonitorStatus(state="running", source="stub", message="运行中"))
    probe = _PrerollUiProbe(worker)
    failed = CalibrationResult(ok=False, message="多曝光暗场采集失败：设备断开")

    probe.apply_preroll_calibration(CalibrationProgress(), failed)
    assert "暗场采集失败" in probe.preroll_progress_label.text()
    assert probe.preroll_calibration_button.isEnabled() is True
    assert "暗场采集失败" in probe.exposure_feedback_label.text()
    # 失败结果渲染后不应被空闲快照清掉（按钮重新可用、文案保留）
    probe.apply_preroll_calibration(CalibrationProgress(), None)
    assert "暗场采集失败" in probe.preroll_progress_label.text()
