"""采集工作线程生命周期离线锁定（全部使用假相机，不打开任何物理设备）。"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectorPipeline,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.recorder import RecorderConfig
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

_BG_FRAMES = 3
_TIMEOUT_S = 6.0
_FRAME = np.full((16, 24), 100, dtype=np.uint8)


class FakeSource:
    """可计数的假来源：记录 open/read/close，并可注入失效。"""

    def __init__(
        self,
        *,
        exposure_ms: float = 10.0,
        fail_open: bool = False,
        fail_read_after: int | None = None,
    ) -> None:
        self._exposure_ms = exposure_ms
        self.fail_open = fail_open
        self.fail_read_after = fail_read_after
        self.open_count = 0
        self.close_count = 0
        self.read_count = 0
        self.opened = threading.Event()

    def open(self) -> None:
        self.open_count += 1
        if self.fail_open:
            raise RuntimeError("BOOM_OPEN")
        self.opened.set()

    def close(self) -> None:
        self.close_count += 1

    def read(self) -> np.ndarray | None:
        self.read_count += 1
        if (
            self.fail_read_after is not None
            and self.read_count >= self.fail_read_after
        ):
            raise RuntimeError("BOOM_READ")
        time.sleep(0.002)
        return _FRAME.copy()

    def exposure_ms(self) -> float | None:
        return self._exposure_ms


def _wait(predicate, *, what: str, timeout: float = _TIMEOUT_S) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail(f"等待超时: {what}")


def _worker(source: FakeSource) -> TrackerWorker:
    return TrackerWorker(
        with_bg_frames(DEFAULT_CONFIG, _BG_FRAMES),
        source_factory=lambda _spec: source,
    )


def _connected(source: FakeSource) -> TrackerWorker:
    worker = _worker(source)
    worker.connect(CameraSourceSpec("usb", "0"))
    _wait(
        lambda: worker.status().state == "running" and worker.latest() is not None,
        what="首次连接后进入运行状态",
    )
    return worker


def test_13fps_timing_two_frame_confirm_velocity_tracking_preroll_and_exposure_guard() -> None:
    """13 fps 时序口径（纯检测/跟踪，无线程，确定性）。

    - 双帧确认：种子帧无观测，紧邻下一帧确认；
    - 速度预测关联：6 px/帧 的快速目标全程保持同一 track_id；
    - 1.5 s 预卷在 13 fps 下折算为 20 帧；
    - 曝光突变保护：整幅亮度跳变帧无效、无目标、不产生观测；随后的正常帧续上同一轨迹。
    """
    fps = 13.0
    assert RecorderConfig(pre_roll_s=1.5, fps=fps).pre_roll_frames() == 20

    shape = (96, 120)
    pipeline = DetectorPipeline(with_bg_frames(DEFAULT_CONFIG, 5))
    pipeline.set_background([np.zeros(shape, np.uint8) for _ in range(5)])

    def blob(x: int) -> np.ndarray:
        image = np.zeros(shape, np.uint8)
        image[40:43, x : x + 3] = 40
        return image

    seed = pipeline.analyze(blob(10), 1000)
    assert seed.valid and seed.target is None and seed.confirmed == ()

    confirm = pipeline.analyze(blob(16), 1001)
    assert confirm.target is not None
    assert confirm.target.frame_index == 1001
    track_id = confirm.target.track_id

    frame_index = 1001
    last_x = 16
    for _ in range(10):
        frame_index += 1
        last_x += 6
        analysis = pipeline.analyze(blob(last_x), frame_index)
        assert analysis.target is not None
        assert analysis.target.track_id == track_id
        assert analysis.target.frame_index == frame_index

    frame_index += 1
    guard = pipeline.analyze(np.full(shape, 60, np.uint8), frame_index)
    assert not guard.valid
    assert guard.target is None
    assert guard.confirmed == ()

    frame_index += 1
    last_x += 6
    resumed = pipeline.analyze(blob(last_x), frame_index)
    assert resumed.target is not None
    assert resumed.target.track_id == track_id


def test_connect_builds_background_then_disconnect_releases_and_bumps_generation() -> None:
    source = FakeSource()
    worker = _connected(source)
    try:
        assert source.open_count == 1
        assert source.close_count == 0
        status = worker.status()
        assert status.background_frames == _BG_FRAMES
        assert status.exposure_ms == 10.0
        assert status.source == "usb:0"
        assert worker.latest().generation == status.generation

        generation = worker.generation()
        worker.disconnect()
        _wait(
            lambda: worker.status().state == "disconnected"
            and worker.latest() is None,
            what="断开后清空最新帧并回到未连接",
        )
        assert source.close_count == 1
        assert worker.generation() > generation
    finally:
        worker.shutdown()


def test_open_failure_reports_error_and_never_publishes_frame() -> None:
    source = FakeSource(fail_open=True)
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("daheng", "0"))
        _wait(lambda: worker.status().state == "error", what="打开失败进入错误态")
        status = worker.status()
        assert "BOOM_OPEN" in status.message
        assert worker.latest() is None
        assert source.close_count == 0
    finally:
        worker.shutdown()


def test_read_failure_closes_source_and_clears_latest() -> None:
    source = FakeSource(fail_read_after=_BG_FRAMES + 2)
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "error"
            and "BOOM_READ" in worker.status().message,
            what="取帧失败上报错误",
        )
        assert worker.latest() is None
        assert source.close_count == 1
    finally:
        worker.shutdown()


def test_exposure_jump_rebuilds_frozen_background() -> None:
    source = FakeSource()
    worker = _connected(source)
    try:
        assert worker.latest().exposure_ms == 10.0
        source._exposure_ms = 20.0
        _wait(
            lambda: worker.latest() is not None
            and worker.latest().exposure_ms == 20.0
            and worker.status().background_frames == _BG_FRAMES,
            what="曝光变化后以新曝光重建背景并恢复运行",
        )
        assert worker.status().state == "running"
        assert worker.status().exposure_ms == 20.0
    finally:
        worker.shutdown()


def test_rebuild_command_uses_requested_preroll_frames() -> None:
    source = FakeSource()
    worker = _connected(source)
    try:
        worker.rebuild_background(2)
        _wait(
            lambda: worker.status().background_target == 2
            and worker.status().background_frames == 2
            and worker.status().state == "running",
            what="重建背景采用请求帧数",
        )
        assert source.open_count == 1
        assert source.close_count == 0
    finally:
        worker.shutdown()


def test_latest_is_single_slot_newest_frame() -> None:
    source = FakeSource()
    worker = _connected(source)
    try:
        first = worker.latest()
        assert first is not None
        _wait(
            lambda: worker.latest() is not None
            and worker.latest().sequence > first.sequence,
            what="最新槽被后续帧覆盖",
        )
        second = worker.latest()
        assert second is not None
        assert second.sequence > first.sequence
        # 工作线程只持有一个结果槽：再次读取拿到的是同一对象，不是排队旧帧。
        assert worker.latest() is second
    finally:
        worker.shutdown()


class _HangingSource(FakeSource):
    """可注入“read 挂起”的假来源：模拟相机取帧阻塞（驱动层无响应）。"""

    def __init__(self) -> None:
        super().__init__()
        self._hang = threading.Event()

    def hang(self) -> None:
        self._hang.set()

    def release(self) -> None:
        self._hang.clear()

    def read(self) -> np.ndarray | None:
        if self._hang.is_set():
            self._hang.wait(timeout=30.0)  # 阻塞直到 release()
        return super().read()


def test_manual_rebuild_clears_latest_and_bumps_generation() -> None:
    """手动重建：入口清空最新帧并递增 generation，重建期间 UI 不显示旧目标。"""
    source = FakeSource()
    worker = _connected(source)
    try:
        gen = worker.generation()
        worker.rebuild_background(60)  # 大预卷使重建窗口可被稳定观测
        _wait(
            lambda: worker.latest() is None and worker.generation() > gen,
            what="手动重建期间清空最新帧并递增 generation",
        )
        _wait(
            lambda: worker.latest() is not None and worker.status().state == "running",
            what="重建完成恢复运行",
        )
        assert source.close_count == 0
    finally:
        worker.shutdown()


def test_exposure_change_rebuild_clears_latest() -> None:
    """曝光突变自动重建：入口清空最新帧并递增 generation（旧 Δ 不再显示）。"""
    source = FakeSource()
    worker = _connected(source)
    try:
        worker.rebuild_background(60)
        _wait(
            lambda: worker.latest() is not None and worker.status().state == "running",
            what="大预卷完成恢复运行",
        )
        gen = worker.generation()
        source._exposure_ms = 25.0
        _wait(
            lambda: worker.latest() is None and worker.generation() > gen,
            what="曝光变化重建清空最新帧并递增 generation",
        )
        _wait(
            lambda: worker.latest() is not None
            and worker.status().state == "running"
            and worker.latest().exposure_ms == 25.0,
            what="曝光变化重建完成恢复运行",
        )
    finally:
        worker.shutdown()


class _ResizingSource(FakeSource):
    """背景建成后切换帧尺寸，并在后续读帧阻塞，使重建窗口可稳定观测。"""

    def __init__(self) -> None:
        super().__init__()
        self._resized = threading.Event()
        self._served_resized = False
        self._release = threading.Event()

    def resize(self) -> None:
        self._resized.set()

    def release(self) -> None:
        self._release.set()

    def read(self) -> np.ndarray:
        if not self._resized.is_set():
            return super().read()
        if not self._served_resized:
            self._served_resized = True
            return np.full((32, 48), 100, dtype=np.uint8)
        self._release.wait(timeout=30.0)
        return np.full((32, 48), 100, dtype=np.uint8)


def test_frame_size_change_rebuild_clears_latest_and_bumps_generation() -> None:
    """尺寸变化自动重建：入口独立清空最新帧并递增 generation（不借用曝光分支）。"""
    source = _ResizingSource()
    worker = _connected(source)
    try:
        gen = worker.generation()
        source.resize()
        _wait(
            lambda: worker.status().message == "画面尺寸变化，重建冻结背景"
            and worker.latest() is None
            and worker.generation() > gen,
            what="尺寸变化重建期间清空最新帧并递增 generation",
        )
        assert worker.latest() is None
        assert worker.generation() > gen

        source.release()
        _wait(
            lambda: worker.latest() is not None
            and worker.status().state == "running"
            and worker.latest().frame.shape == (32, 48),
            what="尺寸变化重建完成恢复运行",
        )
        assert source.close_count == 0
    finally:
        source.release()
        worker.shutdown()


def test_shutdown_releases_camera_even_when_read_blocked() -> None:
    """shutdown 时读阻塞：仍须释放相机句柄并递增 generation（硬件纪律）。"""
    source = _HangingSource()
    worker = _worker(source)
    worker.connect(CameraSourceSpec("usb", "0"))
    _wait(
        lambda: worker.status().state == "running" and worker.latest() is not None,
        what="运行中",
    )
    gen = worker.generation()
    source.hang()
    worker.shutdown(timeout=1.0)
    assert source.close_count >= 1
    assert worker.generation() > gen
    assert worker.latest() is None
    assert worker._thread is None
    source.release()


class _ExposureSource(FakeSource):
    """可被运行时下发曝光的假来源（仿真来源契约），并计次。"""

    def __init__(self) -> None:
        super().__init__(exposure_ms=10.0)
        self.set_count = 0

    def set_exposure_ms(self, value: float) -> None:
        self.set_count += 1
        self._exposure_ms = float(value)


def test_set_exposure_ms_before_connect_applies_at_open() -> None:
    """连接前设置曝光：作为 open 参数生效，且只下发一次。"""
    source = _ExposureSource()
    worker = _worker(source)
    worker.set_exposure_ms(20.0)
    worker.connect(CameraSourceSpec("usb", "0"))
    try:
        _wait(
            lambda: worker.latest() is not None and worker.latest().exposure_ms == 20.0,
            what="连接即以新曝光运行",
        )
        assert worker.status().exposure_ms == 20.0
        assert source.set_count == 1
    finally:
        worker.shutdown()


def test_runtime_exposure_change_rebuilds_background_once() -> None:
    """运行中改曝光：一次下发、一次重建背景，之后不每帧重建。"""
    source = _ExposureSource()
    worker = _connected(source)
    try:
        assert worker.latest().exposure_ms == 10.0
        worker.set_exposure_ms(20.0)
        _wait(
            lambda: worker.latest() is not None
            and worker.latest().exposure_ms == 20.0
            and worker.status().background_frames == _BG_FRAMES,
            what="运行时改曝光后以新曝光重建背景并恢复运行",
        )
        assert source.set_count == 1
        assert worker.status().state == "running"
        assert worker.status().exposure_ms == 20.0
        generation = worker.generation()
        reads = source.read_count
        time.sleep(0.4)  # 让采集循环跑数十帧，验证不会每帧重建
        assert source.read_count > reads
        assert worker.generation() == generation
        assert worker.latest().exposure_ms == 20.0
    finally:
        worker.shutdown()


def test_set_exposure_ms_rejects_non_positive() -> None:
    worker = _worker(FakeSource())
    try:
        with pytest.raises(ValueError, match="正数"):
            worker.set_exposure_ms(0.0)
        with pytest.raises(ValueError, match="正数"):
            worker.set_exposure_ms(float("nan"))
    finally:
        worker.shutdown()
