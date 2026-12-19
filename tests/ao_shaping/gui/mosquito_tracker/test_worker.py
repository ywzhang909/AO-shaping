"""采集工作线程生命周期离线锁定（全部使用假相机，不打开任何物理设备）。"""

from __future__ import annotations

from dataclasses import replace
import threading
import time

import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.channels import ChannelWeightConfig
from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectionConfig,
    DetectorPipeline,
    build_mode_background,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.recorder import RecorderConfig
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker, fps_from_read_times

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


class _MovingBlobSource(FakeSource):
    """背景若干帧后出现匀速小亮斑，供帧级计数断言使用。"""

    def __init__(self, bg_frames: int = 6) -> None:
        super().__init__()
        self._bg_frames = bg_frames

    def read(self) -> np.ndarray:
        self.read_count += 1
        time.sleep(0.02)
        image = np.zeros((96, 120), np.uint8)
        index = self.read_count - 1
        if index >= self._bg_frames:
            x = 10 + 3 * (index - self._bg_frames)
            image[40:43, x : x + 3] = 40
        return image


class _BrightnessJumpSource(FakeSource):
    """建立背景后整幅亮度阶跃并保持稳定，用于验证自动重建冻结背景。

    阶跃由测试显式触发，避免采集线程提速后在测试记录初始 ``generation`` 前
    就已完成重建，造成对 ``generation`` 递增的竞争。
    """

    def __init__(self, bg_frames: int = 3) -> None:
        super().__init__()
        self._bg_frames = bg_frames
        self.jump = threading.Event()

    def read(self) -> np.ndarray:
        self.read_count += 1
        time.sleep(0.002)
        jumped = self.jump.is_set() and self.read_count > self._bg_frames
        value = 170 if jumped else 100
        return np.full((16, 24), value, np.uint8)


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


def test_frame_level_counters_count_frames_with_candidates_and_confirmations() -> None:
    """detected_frames/confirmed_frames 按帧累计，和观测行数/轨迹数不是同一口径。"""
    source = _MovingBlobSource()
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().confirmed_frames >= 2,
            what="至少两帧出现确认目标",
        )
        status = worker.status()
        assert status.detected_frames >= status.confirmed_frames >= 2
        assert status.detected_frames <= status.frames_processed
        assert status.observations >= status.confirmed_frames
        assert status.confirmed_targets >= 1

        worker.rebuild_background(3)
        _wait(
            lambda: worker.status().state == "background",
            what="重建背景期间等待",
        )
        reset = worker.status()
        assert reset.detected_frames == 0 and reset.confirmed_frames == 0
        assert reset.observations == 0 and reset.confirmed_targets == 0
    finally:
        worker.shutdown()


def test_brightness_jump_after_stabilizing_rebuilds_background_and_resumes() -> None:
    """设备曝光读数不变、画面亮度阶跃稳定后，worker 自动重建背景继续识别。"""
    source = _BrightnessJumpSource(bg_frames=_BG_FRAMES)
    cfg = with_bg_frames(DEFAULT_CONFIG, _BG_FRAMES)
    cfg = type(cfg)(
        **{
            **cfg.__dict__,
            "exposure_stable_seconds": 0.001,
            "dynamic_background": True,
        }
    )
    worker = TrackerWorker(cfg, source_factory=lambda _spec: source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="首次建背景后进入运行",
        )
        initial_generation = worker.latest().generation
        source.jump.set()
        _wait(
            lambda: (
                worker.latest() is not None
                and worker.latest().analysis.valid
                and float(worker.latest().frame.mean()) > 150.0
                and worker.latest().generation > initial_generation
                and worker.status().state == "running"
                and worker.status().background_frames == _BG_FRAMES
            ),
            what="亮度阶跃稳定后自动重建背景并恢复有效帧",
        )
        assert source.open_count == 1
        assert source.close_count == 0
        # 跳变恢复后只重建一次：继续跑数十帧 generation 不再变化、仍在运行。
        settled_generation = worker.generation()
        reads = source.read_count
        time.sleep(0.4)
        assert source.read_count > reads
        assert worker.generation() == settled_generation
        assert worker.status().state == "running"
    finally:
        worker.shutdown()


def test_13fps_timing_two_frame_confirm_velocity_tracking_preroll_and_exposure_guard() -> None:
    """13 fps 时序口径（纯检测/跟踪，无线程，确定性）。

    - 双帧确认：种子帧无观测，紧邻下一帧确认；
    - 速度预测关联：6 px/帧 的快速目标全程保持同一 track_id；
    - 1.5 s 预卷在 13 fps 下折算为 20 帧；
    - 曝光突变保护：整幅亮度跳变帧及恢复期帧无效、无目标、不产生观测；
      稳帧达标后由宿主重建背景，重建后目标重新有效。
    """
    fps = 13.0
    assert RecorderConfig(pre_roll_s=1.5, fps=fps).pre_roll_frames() == 20

    shape = (96, 120)
    pipeline = DetectorPipeline(
        with_bg_frames(replace(DEFAULT_CONFIG, dynamic_background=True), 5)
    )
    pipeline.set_background([np.zeros(shape, np.uint8) for _ in range(5)])

    def blob(x: int) -> np.ndarray:
        image = np.zeros(shape, np.uint8)
        image[40:43, x : x + 3] = 40
        return image

    seed = pipeline.analyze(blob(10), 1000, fps=fps)
    assert seed.valid and seed.target is None and seed.confirmed == ()

    confirm = pipeline.analyze(blob(16), 1001, fps=fps)
    assert confirm.target is not None
    assert confirm.target.frame_index == 1001
    track_id = confirm.target.track_id

    frame_index = 1001
    last_x = 16
    for _ in range(10):
        frame_index += 1
        last_x += 6
        analysis = pipeline.analyze(blob(last_x), frame_index, fps=fps)
        assert analysis.target is not None
        assert analysis.target.track_id == track_id
        assert analysis.target.frame_index == frame_index

    frame_index += 1
    guard = pipeline.analyze(np.full(shape, 60, np.uint8), frame_index, fps=fps)
    assert not guard.valid
    assert guard.target is None
    assert guard.confirmed == ()

    # 恢复期：冲高到新电平 60 并保持稳定（真实、持续的电平迁移），
    # 恢复期帧无效，连续稳帧达标后宿主重建背景。回到原基线（单帧毛刺）
    # 会触发撤销、不请求重建，由 test_detector 的单帧毛刺用例单独锁定。
    stable_required = pipeline.config.exposure_stable_frames
    for _ in range(stable_required):
        frame_index += 1
        recovering = pipeline.analyze(np.full(shape, 60, np.uint8), frame_index, fps=fps)
        assert not recovering.valid
        assert recovering.target is None
        assert recovering.confirmed == ()
    assert pipeline.exposure_recovery_ready

    pipeline.set_background([np.zeros(shape, np.uint8) for _ in range(5)])
    # 重建背景后跟踪状态已清空：新目标需两帧重新确认。
    frame_index += 1
    last_x += 6
    reseed = pipeline.analyze(blob(last_x), frame_index, fps=fps)
    assert reseed.valid and reseed.target is None and reseed.confirmed == ()

    frame_index += 1
    last_x += 6
    resumed = pipeline.analyze(blob(last_x), frame_index, fps=fps)
    assert resumed.valid
    assert resumed.target is not None
    assert resumed.target.frame_index == frame_index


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


def test_exposure_readback_change_without_brightness_jump_does_not_rebuild() -> None:
    """名义曝光读数变化但画面亮度不跳变：不重建背景，只更新状态显示。"""
    source = FakeSource()
    worker = _connected(source)
    try:
        assert worker.latest().exposure_ms == 10.0
        _wait(
            lambda: worker.status().state == "running"
            and worker.status().background_frames == _BG_FRAMES,
            what="首次建背景后进入运行",
        )
        generation = worker.generation()
        source._exposure_ms = 20.0
        _wait(
            lambda: worker.latest() is not None
            and worker.latest().exposure_ms == 20.0
            and worker.status().exposure_ms == 20.0,
            what="状态显示新曝光读数",
        )
        reads = source.read_count
        time.sleep(0.2)
        assert source.read_count > reads
        assert worker.generation() == generation
        assert worker.status().state == "running"
        assert worker.status().background_frames == _BG_FRAMES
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


def test_exposure_readback_change_keeps_generation_and_latest() -> None:
    """曝光读数变化但无亮度跳变：不重建、不递增 generation。"""
    source = FakeSource()
    worker = _connected(source)
    try:
        before_rebuild = worker.generation()
        worker.rebuild_background(60)
        _wait(
            lambda: worker.generation() > before_rebuild
            and worker.latest() is None,
            what="手动重建入口清空最新帧",
        )
        _wait(
            lambda: worker.latest() is not None
            and worker.status().state == "running"
            and worker.status().background_frames == 60,
            what="大预卷完成恢复运行",
        )
        gen = worker.generation()
        source._exposure_ms = 25.0
        _wait(
            lambda: worker.latest() is not None
            and worker.latest().exposure_ms == 25.0
            and worker.status().exposure_ms == 25.0,
            what="曝光显示刷新到新读数",
        )
        reads = source.read_count
        time.sleep(0.2)
        assert source.read_count > reads
        assert worker.generation() == gen
        assert worker.status().state == "running"
        assert worker.latest() is not None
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


def test_runtime_exposure_change_without_brightness_jump_does_not_rebuild() -> None:
    """运行中改曝光：只下发一次、更新曝光显示，不因名义曝光变化重建背景。"""
    source = _ExposureSource()
    worker = _connected(source)
    try:
        assert worker.latest().exposure_ms == 10.0
        generation = worker.generation()
        worker.set_exposure_ms(20.0)
        _wait(
            lambda: worker.latest() is not None
            and worker.latest().exposure_ms == 20.0
            and worker.status().exposure_ms == 20.0,
            what="运行时改曝光生效并刷新显示",
        )
        assert source.set_count == 1
        assert worker.status().state == "running"
        reads = source.read_count
        time.sleep(0.4)  # 让采集循环跑数十帧，验证不会重建也不会重复下发
        assert source.read_count > reads
        assert worker.generation() == generation
        assert worker.status().background_frames == _BG_FRAMES
        assert source.set_count == 1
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


def test_fps_from_read_times_uses_real_intervals() -> None:
    assert fps_from_read_times([]) == 0.0
    assert fps_from_read_times([1.0]) == 0.0
    assert fps_from_read_times([0.0, 0.5, 1.0]) == pytest.approx(2.0)
    assert fps_from_read_times([1.0, 1.0]) == 0.0  # 时间为零不产生假 fps


def test_configure_detection_applies_gate_and_static_params_without_reopening_source() -> None:
    """界面改门控/静止参数后由工作线程重建流水线，不重开相机句柄。"""
    source = FakeSource()
    worker = _connected(source)
    try:
        generation = worker.generation()
        opens = source.open_count
        worker.configure_detection(
            min_displacement_px=1.0,
            max_speed_px_s=120.0,
            static_enabled=False,
            static_frames=4,
        )
        _wait(
            lambda: (
                worker.status().state == "running"
                and worker.status().background_frames == _BG_FRAMES
                and worker.generation() > generation
            ),
            what="检测参数生效后重建背景并恢复运行",
        )
        assert worker.config.min_displacement_px == 1.0
        assert worker.config.max_speed_px_s == 120.0
        assert worker.config.static_enabled is False
        assert worker.config.static_frames == 4
        assert source.open_count == opens
        assert worker.status().static_rejections == 0
        assert worker.status().static_track_ends == 0

        # 非法参数当场拒绝，且不污染已生效配置。
        with pytest.raises(ValueError, match="static_frames"):
            worker.configure_detection(static_frames=1)
        assert worker.config.static_frames == 4
    finally:
        worker.shutdown()


def test_configure_detection_while_disconnected_reports_need_reconnect() -> None:
    worker = _connected(FakeSource())
    try:
        worker.disconnect()
        _wait(lambda: worker.status().state == "disconnected", what="断开完成")
        worker.configure_detection(static_seconds=0.5)
        _wait(
            lambda: worker.status().message == "检测参数已更新，请重新连接",
            what="断开状态改参数提示重新连接",
        )
        assert worker.config.static_seconds == 0.5
    finally:
        worker.shutdown()


def test_published_fps_is_throttled_and_zero_clears_immediately() -> None:
    worker = _worker(FakeSource())
    assert worker._publish_fps(0.0) == 0.0
    assert worker._publish_fps(20.0) == 20.0
    # 0.5 s 内的新测量不刷新界面读数，避免每帧跳动。
    assert worker._publish_fps(500.0) == 20.0
    assert worker._publish_fps(float("nan")) == 0.0
    assert worker._publish_fps(-1.0) == 0.0


def test_worker_publishes_measured_fps_and_clears_on_disconnect() -> None:
    source = FakeSource()
    worker = _connected(source)
    try:
        _wait(lambda: worker.status().fps > 0.0, what="真实帧间隔驱动的 fps 读数")
        assert worker.status().fps == pytest.approx(worker._published_fps)
        assert worker.latest() is not None
        assert worker.latest().fps > 0.0  # 回放源未指定 fps 时用实测值

        worker.disconnect()
        _wait(
            lambda: worker.status().state == "disconnected"
            and worker.status().fps == 0.0,
            what="断开后 fps 清零",
        )
    finally:
        worker.shutdown()


def test_capture_loop_polls_commands_non_blocking_while_connected() -> None:
    """已连接时命令轮询不得按帧阻塞 50 ms（会把快抖动采样压到 ~20 fps）。

    用假来源 + 记录 ``queue.get`` 超时来锁定口径：连接态必须 0（非阻塞），
    未连接态才用 0.2 s 阻塞等 connect/shutdown，避免空转。
    """
    seen: list[float] = []
    source = FakeSource()
    worker = _worker(source)
    original = worker._next_command

    def recording(timeout: float) -> tuple[str, object] | None:
        seen.append(timeout)
        return original(timeout)

    worker._next_command = recording  # type: ignore[method-assign]
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(lambda: worker.status().state == "running", what="连接进入运行态")
        # 连接前是未连接态（0.2 s 阻塞等 connect），进入运行态后清零，只看连接态口径。
        seen.clear()
        # 运行态至少转够几帧，确保循环用连接态超时轮询过。
        _wait(lambda: len(seen) >= 3, what="运行态完成多次命令轮询")
        assert set(seen) == {0.0}

        worker.disconnect()
        # 断开后循环回到未连接态，出现 0.2 s 阻塞轮询（等 connect/shutdown）。
        _wait(
            lambda: 0.2 in seen,
            what="未连接态用 0.2 s 阻塞轮询",
        )
    finally:
        worker.shutdown()


# ------------------------------------------------------------------ 通道加权
def test_configure_channel_weights_pushes_config_and_rebuilds_background() -> None:
    """下发通道配置 → 来源收到 set_channel_config → 重建冻结背景并回显标签。"""
    received: list[ChannelWeightConfig] = []

    class _ChannelFake(FakeSource):
        def read(self) -> np.ndarray | None:
            # 放慢帧率，让「重建背景」窗口足够宽，10 ms 轮询可稳定观测到。
            self.read_count += 1
            time.sleep(0.05)
            return _FRAME.copy()

        def set_channel_config(self, config: ChannelWeightConfig) -> None:
            received.append(config)

        @property
        def channel_revision(self) -> int:
            return len(received)

        def channel_status(self) -> dict[str, object]:
            return {"label": "B0.00/G0.00/R1.00"}

    source = _ChannelFake()
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="首次连接后进入运行状态",
        )
        config = ChannelWeightConfig(mode="manual", weights=(0.0, 0.0, 1.0))
        worker.configure_channel_weights(config)
        _wait(
            lambda: len(received) >= 1 and received[-1] == config,
            what="来源收到通道配置（最后一次为刚下发的 manual）",
        )
        assert received[-1] == config
        # 配置变更触发重建（状态回到 background 再回 running）。
        _wait(
            lambda: worker.status().state == "background",
            what="通道配置变更后重建背景",
        )
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="重建完成后回到运行态",
        )
        assert worker.status().channel_label == "B0.00/G0.00/R1.00"
    finally:
        worker.shutdown()


def test_configure_channel_weights_rejects_invalid_manual_weights() -> None:
    """全零或负数权重当场抛错，不进入命令队列。"""
    source = FakeSource()
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(lambda: worker.status().state == "running", what="连接进入运行态")
        with pytest.raises(ValueError, match="非法通道权重"):
            worker.configure_channel_weights(
                ChannelWeightConfig(mode="manual", weights=(0.0, 0.0, 0.0))
            )
        with pytest.raises(ValueError, match="非法通道权重"):
            worker.configure_channel_weights(
                ChannelWeightConfig(mode="manual", weights=(-1.0, 0.5, 0.5))
            )
    finally:
        worker.shutdown()


def test_channel_label_falls_back_to_gray_without_source_api() -> None:
    """来源不支持通道接口时，状态回显按请求配置推断（默认原灰度）。"""
    source = FakeSource()
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="首次连接后进入运行状态",
        )
        assert worker.status().channel_label == "原始灰度"
    finally:
        worker.shutdown()


def test_configure_detection_continuity_preset_rebuilds_and_applies() -> None:
    """检测参数（核心重定位/最小面积/最大丢跟）经 worker 下发后重建并生效。"""
    source = FakeSource()
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="首次连接后进入运行状态",
        )
        worker.configure_detection(core_frac=0.5, min_area=8, max_misses=24)
        # 配置同步落库，重建（背景态→运行态）在后台线程内完成。
        assert worker.config.core_frac == pytest.approx(0.5)
        assert worker.config.min_area == 8
        assert worker.config.max_misses == 24
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="检测参数变更并重建后回到运行态",
        )
        with pytest.raises(ValueError, match="core_frac"):
            worker.configure_detection(core_frac=2.0)
    finally:
        worker.shutdown()


def test_auto_channel_weights_participate_lock_and_rebuild() -> None:
    """auto 模式端到端：连接即下发 → 来源采样足量后一次性锁定 → worker 重建
    冻结背景并回显锁定标签；锁定后不再二次解析，曝光读数保留。"""
    AUTO_SAMPLES = 3
    received: list[ChannelWeightConfig] = []
    resolved = {"n": 0}

    class _AutoFake(FakeSource):
        def __init__(self) -> None:
            super().__init__(exposure_ms=25.0)
            self._pending = False
            self._samples = 0
            self._weights: tuple[float, float, float] | None = None

        def set_channel_config(self, config: ChannelWeightConfig) -> None:
            received.append(config)
            self._pending = config.normalized_mode() == "auto"
            self._samples = 0
            if self._pending:
                self._weights = None

        @property
        def channel_revision(self) -> int:
            return resolved["n"]

        def channel_status(self) -> dict[str, object]:
            label = "B0.00/G0.00/R1.00" if self._weights is not None else "原始灰度"
            return {"label": label}

        def read(self) -> np.ndarray | None:
            self.read_count += 1
            time.sleep(0.03)
            if self._pending and self._samples < AUTO_SAMPLES:
                self._samples += 1
                if self._samples >= AUTO_SAMPLES:
                    self._weights = (0.0, 0.0, 1.0)
                    resolved["n"] += 1
            return _FRAME.copy()

    source = _AutoFake()
    worker = TrackerWorker(
        with_bg_frames(DEFAULT_CONFIG, _BG_FRAMES),
        source_factory=lambda _spec: source,
        channel_config=ChannelWeightConfig(mode="auto"),
    )
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        # 连接即下发 auto 配置到来源（自动采样启动）。
        _wait(
            lambda: bool(received) and received[-1].mode == "auto",
            what="连接后 auto 配置下发到来源",
        )
        # 采样足量 → 来源锁定权重并递增版本 → worker 重建背景并回显锁定标签。
        _wait(
            lambda: resolved["n"] == 1
            and worker.status().channel_label == "B0.00/G0.00/R1.00"
            and worker.status().state == "running"
            and worker.latest() is not None,
            what="auto 锁定后重建背景并回显锁定标签",
        )
        # 锁定后不再二次解析：继续多读若干帧，解析次数保持 1。
        _wait(lambda: source.read_count >= 60, what="继续读取若干帧")
        assert resolved["n"] == 1, "auto 权重应只在采样足量后一次性锁定"
        # 曝光读数保留（重建背景后 exposure_ms 仍为来源当前值）。
        assert worker.status().exposure_ms == 25.0
    finally:
        worker.shutdown()


def test_channel_switch_rebuild_restores_exposure_readout() -> None:
    """运行中切换通道权重 → 重建背景后曝光读数恢复为来源当前值（不丢读）。"""
    class _ExposureFake(FakeSource):
        def __init__(self) -> None:
            super().__init__(exposure_ms=37.5)
            self._pending = False
            self._weights: tuple[float, float, float] | None = None

        def read(self) -> np.ndarray | None:
            self.read_count += 1
            time.sleep(0.03)
            return _FRAME.copy()

        def set_channel_config(self, config: ChannelWeightConfig) -> None:
            self._pending = config.normalized_mode() == "auto"
            self._weights = None if self._pending else (0.0, 0.0, 1.0)

        @property
        def channel_revision(self) -> int:
            return 0

        def channel_status(self) -> dict[str, object]:
            return {"label": "原始灰度"}

    source = _ExposureFake()
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="首次连接后进入运行状态",
        )
        worker.configure_channel_weights(
            ChannelWeightConfig(mode="manual", weights=(0.0, 0.0, 1.0))
        )
        _wait(
            lambda: worker.status().state == "background",
            what="通道配置变更后重建背景",
        )
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="重建完成后回到运行态",
        )
        assert worker.status().exposure_ms == 37.5
    finally:
        worker.shutdown()


def _dynamic_worker(source: FakeSource, dynamic_frames: int = 5) -> TrackerWorker:
    cfg = with_bg_frames(DEFAULT_CONFIG, _BG_FRAMES)
    cfg = type(cfg)(
        **{
            **cfg.__dict__,
            "dynamic_background": True,
            "dynamic_bg_frames": dynamic_frames,
        }
    )
    return TrackerWorker(cfg, source_factory=lambda _spec: source)


def test_dynamic_background_activates_after_clean_window_and_switches_off() -> None:
    """干净帧窗口满后动态众数背景生效；关闭开关后立即退出动态模式并归零。"""
    source = FakeSource()
    worker = _dynamic_worker(source, dynamic_frames=5)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running"
            and worker.status().dynamic_bg_updates >= 1,
            what="窗口满后动态背景生效",
        )
        status = worker.status()
        assert status.dynamic_bg_target == 5
        assert status.dynamic_bg_frames == 5
        assert status.dynamic_bg_updates >= 1

        worker.configure_detection(dynamic_background=False)
        _wait(
            lambda: worker.status().state == "running"
            and worker.latest() is not None
            and worker.status().dynamic_bg_target == 0
            and worker.status().dynamic_bg_frames == 0
            and worker.status().dynamic_bg_updates == 0,
            what="关闭动态背景后退出动态模式并继续运行",
        )
        # 关闭后继续处理若干帧，动态计数保持 0（旧窗口不再入窗/重建）。
        _wait(lambda: source.read_count >= 80, what="关闭后继续读取")
        status = worker.status()
        assert status.dynamic_bg_frames == 0
        assert status.dynamic_bg_updates == 0
    finally:
        worker.shutdown()


def test_dynamic_background_build_runs_off_thread_and_keeps_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """众数构建阻塞在后台线程时，采集循环继续取帧、推预览并保持 running。"""
    source = FakeSource()
    gate = threading.Event()
    calls: list[int] = []

    def slow(snapshot: np.ndarray, config: DetectionConfig) -> object:
        calls.append(int(snapshot.shape[-1]))
        gate.wait(timeout=5.0)
        return build_mode_background(snapshot, config)

    monkeypatch.setattr(
        "ao_shaping.gui.mosquito_tracker.worker.build_mode_background", slow
    )
    worker = _dynamic_worker(source, dynamic_frames=5)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="建立静态背景后运行",
        )
        _wait(lambda: len(calls) == 1, what="窗口满后启动后台动态背景构建")
        assert calls == [5]
        status_before = worker.status()
        assert status_before.dynamic_bg_frames == 5
        assert status_before.dynamic_bg_updates == 0
        assert status_before.state == "running"
        sequence_before = worker.latest().sequence
        frames_before = status_before.frames_processed
        # 后台构建仍阻塞：采集继续推进，预览与识别结果都在更新。
        _wait(
            lambda: worker.latest() is not None
            and worker.latest().sequence > sequence_before
            and worker.status().frames_processed > frames_before,
            what="后台构建期间采集与预览继续推进",
        )
        assert worker.status().state == "running"
        assert worker.status().dynamic_bg_updates == 0
        gate.set()
        _wait(
            lambda: worker.status().dynamic_bg_updates >= 1,
            what="后台构建完成后动态背景生效",
        )
    finally:
        gate.set()
        worker.shutdown()
