"""录像接入采集线程的生命周期与回放绝对帧号验证。"""
from __future__ import annotations

import threading

import numpy as np

from ao_shaping.gui.mosquito_tracker.detector import DetectionConfig, with_bg_frames
from ao_shaping.gui.mosquito_tracker.recorder import SceneRecorder
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import MonitorFrame, TrackerWorker


class ObservedRecorder(SceneRecorder):
    def __init__(self) -> None:
        super().__init__()
        self.received = threading.Event()
        self.item: MonitorFrame | None = None
        self.closes = 0

    def feed(self, frame: MonitorFrame) -> None:
        if frame.analysis.valid:
            self.item = frame
            self.received.set()

    def close(self, timeout: float = 15.0) -> None:
        self.closes += 1
        super().close(timeout=timeout)


class ConstantSource:
    def __init__(self) -> None:
        self.closed = False

    def open(self) -> None:
        pass

    def read(self) -> np.ndarray:
        return np.zeros((32, 40), np.uint8)

    def close(self) -> None:
        self.closed = True

    def exposure_ms(self) -> float:
        return 1.0


def test_worker_feeds_absolute_index_and_source_fps_and_closes_recorder() -> None:
    recorder = ObservedRecorder()
    source = ConstantSource()
    worker = TrackerWorker(
        with_bg_frames(DetectionConfig(), 3), source_factory=lambda _: source,
        recorder=recorder, frame_index_offset=999, source_fps=60.0,
    )
    worker.configure_recording(True, pre_roll_s=1.5, post_roll_s=3)
    try:
        worker.connect(CameraSourceSpec("usb", "offline"))
        assert recorder.received.wait(5)
        assert recorder.item is not None
        assert recorder.item.analysis.frame_index >= 1003
        assert recorder.item.fps == 60.0
    finally:
        worker.shutdown()
    assert source.closed
    assert recorder.closes >= 2
    assert not recorder.status().enabled
