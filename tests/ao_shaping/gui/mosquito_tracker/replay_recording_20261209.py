"""只读真实 AVI，经 FrameSource → worker → detector → recorder 验证可播放带框片段。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.detector import DetectionConfig
from ao_shaping.gui.mosquito_tracker.recorder import RecorderConfig, SceneRecorder
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

AUTH = Path(r"D:\Projects\laser-mosquito-kill\scripts\mosquito_tracking")
VIDEO = Path(r"D:\Projects\laser-mosquito-kill\datasets\mosquito\_2026-12-01_18_23_43_476.avi")
OUTPUT = Path(__file__).resolve().parent / "recording_real_20261209"
START, DETECT_START, END = 716176, 716536, 716852


class ReplaySource:
    """注入 FrameSource 协议的只读解码帧，EOF 后由主线程主动断开。"""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = iter(frames)
        self.eof = threading.Event()
        self.closed = threading.Event()

    def open(self) -> None:
        self.closed.clear()

    def read(self) -> np.ndarray | None:
        frame = next(self.frames, None)
        if frame is None:
            self.eof.set()
        return frame

    def exposure_ms(self) -> float:
        return 1.0

    def close(self) -> None:
        self.closed.set()


def main() -> int:
    sys.path.insert(0, str(AUTH))
    import detection as auth

    before = (VIDEO.stat().st_size, VIDEO.stat().st_mtime_ns)
    info = auth.probe_stream(str(VIDEO))
    frames = [image for _, image in auth.iter_window_frames(
        str(VIDEO), START, END, stream_info=info
    )]
    assert len(frames) == END - START
    print(f"DECODE frames={len(frames)} source_unchanged={before == (VIDEO.stat().st_size, VIDEO.stat().st_mtime_ns)}", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    old_files = set(OUTPUT.glob("*.mp4"))
    recorder = SceneRecorder(RecorderConfig(output_dir=OUTPUT, queue_max=24))
    source = ReplaySource(frames)
    worker = TrackerWorker(
        DetectionConfig(), source_factory=lambda _spec: source, recorder=recorder,
        frame_index_offset=START - 1, source_fps=60.0,
    )
    worker.configure_recording(True)
    try:
        worker.connect(CameraSourceSpec("usb", "AVI replay (no hardware)"))
        if not source.eof.wait(150):
            raise TimeoutError(f"replay did not reach EOF: {worker.status()}")
        worker.disconnect()
        deadline = time.monotonic() + 45
        while worker.status().state != "disconnected" and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        worker.shutdown(timeout=40)
    status = recorder.status()
    assert not status.error, status.error
    assert source.closed.is_set()
    videos = sorted(set(OUTPUT.glob("*.mp4")) - old_files)
    assert videos, f"no videos: {status}"
    results = []
    for video in videos:
        with video.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        manifest = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
        cap = cv2.VideoCapture(str(video))
        count, marked, proof = 0, 0, ""
        while True:
            ok, image = cap.read()
            if not ok:
                break
            # 灰度素材经过压缩后绿色识别框仍有明显 G-R/G-B 差。
            green = (image[:, :, 1].astype(int) - image[:, :, 0] > 35) & (image[:, :, 1].astype(int) - image[:, :, 2] > 35)
            if int(green.sum()) > 10:
                marked += 1
                if not proof:
                    proof_path = video.with_name(video.stem + "_overlay.png")
                    assert cv2.imwrite(str(proof_path), image)
                    proof = str(proof_path)
            count += 1
        cap.release()
        assert count > 0 and marked > 0, (video, count, marked)
        assert count == manifest["frame_count"], (count, manifest["frame_count"])
        assert count == manifest["pre_frames"] + 1 + manifest["post_frames"]
        assert rows and any(int(row["event_frame"]) >= DETECT_START for row in rows)
        result = {"path": str(video), "decoded_frames": count, "marked_frames": marked, "sidecar_rows": len(rows), "proof": proof, "manifest": manifest}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    assert before == (VIDEO.stat().st_size, VIDEO.stat().st_mtime_ns)
    (OUTPUT / "verification.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"REPLAY_PASS clips={len(results)} dropped={status.dropped_frames} source_closed=True source_unchanged=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
