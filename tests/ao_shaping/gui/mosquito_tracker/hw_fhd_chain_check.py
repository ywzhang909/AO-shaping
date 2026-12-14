"""FHD Webcam 真机链路核验：RealCameraSource → TrackerWorker → detector → SceneRecorder。

单次串行占用相机，结束后释放；输出到 tests/.../recording_fhd_20261214/。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.detector import DetectionConfig, with_bg_frames
from ao_shaping.gui.mosquito_tracker.recorder import RecorderConfig, SceneRecorder
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

CAM = os.environ.get("CHAIN_CAM", "0")
SECONDS = float(os.environ.get("CHAIN_SECONDS", "150"))
BG = int(os.environ.get("CHAIN_BG", "360"))
RES_TEXT = os.environ.get("CHAIN_RES", "1280x720")
RES = tuple(int(v) for v in RES_TEXT.lower().split("x")) if RES_TEXT else None
OUT = Path(__file__).resolve().parent / "recording_fhd_20261214"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recorder = SceneRecorder(RecorderConfig(output_dir=OUT))
    worker = TrackerWorker(with_bg_frames(DetectionConfig(), BG), recorder=recorder)
    worker.configure_recording(True, 1.5, 3.0)
    print(f"[occupy] usb:{CAM} FHD Webcam | res={RES_TEXT} | bg={BG} frames | window={SECONDS:.0f}s")

    worker.connect(CameraSourceSpec("usb", CAM, resolution=RES))
    t0 = time.perf_counter()
    reported_scene = False
    while time.perf_counter() - t0 < SECONDS:
        time.sleep(1.0)
        s = worker.status()
        f = worker.latest()
        r = worker.recording_status()
        det = conf = 0
        tid = "-"
        scene = ""
        if f is not None:
            det = len(f.analysis.detections)
            conf = len(f.analysis.current_confirmations)
            tid = "-" if f.analysis.target is None else str(f.analysis.target.track_id)
            if not reported_scene:
                g = f.frame if f.frame.ndim == 2 else cv2.cvtColor(f.frame, cv2.COLOR_BGR2GRAY)
                scene = f" scene_mean={g.mean():.1f} max={int(g.max())} shape={f.frame.shape[:2]}"
                reported_scene = True
        print(
            f"t={time.perf_counter() - t0:5.1f}s state={s.state:12s} bg={s.background_frames}/{s.background_target}"
            f" fps={s.fps:5.1f} exp={s.exposure_ms} det={det} conf={conf} target={tid}"
            f" rec={r.recording} clips={r.clip_count} drop={r.dropped_frames}/{r.dropped_clips}{scene}",
            flush=True,
        )
        if r.error:
            print("RECORDER_ERROR", r.error, flush=True)
        if f is None and s.state == "error":
            print("WORKER_ERROR", s.message, flush=True)
            break
        if r.clip_count >= 1 and not r.recording:
            print("CLIP_DONE, finishing", flush=True)
            break

    worker.disconnect()
    time.sleep(2.0)
    r = worker.recording_status()
    worker.shutdown()
    print("[release] closed | handle_released=", not worker.running)
    print(
        f"CLIPS {r.clip_count} last={r.last_path} frames={r.last_frames} obs={r.last_observations}"
        f" dropped={r.dropped_frames}/{r.dropped_clips} queued={r.queued} error={r.error!r}"
    )

    files = sorted(OUT.glob("*.mp4"))
    print("MP4_FILES", [p.name for p in files])
    for p in files:
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        green = 0
        total = 0
        checked = 0
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            b, g, r_ = fr[:, :, 0].astype(np.int16), fr[:, :, 1].astype(np.int16), fr[:, :, 2].astype(np.int16)
            mask = (g - b > 35) & (g - r_ > 35)
            green += int(mask.sum())
            total += mask.size
            checked += 1
        cap.release()
        side = p.with_suffix(".json")
        print(
            f"CHECK {p.name} frames={n} read={checked} {w}x{h} fps={fps:.1f} size={p.stat().st_size}"
            f" green_px={green} green_ratio={(green / total if total else 0):.5f} sidecar={side.exists()}"
        )
        if side.exists():
            import json

            data = json.loads(side.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else data.get("observations", [])
            print(f"  SIDECAR rows={len(rows)} keys={sorted(rows[0]) if rows else []}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
