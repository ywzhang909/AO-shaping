"""icspring 真机链路核验：RealCameraSource → TrackerWorker → detector → SceneRecorder。

与 hw_fhd_chain_check.py 同骨架，但面向 icspring (DSHOW index 1)。
默认参数走权威 DetectionConfig；如需 Scheme A 用环境变量 CHAIN_SCHEME=A。
输出默认 tests/.../hw_out/chain_icspring_<ts>/。
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.detector import DetectionConfig, with_bg_frames
from ao_shaping.gui.mosquito_tracker.recorder import RecorderConfig, SceneRecorder
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

CAM = os.environ.get("CHAIN_CAM", "1")
SECONDS = float(os.environ.get("CHAIN_SECONDS", "45"))
BG = int(os.environ.get("CHAIN_BG", "120"))
RES_TEXT = os.environ.get("CHAIN_RES", "1280x720")
RES = tuple(int(v) for v in RES_TEXT.lower().split("x")) if RES_TEXT else None
SCHEME = os.environ.get("CHAIN_SCHEME", "authoritative")
OUT = Path(os.environ.get("CHAIN_OUT", "")) if os.environ.get("CHAIN_OUT") else (
    Path(__file__).resolve().parent / "hw_out" / f"chain_icspring_{datetime.now():%Y%m%d_%H%M%S}"
)
SHOT_EVERY = float(os.environ.get("CHAIN_SHOT_EVERY", "5"))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recorder = SceneRecorder(RecorderConfig(output_dir=OUT))
    worker = TrackerWorker(with_bg_frames(DetectionConfig(), BG), recorder=recorder)
    worker.configure_recording(True, 1.5, 3.0)
    print(f"[occupy] usb:{CAM} icspring | res={RES_TEXT} | bg={BG} | window={SECONDS:.0f}s | scheme={SCHEME}")

    worker.connect(CameraSourceSpec("usb", CAM, resolution=RES))
    t0 = time.perf_counter()
    last_shot = 0.0
    n_frames = 0
    max_frame_index = -1
    seen_targets: set[int] = set()
    shots = 0
    mean_first = None
    while time.perf_counter() - t0 < SECONDS:
        time.sleep(1.0)
        s = worker.status()
        f = worker.latest()
        r = worker.recording_status()
        det = conf = 0
        tid = "-"
        if f is not None:
            n_frames += 1
            det = len(f.analysis.detections)
            conf = len(f.analysis.current_confirmations)
            if f.analysis.target is not None:
                tid = str(f.analysis.target.track_id)
                seen_targets.add(f.analysis.target.track_id)
            max_frame_index = max(max_frame_index, int(f.analysis.frame_index))
            g = f.frame if f.frame.ndim == 2 else cv2.cvtColor(f.frame, cv2.COLOR_BGR2GRAY)
            if mean_first is None:
                mean_first = float(g.mean())
            now = time.perf_counter() - t0
            if now - last_shot >= SHOT_EVERY:
                last_shot = now
                annotated = f.frame
                p = OUT / f"shot_{int(now):03d}s_f{f.analysis.frame_index}.png"
                cv2.imwrite(str(p), annotated)
                shots += 1
                print(f"  [shot] {p.name} mean={g.mean():.1f} det={det} conf={conf} tid={tid}", flush=True)
        print(
            f"t={time.perf_counter() - t0:5.1f}s state={s.state:12s} bg={s.background_frames}/{s.background_target}"
            f" fps={s.fps:5.1f} exp={s.exposure_ms} det={det} conf={conf} target={tid}"
            f" rec={r.recording} clips={r.clip_count} drop={r.dropped_frames}/{r.dropped_clips}",
            flush=True,
        )
        if r.error:
            print("RECORDER_ERROR", r.error, flush=True)
        if f is None and s.state == "error":
            print("WORKER_ERROR", s.message, flush=True)
            break

    worker.disconnect()
    time.sleep(2.0)
    r = worker.recording_status()
    worker_thread = worker._thread
    worker.shutdown()
    thread_alive = bool(worker_thread is not None and worker_thread.is_alive())
    end_state = worker.status().state
    handle_released = (not thread_alive) and end_state == "disconnected"
    print(
        f"[release] closed | thread_alive={thread_alive} state={end_state} | "
        f"handle_released={handle_released}"
    )
    print(
        f"CLIPS {r.clip_count} last={r.last_path} frames={r.last_frames} obs={r.last_observations}"
        f" dropped={r.dropped_frames}/{r.dropped_clips} queued={r.queued} error={r.error!r}"
    )

    files = sorted(OUT.glob("*.mp4"))
    print("MP4_FILES", [p.name for p in files])
    sidecar_rows = 0
    for p in files:
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        side = p.with_suffix(".json")
        if side.exists():
            data = json.loads(side.read_text(encoding="utf-8"))
            if isinstance(data, list):
                rows = len(data)
                keys = sorted(data[0]) if data else []
            else:
                rows = int(data.get("observations", 0))
                keys = []
            sidecar_rows += rows
            print(f"  SIDECAR {side.name} rows={rows} keys={keys}")
        print(f"  CHECK {p.name} frames={n} {w}x{h} fps={fps:.1f} size={p.stat().st_size} sidecar={side.exists()}")

    summary = {
        "cam": CAM,
        "scheme": SCHEME,
        "resolution_requested": RES_TEXT,
        "seconds": SECONDS,
        "bg_frames": BG,
        "mean_first_frame": mean_first,
        "poll_samples": n_frames,
        "max_frame_index": max_frame_index,
        "frames_processed": s.frames_processed,
        "detected_frames": s.detected_frames,
        "confirmed_frames": s.confirmed_frames,
        "observations": s.observations,
        "confirmed_targets": s.confirmed_targets,
        "gate_rejections": s.gate_rejections,
        "static_rejections": s.static_rejections,
        "static_track_ends": s.static_track_ends,
        "distinct_targets": sorted(seen_targets),
        "shots": shots,
        "clip_count": r.clip_count,
        "last_path": str(r.last_path),
        "last_frames": r.last_frames,
        "last_observations": r.last_observations,
        "dropped_frames": r.dropped_frames,
        "dropped_clips": r.dropped_clips,
        "sidecar_rows_total": sidecar_rows,
        "handle_released": handle_released,
        "out_dir": str(OUT),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
