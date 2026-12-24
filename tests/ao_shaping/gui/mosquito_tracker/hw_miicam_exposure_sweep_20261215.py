"""MiiCam 曝光时间短采对比（原图/增强图 + 现有检测器帧级统计）。

只占用 MiiCam；不触碰 SLM / 激光 / 大恒 / UVC。调用方须先确认相机空闲。
每个曝光短开短放，记录设置接受/回读、句柄释放与进程复查，并输出量化汇总 JSON。
用法：uv run python tests/ao_shaping/gui/mosquito_tracker/hw_miicam_exposure_sweep_20261215.py
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectorPipeline,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.recorder import _draw_overlay
from ao_shaping.gui.mosquito_tracker.sources import (
    RealCameraSource,
    enumerate_cameras,
)

OUT = (
    Path(__file__).resolve().parent
    / "hw_out"
    / "miicam_exposure_sweep_20261215"
)
EXPOSURES_MS = [30.0, 20.0, 15.0, 10.0, 5.0, 2.0]
FRAMES_PER_EXPOSURE = 60
BACKGROUND_FRAMES = 20
CAPTURE_TIMEOUT_S = 30.0
WARMUP_FRAMES = 2  # 丢弃刚打开时的前两帧，避免旧配置残留帧


class SweepSource(RealCameraSource):
    """记录 close 结果，便于核对句柄是否已释放。"""

    def __init__(self, spec: Any, *, exposure_time_ms: float) -> None:
        super().__init__(spec, exposure_time_ms=exposure_time_ms)
        self.close_ok = False
        self.close_error = ""
        self.camera_reference_cleared = False

    def close(self) -> None:
        camera = self._camera
        self._camera = None
        self._opened = False
        if camera is None:
            return
        try:
            camera.close()
            self.close_ok = True
        except Exception as exc:  # 记录关闭失败
            self.close_error = str(exc)
        self.camera_reference_cleared = True


def _check_processes() -> list[dict[str, Any]]:
    """只读检查是否还有其它 python 相机脚本进程；排除自身。"""
    own_pid = os.getpid()
    query = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.ProcessId -ne "
        f"{own_pid} -and $_.Name -match 'python' -and "
        "$_.CommandLine -match 'hw_miicam|hw_icspring|miicam' } | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", query],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        return [{"error": f"process_check_failed: {exc}"}]
    text = completed.stdout.strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [{"error": "process_check_parse_failed", "raw": text[:300]}]
    if isinstance(data, dict):
        data = [data]
    return [
        {
            "pid": int(item.get("ProcessId", 0)),
            "name": str(item.get("Name", "")),
            "cmd": str(item.get("CommandLine", ""))[:160],
        }
        for item in data
    ]


def _frame_brightness(frame: np.ndarray) -> dict[str, float | int]:
    mean = float(frame.mean())
    std = float(frame.std())
    bright = int(np.count_nonzero(frame > mean + 6.0 * max(std, 1.0)))
    return {
        "mean": round(mean, 3),
        "std": round(std, 3),
        "min": int(frame.min()),
        "max": int(frame.max()),
        "bright_px": bright,
        "bright_frac": round(bright / frame.size, 6),
        "saturated_px": int(np.count_nonzero(frame >= 250)),
    }


def _enhance(frame: np.ndarray) -> tuple[np.ndarray, float, float]:
    """百分位线性拉伸并返回使用到的 lo/hi，不修改原图。"""
    lo = float(np.percentile(frame, 1))
    hi = float(np.percentile(frame, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((frame.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
    return scaled.astype(np.uint8), lo, hi


def _capture_exposure(
    spec: Any, requested_ms: float
) -> dict[str, Any]:
    src = SweepSource(spec, exposure_time_ms=requested_ms)
    entry: dict[str, Any] = {
        "requested_ms": requested_ms,
        "requested_us": int(round(requested_ms * 1000)),
    }
    src.open()
    try:
        entry["readback_ms"] = src.exposure_ms()
        camera = getattr(src, "_camera", None)
        if camera is not None and hasattr(camera, "get_exposure_range"):
            try:
                entry["range_ms"] = list(camera.get_exposure_range())
            except Exception as exc:
                entry["range_ms_error"] = str(exc)
        readback = entry["readback_ms"]
        entry["accepted"] = bool(
            readback is not None and abs(float(readback) - requested_ms) <= 0.002
        )

        frames: list[np.ndarray] = []
        timestamps: list[float] = []
        empty_reads = 0
        started = time.perf_counter()
        while (
            len(frames) < FRAMES_PER_EXPOSURE + WARMUP_FRAMES
            and time.perf_counter() - started < CAPTURE_TIMEOUT_S
        ):
            frame = src.read()
            if frame is None:
                empty_reads += 1
                time.sleep(0.002)
                continue
            copy = frame.copy()
            frames.append(copy)
            timestamps.append(time.perf_counter())
        entry["frames_received_total"] = len(frames)
        entry["empty_reads"] = empty_reads
        entry["capture_seconds"] = round(time.perf_counter() - started, 3)
        if len(frames) > WARMUP_FRAMES:
            frames = frames[WARMUP_FRAMES:]
            timestamps = timestamps[WARMUP_FRAMES:]
        entry["frames_kept"] = len(frames)
        if len(timestamps) >= 2:
            entry["fps"] = round(
                (len(timestamps) - 1) / (timestamps[-1] - timestamps[0]), 3
            )
        else:
            entry["fps"] = None

        if frames:
            stats = [_frame_brightness(f) for f in frames]
            means = [float(s["mean"]) for s in stats]
            stds = [float(s["std"]) for s in stats]
            bright_fracs = [float(s["bright_frac"]) for s in stats]
            diffs = [
                float(np.abs(frames[i].astype(np.int16) - frames[i - 1]).mean())
                for i in range(1, len(frames))
            ]
            entry["brightness"] = {
                "first_frame": stats[0],
                "mean_over_frames": round(sum(means) / len(means), 3),
                "mean_range": [round(min(means), 3), round(max(means), 3)],
                "std_mean": round(sum(stds) / len(stds), 3),
                "max_pixel": max(int(s["max"]) for s in stats),
                "max_bright_frac": max(bright_fracs),
                "saturated_px_max": max(int(s["saturated_px"]) for s in stats),
            }
            entry["frame_diff"] = {
                "mean_abs": round(sum(diffs) / len(diffs), 4) if diffs else None,
                "median_abs": (
                    round(float(np.median(diffs)), 4) if diffs else None
                ),
            }
        else:
            entry["brightness"] = None
            entry["frame_diff"] = None
    finally:
        src.close()
        entry["handle_released"] = bool(src.close_ok and src.camera_reference_cleared)
        entry["camera_close_error"] = src.close_error
        entry["process_check_after_close"] = _check_processes()
        time.sleep(0.4)

    return {"entry": entry, "frames": frames if "frames" in locals() else []}


def _run_detector(
    frames: list[np.ndarray], fps: float | None
) -> tuple[dict[str, Any], list[Any]]:
    if len(frames) < BACKGROUND_FRAMES + 2:
        return {
            "error": f"帧数不足：需要 >= {BACKGROUND_FRAMES + 2}，实际 {len(frames)}"
        }, []
    cfg = with_bg_frames(DEFAULT_CONFIG, BACKGROUND_FRAMES)
    pipeline = DetectorPipeline(cfg)
    bg = pipeline.set_background(frames[:BACKGROUND_FRAMES])

    analyses = []
    for offset, frame in enumerate(frames[BACKGROUND_FRAMES:]):
        frame_index = BACKGROUND_FRAMES + offset
        analyses.append(pipeline.analyze(frame, frame_index, fps=fps))

    detected_frames = sum(
        1 for a in analyses if a.valid and bool(a.detections)
    )
    confirmed_frames = sum(
        1 for a in analyses if a.valid and bool(a.current_confirmations)
    )
    target_frames = sum(
        1 for a in analyses if a.valid and a.target is not None
    )
    observations = sum(len(a.current_confirmations) for a in analyses if a.valid)
    track_ids = sorted(
        {
            obs.track_id
            for a in analyses
            if a.valid
            for obs in a.current_confirmations
        }
    )
    max_score = max(
        (
            float(det.score)
            for a in analyses
            if a.valid
            for det in a.detections
        ),
        default=None,
    )
    return {
        "background": bg.info(),
        "detection_frames_analyzed": len(analyses),
        "detected_frames": detected_frames,
        "confirmed_frames": confirmed_frames,
        "target_frames": target_frames,
        "observations": observations,
        "unique_track_ids": len(track_ids),
        "invalid_frames": sum(1 for a in analyses if not a.valid),
        "max_detection_score": None if max_score is None else round(max_score, 4),
        "gate_rejections": pipeline.gate_rejections,
        "static_rejections": pipeline.static_rejections,
        "static_track_ends": pipeline.static_track_ends,
    }, analyses


def _save_representative(
    tag: str,
    frames: list[np.ndarray],
    analyses: list[Any],
) -> dict[str, Any]:
    if len(frames) <= BACKGROUND_FRAMES or not analyses:
        return {}
    best_offset = 0
    best_key = (-1, -1)
    for offset, analysis in enumerate(analyses):
        key = (
            len(analysis.current_confirmations) if analysis.valid else -1,
            len(analysis.detections) if analysis.valid else -1,
        )
        if key > best_key:
            best_key = key
            best_offset = offset
    if best_key == (0, 0):
        best_offset = len(analyses) // 2
    frame_index = BACKGROUND_FRAMES + best_offset
    analysis = analyses[best_offset]
    frame = frames[frame_index]
    enhanced, lo, hi = _enhance(frame)
    raw_path = OUT / f"raw_{tag}_f{frame_index:04d}.png"
    enhanced_path = OUT / f"enhanced_{tag}_f{frame_index:04d}.png"
    overlay_path = OUT / f"overlay_enhanced_{tag}_f{frame_index:04d}.png"
    cv2.imwrite(str(raw_path), frame)
    cv2.imwrite(str(enhanced_path), enhanced)
    overlay = _draw_overlay(enhanced, analysis)
    cv2.imwrite(str(overlay_path), overlay)
    return {
        "frame_index": frame_index,
        "selection": "most_confirmations_then_detections"
        if best_key != (0, 0)
        else "middle_frame_no_detection",
        "detections": len(analysis.detections),
        "confirmed": len(analysis.current_confirmations),
        "raw": str(raw_path),
        "enhanced": str(enhanced_path),
        "overlay": str(overlay_path),
        "enhancement_p1": lo,
        "enhancement_p99_5": hi,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "output_dir": str(OUT),
        "capture_plan": {
            "exposures_ms": EXPOSURES_MS,
            "frames_per_exposure": FRAMES_PER_EXPOSURE,
            "warmup_frames_discarded": WARMUP_FRAMES,
            "background_frames": BACKGROUND_FRAMES,
            "detection_frames": FRAMES_PER_EXPOSURE - BACKGROUND_FRAMES,
            "capture_timeout_s": CAPTURE_TIMEOUT_S,
        },
        "process_check_before": _check_processes(),
    }
    entries = enumerate_cameras()
    miicam = next((e for e in entries if e.kind == "miicam"), None)
    if miicam is None:
        raise RuntimeError("未枚举到 MiiCam")
    report["enumeration"] = [e.__dict__ for e in entries]
    report["miicam_entry"] = miicam.__dict__
    print("enumerated:", json.dumps(report["enumeration"], ensure_ascii=False), flush=True)

    results: list[dict[str, Any]] = []
    for requested in EXPOSURES_MS:
        tag = f"{requested:g}ms".replace(".", "p")
        print(f"--- exposure {requested} ms ---", flush=True)
        captured = _capture_exposure(miicam.spec(), requested)
        entry = captured["entry"]
        frames = captured["frames"]
        detector_stats, analyses = _run_detector(frames, entry.get("fps"))
        entry["detector"] = detector_stats
        entry["representative"] = _save_representative(tag, frames, analyses)
        results.append(entry)
        print(
            json.dumps(
                {
                    "requested_ms": requested,
                    "readback_ms": entry.get("readback_ms"),
                    "accepted": entry.get("accepted"),
                    "fps": entry.get("fps"),
                    "brightness": entry.get("brightness"),
                    "frame_diff": entry.get("frame_diff"),
                    "detector": detector_stats,
                    "handle_released": entry.get("handle_released"),
                    "other_processes": entry.get("process_check_after_close"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    report["exposures"] = results
    report["process_check_after"] = _check_processes()
    summary_path = OUT / "summary.json"
    summary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"summary written: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
