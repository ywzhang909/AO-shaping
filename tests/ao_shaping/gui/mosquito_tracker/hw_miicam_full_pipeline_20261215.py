"""MiiCam 真机识别全流程（GUI 离屏 + 冻结背景 + 检测/门控 + 触发录像）。

只占用 MiiCam；不触碰 SLM / 激光 / 大恒 / UVC。调用方须先确认相机空闲。
输出：录像片段 + CSV sidecar + JSON 汇总 + 抽帧截图 + GUI 面板截图。

用法：uv run python tests/ao_shaping/gui/mosquito_tracker/hw_miicam_full_pipeline_20261215.py
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.mosquito_tracker.detector import DEFAULT_CONFIG
from ao_shaping.gui.mosquito_tracker.recorder import (
    RecorderConfig,
    SceneRecorder,
    _draw_overlay,
)
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraEntry,
    CameraSourceSpec,
    CameraSourceSpec as Spec,
    RealCameraSource,
    enumerate_cameras,
)
from ao_shaping.gui.mosquito_tracker.ui import MosquitoMonitorWindow
from ao_shaping.gui.mosquito_tracker.worker import MonitorFrame, TrackerWorker

RUN_TAG = os.environ.get("MIICAM_RUN_TAG", "")
OUT = (
    Path(__file__).resolve().parent
    / "hw_out"
    / f"miicam_full_pipeline_20261215{RUN_TAG}"
)
DETECTION_SECONDS = 120.0  # 现场约 20 fps：覆盖 3 个循环（单循环 <= 40 s）的保守时长
MAX_TOTAL_SECONDS = 300.0
THUMB_EVERY = 5
SCREENSHOT_MIN_INTERVAL_S = 4.0


class CountingSource(RealCameraSource):
    """只读计数包装：统计取帧次数与空帧次数，不改变相机行为。"""

    def __init__(self, spec: Spec) -> None:
        super().__init__(spec)
        self.read_calls = 0
        self.empty_reads = 0

    def read(self) -> np.ndarray | None:
        self.read_calls += 1
        frame = super().read()
        if frame is None:
            self.empty_reads += 1
        return frame


def _thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (84, 48), interpolation=cv2.INTER_AREA).astype(np.int16)


def _loop_period(thumbnails: list[np.ndarray], sample_stride: int) -> dict[str, Any]:
    """按缩略图自相关估计循环周期；返回 None 表示无法可靠判定。"""
    if len(thumbnails) < 40:
        return {"period_samples": None, "mean_diff": None, "confidence": None}
    stack = np.stack(thumbnails)
    n = len(stack)
    best: tuple[float, int] | None = None
    for lag in range(12, min(n // 2, 600)):
        diff = np.abs(stack[:-lag] - stack[lag:]).mean()
        if best is None or diff < best[0]:
            best = (float(diff), lag)
    if best is None:
        return {"period_samples": None, "mean_diff": None, "confidence": None}
    diff, lag = best
    return {
        "period_samples": lag,
        "period_seconds": round(lag * THUMB_EVERY / 20.0, 2),  # 用 20 fps 粗估
        "mean_diff": round(diff, 3),
        "confidence": "low" if diff > 4.0 else "medium",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"output_dir": str(OUT)}
    entries = enumerate_cameras()
    miicam = next((e for e in entries if e.kind == "miicam"), None)
    if miicam is None:
        raise RuntimeError("未枚举到 MiiCam")
    report["enumeration"] = [e.__dict__ for e in entries]
    report["miicam_entry"] = miicam.__dict__
    print("enumerated:", json.dumps(report["enumeration"], ensure_ascii=False), flush=True)

    sources: list[CountingSource] = []

    def factory(spec: CameraSourceSpec) -> CountingSource:
        src = CountingSource(spec)
        sources.append(src)
        return src

    recorder = SceneRecorder(
        RecorderConfig(
            pre_roll_s=1.5,
            post_roll_s=3.0,
            fps=20.0,
            queue_max=8,
            encoder="auto",
            output_dir=OUT,
        )
    )
    recorder.set_enabled(True)
    worker = TrackerWorker(config=DEFAULT_CONFIG, source_factory=factory, recorder=recorder)

    # 无头 GUI：用真实控件选 MiiCam、连接、读右侧面板；停自动刷新，由脚本按 0.25 s 驱动。
    app = QApplication.instance() or QApplication([])
    window = MosquitoMonitorWindow(worker=worker)
    window._timer.stop()
    window.set_camera_entries([miicam])
    window.camera_table.selectRow(0)
    assert window._infer_source() == ("miicam", miicam.target)
    worker.configure_recording(True, pre_roll_s=1.5, post_roll_s=3.0)

    # 逐帧轻量钩子：记录判定统计与缩略图，不复制整帧、不阻塞写盘。
    frames_total = 0
    det_frames = 0
    target_frames = 0
    invalid_frames = 0
    target_events: list[int] = []
    thumbnails: list[np.ndarray] = []
    panel_samples: list[dict[str, Any]] = []
    last_screenshot = 0.0
    last_panel_sample = 0.0
    main_thread_frames: list[int] = []
    panel_delta_updates = 0
    panel_target_updates = 0
    first_frame_stats: dict[str, float | int] | None = None
    brightness_samples: list[dict[str, float | int]] = []

    original_publish = worker._publish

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
        }

    def hooked_publish(item: MonitorFrame) -> None:
        nonlocal frames_total, det_frames, target_frames, invalid_frames
        nonlocal last_screenshot, first_frame_stats, brightness_samples
        frames_total += 1
        if not item.analysis.valid:
            invalid_frames += 1
        if item.analysis.detections:
            det_frames += 1
        if item.analysis.target is not None:
            target_frames += 1
            target_events.append(item.analysis.frame_index)
            now = time.monotonic()
            if now - last_screenshot >= SCREENSHOT_MIN_INTERVAL_S:
                last_screenshot = now
                try:
                    overlay = _draw_overlay(item.frame, item.analysis)
                    cv2.imwrite(
                        str(OUT / f"detected_f{item.analysis.frame_index:06d}.png"),
                        cv2.resize(overlay, (1344, 760), interpolation=cv2.INTER_AREA),
                    )
                except Exception as exc:  # 证据截图失败不影响主流程
                    print("screenshot failed:", exc, flush=True)
        if frames_total == 1 and item.frame is not None:
            first_frame_stats = _frame_brightness(item.frame)
        if frames_total % THUMB_EVERY == 0 and item.frame is not None:
            stats = _frame_brightness(item.frame)
            brightness_samples.append({"frame_index": item.analysis.frame_index, **stats})
            thumbnails.append(_thumb(item.frame))
        original_publish(item)

    worker._publish = hooked_publish  # type: ignore[method-assign]

    handle_released = False
    try:
        window.request_connect()
        t0 = time.monotonic()
        running_since: float | None = None
        while time.monotonic() - t0 < MAX_TOTAL_SECONDS:
            app.processEvents()
            now = time.monotonic()
            if now - last_panel_sample >= 0.25:
                last_panel_sample = now
                window.refresh_from_worker()
                st = worker.status()
                rec = worker.recording_status()
                latest = worker.latest()
                if st.state == "running" and running_since is None:
                    running_since = now
                    print("background ready at", round(now - t0, 2), "s", flush=True)
                if latest is not None and latest.analysis.target is not None:
                    panel_target_updates += 1
                if latest is not None and latest.analysis.delta is not None:
                    panel_delta_updates += 1
                if latest is not None and latest.analysis.frame_index not in main_thread_frames:
                    main_thread_frames.append(latest.analysis.frame_index)
                    panel_samples.append(
                        {
                            "frame_index": latest.analysis.frame_index,
                            "det": len(latest.analysis.detections),
                            "target": (
                                latest.analysis.target.as_dict()
                                if latest.analysis.target is not None
                                else None
                            ),
                            "delta": list(latest.analysis.delta)
                            if latest.analysis.delta is not None
                            else None,
                            "panel_target": window.target_value.text(),
                            "panel_dx": window.delta_x_value.text(),
                            "panel_dy": window.delta_y_value.text(),
                            "panel_fps": window.fps_value.text(),
                            "panel_detected_frames": window.detected_frames_value.text(),
                            "panel_confirmed_frames": window.confirmed_frames_value.text(),
                            "status_detected_frames": st.detected_frames,
                            "status_confirmed_frames": st.confirmed_frames,
                            "status": window.status_value.text(),
                            "status_msg": window.status_message.text(),
                            "clip_count": rec.clip_count,
                        }
                    )
                    if (
                        latest.analysis.target is not None
                        and sum(1 for p in panel_samples if p["target"] is not None) == 1
                    ):
                        try:
                            window.grab().save(str(OUT / "gui_panel_target.png"))
                        except Exception as exc:
                            print("gui screenshot failed:", exc, flush=True)
                if (
                    running_since is not None
                    and now - running_since >= DETECTION_SECONDS
                ):
                    print("detection window complete", flush=True)
                    break
            time.sleep(0.05)
        final_status = worker.status()
        final_recorder = worker.recording_status()
        report["status_final"] = final_status.__dict__
        report["recorder_final"] = final_recorder.__dict__
        report["frames"] = {
            "published": frames_total,
            "detection_frames": det_frames,
            "target_frames": target_frames,
            "invalid_frames": invalid_frames,
            "source_read_calls": [s.read_calls for s in sources],
            "source_empty_reads": [s.empty_reads for s in sources],
            "gui_sampled_frames": len(panel_samples),
        }
        report["brightness"] = {
            "first_frame": first_frame_stats,
            "sample_count": len(brightness_samples),
            "mean_over_samples": round(
                sum(float(s["mean"]) for s in brightness_samples)
                / max(len(brightness_samples), 1),
                3,
            ),
            "mean_range": [
                min((float(s["mean"]) for s in brightness_samples), default=None),
                max((float(s["mean"]) for s in brightness_samples), default=None),
            ],
            "max_bright_frac": max(
                (float(s["bright_frac"]) for s in brightness_samples), default=None
            ),
            "samples": brightness_samples[:200],
        }
        report["target_events"] = {
            "count": len(target_events),
            "unique_frames": len(set(target_events)),
            "episodes": 1 + sum(
                1
                for a, b in zip(target_events, target_events[1:])
                if b - a > 40  # >2 s @20fps 视为新一段
            ),
        }
        report["loop_estimate"] = _loop_period(thumbnails, THUMB_EVERY)
        if report["loop_estimate"]["period_samples"] is not None:
            measured_fps = float(final_status.fps)
            if measured_fps > 0:
                report["loop_estimate"]["period_seconds_measured_fps"] = round(
                    report["loop_estimate"]["period_samples"] * THUMB_EVERY / measured_fps,
                    2,
                )
        report["gui_panel_delta_updates"] = panel_delta_updates
        report["gui_panel_target_updates"] = panel_target_updates
        report["panel_samples"] = panel_samples[:200]
        report["panel_target_hits"] = sum(
            1 for p in panel_samples if p["target"] is not None
        )
        mismatches = [
            p
            for p in panel_samples
            if p["panel_detected_frames"] != str(p["status_detected_frames"])
            or p["panel_confirmed_frames"] != str(p["status_confirmed_frames"])
        ]
        report["frame_count_label_mismatches"] = len(mismatches)
        report["panel_frame_count_last"] = {
            "panel_detected_frames": panel_samples[-1]["panel_detected_frames"]
            if panel_samples
            else None,
            "panel_confirmed_frames": panel_samples[-1]["panel_confirmed_frames"]
            if panel_samples
            else None,
            "status_msg": panel_samples[-1]["status_msg"] if panel_samples else None,
        }
        report["status_det_contradictions"] = [
            p for p in panel_samples if p["det"] == 0 and "obs=" not in p["status_msg"]
        ][:10]
        # 工作线程仍可能写最后一段：shutdown 内 close 会等待写盘线程收尾。
        worker.shutdown(timeout=12.0)
        report["recorder_before_shutdown"] = final_recorder.__dict__
        report["recorder_final"] = worker.recording_status().__dict__
        handle_released = not any(
            s._camera is not None or s._opened for s in sources
        )
        window.close()
        app.processEvents()
    finally:
        if not handle_released:
            worker.shutdown(timeout=12.0)
            handle_released = not any(
                s._camera is not None or s._opened for s in sources
            )

    sidecar_rows: list[dict[str, str]] = []
    for csv_path in sorted(OUT.glob("*.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            sidecar_rows.extend(list(csv.DictReader(fh)))
    report["sidecar"] = {
        "files": [p.name for p in sorted(OUT.glob("*.csv"))],
        "rows": len(sidecar_rows),
        "target_rows": sum(1 for r in sidecar_rows if r.get("is_target") == "1"),
    }
    report["clips"] = [p.name for p in sorted(OUT.glob("*.mp4"))]
    report["screenshots"] = [p.name for p in sorted(OUT.glob("*.png"))]
    report["handle_released"] = handle_released
    (OUT / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("SUMMARY:", json.dumps({
        "frames": report["frames"],
        "status": report["status_final"],
        "recorder": report["recorder_final"],
        "sidecar": report["sidecar"],
        "clips": report["clips"],
        "handle_released": handle_released,
        "loop": report["loop_estimate"],
        "target_events": report["target_events"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
