"""USB 摄像头静态空场负控制实测（短开短放，默认 5 分钟）。

只占用 ``usb:0``，不触碰 MiiCam / 大恒 / SLM / 激光。用与 MiiCam 正向实验
完全一致的检测器口径（``with_bg_frames(DEFAULT_CONFIG, 20)``）：前 20 帧冻结
背景，后续逐帧检测/确认，统计静态场景的检出帧、确认帧、误检框、观测、录像
触发（以本帧 ``target`` 为代理）以及门控/静止拒绝。

用法：
    uv run python tests/ao_shaping/gui/mosquito_tracker/hw_usb_static_20261215.py --duration-s 5
    uv run python tests/ao_shaping/gui/mosquito_tracker/hw_usb_static_20261215.py --duration-s 300 --width 1280 --height 720
"""
from __future__ import annotations

import argparse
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
    build_background,
    residual_maps,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.recorder import _draw_overlay
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    RealCameraSource,
    enumerate_cameras,
)

OUT = (
    Path(__file__).resolve().parent
    / "hw_out"
    / "usb_static_20261215"
)
WARMUP_FRAMES = 5
BACKGROUND_FRAMES = 20
BRIGHTNESS_EVERY = 10
SAMPLE_EVERY_S = 15.0
MAX_FALSE_CROPS = 120


class UsbSource(RealCameraSource):
    """记录 close 真值，便于核对句柄释放。"""

    def __init__(self, spec: CameraSourceSpec) -> None:
        super().__init__(spec)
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
        except Exception as exc:  # 记录而非掩盖关闭失败
            self.close_error = str(exc)
        self.camera_reference_cleared = True


def _check_processes() -> list[dict[str, Any]]:
    """只读列出仍占用本实验相机的进程（含脚本自身，便于人工核对）。"""
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "
        "'hw_miicam|hw_icspring|hw_usb' } | Select-Object ProcessId,Name,CommandLine "
        "| ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    text = (result.stdout or "").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return [{"raw": text}]
    return value if isinstance(value, list) else [value]


def _fourcc_text(value: float) -> str:
    code = int(value)
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))


def _brightness(frame: np.ndarray) -> dict[str, float | int]:
    return {
        "mean": round(float(frame.mean()), 3),
        "std": round(float(frame.std()), 3),
        "max": int(frame.max()),
        "saturated_px": int(np.count_nonzero(frame >= 255)),
    }


def _save_false_crop(
    out: Path,
    frame: np.ndarray,
    frame_index: int,
    det_index: int,
    det: dict[str, Any],
    analysis: Any,
    bg: Any,
    cfg: Any,
) -> str:
    """保存误检原图裁剪 + 增强裁剪 + 全帧叠加，便于人工判定。"""
    cx, cy = det["cx"], det["cy"]
    half = 96
    x0, y0 = max(0, int(cx) - half), max(0, int(cy) - half)
    x1, y1 = (
        min(frame.shape[1], int(cx) + half + 1),
        min(frame.shape[0], int(cy) + half + 1),
    )
    crop = frame[y0:y1, x0:x1]
    enhanced = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)
    if bg is not None:
        _raw, enh_full = residual_maps(frame, bg, cfg)
        enhanced = cv2.normalize(enh_full[y0:y1, x0:x1], None, 0, 255, cv2.NORM_MINMAX)
    overlay = _draw_overlay(frame, analysis)
    prefix = f"false_f{frame_index:06d}_d{det_index:02d}"
    cv2.imwrite(str(out / f"{prefix}_crop.png"), crop)
    cv2.imwrite(str(out / f"{prefix}_crop_enh.png"), enhanced)
    cv2.imwrite(
        str(out / f"{prefix}_overlay.jpg"),
        overlay,
        [int(cv2.IMWRITE_JPEG_QUALITY), 80],
    )
    return prefix


def run(duration_s: float, output: Path, resolution: tuple[int, int] | None) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    cfg = with_bg_frames(DEFAULT_CONFIG, BACKGROUND_FRAMES)
    pipeline = DetectorPipeline(cfg)

    summary: dict[str, Any] = {
        "output_dir": str(output),
        "duration_target_s": duration_s,
        "background_frames": BACKGROUND_FRAMES,
        "config": {
            "thr": cfg.thr,
            "noise_floor_k": cfg.noise_floor_k,
            "noise_area_k": cfg.noise_area_k,
            "static_enabled": cfg.static_enabled,
            "static_seconds": cfg.static_seconds,
            "static_frames": cfg.static_frames,
            "min_displacement_px": cfg.min_displacement_px,
            "max_displacement_px": cfg.max_displacement_px,
            "min_speed_px_s": cfg.min_speed_px_s,
            "max_speed_px_s": cfg.max_speed_px_s,
        },
        "process_check_before": _check_processes(),
        "pid": os.getpid(),
    }
    entries = enumerate_cameras()
    usb = next((e for e in entries if e.kind in {"usb", "uvc"}), None)
    if usb is None:
        summary["error"] = "未枚举到 usb/uvc 相机"
        summary["process_check_after"] = _check_processes()
        (output / "static_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary
    summary["camera_entry"] = {
        "uid": usb.uid,
        "kind": usb.kind,
        "target": usb.target,
    }
    src = UsbSource(CameraSourceSpec(usb.kind, usb.target, resolution=resolution))
    try:
        src.open()
        camera = getattr(src, "_camera", None)
        summary["exposure_readback_ms"] = src.exposure_ms()
        summary["exposure_range_ms"] = (
            list(camera.get_exposure_range())
            if camera is not None and hasattr(camera, "get_exposure_range")
            else None
        )
        cap = getattr(camera, "_cap", None)
        if cap is not None:
            summary["device_props"] = {
                "fourcc": _fourcc_text(cap.get(cv2.CAP_PROP_FOURCC)),
                "fps_declared": round(float(cap.get(cv2.CAP_PROP_FPS)), 3),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            }

        def take() -> np.ndarray | None:
            frame = src.read()
            return None if frame is None else frame.copy()

        for _ in range(WARMUP_FRAMES):
            take()
        bg_frames: list[np.ndarray] = []
        bg_timestamps: list[float] = []
        bg_started = time.perf_counter()
        while len(bg_frames) < BACKGROUND_FRAMES:
            frame = take()
            if frame is None:
                time.sleep(0.005)
                continue
            bg_frames.append(frame)
            bg_timestamps.append(time.perf_counter())
        bg_elapsed = bg_timestamps[-1] - bg_timestamps[0]
        fps = (
            (len(bg_timestamps) - 1) / bg_elapsed
            if bg_elapsed > 0 and len(bg_timestamps) > 1
            else None
        )
        summary["fps_estimate_from_background"] = None if fps is None else round(fps, 3)
        bg = pipeline.adopt_background(build_background(bg_frames, cfg))
        summary["background"] = bg.info()
        summary["background_brightness"] = _brightness(bg.image)

        shape = bg_frames[0].shape
        summary["frame_shape"] = [int(shape[0]), int(shape[1])]
        prev_small: np.ndarray | None = None
        diff_values: list[float] = []
        bright_samples: list[dict[str, float | int]] = [_brightness(bg_frames[0])]
        counts = {
            "frames_read": len(bg_frames) + WARMUP_FRAMES,
            "frames_analyzed": 0,
            "empty_reads": 0,
            "det_frames": 0,
            "conf_frames": 0,
            "target_frames": 0,
            "observations": 0,
            "invalid_frames": 0,
        }
        det_entries: list[dict[str, Any]] = []
        track_ids: set[int] = set()
        target_track_ids: set[int] = set()
        false_crops = 0
        started = time.perf_counter()
        last_sample = started
        while time.perf_counter() - started < duration_s:
            frame = take()
            if frame is None:
                counts["empty_reads"] += 1
                time.sleep(0.005)
                continue
            counts["frames_read"] += 1
            if frame.shape != shape:
                counts["invalid_frames"] += 1
                continue
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            if prev_small is not None:
                diff_values.append(float(np.abs(small.astype(np.int16) - prev_small.astype(np.int16)).mean()))
            prev_small = small
            if counts["frames_analyzed"] % BRIGHTNESS_EVERY == 0:
                bright_samples.append(_brightness(frame))
            index = counts["frames_analyzed"]
            analysis = pipeline.analyze(frame, index, fps=fps)
            counts["frames_analyzed"] += 1
            if not analysis.valid:
                counts["invalid_frames"] += 1
                continue
            if analysis.detections:
                counts["det_frames"] += 1
            current = analysis.current_confirmations
            if current:
                counts["conf_frames"] += 1
            if analysis.target is not None:
                counts["target_frames"] += 1
                target_track_ids.add(analysis.target.track_id)
            for obs in analysis.confirmed:
                counts["observations"] += 1
                track_ids.add(obs.track_id)
            if analysis.detections or current:
                entry: dict[str, Any] = {
                    "frame_index": index,
                    "n_det": len(analysis.detections),
                    "n_conf_current": len(current),
                    "target_track_id": (
                        analysis.target.track_id if analysis.target is not None else None
                    ),
                    "detections": [],
                }
                for det_i, det in enumerate(analysis.detections):
                    item = det.as_dict()
                    item["touches_edge"] = (
                        det.bbox_x <= 4
                        or det.bbox_y <= 4
                        or det.bbox_x + det.bbox_w >= shape[1] - 4
                        or det.bbox_y + det.bbox_h >= shape[0] - 4
                    )
                    item["confirmed_here"] = any(
                        obs.frame_index == index
                        and abs(obs.cx - det.cx) < 1
                        and abs(obs.cy - det.cy) < 1
                        for obs in current
                    )
                    entry["detections"].append(item)
                    if false_crops < MAX_FALSE_CROPS:
                        item["crop"] = _save_false_crop(
                            output, frame, index, det_i, item, analysis, bg, cfg
                        )
                        false_crops += 1
                det_entries.append(entry)
            now = time.perf_counter()
            if now - last_sample >= SAMPLE_EVERY_S:
                last_sample = now
                cv2.imwrite(
                    str(output / f"static_sample_{int(now - started):04d}s.jpg"),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 80],
                )
        summary["counts"] = counts
        summary["capture_seconds_actual"] = round(time.perf_counter() - started, 3)
        summary["unique_track_ids"] = sorted(track_ids)
        summary["target_track_ids"] = sorted(target_track_ids)
        summary["gate_rejections"] = pipeline.gate_rejections
        summary["static_rejections"] = pipeline.static_rejections
        summary["static_track_ends"] = pipeline.static_track_ends
        summary["brightness_samples"] = bright_samples
        summary["frame_diff_mean_abs"] = (
            round(float(np.mean(diff_values)), 4) if diff_values else None
        )
        summary["false_positive_entries"] = det_entries
        summary["false_crops_saved"] = false_crops
    finally:
        src.close()
        summary["handle_released"] = bool(src.close_ok and src.camera_reference_cleared)
        summary["camera_close_error"] = src.close_error
        summary["process_check_after_close"] = _check_processes()
        summary["process_check_after"] = _check_processes()
        (output / "static_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=float, default=300.0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT,
        help="证据输出目录（默认 hw_out/usb_static_20261215）",
    )
    args = parser.parse_args()
    result = run(
        args.duration_s,
        args.output,
        resolution=(args.width, args.height),
    )
    print(
        "USB_STATIC_SUMMARY "
        + json.dumps(
            {
                "frames": result.get("counts"),
                "fps": result.get("fps_estimate_from_background"),
                "exposure": result.get("exposure_readback_ms"),
                "handle_released": result.get("handle_released"),
                "error": result.get("error"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
