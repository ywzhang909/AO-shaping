#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UVC USB 相机稳态诊断：亮度/曝光回读/自动曝光属性/跟踪输出短采取证。

只读占用 UVC 相机（按索引），采集结束立即释放；数据全部写入 data/debug 下。
运行示例（仓库根目录，需 .venv 中的 OpenCV）：

    .\\.venv\\Scripts\\python.exe scripts/debug/uvc_steady_diag_20261219.py --indices 0 --frames 180
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectorPipeline,
    build_background,
)
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    RealCameraSource,
)


def probe_index(
    index: int,
    *,
    frames: int,
    preroll: int,
    exposure_ms: float,
    out_dir: Path,
) -> dict[str, object]:
    spec = CameraSourceSpec(kind="usb", target=str(index))
    source = RealCameraSource(spec, exposure_time_ms=exposure_ms)
    source.open()
    camera = getattr(source, "_camera", None)
    capture = getattr(camera, "cam", None)
    samples: list[dict[str, object]] = []
    collected: list[np.ndarray] = []
    started = time.perf_counter()
    released = False
    try:
        initial_auto = capture.get(cv2.CAP_PROP_AUTO_EXPOSURE) if capture is not None else None
        initial_prop_exp = capture.get(cv2.CAP_PROP_EXPOSURE) if capture is not None else None
        for i in range(frames):
            frame = source.read()
            if frame is None:
                samples.append({"index": i, "error": "read returned None"})
                continue
            collected.append(frame.copy())
            now = time.perf_counter() - started
            sat = float(np.mean(frame >= 250))
            entry: dict[str, object] = {
                "index": i,
                "t_s": round(now, 4),
                "mean": round(float(frame.mean(dtype=np.float64)), 4),
                "max": int(frame.max()),
                "p99": round(float(np.percentile(frame, 99)), 3),
                "sat_frac": round(sat, 6),
                "exposure_ms": source.exposure_ms(),
            }
            if i % 20 == 0 and capture is not None:
                entry["auto_prop"] = capture.get(cv2.CAP_PROP_AUTO_EXPOSURE)
                entry["exposure_prop"] = capture.get(cv2.CAP_PROP_EXPOSURE)
            if i in {0, preroll, frames // 2, frames - 1}:
                cv2.imwrite(str(out_dir / f"idx{index}_frame_{i:04d}.png"), frame)
            samples.append(entry)
    finally:
        source.close()
        released = True

    means = [float(s["mean"]) for s in samples if "mean" in s]
    steps = [abs(b - a) for a, b in zip(means, means[1:])]
    exposures = [float(s["exposure_ms"]) for s in samples
                 if isinstance(s.get("exposure_ms"), (int, float))]
    auto_values = [float(s["auto_prop"]) for s in samples if "auto_prop" in s]

    cfg = replace(DEFAULT_CONFIG, dynamic_background=False)
    detection_stats: dict[str, object] = {"skipped": True}
    if len(collected) > preroll + 2:
        background = build_background(collected[:preroll], cfg)
        pipeline = DetectorPipeline(cfg)
        pipeline.adopt_background(background)
        det_frames: list[dict[str, object]] = []
        for i in range(preroll, len(collected)):
            analysis = pipeline.analyze(collected[i], i, fps=None)
            det_frames.append({
                "index": i,
                "valid": analysis.valid,
                "reason": analysis.invalid_reason,
                "n_det": len(analysis.detections),
                "n_current": len(analysis.current_confirmations),
                "target": None if analysis.target is None else {
                    "cx": round(analysis.target.cx, 2),
                    "cy": round(analysis.target.cy, 2),
                    "area": analysis.target.area,
                },
            })
        det_valid = [x for x in det_frames if x["valid"]]
        detection_stats = {
            "skipped": False,
            "analyzed": len(det_frames),
            "valid": len(det_valid),
            "invalid_reasons": sorted({str(x["reason"]) for x in det_frames if not x["valid"]}),
            "frames_with_detection": sum(1 for x in det_valid if x["n_det"] > 0),
            "max_detections_per_frame": max((int(x["n_det"]) for x in det_valid), default=0),
            "frames_with_current_confirmation": sum(1 for x in det_valid if x["n_current"] > 0),
            "frames_with_target": sum(1 for x in det_valid if x["target"] is not None),
            "detail": det_frames,
        }

    result: dict[str, object] = {
        "index": index,
        "frames_requested": frames,
        "frames_read": len(means),
        "preroll": preroll,
        "exposure_request_ms": exposure_ms,
        "initial_auto_prop": initial_auto,
        "initial_exposure_prop": initial_prop_exp,
        "auto_prop_values": auto_values,
        "exposure_readback_first": exposures[0] if exposures else None,
        "exposure_readback_last": exposures[-1] if exposures else None,
        "exposure_readback_distinct": sorted(set(exposures)),
        "released": released,
        "mean_min": round(min(means), 4) if means else None,
        "mean_max": round(max(means), 4) if means else None,
        "mean_first": round(means[0], 4) if means else None,
        "mean_last": round(means[-1], 4) if means else None,
        "step_max": round(max(steps), 4) if steps else None,
        "step_over_5_count": sum(1 for x in steps if x > DEFAULT_CONFIG.exposure_jump_mean_abs),
        "sat_frac_max": round(max(float(s["sat_frac"]) for s in samples if "sat_frac" in s), 6),
        "detection": detection_stats,
        "samples": samples,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--preroll", type=int, default=60)
    parser.add_argument("--exposure-ms", type=float, default=20.0)
    parser.add_argument("--out", type=str, default="data/debug/uvc_steady_20261219")
    args = parser.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for idx in args.indices:
        try:
            results.append(probe_index(idx, frames=args.frames, preroll=args.preroll,
                                       exposure_ms=args.exposure_ms, out_dir=out_dir))
        except Exception as exc:
            results.append({"index": idx, "error": f"{type(exc).__name__}: {exc}", "released": False})
    payload = {
        "note": "UVC short capture; brightness/exposure/auto property/tracking; data under data/debug",
        "frames": args.frames,
        "preroll": args.preroll,
        "config": {
            "exposure_jump_mean_abs": DEFAULT_CONFIG.exposure_jump_mean_abs,
            "dynamic_background": DEFAULT_CONFIG.dynamic_background,
        },
        "results": results,
    }
    target = out_dir / "probe.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {target}")
    for result in results:
        print({k: v for k, v in result.items() if k not in ("samples", "detection")})
        if "detection" in result:
            det = result["detection"]
            print("detection:", {k: v for k, v in det.items() if k != "detail"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
