#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UVC 静态实验室场景误检取证：锁定手动曝光后统计候选特征与亮区关系。

数据写入 data/debug/uvc_steady_20261219/static_fp_analysis.json。
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectorPipeline,
    build_background,
    detection_criteria,
)
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec, RealCameraSource


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--preroll", type=int, default=60)
    parser.add_argument("--exposure-ms", type=float, default=31.25)
    args = parser.parse_args()
    out_dir = ROOT / "data/debug/uvc_steady_20261219"
    out_dir.mkdir(parents=True, exist_ok=True)

    source = RealCameraSource(CameraSourceSpec(kind="usb", target=str(args.index)),
                              exposure_time_ms=args.exposure_ms)
    source.open()
    camera = getattr(source, "_camera", None)
    capture = getattr(camera, "cam", None)
    ae_set = capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25) if capture is not None else False
    frames: list[np.ndarray] = []
    released = False
    try:
        for _ in range(6):
            source.read()
        for _ in range(args.frames):
            frame = source.read()
            if frame is not None:
                frames.append(frame.copy())
    finally:
        source.close()
        released = True

    cfg = replace(DEFAULT_CONFIG, dynamic_background=False)
    bg = build_background(frames[:args.preroll], cfg)
    pipeline = DetectorPipeline(cfg)
    pipeline.adopt_background(bg)
    detail: list[dict[str, object]] = []
    for idx in range(args.preroll, len(frames)):
        frame = frames[idx]
        analysis = pipeline.analyze(frame, idx)
        if idx > args.preroll + 19:
            break
        mask, raw, enhanced = detection_criteria(frame, bg, cfg)
        per_det = []
        for det in analysis.detections:
            x0 = max(0, det.bbox_x - 2)
            y0 = max(0, det.bbox_y - 2)
            x1 = min(frame.shape[1], det.bbox_x + det.bbox_w + 2)
            y1 = min(frame.shape[0], det.bbox_y + det.bbox_h + 2)
            per_det.append({
                **det.as_dict(),
                "frame_min": int(frame[y0:y1, x0:x1].min()),
                "frame_max": int(frame[y0:y1, x0:x1].max()),
                "bg_min": round(float(bg.image[y0:y1, x0:x1].min()), 2),
                "bg_max": round(float(bg.image[y0:y1, x0:x1].max()), 2),
                "raw_max": round(float(raw[y0:y1, x0:x1].max()), 3),
                "enhanced_max": round(float(enhanced[y0:y1, x0:x1].max()), 4),
            })
        detail.append({
            "index": idx,
            "valid": analysis.valid,
            "reason": analysis.invalid_reason,
            "n_det": len(analysis.detections),
            "target": None if analysis.target is None else analysis.target.as_dict(),
            "detections": per_det,
        })

    payload = {
        "index": args.index,
        "frames": len(frames),
        "preroll": args.preroll,
        "auto_set_ok": bool(ae_set),
        "released": released,
        "exposure_ms": source.exposure_ms(),
        "config": {
            "thr": cfg.thr, "raw_floor": cfg.raw_floor, "noise_floor_k": cfg.noise_floor_k,
            "frame_bright_max": cfg.frame_bright_max, "bg_bright_max": cfg.bg_bright_max,
            "saturated_gray": cfg.saturated_gray, "frame_saturated_frac": cfg.frame_saturated_frac,
        },
        "detail": detail,
    }
    target = out_dir / "static_fp_analysis.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {target}")
    for frame in detail[:3]:
        print("frame", frame["index"], "n_det", frame["n_det"], "target", frame["target"])
        for det in frame["detections"][:8]:
            print("  ", {k: det[k] for k in ("cx", "cy", "area", "score", "frame_max", "bg_max", "raw_max", "enhanced_max")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
