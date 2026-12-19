#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UVC 自动曝光档位对照短采：仅在本次进程内改档，结束前恢复手动档并释放相机。

数据写入 data/debug/uvc_steady_20261219/auto_exposure_probe.json。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec, RealCameraSource


def sample(source: RealCameraSource, capture: object, count: int, discard: int = 4) -> dict[str, object]:
    for _ in range(discard):
        source.read()
    means: list[float] = []
    sat: list[float] = []
    for _ in range(count):
        frame = source.read()
        if frame is None:
            continue
        means.append(float(frame.mean(dtype=np.float64)))
        sat.append(float((frame >= 250).mean()))
    return {
        "frames": len(means),
        "mean_min": round(min(means), 4) if means else None,
        "mean_max": round(max(means), 4) if means else None,
        "mean_avg": round(float(np.mean(means)), 4) if means else None,
        "sat_max": round(max(sat), 6) if sat else None,
        "auto_readback": capture.get(cv2.CAP_PROP_AUTO_EXPOSURE) if capture is not None else None,
        "exposure_prop": capture.get(cv2.CAP_PROP_EXPOSURE) if capture is not None else None,
        "exposure_ms": source.exposure_ms(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--exposure-ms", type=float, default=31.25)
    args = parser.parse_args()
    out = ROOT / "data/debug/uvc_steady_20261219/auto_exposure_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    source = RealCameraSource(CameraSourceSpec(kind="usb", target=str(args.index)),
                              exposure_time_ms=args.exposure_ms)
    source.open()
    camera = getattr(source, "_camera", None)
    capture = getattr(camera, "cam", None)
    results: dict[str, object] = {"index": args.index, "exposure_request_ms": args.exposure_ms}
    released = False
    try:
        results["as_opened"] = sample(source, capture, args.count)
        for label, value in [("manual_025", 0.25), ("auto_10", 1.0), ("manual_025_restore", 0.25)]:
            ok = capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, value) if capture is not None else False
            time.sleep(0.2)
            results[label] = {"set_ok": bool(ok)}
            results[label].update(sample(source, capture, args.count))
    finally:
        source.close()
        released = True
        results["released"] = released
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {out}")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
