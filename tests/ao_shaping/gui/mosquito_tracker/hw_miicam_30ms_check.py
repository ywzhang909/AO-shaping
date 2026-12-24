"""MiiCam 真机短开短放核验：枚举、30 ms 曝光回读、帧统计、释放。

只操作 MiiCam；不触碰 SLM / 激光 / 大恒 / UVC，不开 GUI。设备占用仅限本脚本
从 open() 到 close() 的几秒，运行中不要并行启动其它相机进程。
"""
from __future__ import annotations

import json
import time

import numpy as np

from ao_shaping.drivers.ccd.miicam.driver import MIICamera
from ao_shaping.gui.mosquito_tracker.sources import enumerate_cameras


def main() -> None:
    entries = enumerate_cameras()
    miicam_entries = [e for e in entries if e.kind == "miicam"]
    print("enumerate:", json.dumps([e.__dict__ for e in entries], ensure_ascii=False))

    cam = MIICamera(cam_id=0, exposure_time_ms=30.0)
    try:
        cam.open()
        effective_exposure = cam.get_exposure_time_ms()
        frames: list[np.ndarray] = []
        stamps: list[float] = []
        for _ in range(5):
            frame = cam.get_numpy_image(1, skip_first=False)
            if frame is None:
                continue
            frames.append(np.asarray(frame))
            stamps.append(time.perf_counter())
        result = {
            "exposure_request_ms": 30.0,
            "exposure_readback_ms": effective_exposure,
            "width": cam.cam_width,
            "height": cam.cam_height,
            "bit_depth": cam.bit_depth,
            "pixel_format": cam._pixel_format,
            "pixel_size_um": cam.pixel_size_um,
            "frames": len(frames),
            "dtype": str(frames[0].dtype) if frames else None,
            "shape": list(frames[0].shape) if frames else None,
            "fps_measured": (
                (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) >= 2 else None
            ),
            "brightness": (
                {
                    "min": float(np.min(frames[0])),
                    "mean": float(np.mean(frames[0])),
                    "max": float(np.max(frames[0])),
                    "std": float(np.std(frames[0])),
                }
                if frames
                else None
            ),
        }
    finally:
        cam.close()
    print("hardware:", json.dumps(result, ensure_ascii=False, indent=2))
    print("miicam_entries:", len(miicam_entries))


if __name__ == "__main__":
    main()
