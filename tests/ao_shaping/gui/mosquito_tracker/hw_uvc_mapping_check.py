"""真机核验：DirectShow 名称顺序 ↔ OpenCV 索引对应，并逐台短采一帧后释放。

核验方法：同一台相机分别用 OpenCV 索引、ffmpeg 设备名各取一帧，比较分辨率与
灰度相关系数；交叉组合（索引 i vs 名称 j≠i）应明显更差。串行使用，不并行占用。
"""
from __future__ import annotations

import subprocess
import sys
import time

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    RealCameraSource,
    dshow_video_devices,
    enumerate_cameras,
)


def grab_by_name(name: str) -> np.ndarray | None:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "dshow", "-i", f"video={name}",
         "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, timeout=20,
    )
    if proc.returncode != 0 or not proc.stdout:
        print("  ffmpeg 失败:", proc.stderr.decode("utf-8", "replace")[-200:])
        return None
    return cv2.imdecode(np.frombuffer(proc.stdout, np.uint8), cv2.IMREAD_GRAYSCALE)


def sig(img: np.ndarray) -> np.ndarray:
    small = cv2.resize(img, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small - small.mean()) / (small.std() + 1e-6)


def main() -> int:
    names = dshow_video_devices()
    print("DSHOW_NAMES:", names)
    entries = enumerate_cameras()
    for e in entries:
        print("ENTRY:", e.uid, "|", e.kind, "|", e.target)
    usb = [e for e in entries if e.kind == "usb"]
    cv_frames: dict[int, np.ndarray] = {}
    for e in usb:
        src = RealCameraSource(CameraSourceSpec("usb", e.target))
        print(f"[occupy] usb:{e.target}")
        t0 = time.perf_counter()
        try:
            src.open()
            frame = None
            for _ in range(5):  # 丢几帧让 AE 稳定
                frame = src.read()
            print(f"  read shape={None if frame is None else frame.shape} {1e3*(time.perf_counter()-t0):.0f} ms")
            if frame is not None:
                cv_frames[int(e.target)] = frame
        finally:
            src.close()
            print(f"[release] usb:{e.target} handle_released={src._camera is None}")
    name_frames = {}
    for i, (name, _p) in enumerate(names):
        print(f"[occupy] ffmpeg name={name}")
        img = grab_by_name(name)
        print(f"[release] ffmpeg name={name} shape={None if img is None else img.shape}")
        if img is not None:
            name_frames[i] = img
    ok = True
    for i, a in cv_frames.items():
        for j, b in name_frames.items():
            corr = float((sig(a) * sig(b)).mean())
            same_shape = a.shape == b.shape
            print(f"MATCH idx{i} vs name{j}: shape_eq={same_shape} corr={corr:.3f}")
        if i in name_frames:
            diag = float((sig(a) * sig(name_frames[i])).mean())
            others = [float((sig(a) * sig(b)).mean()) for j, b in name_frames.items() if j != i]
            if others and diag <= max(others):
                ok = False
    print("MAPPING_OK" if ok else "MAPPING_AMBIGUOUS")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
