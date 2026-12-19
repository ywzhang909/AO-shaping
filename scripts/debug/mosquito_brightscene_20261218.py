"""亮背景/过曝区误检取证（2026-12-18）。

目的：给出「背景本来就很亮（甚至饱和）的地方扣完仍触发识别」的定量证据，
并对比修法前后的误检/命中。

用法::

    & .\\.venv\\Scripts\\python.exe scripts/debug/mosquito_brightscene_20261218.py \\
        --preset avi --max-frames 900
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectionConfig,
    background_brightness_offset,
    build_background,
    detect,
    with_bg_frames,
)

AVI = Path("D:/Projects/laser-mosquito-kill/datasets/mosquito/_2026-12-01_18_23_43_476.avi")
MOT = Path("D:/Projects/TIFO/AO-shaping/data/capture/motivation/906b329ed656980dff7ca2ca02ba9c7a.mp4")


def _gray(path: Path, max_frames: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        frames.append(gray)
    cap.release()
    return np.stack(frames)


def _synthetic(n_bg: int = 30, n_frames: int = 60, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = 64, 96
    bg_stack = np.clip(_synthetic_base(0) + rng.normal(0, 1.0, (n_bg, h, w)), 0, 255)
    frames = []
    for i in range(n_frames):
        jitter = int(rng.integers(-1, 2))
        img = _synthetic_base(jitter) + rng.normal(0, 1.0, (h, w))
        y0, x0 = 20, 10 + (i % 10)
        img[y0 : y0 + 3, x0 : x0 + 3] += 35.0
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    return np.concatenate([bg_stack.astype(np.uint8), np.stack(frames)], axis=0)


def _synthetic_base(jitter: int) -> np.ndarray:
    h, w = 64, 96
    img = np.full((h, w), 3.0, np.float32)
    img[:, 40 + jitter :] = 248.0
    img[:, 44 + jitter :] = 255.0
    return img


def _truth_centroids(frame: np.ndarray, prev: np.ndarray) -> set[tuple[int, int]]:
    """真值：画面变化强烈（|I - 前一帧| >= 25、面积 >= 9）的连通域质心。"""
    diff = np.abs(frame.astype(np.int16) - prev.astype(np.int16)).astype(np.uint8)
    mask = (diff >= 25).astype(np.uint8)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: set[tuple[int, int]] = set()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 9:
            out.add((int(round(cents[i][0])), int(round(cents[i][1]))))
    return out


def _bright_zone(bg_img: np.ndarray, cfg: DetectionConfig) -> np.ndarray:
    """亮区：背景 >= bg_bright_max - 8（含灯晕过渡带），用于给误检定位。"""
    return bg_img >= max(0, cfg.bg_bright_max - 8)


def evaluate(frames: np.ndarray, cfg: DetectionConfig, *, label: str) -> dict[str, object]:
    bg_n = min(cfg.bg_frames, max(cfg.bg_min_frames, len(frames) // 4))
    bg = build_background(frames[:bg_n], cfg)
    zone = _bright_zone(bg.image, cfg)
    supported = bg.supported
    stat: dict[str, object] = {
        "label": label,
        "frames": 0,
        "detections": 0,
        "detections_in_bright": 0,
        "detections_in_bright_supported": 0,
        "truth_frames": 0,
        "hit_frames": 0,
        "bright_det_frames": 0,
        "bright_px": int(zone.sum()),
        "bright_frac": round(float(zone.mean()), 4),
        "bg_p99": int(np.percentile(bg.image, 99)),
        "bg_max": int(bg.image.max()),
        "noise_sigma": round(float(bg.noise_sigma), 3),
        "frame_hw": list(frames.shape[1:]),
        "samples": [],
    }
    offsets = []
    prev = frames[bg_n - 1]
    truth_hit = 0
    hit_in_bright = 0
    for idx in range(bg_n, len(frames)):
        frame = frames[idx]
        stat["frames"] += 1
        dets = detect(frame, bg, cfg)
        stat["detections"] += len(dets)
        bright_hits = 0
        for det in dets:
            x, y = int(round(det.cx)), int(round(det.cy))
            if 0 <= y < zone.shape[0] and 0 <= x < zone.shape[1] and bool(zone[y, x]):
                bright_hits += 1
                if bool(supported[y, x]):
                    stat["detections_in_bright_supported"] += 1
                if len(stat["samples"]) < 200:
                    stat["samples"].append(
                        {
                            "frame": idx,
                            "cx": det.cx,
                            "cy": det.cy,
                            "bg": int(bg.image[y, x]),
                            "area": det.area,
                            "score": det.score,
                        }
                    )
        stat["detections_in_bright"] += bright_hits
        if bright_hits:
            stat["bright_det_frames"] += 1
        truth = _truth_centroids(frame, prev)
        prev = frame
        if truth:
            stat["truth_frames"] += 1
            hit_pts = []
            for tx, ty in truth:
                for det in dets:
                    if abs(det.cx - tx) <= 6 and abs(det.cy - ty) <= 6:
                        hit_pts.append((tx, ty))
                        break
            if hit_pts:
                truth_hit += 1
                if any(0 <= ty < zone.shape[0] and 0 <= tx < zone.shape[1] and zone[ty, tx] for tx, ty in hit_pts):
                    hit_in_bright += 1
        stat["hit_frames"] = truth_hit
        stat["hit_frames_in_bright"] = hit_in_bright
        offsets.append(background_brightness_offset(frame, bg))
    stat["mean_abs_offset"] = round(float(np.mean(offsets)), 3) if offsets else 0.0
    frames_n = int(stat["frames"]) or 1
    stat["det_per_frame"] = round(float(stat["detections"]) / frames_n, 4)
    stat["bright_det_per_frame"] = round(float(stat["detections_in_bright"]) / frames_n, 4)
    stat["bright_det_frames_frac"] = round(float(stat["bright_det_frames"]) / frames_n, 4)
    truth_frames = int(stat["truth_frames"]) or 1
    stat["hit_rate"] = round(float(truth_hit) / truth_frames, 4)
    return stat


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="avi", choices=["avi", "usb", "synthetic"])
    parser.add_argument("--max-frames", type=int, default=900)
    parser.add_argument("--bg-frames", type=int, default=360)
    parser.add_argument("--thr", type=float, default=None)
    parser.add_argument("--headroom-gate", action="store_true")
    parser.add_argument("--bright-zone-gate", action="store_true")
    parser.add_argument("--out", default="data/debug/brightscene_20261218")
    args = parser.parse_args()

    if args.preset == "avi":
        frames = _gray(AVI, args.max_frames)
        label = "avi"
    elif args.preset == "usb":
        frames = _gray(MOT, args.max_frames)
        label = "usb_motivation"
    else:
        frames = _synthetic()
        label = "synthetic"

    cfg = with_bg_frames(DEFAULT_CONFIG, max(args.bg_frames, DEFAULT_CONFIG.bg_min_frames))
    overrides = {}
    if args.thr is not None:
        overrides["thr"] = args.thr
    if args.headroom_gate:
        overrides["headroom_gate"] = True
    if args.bright_zone_gate:
        overrides["bright_zone_gate"] = True
    if overrides:
        cfg = replace_cfg(cfg, overrides)
    cfg.validate()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stat = evaluate(frames, cfg, label=label)
    suffix = "baseline"
    if args.headroom_gate:
        suffix = "headroom_gate"
    if args.bright_zone_gate:
        suffix += "+bright_zone_gate"
    if args.thr is not None:
        suffix += f"+thr{args.thr}"
    text = json.dumps(stat, ensure_ascii=False, indent=2)
    print(text)
    (out / f"{label}_{suffix}.json").write_text(text, encoding="utf-8")
    np.save(out / f"{label}_bg_frames_{min(len(frames), 40)}.npy", frames[: min(len(frames), 40)])
    return 0


def replace_cfg(cfg: DetectionConfig, overrides: dict[str, object]) -> DetectionConfig:
    from dataclasses import replace as _replace

    return _replace(cfg, **overrides)


if __name__ == "__main__":
    raise SystemExit(main())
