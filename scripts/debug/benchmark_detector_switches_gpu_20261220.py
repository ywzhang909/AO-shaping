#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检测整链 CPU/GPU(auto) 合成帧基准，结果写入本轮 debug 目录。"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Projects\TIFO\AO-shaping")
sys.path.insert(0, str(ROOT / "src"))
from ao_shaping.gui.mosquito_tracker import detector

OUT = ROOT / "data" / "debug" / "detector_switches_gpu_20261220" / "performance.json"
FRAMES = 50
ANALYZED_FRAMES = 30
WARMUP = 3


def make_frames(height: int, width: int) -> list[np.ndarray]:
    rng = np.random.default_rng(20261220 + height + width)
    frames = []
    yy, xx = np.ogrid[:height, :width]
    for i in range(FRAMES):
        frame = rng.normal(3.0, 1.0, (height, width)).clip(0, 255).astype(np.uint8)
        cx = width // 2 + i - FRAMES // 2
        cy = height // 2
        spot = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 9
        frame[spot] = np.minimum(frame[spot].astype(np.int16) + 45, 255).astype(np.uint8)
        frames.append(frame)
    return frames


def run(frames: list[np.ndarray], backend: str) -> dict[str, float | int | str]:
    cfg = replace(
        detector.DEFAULT_CONFIG,
        compute_backend=backend,
        bg_frames=max(20, min(60, len(frames))),
        bg_min_frames=20,
        dynamic_background=False,
    )
    cfg.validate()
    background = detector.build_background(frames[:20], cfg)
    durations = []
    pipe = detector.DetectorPipeline(cfg)
    pipe.set_background(frames[:20])
    for i, frame in enumerate(frames[20:], start=20):
        t0 = time.perf_counter()
        pipe.analyze(frame, i)
        durations.append((time.perf_counter() - t0) * 1000.0)
    if len(durations) > ANALYZED_FRAMES:
        durations = durations[:ANALYZED_FRAMES]
    durations_np = np.asarray(durations, dtype=float)
    return {
        "backend": backend,
        "n_frames": int(len(durations)),
        "mean_ms": float(durations_np.mean()),
        "p95_ms": float(np.percentile(durations_np, 95)),
        "total_ms": float(durations_np.sum()),
        "background_shape": list(background.image.shape),
    }


def main() -> None:
    result = {"frames_per_case": ANALYZED_FRAMES, "source_frames_per_case": FRAMES, "warmup_frames": WARMUP, "cases": {}}
    for height, width in ((1200, 1920), (800, 1280)):
        frames = make_frames(height, width)
        case = {}
        for backend in ("cpu", "auto"):
            for _ in range(WARMUP):
                run(frames, backend)
            case[backend] = run(frames, backend)
        result["cases"][f"{width}x{height}"] = case
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
