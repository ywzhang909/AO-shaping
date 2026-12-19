r"""动态背景离线取证（2026-12-19）。

回答两个问题：开启最近 N 个确认干净帧的逐像素众数背景，相比冻结中值背景
能否在慢漂移场景下保持硬判据不变并降低背景残差；众数构建放到后台线程后，
采集预览是否连续无卡顿。

只读权威 AVI 与合成场景，不打开任何物理相机、不改生产代码；输出写到
``data/debug/dynamic_background_20261219/``：

- ``replay.json``：权威 AVI 480–979 帧（500 帧）静态/动态对照；
- ``synthetic.json``：合成慢漂移场景（含移动目标真值）静态/动态对照；
- ``mode_build_timing.json``：1280×1024、N=30 的众数构建与快照拷贝耗时；
- ``worker_preview.json``：后台构建阻塞 0.5 s 时预览间隔验证。

复现（仓库根目录）::

    .\.venv\Scripts\python.exe scripts/debug/dynamic_background_20261219.py
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectionConfig,
    DetectorPipeline,
    DynamicBackgroundWindow,
    build_background,
    build_mode_background,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

OUT_DIR = ROOT / "data" / "debug" / "dynamic_background_20261219"
AVA_DIR = Path(r"D:\Projects\laser-mosquito-kill\datasets\mosquito")
REPLAY_AVI = AVA_DIR / "_2026-12-01_18_23_43_476.avi"
REPLAY_START = 480
REPLAY_FRAMES = 500
WINDOW_FRAMES = 30
BG_FRAMES = 30
FPS = 60.0
HIT_RADIUS_PX = 6.0

SYNTH_H, SYNTH_W = 192, 256
SYNTH_FRAMES = 300
SYNTH_SEED = 20261219
SYNTH_NOISE_SIGMA = 1.5
SYNTH_DRIFT_RATE = 0.15
SYNTH_GLOW_SIGMA = 5.0
SYNTH_TARGET_START = 150
SYNTH_TARGET_END = 240
SYNTH_TARGET_AMPLITUDE = 40.0
SYNTH_TARGETS = (
    (30.0, 20.0, 0.5, 1.8),
    (165.0, 35.0, -0.2, 1.5),
    (175.0, 220.0, 0.0, -1.8),
)

TIMING_REPS = 15
STATIC_TIMING_REPS = 3
SNAPSHOT_REPS = 10
WORKER_BUILD_STALL_S = 0.5
WORKER_READ_SLEEP_S = 0.02
WORKER_N = 30
WORKER_BG_FRAMES = 5
WORKER_SHAPE = (96, 120)


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "platform": platform.platform(),
    }


def _dyn_config(dynamic: bool, frames: int = WINDOW_FRAMES) -> DetectionConfig:
    base = with_bg_frames(DEFAULT_CONFIG, BG_FRAMES)
    cfg = replace(base, dynamic_background=dynamic, dynamic_bg_frames=frames)
    cfg.validate()
    return cfg


def _load_gray(path: Path, start: int, count: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    frames: list[np.ndarray] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(count):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    if len(frames) < count:
        raise RuntimeError(f"视频帧读取不足: 期望 {count}，实际 {len(frames)}")
    return np.stack(frames)


def _residual_stats(
    frame: np.ndarray, bg_image: np.ndarray, raw_floor: float
) -> dict[str, float]:
    diff = np.abs(frame.astype(np.int16) - bg_image.astype(np.int16))
    return {
        "mean_abs": float(diff.mean()),
        "p99": float(np.percentile(diff, 99)),
        "p999": float(np.percentile(diff, 99.9)),
        "max": float(diff.max()),
        "ge_raw_floor_frac": float((diff >= raw_floor).mean()),
    }


def _summarize_residual(rows: list[dict[str, float]]) -> dict[str, float]:
    mean_abs = np.array([row["mean_abs"] for row in rows], dtype=np.float64)
    p99 = np.array([row["p99"] for row in rows], dtype=np.float64)
    p999 = np.array([row["p999"] for row in rows], dtype=np.float64)
    maxes = np.array([row["max"] for row in rows], dtype=np.float64)
    frac = np.array([row["ge_raw_floor_frac"] for row in rows], dtype=np.float64)
    return {
        "mean_abs": round(float(mean_abs.mean()), 4),
        "mean_abs_frame_p95": round(float(np.percentile(mean_abs, 95)), 4),
        "p99_mean": round(float(p99.mean()), 4),
        "p999_mean": round(float(p999.mean()), 4),
        "max": round(float(maxes.max()), 3),
        "ge_raw_floor_frac_mean": round(float(frac.mean()), 6),
    }


def _pipeline_replay(
    frames: list[np.ndarray] | np.ndarray,
    cfg: DetectionConfig,
    *,
    label: str,
    truths: list[list[tuple[float, float]]] | None = None,
) -> dict[str, Any]:
    """按采集顺序回放：静态只建一次冻结背景，动态按窗口门控同步采纳众数背景。

    动态采纳在每帧分析之后、判定前背景不变，保持与检测同帧口径；同步采纳
    代表后台构建零延迟的理想节奏（实际后台耗时与节流见耗时取证）。
    """
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background([frames[i] for i in range(BG_FRAMES)])
    valid = 0
    invalid_reasons: dict[str, int] = {}
    detection_frames = 0
    detections_total = 0
    confirmed_frames = 0
    target_frames = 0
    false_detections = 0 if truths is not None else None
    truth_frames = 0
    hit_frames = 0
    truth_instances = 0
    matched_instances = 0
    updates = 0
    residuals: list[dict[str, float]] = []
    raw_floor = float(cfg.raw_floor)
    for t in range(BG_FRAMES, len(frames)):
        frame = frames[t]
        bg_now = pipeline.background
        assert bg_now is not None
        residuals.append(_residual_stats(frame, bg_now.image, raw_floor))
        analysis = pipeline.analyze(frame, t, fps=FPS)
        frame_truth = [] if truths is None else truths[t]
        if analysis.valid:
            valid += 1
            if analysis.detections:
                detection_frames += 1
            detections_total += len(analysis.detections)
            if analysis.confirmed:
                confirmed_frames += 1
            if analysis.target is not None:
                target_frames += 1
            matched: set[int] = set()
            for detection in analysis.detections:
                matched_any = False
                for index, (cx, cy) in enumerate(frame_truth):
                    if math.hypot(detection.cx - cx, detection.cy - cy) <= HIT_RADIUS_PX:
                        matched.add(index)
                        matched_any = True
                if false_detections is not None and not matched_any:
                    false_detections += 1
            if frame_truth:
                truth_frames += 1
                truth_instances += len(frame_truth)
                matched_instances += len(matched)
                if matched:
                    hit_frames += 1
        else:
            reason = analysis.invalid_reason.split("（")[0]
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
        if cfg.dynamic_background:
            window = pipeline.dynamic_window
            if window is not None and window.rebuild_due:
                request = window.begin_build()
                if request is not None:
                    snapshot, _generation = request
                    built = build_mode_background(snapshot, pipeline.config)
                    pipeline.adopt_dynamic_background(built)
                    updates += 1
    evaluated = len(frames) - BG_FRAMES
    hard: dict[str, Any] = {
        "evaluated_frames": evaluated,
        "valid_frames": valid,
        "valid_rate": round(valid / evaluated, 4),
        "invalid_reasons": invalid_reasons,
        "detection_frames": detection_frames,
        "detections": detections_total,
        "confirmed_frames": confirmed_frames,
        "target_frames": target_frames,
        "background_updates": updates,
        "background_is_dynamic": bool(pipeline.background_is_dynamic),
    }
    if truths is not None:
        hard.update(
            {
                "false_detections": int(false_detections or 0),
                "truth_frames": truth_frames,
                "hit_frames": hit_frames,
                "hit_rate": round(hit_frames / truth_frames, 4) if truth_frames else None,
                "truth_instances": truth_instances,
                "matched_instances": matched_instances,
                "instance_hit_rate": (
                    round(matched_instances / truth_instances, 4)
                    if truth_instances
                    else None
                ),
            }
        )
    final_window = pipeline.dynamic_window
    return {
        "label": label,
        "dynamic_background": bool(cfg.dynamic_background),
        "window_frames": int(cfg.dynamic_bg_frames),
        "hard_criteria": hard,
        "diagnostics": _summarize_residual(residuals),
        "final_dynamic_window_frames": 0 if final_window is None else final_window.count,
    }


def run_replay() -> dict[str, Any]:
    frames = _load_gray(REPLAY_AVI, REPLAY_START, REPLAY_FRAMES)
    results = {
        "source": str(REPLAY_AVI),
        "read_only": True,
        "start_frame": REPLAY_START,
        "frame_count": REPLAY_FRAMES,
        "frame_shape": [int(frames.shape[1]), int(frames.shape[2])],
        "fps": FPS,
        "initial_background_frames": BG_FRAMES,
        "window_frames": WINDOW_FRAMES,
        "mean_grayscale_first_last": [
            round(float(frames[0].mean()), 3),
            round(float(frames[-1].mean()), 3),
        ],
        "static": _pipeline_replay(frames, _dyn_config(False), label="static_median"),
        "dynamic": _pipeline_replay(frames, _dyn_config(True), label="dynamic_mode"),
        "environment": _environment(),
    }
    return results


def _synthetic_scene() -> tuple[list[np.ndarray], list[list[tuple[float, float]]]]:
    rng = np.random.default_rng(SYNTH_SEED)
    yy, xx = np.mgrid[0:SYNTH_H, 0:SYNTH_W].astype(np.float32)
    base = 25.0 + 0.02 * yy + 0.01 * xx
    glow_shape = np.exp(
        -((yy - 96.0) ** 2 + (xx - 128.0) ** 2) / (2.0 * SYNTH_GLOW_SIGMA**2)
    )
    frames: list[np.ndarray] = []
    truths: list[list[tuple[float, float]]] = []
    for t in range(SYNTH_FRAMES):
        img = base + SYNTH_DRIFT_RATE * t * glow_shape
        img = img + rng.normal(0.0, SYNTH_NOISE_SIGMA, (SYNTH_H, SYNTH_W))
        truth: list[tuple[float, float]] = []
        if SYNTH_TARGET_START <= t < SYNTH_TARGET_END:
            step = t - SYNTH_TARGET_START
            for y0, x0, vy, vx in SYNTH_TARGETS:
                cy = y0 + vy * step
                cx = x0 + vx * step
                iy, ix = int(round(cy)), int(round(cx))
                img[iy - 1 : iy + 2, ix - 1 : ix + 2] += SYNTH_TARGET_AMPLITUDE
                truth.append((cx, cy))
        frames.append(np.clip(img, 0.0, 255.0).astype(np.uint8))
        truths.append(truth)
    return frames, truths


def run_synthetic() -> dict[str, Any]:
    frames, truths = _synthetic_scene()
    return {
        "scene": {
            "height": SYNTH_H,
            "width": SYNTH_W,
            "frames": SYNTH_FRAMES,
            "seed": SYNTH_SEED,
            "noise_sigma": SYNTH_NOISE_SIGMA,
            "drift": "中心处高斯亮斑幅值按每帧固定增量线性增长",
            "drift_rate_gray_per_frame": SYNTH_DRIFT_RATE,
            "glow_sigma_px": SYNTH_GLOW_SIGMA,
            "target_frames": [SYNTH_TARGET_START, SYNTH_TARGET_END - 1],
            "targets": [list(item) for item in SYNTH_TARGETS],
            "target_amplitude": SYNTH_TARGET_AMPLITUDE,
            "hit_radius_px": HIT_RADIUS_PX,
        },
        "initial_background_frames": BG_FRAMES,
        "window_frames": WINDOW_FRAMES,
        "static": _pipeline_replay(
            frames, _dyn_config(False), label="static_median", truths=truths
        ),
        "dynamic": _pipeline_replay(
            frames, _dyn_config(True), label="dynamic_mode", truths=truths
        ),
        "environment": _environment(),
    }


def _ms_stats(values: list[float]) -> dict[str, float]:
    arr = np.array(values, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "mean": round(float(arr.mean()), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


def run_timing(frames: np.ndarray) -> dict[str, Any]:
    cfg = _dyn_config(True, WINDOW_FRAMES)
    start = 200
    stack = np.ascontiguousarray(
        np.stack([frames[start + i] for i in range(WINDOW_FRAMES)], axis=-1)
    )
    build_mode_background(stack, cfg)  # warmup
    mode_times_ms: list[float] = []
    for _ in range(TIMING_REPS):
        t0 = time.perf_counter()
        build_mode_background(stack, cfg)
        mode_times_ms.append((time.perf_counter() - t0) * 1000.0)

    window = DynamicBackgroundWindow(stack.shape[:2], WINDOW_FRAMES)
    for i in range(WINDOW_FRAMES):
        window.add(frames[start + i])
    window.snapshot()  # warmup
    snap_times_ms: list[float] = []
    for _ in range(SNAPSHOT_REPS):
        t0 = time.perf_counter()
        window.snapshot()
        snap_times_ms.append((time.perf_counter() - t0) * 1000.0)

    frame_list = [frames[start + i] for i in range(WINDOW_FRAMES)]
    build_background(frame_list, cfg)  # warmup
    static_times_ms: list[float] = []
    for _ in range(STATIC_TIMING_REPS):
        t0 = time.perf_counter()
        build_background(frame_list, cfg)
        static_times_ms.append((time.perf_counter() - t0) * 1000.0)

    mode_stats = _ms_stats(mode_times_ms)
    cycle_ms = WINDOW_FRAMES / FPS * 1000.0
    return {
        "shape": [int(stack.shape[0]), int(stack.shape[1])],
        "window_frames": WINDOW_FRAMES,
        "replicates": TIMING_REPS,
        "mode_build_ms": mode_stats,
        "mode_build_ms_samples": [round(x, 3) for x in mode_times_ms],
        "snapshot_copy_ms": _ms_stats(snap_times_ms),
        "static_median_build_ms": _ms_stats(static_times_ms),
        "static_median_build_ms_samples": [round(x, 3) for x in static_times_ms],
        "window_cycle_ms_at_60fps": round(cycle_ms, 1),
        "build_to_window_cycle_ratio": round(mode_stats["p50"] / cycle_ms, 3),
        "environment": _environment(),
    }


class _ConstantSource:
    def __init__(self) -> None:
        self.read_count = 0

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    def read(self) -> np.ndarray:
        self.read_count += 1
        time.sleep(WORKER_READ_SLEEP_S)
        return np.full(WORKER_SHAPE, 100, dtype=np.uint8)

    def exposure_ms(self) -> float:
        return 10.0


def run_worker_preview() -> dict[str, Any]:
    """后台众数构建被显式拖慢0.5s时，采集线程仍按源节拍投递预览。"""
    import ao_shaping.gui.mosquito_tracker.worker as worker_module

    real_build = worker_module.build_mode_background
    spans: list[tuple[float, float]] = []

    def stalled_build(
        snapshot: np.ndarray, config: DetectionConfig, **kwargs: Any
    ) -> Any:
        start = time.perf_counter()
        time.sleep(WORKER_BUILD_STALL_S)
        background = real_build(snapshot, config, **kwargs)
        spans.append((start, time.perf_counter()))
        return background

    source = _ConstantSource()
    base = with_bg_frames(DEFAULT_CONFIG, WORKER_BG_FRAMES)
    cfg = replace(
        base,
        dynamic_background=True,
        dynamic_bg_frames=WORKER_N,
        bg_frames=WORKER_BG_FRAMES,
    )
    cfg.validate()
    worker = TrackerWorker(cfg, source_factory=lambda _spec: source)
    worker_module.build_mode_background = stalled_build
    stamps: list[float] = []
    sequences: list[int] = []
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 8.0:
            preview = worker.take_preview()
            if preview is not None:
                stamps.append(time.perf_counter())
                sequences.append(preview.sequence)
            if spans and time.perf_counter() > spans[0][1] + 0.25:
                break
            time.sleep(0.002)
        deadline = time.perf_counter() + 2.0
        while (
            worker.status().dynamic_bg_updates < 1
            and time.perf_counter() < deadline
        ):
            time.sleep(0.01)
        status = worker.status()
    finally:
        worker_module.build_mode_background = real_build
        worker.shutdown()
    if not spans:
        raise RuntimeError("后台众数构建未在等待时间内触发")
    span_start, span_end = spans[0]
    before = [t for t in stamps if t < span_start]
    during = [t for t in stamps if span_start <= t <= span_end]

    def _gap_stats(values: list[float]) -> dict[str, float | None]:
        if len(values) < 2:
            return {"p50": None, "p95": None, "max": None}
        gaps = np.diff(values) * 1000.0
        return {
            "p50": round(float(np.median(gaps)), 1),
            "p95": round(float(np.percentile(gaps, 95)), 1),
            "max": round(float(gaps.max()), 1),
        }

    during_stats = _gap_stats(during)
    if during_stats["max"] is None:
        raise RuntimeError("后台构建期间预览帧不足，无法统计间隔")
    return {
        "source_shape": list(WORKER_SHAPE),
        "source_read_interval_ms": round(WORKER_READ_SLEEP_S * 1000.0, 1),
        "window_frames": WORKER_N,
        "stalled_build_seconds": WORKER_BUILD_STALL_S,
        "build_spans_seconds": [
            [round(start - t0, 3), round(end - t0, 3)] for start, end in spans
        ],
        "preview_count_total": len(stamps),
        "preview_sequence_max": max(sequences) if sequences else 0,
        "source_read_count": source.read_count,
        "before_build_previews": len(before),
        "before_build_gap_ms": _gap_stats(before),
        "during_build_previews": len(during),
        "during_build_gap_ms": during_stats,
        "status_after": {
            "state": status.state,
            "dynamic_bg_frames": status.dynamic_bg_frames,
            "dynamic_bg_target": status.dynamic_bg_target,
            "dynamic_bg_updates": status.dynamic_bg_updates,
            "frames_processed": status.frames_processed,
        },
        "environment": _environment(),
    }


def _write_json(name: str, data: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[写出] {path.relative_to(ROOT)}")


def main() -> None:
    frames = _load_gray(REPLAY_AVI, REPLAY_START, REPLAY_FRAMES)
    replay = {
        "source": str(REPLAY_AVI),
        "read_only": True,
        "start_frame": REPLAY_START,
        "frame_count": REPLAY_FRAMES,
        "frame_shape": [int(frames.shape[1]), int(frames.shape[2])],
        "fps": FPS,
        "initial_background_frames": BG_FRAMES,
        "window_frames": WINDOW_FRAMES,
        "mean_grayscale_first_last": [
            round(float(frames[0].mean()), 3),
            round(float(frames[-1].mean()), 3),
        ],
        "static": _pipeline_replay(frames, _dyn_config(False), label="static_median"),
        "dynamic": _pipeline_replay(frames, _dyn_config(True), label="dynamic_mode"),
        "environment": _environment(),
    }
    _write_json("replay.json", replay)
    synthetic = run_synthetic()
    _write_json("synthetic.json", synthetic)
    timing = run_timing(frames)
    _write_json("mode_build_timing.json", timing)
    preview = run_worker_preview()
    _write_json("worker_preview.json", preview)
    print(
        "replay: static/dynamic valid={}/{} det={}/{} updates={}/{}".format(
            replay["static"]["hard_criteria"]["valid_frames"],
            replay["dynamic"]["hard_criteria"]["valid_frames"],
            replay["static"]["hard_criteria"]["detections"],
            replay["dynamic"]["hard_criteria"]["detections"],
            replay["static"]["hard_criteria"]["background_updates"],
            replay["dynamic"]["hard_criteria"]["background_updates"],
        )
    )
    print(
        "synthetic: static/dynamic false={}/{} hit_rate={}/{} updates={}/{}".format(
            synthetic["static"]["hard_criteria"]["false_detections"],
            synthetic["dynamic"]["hard_criteria"]["false_detections"],
            synthetic["static"]["hard_criteria"]["hit_rate"],
            synthetic["dynamic"]["hard_criteria"]["hit_rate"],
            synthetic["static"]["hard_criteria"]["background_updates"],
            synthetic["dynamic"]["hard_criteria"]["background_updates"],
        )
    )
    print(
        "timing: mode p50={} ms p95={} ms".format(
            timing["mode_build_ms"]["p50"], timing["mode_build_ms"]["p95"]
        )
    )
    print(
        "worker: previews during build={} gap max={} ms".format(
            preview["during_build_previews"],
            preview["during_build_gap_ms"]["max"],
        )
    )


if __name__ == "__main__":
    main()
