#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实 AVI 离线评估：静态背景+对比增强与帧间位移速度门控。

只读源素材 ``D:\\Projects\\laser-mosquito-kill\\datasets\\mosquito\\_2026-12-01_18_23_43_476.avi``，
不复制、不改写、不打开任何相机/激光/SLM。事件 7 窗口 ``[716536,716852)``，
预卷 ``[716176,716536)``。视频无逐帧人工标注，权威脚本输出与事件清单是唯一对照口径。

一次解码，逐帧同时驱动多套跟踪配置：
  1. authority：laser-mosquito-kill 权威 ``detection.py``（无帧间速度门控）；
  2. baseline_no_gate：本仓库流水线，关闭帧间位移速度门控（等价于优化前）；
  3. gate_current_0p5_40：本仓库原默认配置，60 fps 下 0.5–40 px/帧（暴露召回损失）；
  4. gate_tuned_0_4：按真实位移分布重标定的 0–4 px/帧（240 px/s）配置；
  5. gate_tuned_0_2：上限收紧到 2 px/帧的敏感性对照；
  6. gate_tuned_unknown_fps：0–4 px/帧但不传 fps，验证口径回退与帧率换算等价；
   7. static_default_0_4：默认 0.25 s / 15 帧持续静止判定；
   8. static_aggressive_0_4：0.10 s / 1.0 px 激进判定（展示误伤边界）；
   9. static_unknown_fps：静止判定 + fps 未知，验证 static_frames 帧数回退。

统计：帧数、确认轨迹数/观测数、相对权威的观测级 TP/FP/FN、
最长轨迹六项指标、门控拒绝数（过慢/过快）、持续静止拒绝数/结束轨迹数、
权威静止段时长分布、耗时与帧率。
输出同目录 ``offline_algorithm_eval_20261215.json``。

用法：
  .\\.venv\\Scripts\\python.exe tests\\ao_shaping\\gui\\mosquito_tracker\\offline_algorithm_eval_20261215.py
退出码：0 = 解码与背景一致性校验通过；非 0 = 数据或背景不一致。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[4]
AO_SRC = REPO_ROOT / "src"
LJ_ROOT = Path(r"D:\Projects\laser-mosquito-kill")
AUTH_SCRIPTS = LJ_ROOT / "scripts" / "mosquito_tracking"
VIDEO = LJ_ROOT / "datasets" / "mosquito" / "_2026-12-01_18_23_43_476.avi"
OUT_DIR = Path(__file__).resolve().parent

WINDOW_START = 716536
WINDOW_END = 716852
BG_FRAMES = 360
FPS_EXPECT = 60.0

sys.path.insert(0, str(AO_SRC))
sys.path.insert(0, str(AUTH_SCRIPTS))

import numpy as np  # noqa: E402

import detection as auth  # noqa: E402
from ao_shaping.gui.mosquito_tracker import detector as ao  # noqa: E402

_GATE_COUNTERS: dict[str, Counter[str]] = defaultdict(Counter)
_CFG_LABELS: dict[int, str] = {}
_ORIGINAL_GATE = ao.displacement_gate


def _counting_gate(
    cfg: ao.DetectionConfig,
    dx: float,
    dy: float,
    *,
    fps: float | None = None,
    dt_frames: int = 1,
) -> bool:
    """包装帧间门控，按配置标签统计通过/过慢/过快拒绝。"""
    label = _CFG_LABELS.get(id(cfg), "unknown")
    passed = _ORIGINAL_GATE(cfg, dx, dy, fps=fps, dt_frames=dt_frames)
    counter = _GATE_COUNTERS[label]
    counter["evaluated"] += 1
    if passed:
        counter["passed"] += 1
        return True
    lo, hi = ao.speed_gate_limits(cfg, fps)
    step_px = math.hypot(dx, dy) / max(dt_frames, 1)
    if step_px < lo:
        counter["reject_too_slow"] += 1
    elif step_px > hi:
        counter["reject_too_fast"] += 1
    else:
        counter["reject_other"] += 1
    return False


def _key(obs: Any) -> tuple[int, float, float]:
    """观测级对照键：绝对帧号 + 亚像素质心（4 位小数）。"""
    return (obs.frame_index, round(float(obs.cx), 4), round(float(obs.cy), 4))


def _obs_rows(observations: Sequence[Any]) -> list[tuple[int, float, float, float]]:
    return [
        (o.frame_index, float(o.cx), float(o.cy), float(o.score))
        for o in observations
    ]


def _summarize(points: list[tuple[int, float, float, float]], fps: float) -> dict[str, Any]:
    """与权威页面同口径：观测数、首末直线跨度、位移速度、峰值、缺测。"""
    if not points:
        return {"n_points": 0}
    frames = [p[0] for p in points]
    gaps = [b - a - 1 for a, b in zip(frames, frames[1:]) if b - a > 1]
    first, last = points[0], points[-1]
    span = math.hypot(last[1] - first[1], last[2] - first[2])
    time_span = (last[0] - first[0]) / fps
    return {
        "first_frame": first[0],
        "last_frame": last[0],
        "n_points": len(points),
        "span_px": span,
        "avg_speed_px_s": span / time_span if time_span > 0 else 0.0,
        "peak_score": max(p[3] for p in points),
        "gap_segments": len(gaps),
        "gap_frames": sum(gaps),
        "max_gap_frames": max(gaps) if gaps else 0,
    }


def _track_summary(
    observations: Sequence[Any], fps: float
) -> tuple[dict[str, Any], dict[int, list[tuple[int, float, float, float]]]]:
    by_track: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)
    for obs in observations:
        by_track[obs.track_id].append(_obs_rows([obs])[0])
    for rows in by_track.values():
        rows.sort(key=lambda row: row[0])
    longest = max(by_track.values(), key=len) if by_track else []
    return _summarize(longest, fps), dict(by_track)


def _speed_profile(by_track: dict[int, list[tuple[int, float, float, float]]]) -> dict[str, Any]:
    """权威相邻观测的每帧位移分布：用于核验 0.5–40 px/帧门限覆盖真实运动。"""
    steps: list[float] = []
    for rows in by_track.values():
        for a, b in zip(rows, rows[1:]):
            dt = b[0] - a[0]
            if dt > 0:
                steps.append(math.hypot(b[1] - a[1], b[2] - a[2]) / dt)
    if not steps:
        return {"n_pairs": 0}
    ordered = sorted(steps)
    thresholds = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 40.0)
    return {
        "n_pairs": len(ordered),
        "min_px_per_frame": ordered[0],
        "median_px_per_frame": statistics.median(ordered),
        "p90_px_per_frame": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        "max_px_per_frame": ordered[-1],
        "exact_zero_pairs": sum(v == 0.0 for v in steps),
        "below_thresholds": {
            str(t): sum(v < t for v in steps) for t in thresholds
        },
        "above_thresholds": {
            str(t): sum(v > t for v in steps) for t in thresholds
        },
    }


def _static_run_summary(
    by_track: dict[int, list[tuple[int, float, float, float]]],
    fps: float,
    eps_px_per_frame: float,
) -> dict[str, Any]:
    """权威轨迹中连续位移 ``< eps`` 的静止段时长分布（按帧累计，帧率换算为秒）。"""
    runs: list[int] = []
    for rows in by_track.values():
        run_frames = 0
        for a, b in zip(rows, rows[1:]):
            dt = b[0] - a[0]
            if dt <= 0:
                continue
            step = math.hypot(b[1] - a[1], b[2] - a[2]) / dt
            if step < eps_px_per_frame:
                run_frames += dt
            else:
                if run_frames:
                    runs.append(run_frames)
                run_frames = 0
        if run_frames:
            runs.append(run_frames)
    ordered = sorted(runs)
    return {
        "eps_px_per_frame": eps_px_per_frame,
        "n_runs": len(ordered),
        "max_frames": ordered[-1] if ordered else 0,
        "max_seconds": (ordered[-1] / fps) if ordered else 0.0,
        "p90_frames": ordered[int(0.9 * (len(ordered) - 1))] if ordered else 0,
        "runs_at_least_frames": {
            str(n): sum(r >= n for r in ordered)
            for n in (5, 7, 10, 15, 30, 60, 120)
        },
    }


def _compare_with_reference(
    reference: Sequence[Any], candidate: Sequence[Any]
) -> dict[str, Any]:
    """观测级 TP/FP/FN：同一绝对帧、同一质心即视为同一真实观测。"""
    ref = Counter(_key(o) for o in reference)
    cand = Counter(_key(o) for o in candidate)
    tp = int(sum((ref & cand).values()))
    fp = int(sum((cand - ref).values()))
    fn = int(sum((ref - cand).values()))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def main() -> int:
    started = time.perf_counter()
    ao.displacement_gate = _counting_gate
    try:
        info = auth.probe_stream(str(VIDEO))
        fps = float(info.fps if info.fps is not None else FPS_EXPECT)
        print(f"[info] fps={fps} width={info.width} height={info.height} nb_frames={info.nb_frames}")
        if fps <= 0:
            print("[FATAL] fps 非法")
            return 2

        bg_start = WINDOW_START - BG_FRAMES
        auth_cfg = auth.DetectionConfig(
            video=str(VIDEO), out_dir="-", start_frame=WINDOW_START,
            end_frame=WINDOW_END, fps=fps, stream_info=info,
        )
        # 2026-12-16：detector.py 的 GUI 默认 thr=0.30 / noise_floor_k=6 /
        # noise_area_k=6 是按 MiiCam + USB 静态空场联合标定得到，属于实时检测口径；
        # 权威 AVI 离线基线必须用权威实现的检测口径（thr=0.20、关闭噪声自适应），
        # 否则参数默认值变动会改写历史对照，出现 detection_layer_mismatch_frames=256。
        # 这里显式钉住权威检测参数，门控/静止参数仍按各变体独立设置。
        authoritative_cfg = replace(
            ao.DEFAULT_CONFIG,
            thr=0.20,
            noise_floor_k=0.0,
            noise_area_k=0.0,
        )
        baseline_cfg = replace(
            authoritative_cfg,
            min_displacement_px=0.0,
            max_displacement_px=1e9,
            min_speed_px_s=0.0,
            max_speed_px_s=1e9,
            static_enabled=False,  # 历史变体关闭静止判定，保持与旧结果可比
        )
        # 每个变体用独立配置对象：门控计数器按配置 id 归属，不能共享同一个对象。
        # 历史门控显式写死，避免随 detector.py 默认值调整而失去可复现性。
        current_cfg = replace(
            authoritative_cfg,
            min_displacement_px=0.5,
            max_displacement_px=40.0,
            min_speed_px_s=30.0,
            max_speed_px_s=2400.0,
            static_enabled=False,
        )
        tuned_cfg = replace(
            authoritative_cfg,
            min_displacement_px=0.0,
            max_displacement_px=4.0,
            min_speed_px_s=0.0,
            max_speed_px_s=240.0,
            static_enabled=False,  # 历史标签 gate_tuned_0_4 不含静止判定
        )
        tuned_cfg_strict = replace(
            tuned_cfg,
            max_displacement_px=2.0,
            max_speed_px_s=120.0,
        )
        tuned_cfg_unknown = replace(tuned_cfg)
        static_default_cfg = replace(tuned_cfg, static_enabled=True)
        static_aggressive_cfg = replace(
            tuned_cfg,
            static_enabled=True,
            static_displacement_px=1.0,
            static_seconds=0.10,
            static_frames=6,
        )
        variants: dict[str, tuple[ao.DetectorPipeline, float | None]] = {
            "baseline_no_gate": (ao.DetectorPipeline(baseline_cfg), fps),
            "gate_current_0p5_40": (ao.DetectorPipeline(current_cfg), fps),
            "gate_tuned_0_4": (ao.DetectorPipeline(tuned_cfg), fps),
            "gate_tuned_0_2": (ao.DetectorPipeline(tuned_cfg_strict), fps),
            "gate_tuned_unknown_fps": (ao.DetectorPipeline(tuned_cfg_unknown), None),
            "static_default_0_4": (ao.DetectorPipeline(static_default_cfg), fps),
            "static_aggressive_0_4": (ao.DetectorPipeline(static_aggressive_cfg), fps),
            "static_unknown_fps": (ao.DetectorPipeline(replace(static_default_cfg)), None),
        }
        for label, (pipe, _fps_arg) in variants.items():
            _CFG_LABELS[id(pipe.config)] = label

        # 一次解码：预卷累积成背景，窗口帧逐帧同时喂给所有配置。
        print(f"[decode] bg[{bg_start},{WINDOW_START}) window[{WINDOW_START},{WINDOW_END})")
        bg_frames: list[np.ndarray] = []
        auth_tracker = auth.Tracker(auth_cfg)
        observed: dict[str, list[Any]] = {label: [] for label in variants}
        elapsed: dict[str, float] = {label: 0.0 for label in variants}
        auth_elapsed = 0.0
        n_frames = 0
        auth_invalid = 0
        det_mismatch = 0
        auth_bg: auth.Background | None = None
        background_identical: bool | None = None
        decode_started = time.perf_counter()

        for index, frame in auth.iter_window_frames(
            str(VIDEO), bg_start, WINDOW_END, stream_info=info
        ):
            if index < WINDOW_START:
                bg_frames.append(frame)
                continue
            n_frames += 1
            if auth_bg is None:
                stack = np.empty((len(bg_frames),) + bg_frames[0].shape, dtype=np.uint8)
                for i, bg_frame in enumerate(bg_frames):
                    stack[i] = bg_frame
                auth_bg = auth.make_background(
                    auth.median_uint8_stack(stack), auth_cfg,
                    bg_start, WINDOW_START, len(bg_frames),
                )
                for pipe, _fps_arg in variants.values():
                    pipe.set_background(bg_frames)
                ao_bg = next(iter(variants.values()))[0].background
                background_identical = bool(
                    ao_bg is not None and np.array_equal(auth_bg.image, ao_bg.image)
                )
                print(f"[bg] frames={len(bg_frames)} identical={background_identical}")

            t_auth = time.perf_counter()
            exposure = auth.exposure_mean_abs(frame, auth_bg)
            if exposure > auth_cfg.exposure_guard_mean_abs:
                auth_invalid += 1
                auth_dets: list[auth.Detection] = []
            else:
                auth_dets = auth.detect_frame(frame, auth_bg, auth_cfg)
            auth_tracker.update(index, auth_dets)
            auth_elapsed += time.perf_counter() - t_auth

            for label, (pipe, fps_arg) in variants.items():
                t0 = time.perf_counter()
                analysis = pipe.analyze(frame, index, fps=fps_arg)
                elapsed[label] += time.perf_counter() - t0
                observed[label].extend(analysis.confirmed)
                if label == "gate_current_0p5_40":
                    if len(auth_dets) != len(analysis.detections):
                        det_mismatch += 1
                    else:
                        for ad, od in zip(auth_dets, analysis.detections):
                            if (abs(ad.cx - od.cx) > 1e-6
                                    or abs(ad.cy - od.cy) > 1e-6
                                    or abs(ad.score - od.score) > 1e-6):
                                det_mismatch += 1
                                break

        decode_elapsed = time.perf_counter() - decode_started
        if len(bg_frames) != BG_FRAMES or n_frames != WINDOW_END - WINDOW_START:
            print(f"[FATAL] 帧数不符 bg={len(bg_frames)} window={n_frames}")
            return 2
        auth_tracker.finish()
        auth_rows = list(auth_tracker.observations())
        auth_longest, auth_by_track = _track_summary(auth_rows, fps)

        static_counters = {
            label: {
                "static_rejections": pipe.static_rejections,
                "static_track_ends": pipe.static_track_ends,
            }
            for label, (pipe, _fps_arg) in variants.items()
        }
        variants_report: dict[str, Any] = {}
        for label, rows in observed.items():
            longest, by_track = _track_summary(rows, fps)
            variants_report[label] = {
                "n_tracks": len(by_track),
                "n_observations": len(rows),
                "frames_with_observation": len({row[0] for row in _obs_rows(rows)}),
                "longest_track": longest,
                "comparison_to_authority": _compare_with_reference(auth_rows, rows),
                "gate_counters": dict(_GATE_COUNTERS[label]),
                **static_counters[label],
                "process_seconds": elapsed[label],
                "process_fps": n_frames / elapsed[label] if elapsed[label] > 0 else 0.0,
            }

        report: dict[str, Any] = {
            "video": str(VIDEO),
            "window": {
                "background": [bg_start, WINDOW_START],
                "detection": [WINDOW_START, WINDOW_END],
                "frames": n_frames,
            },
            "fps": fps,
            "authoritative_detection_params": {
                "thr": authoritative_cfg.thr,
                "noise_floor_k": authoritative_cfg.noise_floor_k,
                "noise_area_k": authoritative_cfg.noise_area_k,
                "note": "显式钉住权威 AVI 检测口径，实时 GUI 默认 thr=0.30 不参与本评估",
            },
            "decode_seconds": decode_elapsed,
            "authority_process_seconds": auth_elapsed,
            "background_identical": background_identical,
            "detection_layer_mismatch_frames": det_mismatch,
            "authority_invalid_frames": auth_invalid,
            "authority": {
                "n_tracks": len(auth_by_track),
                "n_observations": len(auth_rows),
                "longest_track": auth_longest,
                "speed_per_frame": _speed_profile(auth_by_track),
                "static_runs": [
                    _static_run_summary(auth_by_track, fps, eps)
                    for eps in (0.01, 0.1, 0.5, 1.0)
                ],
            },
            "static_frames_required": {
                "default_60fps": ao.static_frames_required(ao.DEFAULT_CONFIG, 60.0),
                "default_30fps": ao.static_frames_required(ao.DEFAULT_CONFIG, 30.0),
                "default_120fps": ao.static_frames_required(ao.DEFAULT_CONFIG, 120.0),
                "default_unknown_fps": ao.static_frames_required(ao.DEFAULT_CONFIG),
                "aggressive_60fps": ao.static_frames_required(
                    static_aggressive_cfg, fps
                ),
            },
            "gate_limits_by_fps": {
                "current_0p5_40": {
                    str(value): list(ao.speed_gate_limits(current_cfg, value))
                    for value in (30.0, 60.0, 120.0)
                },
                "tuned_0_4": {
                    str(value): list(ao.speed_gate_limits(tuned_cfg, value))
                    for value in (30.0, 60.0, 120.0)
                },
            },
            "variants": variants_report,
            "total_seconds": time.perf_counter() - started,
        }
        out_path = OUT_DIR / "offline_algorithm_eval_20261215.json"
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        print(f"[auth] 轨迹数={len(auth_by_track)} 观测={len(auth_rows)} 无效帧={auth_invalid}")
        for label, data in variants_report.items():
            cmp_data = data["comparison_to_authority"]
            print(
                f"[{label}] 轨迹={data['n_tracks']} 观测={data['n_observations']} "
                f"TP={cmp_data['tp']} FP={cmp_data['fp']} FN={cmp_data['fn']} "
                f"门控拒绝={dict(_GATE_COUNTERS[label])} "
                f"静止拒绝={data['static_rejections']} 静止终止={data['static_track_ends']} "
                f"耗时={data['process_seconds']:.1f}s ({data['process_fps']:.1f} fps)"
            )
        for run in report["authority"]["static_runs"]:
            print(
                f"[static-runs] eps={run['eps_px_per_frame']} 段数={run['n_runs']} "
                f"最长={run['max_frames']}帧/{run['max_seconds']:.3f}s "
                f">=15帧={run['runs_at_least_frames']['15']}"
            )
        print(f"[check] 检测层不一致帧={det_mismatch} 背景一致={background_identical}")
        print(f"[json] {out_path}")
        ok = det_mismatch == 0 and background_identical is True
        print(f"[VERDICT] {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    finally:
        ao.displacement_gate = _ORIGINAL_GATE


if __name__ == "__main__":
    raise SystemExit(main())
