#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线 AVI 复现算法页指标，并与本仓库 DetectorPipeline 对照。

只读源素材 ``D:\\Projects\\laser-mosquito-kill\\datasets\\mosquito\\_2026-12-01_18_23_43_476.avi``，
不复制、不改动。窗口为事件 7：检测 ``[716536, 716852)``，预卷默认 360 帧 ``[716176, 716536)``。

流程（只解码一次，预卷 + 窗口连续）：
  1. 用权威解码器 ``FrameReader`` 取帧；
  2. 冻结中值背景，按权威 ``run_detection`` 的逐帧循环（曝光保护 + ``detect_frame`` +
     ``Tracker.update``）驱动权威 ``Tracker``，复现页面指标；
  3. 同一帧送入本仓库 ``DetectorPipeline.analyze``，逐帧比对检测（连通域/质心/分数）；
  4. 汇总两版最长轨迹的观测数 / 跨度 / 平均速度 / 峰值 / 缺测段，输出对照表。

页面口径（``artifacts/video_tracking/final/summary.md``）：
  观测数 = 轨迹点数；跨度 = 首末点直线距离；平均速度 = 跨度 / 时间跨度（位移速度）。

用法：
  .\\.venv\\Scripts\\python.exe tests\\ao_shaping\\gui\\mosquito_tracker\\offline_video_compare_20261209.py
退出码：0 = 通过（检测层一致，双方六项指标均与页面一致）；非 0 = 存在未解释偏差。
"""
from __future__ import annotations

import math
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
AO_SRC = REPO_ROOT / "src"
LJ_ROOT = Path(r"D:\Projects\laser-mosquito-kill")
AUTH_SCRIPTS = LJ_ROOT / "scripts" / "mosquito_tracking"
VIDEO = LJ_ROOT / "datasets" / "mosquito" / "_2026-12-01_18_23_43_476.avi"

WINDOW_START = 716536
WINDOW_END = 716852
BG_FRAMES = 360
FPS_EXPECT = 60.0

sys.path.insert(0, str(AO_SRC))
sys.path.insert(0, str(AUTH_SCRIPTS))

import numpy as np  # noqa: E402

import detection as auth  # 权威实现（laser-mosquito-kill）  # noqa: E402
from ao_shaping.gui.mosquito_tracker import detector as ao  # noqa: E402


def _summarize_points(points: list[tuple[int, float, float, float]], fps: float) -> dict:
    """points: [(frame_index, cx, cy, score), ...] 已按帧排序。页面口径摘要。"""
    if not points:
        return {"n_points": 0}
    frames = [p[0] for p in points]
    scores = [p[3] for p in points]
    gaps = [b - a - 1 for a, b in zip(frames, frames[1:]) if b - a > 1]
    path = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(points, points[1:]))
    first, last = points[0], points[-1]
    time_span = (last[0] - first[0]) / fps
    span = math.hypot(last[1] - first[1], last[2] - first[2])
    return {
        "first_frame": frames[0],
        "last_frame": frames[-1],
        "n_points": len(points),
        "n_gaps": len(gaps),
        "total_missing_frames": sum(gaps),
        "max_gap": max(gaps) if gaps else 0,
        "peak_score": max(scores),
        "span_px": span,
        "mean_speed_px_s": span / time_span if time_span > 0 else 0.0,      # 页面口径
        "path_px": path,
        "path_speed_px_s": path / time_span if time_span > 0 else 0.0,       # 参考
    }


def main() -> int:
    if not VIDEO.exists():
        print(f"[FATAL] 源视频不存在: {VIDEO}")
        return 2
    started = time.time()
    info = auth.probe_stream(str(VIDEO))
    fps = float(info.fps if info.fps is not None else FPS_EXPECT)
    print(f"[info] fps={fps} width={info.width} height={info.height} nb_frames={info.nb_frames}")
    if fps <= 0:
        print("[FATAL] fps 非法")
        return 2

    bg_start = WINDOW_START - BG_FRAMES
    bg_end = WINDOW_START
    cfg = auth.DetectionConfig(
        video=str(VIDEO), out_dir="-", start_frame=WINDOW_START,
        end_frame=WINDOW_END, fps=fps, stream_info=info,
    )

    # ---- 1. 一次解码：预卷 + 检测窗口 ----
    print(f"[decode] bg[{bg_start},{bg_end}) window[{WINDOW_START},{WINDOW_END})")
    bg_frames: list[np.ndarray] = []
    det_frames: list[tuple[int, np.ndarray]] = []
    for index, frame in auth.iter_window_frames(
        str(VIDEO), bg_start, WINDOW_END, stream_info=info
    ):
        if index < bg_end:
            bg_frames.append(frame)
        else:
            det_frames.append((index, frame))
    if len(bg_frames) != BG_FRAMES:
        print(f"[FATAL] 预卷帧数不符: {len(bg_frames)} != {BG_FRAMES}")
        return 2
    if len(det_frames) != WINDOW_END - WINDOW_START:
        print(f"[FATAL] 检测帧数不符: {len(det_frames)} != {WINDOW_END - WINDOW_START}")
        return 2
    print(f"[decode] bg={len(bg_frames)} detection={len(det_frames)} elapsed={time.time()-started:.1f}s")

    stack = np.empty((len(bg_frames),) + bg_frames[0].shape, dtype=np.uint8)
    for i, f in enumerate(bg_frames):
        stack[i] = f
    auth_bg = auth.make_background(
        auth.median_uint8_stack(stack), cfg, bg_start, bg_end, len(bg_frames)
    )
    print(f"[auth] 背景就绪: {auth_bg.info()}")

    # ---- 2. 权威 Tracker（复刻 run_detection 逐帧循环）+ 本仓库流水线 ----
    auth_tracker = auth.Tracker(cfg)
    ao_pipe = ao.DetectorPipeline(ao.DEFAULT_CONFIG)
    ao_pipe.set_background(bg_frames)

    det_mismatch = 0
    auth_invalid = 0
    ao_obs_by_track: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)
    for index, frame in det_frames:
        # 权威：曝光保护（与 run_detection 一致）
        exposure = auth.exposure_mean_abs(frame, auth_bg)
        if exposure > cfg.exposure_guard_mean_abs:
            auth_invalid += 1
            auth_dets: list[auth.Detection] = []
        else:
            auth_dets = auth.detect_frame(frame, auth_bg, cfg)
        auth_tracker.update(index, auth_dets)

        # 本仓库
        ao_ana = ao_pipe.analyze(frame, index)
        for obs in ao_ana.confirmed:
            ao_obs_by_track[obs.track_id].append((obs.frame_index, obs.cx, obs.cy, obs.score))

        # 检测层逐帧对照（数量 + 质心 + 分数）
        if len(auth_dets) != len(ao_ana.detections):
            det_mismatch += 1
            print(f"[mismatch] 帧 {index} 检测数 auth={len(auth_dets)} ao={len(ao_ana.detections)}")
            continue
        for ad, od in zip(auth_dets, ao_ana.detections):
            if (abs(ad.cx - od.cx) > 1e-6 or abs(ad.cy - od.cy) > 1e-6
                    or abs(ad.score - od.score) > 1e-6):
                det_mismatch += 1
                print(f"[mismatch] 帧 {index} auth=({ad.cx},{ad.cy},{ad.score})"
                      f" ao=({od.cx},{od.cy},{od.score})")
                break

    auth_tracker.finish()
    auth_rows = auth_tracker.observations()
    auth_track_summaries = auth.summarize_tracks(auth_tracker.tracks, fps)
    by_track: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)
    for obs in auth_rows:
        by_track[obs.track_id].append((obs.frame_index, obs.cx, obs.cy, obs.score))
    longest_tid = max(by_track, key=lambda t: (len(by_track[t]), -t))
    auth_points = sorted(by_track[longest_tid])
    auth_summary = _summarize_points(auth_points, fps)

    ao_longest_tid = max(ao_obs_by_track, key=lambda t: (len(ao_obs_by_track[t]), -t))
    ao_points = sorted(ao_obs_by_track[ao_longest_tid])
    ao_summary = _summarize_points(ao_points, fps)

    auth_longest_summary = next(
        (s for s in auth_track_summaries if s["track_id"] == longest_tid), {})
    print(f"[auth] 轨迹数={len(by_track)} 观测={len(auth_rows)} 曝光无效帧={auth_invalid}")
    print(f"[auth] track_summary longest={auth_longest_summary}")
    print(f"[auth] 页面口径摘要: {auth_summary}")
    print(f"[ao]   检测层对照 {len(det_frames)} 帧，不一致 {det_mismatch}")
    print(f"[ao]   轨迹数={len(ao_obs_by_track)} 摘要: {ao_summary}")

    # ---- 3. 对照表（页面指标 vs 本仓库） ----
    page = {
        "n_points": 260, "span_px": 97.96, "mean_speed_px_s": 21.93,
        "peak_score": 0.8311, "n_gaps": 2, "total_missing_frames": 9,
    }
    print()
    print("=" * 78)
    print("事件 7 最长轨迹：页面指标 → 权威复现 → 本仓库在线版")
    print("=" * 78)
    hdr = ["指标", "页面值", "权威复现", "本仓库", "页面-权威", "说明"]
    rows_out = [
        ("观测数", page["n_points"], auth_summary["n_points"], ao_summary["n_points"],
         auth_summary["n_points"] - page["n_points"],
         "已对齐权威：确认时同时写入 seed+current，计数含种子观测"),
        ("跨度(px)", page["span_px"], round(auth_summary["span_px"], 2),
         round(ao_summary["span_px"], 2), round(auth_summary["span_px"] - page["span_px"], 2),
         "首末观测点直线距离"),
        ("平均速度(px/s)", page["mean_speed_px_s"], round(auth_summary["mean_speed_px_s"], 2),
         round(ao_summary["mean_speed_px_s"], 2),
         round(auth_summary["mean_speed_px_s"] - page["mean_speed_px_s"], 2),
         "跨度 / 时间跨度（位移速度）"),
        ("峰值 score", page["peak_score"], round(auth_summary["peak_score"], 4),
         round(ao_summary["peak_score"], 4),
         round(auth_summary["peak_score"] - page["peak_score"], 4), "连通块内 G 峰值"),
        ("缺测段数", page["n_gaps"], auth_summary["n_gaps"], ao_summary["n_gaps"],
         auth_summary["n_gaps"] - page["n_gaps"], "内部帧缺口分段数"),
        ("缺测帧数", page["total_missing_frames"], auth_summary["total_missing_frames"],
         ao_summary["total_missing_frames"],
         auth_summary["total_missing_frames"] - page["total_missing_frames"], "缺测段内帧数合计"),
    ]
    print(f"{'指标':<16}{'页面值':>10}{'权威复现':>10}{'本仓库':>10}{'页面-权威':>10}  说明")
    for r in rows_out:
        print(f"{r[0]:<16}{str(r[1]):>10}{str(r[2]):>10}{str(r[3]):>10}{str(r[4]):>10}  {r[5]}")
    print("=" * 78)

    # ---- 4. 判定 ----
    ok = True
    page_match = (
        auth_summary["n_points"] == page["n_points"]
        and round(auth_summary["span_px"], 2) == page["span_px"]
        and round(auth_summary["mean_speed_px_s"], 2) == page["mean_speed_px_s"]
        and round(auth_summary["peak_score"], 4) == page["peak_score"]
        and auth_summary["n_gaps"] == page["n_gaps"]
        and auth_summary["total_missing_frames"] == page["total_missing_frames"]
    )
    if page_match:
        print("[VERDICT] 权威复现：页面 6 项指标逐项一致")
    else:
        ok = False
        print("[VERDICT] FAIL: 权威复现与页面指标不一致")
    if det_mismatch == 0:
        print("[VERDICT] 检测层：316 帧连通域/质心/分数与权威逐项一致")
    else:
        ok = False
        print(f"[VERDICT] FAIL: 检测层不一致 {det_mismatch} 处")
    ao_match = (
        ao_summary["n_points"] == page["n_points"]
        and round(ao_summary["span_px"], 2) == page["span_px"]
        and round(ao_summary["mean_speed_px_s"], 2) == page["mean_speed_px_s"]
        and round(ao_summary["peak_score"], 4) == page["peak_score"]
        and ao_summary["n_gaps"] == page["n_gaps"]
        and ao_summary["total_missing_frames"] == page["total_missing_frames"]
    )
    if ao_match:
        print("[VERDICT] 本仓库：页面 6 项指标逐项一致（确认已写入 seed+current）")
    else:
        ok = False
        print("[VERDICT] FAIL: 本仓库与页面指标不一致，需人工复核")
    print(f"[VERDICT] {'PASS' if ok else 'FAIL'} elapsed={time.time()-started:.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
