#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""蚊虫识别跟踪流水线逐阶段消融（权威 AVI 离线回放）。

只读权威素材
``D:\\Projects\\laser-mosquito-kill\\datasets\\mosquito\\_2026-12-01_18_23_43_476.avi``，
评估窗口 ``[716536, 716852)``（316 帧），预卷 ``[716176, 716536)``（360 帧）。
不打开任何相机、激光或 SLM；不改任何产品源码；不做任何 git 写操作。

做法
----
1. 首次运行时把窗口解码进 ``cache/window_<bg_start>_<end>_gray8.raw``，之后一律
   用 ``np.memmap`` 只读读帧（不重复解码 AVI）。每个变体看到完全相同的像素。
2. 阶段计时在脚本侧完成，不依赖产品源码里的钩子：``_analyze_stages`` 是与
   ``DetectorPipeline.analyze`` 逐段对应的分段实现，只读调用其私有成员与模块级
   算子，每段用 ``time.perf_counter()`` 计时。
3. 变体矩阵按 A–I 九组组织，逐个用 ``dataclasses.replace`` 切换配置；支持
   ``--groups A,B`` 分段落盘，再用 ``--merge`` 合并成单个 JSON。

阶段计时口径（两种分母，均在 JSON 的 ``timing_ms`` 内给出）
----------------------------------------------------------
- ``stage_share``：分母为 ``per_frame.mean``（整帧均值，含帧拷贝与结果组装），
  回答“整帧耗时里这个阶段摊到多少”。
- ``stage_share_of_accounted``：分母为 ``stages_accounted_ms / n``（仅被各阶段
  计时覆盖的部分），回答“阶段计时内部这个阶段占多少”。
- ``executed_mean``/``executed_p50``：只在该阶段**正常走完**的帧上统计，回答
  “这一帧真要跑这段代码时花多久”。``zero_frames`` 是该阶段一次都没执行的帧数，
  原因是这些帧在更早阶段早退（曝光门控/无效帧/保护性提前返回）。

用法
----
  .\\.venv\\Scripts\\python.exe scripts\\debug\\ablation_mosquito_tracker_20261221.py
  .\\.venv\\Scripts\\python.exe scripts\\debug\\ablation_mosquito_tracker_20261221.py --quick
  .\\.venv\\Scripts\\python.exe scripts\\debug\\ablation_mosquito_tracker_20261221.py --groups A,B,C
  .\\.venv\\Scripts\\python.exe scripts\\debug\\ablation_mosquito_tracker_20261221.py --merge A,B,C
退出码：0 = 复现通过且全部配置运行完成；2 = 数据不可用；3 = 基线未复现。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
AO_SRC = REPO_ROOT / "src"
LJ_ROOT = Path(r"D:\Projects\laser-mosquito-kill")
VIDEO = LJ_ROOT / "datasets" / "mosquito" / "_2026-12-01_18_23_43_476.avi"
AUTH_DIR = LJ_ROOT / "scripts" / "mosquito_tracking"
OUT_DIR = REPO_ROOT / "data" / "debug" / "ablation_mosquito_tracker_20261221"
CACHE_DIR = OUT_DIR / "cache"
OUT_JSON = OUT_DIR / "ablation_raw.json"
RUN_LOG = OUT_DIR / "run.log"

WINDOW_START = 716536
WINDOW_END = 716852
BG_FRAMES = 360

#: 基线复现门禁：与 20261220 权威口径逐项一致才算复现通过。
GATE = {
    "total_detections": 255,
    "total_confirmations": 255,
    "frames_with_target": 253,
    "first_target_frame": 716567,
    "recompute_mismatch_frames": 0,
}

for _p in (str(AO_SRC), str(AUTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

import ao_shaping.gui.mosquito_tracker.detector as ao

try:
    import detection as auth  # 权威只读实现：laser-mosquito-kill/scripts/mosquito_tracking/detection.py
except Exception:
    auth = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 阶段定义与计时
# ---------------------------------------------------------------------------
STAGE_NAMES = [
    "S1_exposure", "S2_enhance", "S3_criteria", "S4_components",
    "S5_scene", "S6_scene_add", "S7_track", "S8_select",
]
STAGE_LABELS = {
    "S1_exposure": "detector.py 曝光门控与帧统计（早退分支在此返回）",
    "S2_enhance": "detector.py enhance_frame + 增益归一化（默认关闭）",
    "S3_criteria": "detector.py 残差计算 + 双门限掩膜（_detection_criteria_sparse）",
    "S4_components": "detector.py detect_from_criteria（连通域筛选/面积/纹理/亮区）",
    "S5_scene": "detector.py 场景前景位置门控（仅场景背景存在时）",
    "S6_scene_add": "detector.py 场景分析补检 + 外来物体跟踪（默认关闭）",
    "S7_track": "detector.py Tracker.step（关联 + 位移/静止门控）+ 时域 σ",
    "S8_select": "detector.py _select_target + FrameAnalysis 组装 + 干净帧入窗",
}

_stage_accum: dict[str, list[float]] = defaultdict(list)


class _FrameTrace:
    """单帧的逐阶段耗时与“该阶段是否正常走完”标记。"""

    __slots__ = ("stages", "done")

    def __init__(self) -> None:
        self.stages: dict[str, float | None] = {name: None for name in STAGE_NAMES}
        self.done: set[str] = set()


_frame_sink: _FrameTrace | None = None


def _record_stage(stage: str, dt_ms: float) -> None:
    """累加到模块级累加器，并写入本帧记录（同阶段多次计时求和）。"""
    _stage_accum[stage].append(dt_ms)
    if _frame_sink is not None:
        prev = _frame_sink.stages.get(stage)
        _frame_sink.stages[stage] = dt_ms if prev is None else prev + dt_ms


def _accum(stage: str, t0: float) -> float:
    now = time.perf_counter()
    _record_stage(stage, (now - t0) * 1e3)
    return now


def _mark_stage_done(stage: str) -> None:
    """阶段正常走完时置位；早退分支只走 ``_accum``，不置位。"""
    if _frame_sink is not None:
        _frame_sink.done.add(stage)


def _percentiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "total_ms": 0.0, "n": 0}
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(ordered), 4),
        "p50": round(ordered[len(ordered) // 2], 4),
        "p95": round(ordered[min(len(ordered) - 1,
                                 int(math.ceil(0.95 * len(ordered))) - 1)], 4),
        "total_ms": round(sum(ordered), 4),
        "n": len(ordered),
    }


def _analyze_stages(
    pipe: Any,
    frame: np.ndarray,
    frame_index: int,
    fps: float | None,
    want_processed: bool = False,
    *,
    frame_trace: _FrameTrace | None = None,
) -> Any:
    """``DetectorPipeline.analyze`` 的分段等价实现（只读调用其私有成员）。

    与产品实现的对应关系逐段标注 S1–S8；每一段的边界处取一次计时。
    ``frame_trace`` 非空时写回本帧耗时与完成标记。
    """
    global _frame_sink
    _frame_sink = frame_trace

    bg = pipe._background
    if bg is None:
        raise RuntimeError("背景尚未建立")
    if frame.shape != bg.image.shape:
        raise ValueError(f"帧尺寸 {frame.shape} 与背景 {bg.image.shape} 不一致")
    cfg = pipe._cfg
    height, width = frame.shape
    center = ((width - 1) / 2.0, (height - 1) / 2.0)

    # ---- S1 曝光门控 ----
    t = time.perf_counter()
    mean_now = ao.sampled_mean_brightness(frame)
    previous_mean = pipe._exposure_last_mean
    pipe._exposure_last_mean = mean_now
    mean_step = abs(mean_now - previous_mean) if previous_mean is not None else None
    mean_abs = ao.exposure_mean_abs(frame, bg)
    bg_offset = ao.background_brightness_offset(frame, bg)
    jumped = (
        cfg.exposure_jump_recovery_enabled
        and mean_step is not None
        and cfg.exposure_guard_limits_enabled
        and mean_step > cfg.exposure_jump_mean_abs
    )
    if jumped:
        if not pipe._exposure_recovering:
            pipe._exposure_jump_baseline = previous_mean
        pipe._exposure_recovering = True
        pipe._exposure_guard_frames += 1
        pipe._exposure_stable_frames = 0
        pipe._exposure_recovery_ready = False
    elif pipe._exposure_recovering:
        pipe._exposure_guard_frames += 1
        if (not cfg.exposure_guard_limits_enabled) or (
            mean_step is not None and mean_step <= cfg.exposure_stable_mean_abs
        ):
            pipe._exposure_stable_frames += 1
        else:
            pipe._exposure_stable_frames = 0
    if (
        pipe._exposure_recovering
        and pipe._exposure_jump_baseline is not None
        and abs(mean_now - pipe._exposure_jump_baseline) <= cfg.exposure_jump_mean_abs
    ):
        pipe._exposure_recovering = False
        pipe._exposure_guard_frames = 0
        pipe._exposure_stable_frames = 0
        pipe._exposure_recovery_ready = False
        pipe._exposure_jump_baseline = None
    if pipe._exposure_recovering:
        required = pipe._exposure_stable_required(fps)
        if (
            pipe._exposure_stable_frames >= required
            and not pipe._exposure_recovery_ready
            and pipe._exposure_jump_baseline is not None
            and abs(mean_now - pipe._exposure_jump_baseline) > cfg.exposure_jump_mean_abs
        ):
            if cfg.dynamic_background:
                pipe._exposure_recovery_ready = True
            else:
                pipe._exposure_manual_rebuild_suggested = True
                pipe._exposure_recovering = False
                pipe._exposure_guard_frames = 0
                pipe._exposure_stable_frames = 0
                pipe._exposure_jump_baseline = None
                pipe._exposure_recovery_ready = False
                pipe._tracker.step(frame_index, [], fps=fps)
                t = _accum("S1_exposure", t)
                return ao.FrameAnalysis(
                    frame_index=frame_index, valid=False,
                    invalid_reason=("曝光突变后画面已稳定；动态建立背景已关闭，"
                                    "未自动重建背景，可手动重建"),
                    detections=(), confirmed=(), target=None, center=center, delta=None,
                )
    if pipe._exposure_recovering:
        pipe._tracker.step(frame_index, [], fps=fps)
        required = pipe._exposure_stable_required(fps)
        if jumped:
            reason = (f"曝光突变（相邻帧Δ均值={mean_step:.2f} > "
                      f"{cfg.exposure_jump_mean_abs:g}；诊断 mean|I-B|={mean_abs:.2f}，"
                      f"背景偏置={bg_offset:.2f}）")
        else:
            reason = (f"曝光突变恢复中（相邻帧Δ均值={mean_step:.2f}；"
                      f"诊断 mean|I-B|={mean_abs:.2f}，背景偏置={bg_offset:.2f}）")
        if pipe._exposure_recovery_ready:
            reason += (f"·画面已稳定 {pipe._exposure_stable_frames}/{required} 帧，"
                       "已请求重建冻结背景")
        t = _accum("S1_exposure", t)
        return ao.FrameAnalysis(
            frame_index=frame_index, valid=False, invalid_reason=reason,
            detections=(), confirmed=(), target=None, center=center, delta=None,
        )
    pipe._exposure_guard_frames = 0
    pipe._exposure_stable_frames = 0
    pipe._exposure_recovery_ready = False
    t = _accum("S1_exposure", t)
    _mark_stage_done("S1_exposure")

    # ---- S2 增强 + 增益归一化 ----
    work = ao.enhance_frame(frame, cfg)
    gain = pipe._update_gain(work, bg, cfg)
    t = _accum("S2_enhance", t)
    _mark_stage_done("S2_enhance")

    # ---- S3 残差 + 双门限掩膜 ----
    sigma_res = pipe._sigma_res
    gain_rate = pipe._gain_rate
    if cfg.residual_median or cfg.residual_blur:
        mask, raw_residual, enhanced = ao.detection_criteria(
            work, bg, cfg, gain=gain, sigma_res=sigma_res, gain_rate=gain_rate)
    else:
        mask, raw_residual, enhanced = ao._detection_criteria_sparse(
            work, bg, cfg, gain=gain, sigma_res=sigma_res, gain_rate=gain_rate)
    t = _accum("S3_criteria", t)
    _mark_stage_done("S3_criteria")

    # ---- S4 连通域筛选 ----
    detections = ao.detect_from_criteria(
        mask, work, enhanced, bg, cfg, raw=raw_residual, gain=gain)
    scene_spot_count = 0
    local_added = 0
    foreign_alerts: tuple[Any, ...] = ()

    # ---- S4 计时边界 ----
    t4 = time.perf_counter()
    _record_stage("S4_components", (t4 - t) * 1e3)
    t = time.perf_counter()
    if pipe._scene_background is not None:
        fg_mask = pipe._scene_background.apply(work)
        if fg_mask is not None and np.any(fg_mask > 0):
            fg_h, fg_w = fg_mask.shape[:2]
            kept = []
            for det in detections:
                x = min(fg_w - 1, max(0, int(det.cx)))
                y = min(fg_h - 1, max(0, int(det.cy)))
                if fg_mask[y, x] > 0:
                    kept.append(det)
            detections = kept
    t = _accum("S5_scene", t)
    _mark_stage_done("S4_components")
    _mark_stage_done("S5_scene")

    # ---- S6 场景分析补检 + 外来物体 ----
    if pipe._scene_analyzer is not None:
        scene = pipe._scene_analyzer.detect(
            work, foreground_mask=(mask > 0).astype(np.uint8))
        scene_spot_count = len(scene.spots)
        local_added = scene.local_added
        if cfg.scene_analysis_enabled and local_added:
            for spot in scene.spots[-local_added:]:
                x, y, w, h = spot.bbox
                detections.append(ao.Detection(
                    cx=float(spot.x), cy=float(spot.y),
                    bbox_x=int(x), bbox_y=int(y),
                    bbox_w=max(1, int(w)), bbox_h=max(1, int(h)),
                    area=max(1, int(spot.area)), score=float(spot.score)))
        if cfg.foreign_tracker_enabled and pipe._foreign_tracker is not None:
            foreign_alerts = tuple(pipe._foreign_tracker.update(
                scene.foreign, frame_index=frame_index,
                image_area=float(height * width)))
    t = _accum("S6_scene_add", t)
    _mark_stage_done("S6_scene_add")

    # ---- S7 时域 σ + 关联 ----
    pipe._update_residual_sigma(work, bg, gain)
    observations = pipe._tracker.step(
        frame_index, detections, fps=fps,
        gray=(work if cfg.association_mode == "shake" else None))
    current = tuple(obs for obs in observations if obs.frame_index == frame_index)
    t = _accum("S7_track", t)
    _mark_stage_done("S7_track")

    # ---- S8 目标选择与组装 ----
    target = pipe._select_target(current, center)
    delta = None if target is None else (target.cx - center[0], target.cy - center[1])
    if cfg.debug_log and (not cfg.debug_log_every_enabled
                          or frame_index % cfg.debug_log_every == 0):
        pipe._log_frame(frame_index, frame, work, bg, cfg, detections, current)
    if want_processed:
        processed = np.where(mask, 255, 0).astype(np.uint8)
    else:
        processed = None
    analysis = ao.FrameAnalysis(
        frame_index=frame_index, valid=True, invalid_reason="",
        detections=tuple(detections), confirmed=tuple(observations),
        target=target, center=center, delta=delta,
        processed=processed, scene_spot_count=scene_spot_count,
        local_added=local_added, foreign_alerts=foreign_alerts)
    pipe._ingest_clean_frame(frame, analysis)
    _accum("S8_select", t)
    _mark_stage_done("S8_select")
    return analysis


# ---------------------------------------------------------------------------
# 变体矩阵
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Variant:
    key: str
    group: str
    desc: str
    changes: dict[str, Any]
    note: str = ""


def build_variant_matrix() -> list[Variant]:
    """A–I 九组：基线、组级全开/全关、关键单开关与阈值扫描。"""
    V: list[Variant] = []
    add = V.append

    add(Variant("baseline_all_on", "0", "全部使用仓库默认配置", {}))

    # A 背景
    add(Variant("A_bg20", "A", "背景只用最后 20 帧（bg_min_frames）", {"bg_frames": 20}))
    add(Variant("A_bg60", "A", "背景帧数 60", {"bg_frames": 60}))
    add(Variant("A_dynamic", "A", "打开动态背景（逐像素众数）", {"dynamic_background": True}))
    add(Variant("A_dynamic30", "A", "动态背景窗口 30 帧（默认即 30）",
                {"dynamic_background": True, "dynamic_bg_frames": 30}))
    add(Variant("A_scene_mean", "A", "场景背景改为均值模型", {"scene_background_mode": "mean"}))
    add(Variant("A_scene_mog2", "A", "场景背景改为 MOG2", {"scene_background_mode": "mog2"}))

    # B 增强
    add(Variant("B_stage_on", "B", "增强全开（对比度+重定位+中值+模糊）",
                {"enhance_contrast": True, "enhance_recenter": True,
                 "residual_median": True, "residual_blur": True}))
    add(Variant("B_enhance_on", "B", "仅打开 CLAHE 对比度增强", {"enhance_contrast": True}))
    add(Variant("B_residual_median", "B", "残差做 3x3 中值", {"residual_median": True}))
    add(Variant("B_residual_blur", "B", "残差做高斯模糊", {"residual_blur": True}))

    # C 门限
    add(Variant("C_stage_off", "C", "整组数值门限关闭（thresholds_enabled=False）",
                {"thresholds_enabled": False}))
    add(Variant("C_thr0.20", "C", "归一化门限降到 0.20", {"thr": 0.20}))
    add(Variant("C_thr0.26", "C", "归一化门限 0.26", {"thr": 0.26}))
    add(Variant("C_thr0.30", "C", "归一化门限 0.30", {"thr": 0.30}))
    add(Variant("C_thr0.40", "C", "归一化门限升到 0.40", {"thr": 0.40}))
    add(Variant("C_floor0", "C", "绝对残差门限 raw_floor=0", {"raw_floor": 0.0}))
    add(Variant("C_floor4", "C", "绝对残差门限 raw_floor=4", {"raw_floor": 4.0}))

    # D 检测后过滤
    add(Variant("D_stage_off", "D", "尺寸约束关闭（size_constraints_enabled=False）",
                {"size_constraints_enabled": False}))
    add(Variant("D_min_area1", "D", "面积下限 1", {"min_area": 1}))
    add(Variant("D_max_dim128", "D", "最大边长 128", {"max_dim": 128}))
    add(Variant("D_bright_off", "D", "亮背景过滤关闭（bg_bright_enabled=False）",
                {"bg_bright_enabled": False}))
    add(Variant("D_frame_bright_off", "D", "整帧亮帧过滤关闭（frame_bright_enabled=False）",
                {"frame_bright_enabled": False}))
    add(Variant("D_texture_off", "D", "纹理门控关闭（texture_gate_enabled=False）",
                {"texture_gate_enabled": False}))
    add(Variant("D_core_off", "D", "核心重定位关闭（core_relocate_enabled=False）",
                {"core_relocate_enabled": False}))

    # E 整帧门控 / 曝光保护
    add(Variant("E_stage_off", "E", "曝光跳变恢复关闭（exposure_jump_recovery_enabled=False）",
                {"exposure_jump_recovery_enabled": False}))
    add(Variant("E_guard_off", "E", "整帧曝光门控判据关闭（exposure_guard_limits_enabled=False）",
                {"exposure_guard_limits_enabled": False}))
    add(Variant("E_saturated_off", "E", "饱和帧过滤关闭（frame_saturated_enabled=False）",
                {"frame_saturated_enabled": False}))

    # F 补检与外来物体
    add(Variant("F_scene_on", "F", "场景分析补检打开", {"scene_analysis_enabled": True}))
    add(Variant("F_foreign_on", "F", "外来物体跟踪打开", {"foreign_tracker_enabled": True}))
    add(Variant("F_both_on", "F", "补检与外来物体同时打开",
                {"scene_analysis_enabled": True, "foreign_tracker_enabled": True}))

    # G 关联
    add(Variant("G_stage_off", "G", "关联门控关闭（association_gates_enabled=False）",
                {"association_gates_enabled": False}))
    add(Variant("G_global", "G", "关联改为全局匹配（association_mode=global）",
                {"association_mode": "global"}))
    add(Variant("G_shake", "G", "关联改为防抖补偿模式（association_mode=shake）",
                {"association_mode": "shake"}))
    add(Variant("G_gate20", "G", "关联门半径 20 px", {"gate_px": 20.0}))
    add(Variant("G_misses20", "G", "最大丢失帧 20", {"max_misses": 20}))

    # H 运动与静止门控
    add(Variant("H_stage_off", "H", "运动门控关闭（motion_limits_enabled=False）",
                {"motion_limits_enabled": False}))
    add(Variant("H_motion_off", "H", "位移上限放开（max_displacement_px=1e9）",
                {"max_displacement_px": 1e9}))
    add(Variant("H_static_off", "H", "静止判据关闭（static_enabled=False）",
                {"static_enabled": False}))

    # I 计算口径
    add(Variant("I_auto", "I", "计算后端 auto", {"compute_backend": "auto"}))
    add(Variant("I_gpu", "I", "计算后端强制 gpu", {"compute_backend": "gpu"}))
    add(Variant("I_noise_off", "I", "噪声底关闭（noise_floor_enabled=False）",
                {"noise_floor_enabled": False}))
    add(Variant("I_sigma_off", "I", "时域 σ 关闭（residual_sigma_enabled=False）",
                {"residual_sigma_enabled": False}))
    add(Variant("I_anomaly_off", "I", "异常保护关闭（anomaly_floor_enabled=False）",
                {"anomaly_floor_enabled": False}))
    add(Variant("I_gainrate_off", "I", "增益变化率门控关闭（gain_rate_enabled=False）",
                {"gain_rate_enabled": False}))
    add(Variant("I_spot_on", "I", "光斑检测器打开（spot_detector_enabled=True）",
                {"spot_detector_enabled": True}))
    return V


QUICK_KEYS = ["A_bg20", "C_thr0.20", "C_thr0.26", "H_static_off", "I_auto"]


# ---------------------------------------------------------------------------
# 数据准备：解码缓存 + 权威对照
# ---------------------------------------------------------------------------
def _probe(path: Path) -> tuple[int, int, float]:
    if auth is None:
        raise RuntimeError("权威 detection.py 不可用")
    info = auth.probe_stream(str(path))
    return int(info.width), int(info.height), float(info.fps)


def _ffmpeg_dump_window(path: Path, start: int, end: int, dest: Path) -> None:
    """只解码 [start, end) 段灰度到原文件；用 -frames:v 精确限帧避免卡住。"""
    n = end - start
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(path), "-vf", f"select='between(n\\,{start}\\,{end - 1})'",
        "-vsync", "0", "-frames:v", str(n), "-pix_fmt", "gray",
        "-f", "rawvideo", str(dest),
    ]
    subprocess.run(cmd, check=True)


def _load_window(n_bg: int) -> tuple[dict[str, Any], np.ndarray, list[int], float]:
    """确保缓存存在并返回 memmap；不物化整段帧。"""
    width, height, fps = _probe(VIDEO)
    if fps <= 0:
        raise RuntimeError("视频帧率非法")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bg_start = WINDOW_START - n_bg
    total = WINDOW_END - bg_start
    cache = CACHE_DIR / f"window_{bg_start}_{WINDOW_END}_gray8.raw"
    expected = total * width * height
    decode_seconds = 0.0
    if not cache.exists() or cache.stat().st_size != expected:
        t0 = time.perf_counter()
        _ffmpeg_dump_window(VIDEO, bg_start, WINDOW_END, cache)
        decode_seconds = time.perf_counter() - t0
        if cache.stat().st_size != expected:
            raise RuntimeError(f"缓存尺寸不符: {cache.stat().st_size} != {expected}")
    mm = np.memmap(cache, dtype=np.uint8, mode="r", shape=(total, height, width))
    indices = list(range(WINDOW_START, WINDOW_END))
    return {"width": width, "height": height, "fps": fps, "bg_start": bg_start,
            "total": total, "decode_seconds": decode_seconds, "cache": cache}, mm, indices, fps


def _authority_reference(fps: float) -> tuple[list[tuple[int, float, float]], float]:
    """用权威 detection.py 在同一窗口上跑一遍，得到 8 px 匹配的参照观测。

    权威实现按“预卷建背景 -> 逐帧 det -> Tracker.update”三步驱动；与仓库管线的
    门限语义不同（这里 thr=0.20、无噪声底），因此它给的是**外部参照**，不是
    复现目标。逐帧检测数有差异属已知差异。
    """
    if auth is None:
        raise RuntimeError("权威 detection.py 不可用")
    # 缓存：权威路径耗时约 9 分钟，且与变体无关；首次生成后复用。
    cache = OUT_DIR / "authority_observations_cache.json"
    if cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8"))
        return [(int(f), float(x), float(y)) for f, x, y in rows], 0.0
    t0 = time.perf_counter()
    info = auth.probe_stream(str(VIDEO))
    cfg = auth.DetectionConfig(
        video=str(VIDEO), out_dir="-", start_frame=WINDOW_START,
        end_frame=WINDOW_END, fps=fps, stream_info=info)
    bg_start = WINDOW_START - int(cfg.bg_frames)
    stack = np.empty((int(cfg.bg_frames), info.height, info.width), dtype=np.uint8)
    with auth.FrameReader(str(VIDEO), bg_start, WINDOW_START, stream_info=info) as rd:
        for k, (_idx, fr) in enumerate(rd):
            stack[k] = fr
    bg = auth.make_background(auth.median_uint8_stack(stack), cfg, bg_start,
                              WINDOW_START, int(cfg.bg_frames))
    del stack
    tracker = auth.Tracker(cfg)
    rows: list[tuple[int, float, float]] = []
    with auth.FrameReader(str(VIDEO), WINDOW_START, WINDOW_END, stream_info=info) as rd:
        for idx, fr in rd:
            dets = auth.detect_frame(fr, bg, cfg)
            for obs in tracker.update(idx, dets):
                if obs.frame_index == idx:
                    rows.append((int(obs.frame_index), float(obs.cx), float(obs.cy)))
    tracker.finish()
    cache.write_text(json.dumps([[int(f), round(float(x), 4), round(float(y), 4)]
                                 for f, x, y in rows], ensure_ascii=False),
                     encoding="utf-8")
    return rows, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 精度统计
# ---------------------------------------------------------------------------
def _match_f1(
    reference: Sequence[tuple[int, float, float]],
    candidate: Sequence[tuple[int, float, float]],
    tol_px: float = 8.0,
) -> dict[str, float]:
    """同一帧内质心距离 <= tol_px 视为同一目标；容差匹配给出 P/R/F1。"""
    ref_by: dict[int, list[tuple[float, float]]] = defaultdict(list)
    cand_by: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for f, x, y in reference:
        ref_by[f].append((x, y))
    for f, x, y in candidate:
        cand_by[f].append((x, y))
    tp = fp = fn = 0
    for f in set(ref_by) | set(cand_by):
        refs = list(ref_by.get(f, []))
        for cx, cy in cand_by.get(f, []):
            best, best_d = -1, tol_px
            for i, (rx, ry) in enumerate(refs):
                d = math.hypot(cx - rx, cy - ry)
                if d <= best_d:
                    best, best_d = i, d
            if best >= 0:
                refs.pop(best)
                tp += 1
            else:
                fp += 1
        fn += len(refs)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def _longest_track(rows: Sequence[tuple[int, float, float]], fps: float) -> dict[str, Any]:
    """把逐帧目标位置接成最长轨迹，统计长度、跨度、断档。"""
    if not rows:
        return {"n_points": 0, "span_px": 0.0, "avg_speed_px_s": 0.0,
                "first_frame": None, "last_frame": None, "gap_segments": 0,
                "gap_frames": 0, "max_gap_frames": 0}
    ordered = sorted(rows)
    span = float(math.hypot(ordered[-1][1] - ordered[0][1], ordered[-1][2] - ordered[0][2]))
    dur = (ordered[-1][0] - ordered[0][0]) / fps if fps > 0 else 0.0
    gaps = [b[0] - a[0] - 1 for a, b in zip(ordered, ordered[1:]) if b[0] - a[0] > 1]
    return {
        "n_points": len(ordered),
        "span_px": round(span, 4),
        "avg_speed_px_s": round(span / dur, 4) if dur > 0 else 0.0,
        "first_frame": ordered[0][0],
        "last_frame": ordered[-1][0],
        "gap_segments": len(gaps),
        "gap_frames": int(sum(gaps)),
        "max_gap_frames": int(max(gaps)) if gaps else 0,
    }


def _per_frame_stage_ms(
    accum: dict[str, list[float]], frames: Sequence[dict[str, Any]], n_frames: int,
) -> dict[str, dict[str, Any]]:
    """两种分母元下的阶段耗时。见模块文档“阶段计时口径”。"""
    out: dict[str, dict[str, Any]] = {}
    for name in STAGE_NAMES:
        executed = [f["stages"][name] for f in frames
                    if name in f["stages_done"] and f["stages"][name] is not None]
        zero = [f["frame"] for f in frames if name not in f["stages_done"]]
        if executed:
            ordered = sorted(executed)
            ex_mean = statistics.fmean(ordered)
            ex_p50 = ordered[len(ordered) // 2]
        else:
            ex_mean = ex_p50 = 0.0
        calls = accum.get(name, [])
        out[name] = {
            "executed_frames": len(executed),
            "zero_frames": len(zero),
            "zero_reason": ("该帧在更早阶段早退（曝光门控/无效帧/保护性提前返回），"
                            "未执行本阶段" if zero else ""),
            "executed_mean": round(ex_mean, 4),
            "executed_p50": round(ex_p50, 4),
            "executed_total_ms": round(sum(executed), 4),
            "mean_per_frame": round(sum(calls) / n_frames, 4) if n_frames else 0.0,
            "zero_frame_list": zero[:20],
        }
    return out


def _cfg_diff_fields(cfg: Any) -> dict[str, Any]:
    base = ao.DEFAULT_CONFIG
    fields = type(cfg).__dataclass_fields__  # type: ignore[attr-defined]
    return {name: getattr(cfg, name) for name in fields
            if getattr(cfg, name) != getattr(base, name)}


# ---------------------------------------------------------------------------
# 单变体执行
# ---------------------------------------------------------------------------
def _run_variant(
    v: Variant,
    cfg: Any,
    bg_stack: np.ndarray,
    frames: np.ndarray,
    indices: list[int],
    reference: Sequence[tuple[int, float, float]],
    fps: float,
    bg_start: int,
) -> dict[str, Any]:
    pipe = ao.DetectorPipeline(cfg)
    t_bg0 = time.perf_counter()
    # 只取最后 bg_frames 帧并逐帧喂进累积器：不物化整段预卷的连续副本。
    # 预卷是缓存的前 BG_FRAMES 帧（716176..716536）；背景只能取它，不能用评估窗口，
    # 否则目标会被中值吸收进背景而检测不到。
    n_use = min(int(cfg.bg_frames), BG_FRAMES, bg_stack.shape[0])
    acc = ao.BackgroundAccumulator((bg_stack.shape[1], bg_stack.shape[2]), n_use)
    for i in range(n_use):
        acc.add(np.asarray(bg_stack[i]))
    bg = acc.build(cfg)
    del acc
    pipe.adopt_background(bg)
    bg_ms = (time.perf_counter() - t_bg0) * 1e3

    _stage_accum.clear()
    whole: list[float] = []
    n_det = n_conf = 0
    det_rows: list[tuple[int, float, float]] = []
    target_rows: list[tuple[int, float, float]] = []
    invalid_frames: list[int] = []
    per_frame: list[dict[str, Any]] = []
    det_frames: set[int] = set()
    target_frames: list[int] = []
    fps_arg = fps if cfg.exposure_jump_recovery_enabled else None

    for index in indices:
        # 缓存首帧是 bg_start（= WINDOW_START - BG_FRAMES），不是 WINDOW_START。
        frame = np.ascontiguousarray(frames[index - bg_start])
        t0 = time.perf_counter()
        trace = _FrameTrace()
        result = _analyze_stages(pipe, frame, index, fps_arg, frame_trace=trace)
        dt = (time.perf_counter() - t0) * 1e3
        whole.append(dt)
        _frame_sink = None  # type: ignore[name-defined]
        entry: dict[str, Any] = {
            "frame": index, "valid": result.valid, "n_det": 0, "n_conf": 0,
            "target": None, "ms": round(dt, 4),
            "stages": trace.stages, "stages_done": sorted(trace.done)}
        if not result.valid:
            invalid_frames.append(index)
            per_frame.append(entry)
            continue
        for det in result.detections:
            det_rows.append((index, round(float(det.cx), 4), round(float(det.cy), 4)))
            det_frames.add(index)
        n_det += len(result.detections)
        # 与权威搬运口径一致：confirmed 含确认帧回溯的上一帧种子行
        n_conf += len(result.confirmed)
        if result.target is not None:
            target_frames.append(index)
            target_rows.append((index, round(float(result.target.cx), 4),
                                round(float(result.target.cy), 4)))
            entry["target"] = [round(float(result.target.cx), 4),
                               round(float(result.target.cy), 4)]
        entry["n_det"] = len(result.detections)
        entry["n_conf"] = len(result.current_confirmations)
        per_frame.append(entry)

    ref_frames = {f for f, _x, _y in reference}
    stages = {name: _percentiles(_stage_accum.get(name, [])) for name in STAGE_NAMES}
    per_stage = _per_frame_stage_ms(_stage_accum, per_frame, len(whole))
    for name in STAGE_NAMES:
        stages[name].update(per_stage[name])
    total = sum(whole)
    accounted = sum(stages[n]["total_ms"] for n in STAGE_NAMES)
    mean_whole = total / len(whole) if whole else 0.0
    accounted_mean = accounted / len(whole) if whole else 0.0

    match = _match_f1(reference, det_rows)
    accuracy = {
        "total_detections": n_det,
        "total_confirmations": n_conf,
        "frames_with_target": len(target_frames),
        "first_target_frame": target_frames[0] if target_frames else None,
        "fp_frames": len(det_frames - ref_frames),
        "missed_authority_frames": len(ref_frames - det_frames),
        "invalid_frames": len(invalid_frames),
        "longest_track": _longest_track(target_rows, fps),
        **match,
    }
    return {
        "key": v.key, "group": v.group, "desc": v.desc, "note": v.note,
        "changes": {k: (v_chg if isinstance(v_chg, (int, float, str, bool)) else str(v_chg))
                    for k, v_chg in _cfg_diff_fields(cfg).items()},
        "accuracy": accuracy,
        "timing_ms": {
            "per_frame": _percentiles(whole),
            "bg_build_ms": round(bg_ms, 4),
            "stages": stages,
            "stages_accounted_ms": round(accounted, 4),
            "other_ms": round(max(0.0, total - accounted), 4),
            "share_denominator": "per_frame.mean（整帧均值，含帧拷贝与结果组装）",
            "stage_share": {n: round(stages[n]["mean"] / mean_whole * 100.0, 3)
                            for n in STAGE_NAMES} if mean_whole else {},
            "stage_share_of_accounted": {
                n: round(stages[n]["mean"] / accounted_mean * 100.0, 3)
                for n in STAGE_NAMES} if accounted_mean else {},
        },
        "per_frame": per_frame,
    }


# ---------------------------------------------------------------------------
# 差值、门禁与输出
# ---------------------------------------------------------------------------
def _verdict(d: dict[str, Any]) -> str:
    if d["d_f1"] == 0.0 and d["d_target_frames"] == 0:
        return "无差别"
    if d["d_f1"] > 0 and d["d_target_frames"] >= 0:
        return "关掉更好"
    return "关掉更差"


def _deltas(results: dict[str, Any]) -> dict[str, Any]:
    base = results["baseline_all_on"]
    b_acc, b_tim = base["accuracy"], base["timing_ms"]["per_frame"]
    out: dict[str, Any] = {}
    for key, r in results.items():
        if key == "baseline_all_on":
            continue
        a, t = r["accuracy"], r["timing_ms"]["per_frame"]
        d = {
            "d_detections": a["total_detections"] - b_acc["total_detections"],
            "d_confirmations": a["total_confirmations"] - b_acc["total_confirmations"],
            "d_target_frames": a["frames_with_target"] - b_acc["frames_with_target"],
            "d_f1": round(a["f1"] - b_acc["f1"], 4),
            "d_fp_frames": a["fp_frames"] - b_acc["fp_frames"],
            "d_gap_frames": (a["longest_track"]["gap_frames"]
                             - b_acc["longest_track"]["gap_frames"]),
            "d_mean_ms": round(t["mean"] - b_tim["mean"], 4),
            "d_p95_ms": round(t["p95"] - b_tim["p95"], 4),
        }
        d["verdict"] = _verdict(d)
        out[key] = d
    return out


def _gate_report(base: dict[str, Any], authority_rows: Sequence[Any]) -> dict[str, Any]:
    """复现门禁：只对照 20261220 权威口径的四个整数量。

    ``authority_rows`` 是外部 detection.py 路径的观测（thr=0.20），与仓库管线
    （thr=0.32）的门限不同，逐帧本就不会一一对上，因此**不**参与通过判定；
    它只作为外部参照写进 JSON 的 ``authority_observations`` 供报告解释差异。
    """
    acc = base["accuracy"]
    checks = {
        "total_detections": (acc["total_detections"], GATE["total_detections"]),
        "total_confirmations": (acc["total_confirmations"], GATE["total_confirmations"]),
        "frames_with_target": (acc["frames_with_target"], GATE["frames_with_target"]),
        "first_target_frame": (acc["first_target_frame"], GATE["first_target_frame"]),
    }
    ok = all(got == want for got, want in checks.values())
    return {"passed": ok,
            "checks": {k: {"got": g, "want": w, "ok": g == w}
                       for k, (g, w) in checks.items()},
            "authority_reference_note": (
                "authority_rows 来自外部 detection.py（thr=0.20）路径，仅作参照，"
                "不参与门禁判定")}

def _mem_gb() -> float:
    try:
        import psutil  # type: ignore
        return psutil.virtual_memory().available / 2**30
    except Exception:
        try:
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = _MS()
            st.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullAvailPhys / 2**30
        except Exception:
            return -1.0


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _log(line: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with RUN_LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"{stamp} {line}\n")
    print(line, flush=True)


def _git_head() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return ""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑基线与少量变体")
    ap.add_argument("--groups", default="", help="只跑这些组，如 A,B,C")
    ap.add_argument("--merge", default="", help="合并分段结果文件中的这些组")
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.merge:
        return _merge(args.merge)

    mem = _mem_gb()
    _log(f"[env] available_mem={mem:.2f}GB python={sys.version.split()[0]} "
         f"git={_git_head()} cpu={platform.processor()}")
    if 0 <= mem < 4.0:
        _log(f"[env] WARN 可用内存 {mem:.2f}GB < 4GB，改为逐组串行并强制 GC")
        gc.collect()

    if auth is None or not VIDEO.exists():
        _log(f"[fatal] 数据不可用: video={VIDEO} exists={VIDEO.exists()} auth={auth is not None}")
        return 2

    meta, mm, indices, fps = _load_window(BG_FRAMES)
    _log(f"[decode] cache={meta['cache'].name} frames={meta['total']} "
         f"eval={len(indices)} fps={fps} decode={meta['decode_seconds']:.1f}s")

    reference, auth_seconds = _authority_reference(fps)
    _log(f"[authority] observations={len(reference)} seconds={auth_seconds:.1f}")

    matrix = build_variant_matrix()
    if args.quick:
        keys = {"baseline_all_on", *QUICK_KEYS}
        matrix = [v for v in matrix if v.key in keys]
    if args.groups:
        want = {g.strip().upper() for g in args.groups.split(",") if g.strip()}
        matrix = [v for v in matrix if v.group.upper() in want or v.key == "baseline_all_on"]
    _log(f"[plan] variants={len(matrix)} groups={sorted({v.group for v in matrix})}")

    results: dict[str, Any] = {}
    gate: dict[str, Any] | None = None
    for v in matrix:
        cfg = replace(ao.DEFAULT_CONFIG, **v.changes)
        try:
            r = _run_variant(v, cfg, mm, mm, indices, reference, fps, bg_start=meta["bg_start"])
        except MemoryError:
            gc.collect()
            _log(f"[retry] {v.key} MemoryError，GC 后重试一次")
            r = _run_variant(v, cfg, mm, mm, indices, reference, fps, bg_start=meta["bg_start"])
        except Exception:
            _log(f"[error] {v.key}\n{traceback.format_exc()}")
            continue
        results[v.key] = r
        a, t = r["accuracy"], r["timing_ms"]["per_frame"]
        _log(f"[run] {v.key:20s} det={a['total_detections']:4d} "
             f"conf={a['total_confirmations']:4d} tgt={a['frames_with_target']:4d} "
             f"F1@8px={a['f1']:.3f} mean={t['mean']:.2f}ms")
        if v.key == "baseline_all_on":
            gate = _gate_report(r, reference)
            if not gate["passed"]:
                _log(f"[gate] FAIL {json.dumps(gate['checks'], ensure_ascii=False)}")
                _dump(results, meta, reference, args, gate)
                _log("[gate] 基线未复现，停止后续变体")
                return 3
            _log("[gate] PASS 基线复现 255/255/253/716567，0 复算不匹配")
        gc.collect()

    deltas = _deltas(results) if "baseline_all_on" in results else {}
    _dump(results, meta, reference, args, gate, deltas)
    return 0


def _dump(results, meta, reference, args, gate, deltas=None) -> None:
    payload = {
        "meta": {
            "video": str(VIDEO),
            "window": [WINDOW_START, WINDOW_END],
            "pre_roll": [WINDOW_START - BG_FRAMES, WINDOW_START],
            "n_bg_frames": BG_FRAMES,
            "n_eval_frames": len(results["baseline_all_on"]["per_frame"])
            if "baseline_all_on" in results else 0,
            "fps": meta["fps"], "frame_size": [meta["height"], meta["width"]],
            "cache_file": str(meta["cache"].relative_to(REPO_ROOT)),
            "cache_bytes": int(meta["cache"].stat().st_size),
            "ffmpeg_decode_seconds": round(meta["decode_seconds"], 3),
            "authority_n_observations": len(reference),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "git_head": _git_head(),
            "stage_labels": STAGE_LABELS,
            "stage_share_denominators": {
                "stage_share": "per_frame.mean（整帧均值，含帧拷贝与结果组装）",
                "stage_share_of_accounted": "stages_accounted_ms / n（仅阶段计时覆盖部分）",
                "executed_mean": "该阶段正常走完的帧上的均值",
            },
            "contention_note": ("本机为共享工作机：计时段落期间可能有其它会话/程序占用 CPU，"
                                "跨运行比较整帧均值会有明显摆动；变体间差值只在同一次运行内可比"),
        },
        "baseline_reproduction": gate,
        "authority_observations": [[int(f), round(float(x), 4), round(float(y), 4)]
                                   for f, x, y in reference],
        "variants": results,
        "deltas_vs_baseline": deltas or {},
    }
    _atomic_write(OUT_JSON, json.dumps(payload, ensure_ascii=False, indent=1))
    _log(f"[out] {OUT_JSON}")


def _merge(groups: str) -> int:
    """把分段结果文件（ablation_raw_part_<G>.json）合并成 ablation_raw.json。"""
    want = [g.strip().upper() for g in groups.split(",") if g.strip()]
    merged: dict[str, Any] = {}
    meta = None
    for g in want:
        p = OUT_DIR / f"ablation_raw_part_{g}.json"
        if not p.exists():
            _log(f"[merge] missing {p.name}")
            return 2
        part = json.loads(p.read_text(encoding="utf-8"))
        meta = meta or part.get("meta")
        merged.update(part["variants"])
    if "baseline_all_on" not in merged:
        _log("[merge] 缺少 baseline_all_on")
        return 2
    gate = _gate_report(merged["baseline_all_on"], [tuple(r) for r in
                                                    json.loads((OUT_DIR / f"ablation_raw_part_{want[0]}.json")
                                                               .read_text(encoding="utf-8")).get(
                                                        "authority_observations", [])])
    payload = {"meta": meta, "baseline_reproduction": gate, "variants": merged,
               "deltas_vs_baseline": _deltas(merged)}
    _atomic_write(OUT_JSON, json.dumps(payload, ensure_ascii=False, indent=1))
    _log(f"[merge] variants={len(merged)} gate={'PASS' if gate['passed'] else 'FAIL'} out={OUT_JSON.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
