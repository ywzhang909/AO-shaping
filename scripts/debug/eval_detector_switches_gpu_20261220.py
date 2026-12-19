#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阈值/增强开关 + utils GPU 算子接入核验（2026-12-20）。

只读权威 AVI 与既有基线 JSON；产物仅写入 data/debug/detector_switches_gpu_20261220/。
用当前 venv 运行：.venv\\Scripts\\python.exe scripts\\debug\\eval_detector_switches_gpu_20261220.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(r"D:\Projects\TIFO\AO-shaping")
LJ_ROOT = Path(r"D:\Projects\laser-mosquito-kill")
AUTH_SCRIPTS = LJ_ROOT / "scripts" / "mosquito_tracking"
VIDEO = LJ_ROOT / "datasets" / "mosquito" / "_2026-12-01_18_23_43_476.avi"
BASELINE = ROOT / "data" / "debug" / "uvc_steady_fix_20261219" / "avi_after_gate2.json"
STATIC_BASELINE = ROOT / "data" / "debug" / "uvc_steady_fix_20261219" / "uvc_after_final.json"
STATIC_DIR = ROOT / "data" / "debug" / "uvc_steady_20261219"
OUT_DIR = ROOT / "data" / "debug" / "detector_switches_gpu_20261220"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTH_SCRIPTS))

import detection as auth  # noqa: E402
from ao_shaping.gui.mosquito_tracker import detector as ao  # noqa: E402

WINDOW_START = 716536
WINDOW_END = 716852
BG_FRAMES = 360


def _safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _safe(v) for k, v in value.items()}
    return value


def _run(tag: str, cfg: ao.DetectionConfig, frames: list[tuple[int, np.ndarray]]) -> dict:
    cfg.validate()
    pipe = ao.DetectorPipeline(cfg)
    pipe.set_background([fr for idx, fr in frames if idx < WINDOW_START])
    details: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for index, frame in frames:
        if index < WINDOW_START:
            continue
        analysis = pipe.analyze(frame, index)
        details.append(
            {
                "frame_index": index,
                "valid": analysis.valid,
                "n_det": len(analysis.detections),
                "n_confirmed": len(analysis.confirmed),
                "target": None if analysis.target is None else analysis.target.as_dict(),
                "detections": [
                    {"cx": det.cx, "cy": det.cy} for det in analysis.detections
                ],
            }
        )
    elapsed = time.perf_counter() - t0
    return {
        "tag": tag,
        "config": {
            "compute_backend": cfg.compute_backend,
            "dynamic_background": cfg.dynamic_background,
            "enhance_contrast": cfg.enhance_contrast,
            "residual_median": cfg.residual_median,
            "residual_blur": cfg.residual_blur,
            "texture_gate_enabled": cfg.texture_gate_enabled,
            "texture_min_ratio": cfg.texture_min_ratio,
            "spot_detector_enabled": cfg.spot_detector_enabled,
            "scene_background_mode": cfg.scene_background_mode,
            "scene_analysis_enabled": cfg.scene_analysis_enabled,
            "association_mode": cfg.association_mode,
            "foreign_tracker_enabled": cfg.foreign_tracker_enabled,
        },
        "summary": {
            "n_frames": len(details),
            "total_detections": sum(d["n_det"] for d in details),
            "total_confirmed": sum(d["n_confirmed"] for d in details),
            "frames_with_detections": sum(1 for d in details if d["n_det"]),
            "frames_with_target": sum(1 for d in details if d["target"] is not None),
            "elapsed_s": round(elapsed, 4),
        },
        "details": details,
    }


def _compare(baseline: dict, result: dict) -> dict:
    base_rows = baseline.get("rows", baseline.get("frames", baseline.get("details", [])))
    b_rows = {r["frame_index"]: r for r in base_rows}
    r_rows = {r["frame_index"]: r for r in result["details"]}
    common = sorted(set(b_rows) & set(r_rows))
    idx_mismatch = sum(
        1 for idx in common if b_rows[idx].get("valid") != r_rows[idx]["valid"]
    )
    det_mismatch = sum(1 for idx in common if b_rows[idx].get("n_det") != r_rows[idx]["n_det"])
    conf_mismatch = sum(
        1
        for idx in common
        if (
            len(b_rows[idx].get("confirmed") or [])
            if b_rows[idx].get("confirmed") is not None
            else b_rows[idx].get("n_conf", b_rows[idx].get("n_confirmed"))
        )
        != r_rows[idx]["n_confirmed"]
    )
    tgt_mismatch = sum(
        1
        for idx in common
        if (b_rows[idx].get("target") is not None) != (r_rows[idx]["target"] is not None)
    )
    max_det_diff = 0.0
    max_tgt_diff = 0.0
    for idx in common:
        bd = b_rows[idx].get("detections") or []
        rd = r_rows[idx]["detections"] or []
        for a, b in zip(bd, rd):
            max_det_diff = max(
                max_det_diff,
                abs(float(a["cx"]) - float(b["cx"])),
                abs(float(a["cy"]) - float(b["cy"])),
            )
        bt, rt = b_rows[idx].get("target"), r_rows[idx]["target"]
        if bt is not None and rt is not None:
            max_tgt_diff = max(
                max_tgt_diff,
                abs(float(bt["cx"]) - float(rt["cx"])),
                abs(float(bt["cy"]) - float(rt["cy"])),
            )
    return {
        "compared_frames": len(common),
        "index_mismatch": idx_mismatch,
        "n_det_mismatch": det_mismatch,
        "n_confirmed_mismatch": conf_mismatch,
        "target_presence_mismatch": tgt_mismatch,
        "max_detection_coord_diff_px": max_det_diff,
        "max_target_coord_diff_px": max_tgt_diff,
        "identical": not any(
            (
                idx_mismatch,
                det_mismatch,
                conf_mismatch,
                tgt_mismatch,
                max_det_diff,
                max_tgt_diff,
            )
        ),
    }


def _static_control() -> dict:
    """静态 UVC 只有抽样 PNG、原始 60 帧未落盘；用现存样本做负对照并核对基线 JSON。"""
    baseline = json.loads(STATIC_BASELINE.read_text(encoding="utf-8"))
    cfg = replace(ao.DEFAULT_CONFIG, dynamic_background=False)
    cfg.validate()
    samples = sorted(STATIC_DIR.glob("idx*_frame_*.png"))
    per_sample: list[dict[str, Any]] = []
    for path in samples:
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        bg = ao.build_background([frame] * max(cfg.bg_min_frames, 20), cfg)
        dets = ao.detect(frame, bg, cfg)
        per_sample.append({"file": path.name, "shape": list(frame.shape), "n_det": len(dets)})
    return {
        "baseline": {
            k: baseline[k]
            for k in (
                "frames_read",
                "eval_frames",
                "total_detections",
                "total_confirmations",
                "frames_with_detection",
                "frames_with_target",
                "invalid_frames",
            )
        },
        "note": "原始 60 帧未落盘，仅能用现存抽样 PNG 复核默认口径不误检；基线 JSON 保持 0 检测。",
        "sample_detections": per_sample,
        "all_samples_zero": all(s["n_det"] == 0 for s in per_sample),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    info = auth.probe_stream(str(VIDEO))
    frames = list(
        auth.iter_window_frames(
            str(VIDEO),
            WINDOW_START - BG_FRAMES,
            WINDOW_END,
            stream_info=info,
        )
    )
    print(f"frames loaded: {len(frames)}", flush=True)

    default_cfg = replace(ao.DEFAULT_CONFIG, dynamic_background=False)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    runs: dict[str, dict] = {}
    branches = {
        "default_cpu": default_cfg,
        "gpu": replace(default_cfg, compute_backend="gpu"),
        "auto": replace(default_cfg, compute_backend="auto"),
        "enhance": replace(default_cfg, enhance_contrast=True),
        "residual_median": replace(default_cfg, residual_median=True),
        "residual_blur": replace(default_cfg, residual_blur=True),
        "texture_gate": replace(default_cfg, texture_gate_enabled=True),
        "spot_detector": replace(default_cfg, spot_detector_enabled=True),
        "scene_mean": replace(default_cfg, scene_background_mode="mean"),
        "scene_analysis": replace(default_cfg, scene_analysis_enabled=True),
        "association_global": replace(default_cfg, association_mode="global"),
        "association_shake": replace(default_cfg, association_mode="shake"),
        "foreign_tracker": replace(default_cfg, foreign_tracker_enabled=True),
        "dynamic_background": replace(default_cfg, dynamic_background=True),
        "all_optional": replace(
            default_cfg,
            compute_backend="gpu",
            enhance_contrast=True,
            texture_gate_enabled=True,
            spot_detector_enabled=True,
            scene_background_mode="mean",
            scene_analysis_enabled=True,
            association_mode="shake",
            foreign_tracker_enabled=True,
        ),
    }
    for tag, cfg in branches.items():
        print(f"run {tag} ...", flush=True)
        runs[tag] = _run(tag, cfg, frames)

    ref = runs["default_cpu"]
    out = {
        "baseline_summary": {
            k: baseline[k]
            for k in (
                "n_frames",
                "total_detections",
                "total_confirmed",
                "frames_with_detections",
                "frames_with_target",
            )
        },
        "default_vs_baseline": _compare(baseline, ref),
        "branch_vs_default": {
            tag: _compare(ref, run) for tag, run in runs.items() if tag != "default_cpu"
        },
        "gpu_operator_timing_s": {
            tag: runs[tag]["summary"]["elapsed_s"] for tag in ("default_cpu", "gpu", "auto")
        },
        "summaries": {tag: run["summary"] for tag, run in runs.items()},
        "configs": {tag: run["config"] for tag, run in runs.items()},
        "static_control": _static_control(),
    }
    (OUT_DIR / "comparison.json").write_text(
        json.dumps(_safe(out), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for tag, run in runs.items():
        (OUT_DIR / f"{tag}.json").write_text(
            json.dumps(_safe(run), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(_safe(out["default_vs_baseline"]), ensure_ascii=False), flush=True)
    for tag, cmp in out["branch_vs_default"].items():
        print(tag, cmp["identical"], cmp["n_det_mismatch"], cmp["target_presence_mismatch"], flush=True)
    print("timing", out["gpu_operator_timing_s"], flush=True)


if __name__ == "__main__":
    main()
