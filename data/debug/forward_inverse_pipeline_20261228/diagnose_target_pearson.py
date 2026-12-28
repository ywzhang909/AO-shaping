# -*- coding: utf-8 -*-
"""诊断旧入口 fbf53b1f 的 target_pearson 负值来源（只读，不改旧产物）。

区分三个候选原因：
1. 指标/窗口布置：零级层位于采样窗左缘 (1272.9, 1164.1)，70% 能量如何分布；
2. 归一化/裁剪：target_metrics 未 clamp，inversion_loss 对 cal clamp_min(0)；
3. 反演质量：去掉零级层/屏蔽零级圆盘后前向主瓣对目标的匹配程度。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "data/debug/forward_inverse_ready_20261228"
for p in (str(ROOT), str(ROOT / "src"), str(OLD)):
    if p not in sys.path:
        sys.path.insert(0, p)

import frozen_inverse_ready_20261228 as old  # noqa: E402


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / denom) if denom > 0 else 0.0


def summarize(arr: np.ndarray, mask: np.ndarray, xy: np.ndarray, zero_mask: np.ndarray) -> dict:
    total = float(arr.sum())
    peak_i = int(np.argmax(arr))
    py, px = np.unravel_index(peak_i, arr.shape)
    outside = ~mask & ~zero_mask
    w = arr * mask
    if w.sum() > 0:
        cx = float((xy[..., 0] * w).sum() / w.sum())
        cy = float((xy[..., 1] * w).sum() / w.sum())
    else:
        cx = cy = float("nan")
    return {
        "pearson_full_window": pearson(arr, mask.astype(np.float64)),
        "pearson_excl_zero_disc": pearson(
            np.where(zero_mask, 0.0, arr), np.where(zero_mask, 0.0, mask.astype(np.float64))
        ),
        "pearson_inside_target_only_metric": pearson(
            np.where(~mask, 0.0, arr), mask.astype(np.float64)
        ),
        "sum": total,
        "max": float(arr.max()),
        "max_xy": [float(xy[py, px, 0]), float(xy[py, px, 1])],
        "energy_frac_target": float(w.sum() / total) if total > 0 else 0.0,
        "energy_frac_zero_disc": float((arr * zero_mask).sum() / total) if total > 0 else 0.0,
        "energy_frac_outside": float((arr * outside).sum() / total) if total > 0 else 0.0,
        "mean_target": float(arr[mask].mean()),
        "mean_outside": float(arr[outside].mean()),
        "min": float(arr.min()),
        "frac_negative": float((arr < 0).mean()),
        "centroid_target_weighted_xy": [cx, cy],
    }


def main() -> int:
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    out = ROOT / "data/debug/forward_inverse_pipeline_20261228/evidence/old_entry_diagnosis.json"
    forward, zero, xy, meta, affine = old.build_chain(device)
    zero_pattern = zero.pattern(xy, old.EXPOSURE_MS)
    equiv_radius = old.EQUIV_RADIUS if hasattr(old, "EQUIV_RADIUS") else 40.0
    zero_cx, zero_cy = zero.center_xy_ccd
    zero_mask = (xy[..., 0] - zero_cx) ** 2 + (xy[..., 1] - zero_cy) ** 2 <= 40.0 ** 2
    window_center = np.array([1654.8, 1107.1])
    report: dict = {
        "device": device,
        "checkpoint_sha256": meta["sha256"],
        "affine": affine,
        "window": {
            "xy_x_range": [float(xy[..., 0].min()), float(xy[..., 0].max())],
            "xy_y_range": [float(xy[..., 1].min()), float(xy[..., 1].max())],
            "zero_center_xy": [zero_cx, zero_cy],
            "zero_to_window_left_px": float(zero_cx - xy[..., 0].min()),
            "zero_to_window_bottom_px": float(xy[..., 1].min() - zero_cy),
        },
        "targets": {},
    }
    manifest = json.loads((OLD / "phases/manifest.json").read_text(encoding="utf-8"))
    for name in ("rectangle", "annular", "pentagon"):
        spec = manifest["targets"][name]["spec"]
        target = old.sample_target_mask(xy, spec)
        mask = target > 0.5
        # 控制网格盘回放（旧盘）
        grid = np.load(OLD / f"phases/{name}_inverted_grid.npy")
        theta = torch.as_tensor(grid.astype(np.float32), device=forward.device)
        with torch.no_grad():
            cal_t, raw_t = old.predict_calibrated(forward, zero, affine, theta, xy)
            fwd_t = forward.predict(theta, exposure_ms=old.EXPOSURE_MS)
            if fwd_t.ndim == 3:
                fwd_t = fwd_t[0]
        cal = cal_t.detach().cpu().numpy().astype(np.float64)
        raw = raw_t.detach().cpu().numpy().astype(np.float64)
        fwd_raw = fwd_t.detach().cpu().numpy().astype(np.float64)
        zero_cal = zero_pattern * affine["scale"] + 0.0
        cal_nz = fwd_raw * affine["scale"] + affine["offset"]
        cal_clamped = np.clip(cal, 0.0, None)
        nz_mask = np.where(zero_mask, 0.0, mask.astype(np.float64))
        cal_noz = np.where(zero_mask, 0.0, cal)
        tgt_sum = float(target.sum())
        report["targets"][name] = {
            "target_cells": int(mask.sum()),
            "target_sum_float": tgt_sum,
            "target_bbox_ccd": {
                "x": [float(xy[..., 0][mask].min()), float(xy[..., 0][mask].max())],
                "y": [float(xy[..., 1][mask].min()), float(xy[..., 1][mask].max())],
            },
            "phase_grid": {
                "max_abs_rad": float(np.max(np.abs(grid))),
                "nonzero_frac": float((np.abs(grid) > 1e-6).mean()),
                "rms_rad": float(np.sqrt(np.mean(grid ** 2))),
            },
            "old_metrics_calibrated": old.target_metrics(cal, target),
            "old_metrics_calibrated_clamped": old.target_metrics(cal_clamped, target),
            "calibrated": summarize(cal, mask, xy, zero_mask),
            "calibrated_no_zero_disc": summarize(cal_noz, mask, xy, zero_mask),
            "raw_total": summarize(raw, mask, xy, zero_mask),
            "forward_only_calibrated": summarize(cal_nz, mask, xy, zero_mask),
            "zero_layer_calibrated": summarize(zero_cal, mask, xy, zero_mask),
            "loss_components_old": {},
        }
        p = torch.as_tensor(cal, dtype=torch.float32, device=forward.device).clamp_min(0.0)
        t_t = torch.as_tensor(target, dtype=torch.float32, device=forward.device)
        p_norm = p / (p.sum() + 1e-12)
        t_norm = t_t / (t_t.sum() + 1e-12)
        l2 = float((((p_norm - t_norm) ** 2).sum() * t_t.numel()).item())
        pear = old.target_metrics(cal_clamped, target)["target_pearson"]
        report["targets"][name]["loss_components_old"] = {
            "clamped_pearson": pear,
            "l2": l2,
            "1_minus_pear_plus_l2": 1.0 - pear + l2,
            "unclamped_pearson_metrics": old.target_metrics(cal, target)["target_pearson"],
        }
        print(name, json.dumps(report["targets"][name]["calibrated"], ensure_ascii=False))
        print(name, "loss", report["targets"][name]["loss_components_old"])
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
