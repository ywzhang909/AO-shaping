"""离线复算 #267 y 轴半平面加密采集与 12-15 对照的拟合诊断。

不接触 SLM/CCD/激光、不请求 bench.lock，只读取 ``data/capture`` 下已保存的
原始帧、参考帧与侧车 JSON。通过 importlib 按路径加载冻结脚本
``scripts/slm/hwverify_halfplane_20261214.py``，复用其 ``S2B1._first_order_peak``
与 ``S2B1._window_energy`` 的原始能量提取，以及 ``seg_fraction``、
``fit_pupil_profile``、``analyze_axis``、``evaluate_criteria`` 的拟合与判据；
只把模块内 ``SWEEP_Y`` 赋值为 (420, 1190, 3) 以标识本次复算网格，不改任何
冻结门限、不改冻结脚本文件、不改既有采集裁决。

输出目录：``data/debug/target_phase_next_capture_20261216/fit_diagnosis/``
（JSON 数值与 PNG 图；仅为离线诊断，不改变冻结采集结果）。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FROZEN_PATH = ROOT / "scripts" / "slm" / "hwverify_halfplane_20261214.py"
DENSE_DIR = ROOT / "data" / "capture" / "halfplane_boundary_20261216_y_dense1"
CONTROL_DIR = ROOT / "data" / "capture" / "halfplane_boundary_20261215_y"
DEFAULT_OUT = (
    ROOT / "data" / "debug" / "target_phase_next_capture_20261216" / "fit_diagnosis"
)
DENSE_SWEEP_Y = (420.0, 1190.0, 3.0)
CONTROL_SWEEP_Y = (420.0, 1190.0, 15.0)
OFFSETS_PX = (0, 3, 6, 9, 12)
REGION_DEFS = {
    "plateau_420_700": {"lo": 420.0, "hi": 700.0, "lo_inclusive": True, "hi_inclusive": True},
    "transition_824p5_1050": {
        "lo": 824.5,
        "hi": 1050.0,
        "lo_inclusive": True,
        "hi_inclusive": True,
    },
    "tail_gt_1050": {"lo": 1050.0, "hi": None, "lo_inclusive": False, "hi_inclusive": False},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_json(value: Any) -> Any:
    """把 numpy 类型与非有限浮点转换为可写入标准 JSON 的值。"""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if np.isfinite(f) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(clean_json(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def load_frozen_module() -> ModuleType:
    """按文件路径加载冻结脚本（只读，不修改其文件）。"""
    spec = importlib.util.spec_from_file_location("halfplane_frozen", FROZEN_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载冻结脚本: {FROZEN_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def function_line_span(path: Path, name: str) -> dict[str, Any]:
    """返回源码中顶层 ``def name`` 的起止行号，供 JSON 记录来源。"""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = None
    for i, line in enumerate(lines, 1):
        if line.startswith(f"def {name}("):
            start = i
            break
    if start is None:
        return {"file": str(path), "name": name, "start_line": None, "end_line": None}
    end = len(lines)
    for j in range(start, len(lines)):
        line = lines[j]
        if line and not line[0].isspace() and (
            line.startswith("def ") or line.startswith("class ")
        ):
            end = j
            break
    return {"file": str(path), "name": name, "start_line": start, "end_line": end}


def region_masks(xs: np.ndarray) -> dict[str, np.ndarray]:
    xs = np.asarray(xs, dtype=np.float64)
    masks: dict[str, np.ndarray] = {}
    for name, spec in REGION_DEFS.items():
        lo = spec["lo"]
        hi = spec["hi"]
        m = xs >= lo if spec["lo_inclusive"] else xs > lo
        if hi is not None:
            m = m & (xs <= hi if spec["hi_inclusive"] else xs < hi)
        masks[name] = m
    return masks


def downsample_indices_for_dense(xs: np.ndarray, offset_px: int) -> np.ndarray:
    """在 3 px 加密网格上按给定起点偏移取 15 px 网格（诊断用）。"""
    xs = np.asarray(xs, dtype=np.float64)
    if offset_px not in OFFSETS_PX:
        raise ValueError(f"unsupported offset {offset_px}; expected one of {OFFSETS_PX}")
    if xs.size < 2 or not np.allclose(np.diff(xs), 3.0):
        raise ValueError("downsample only applies to 3 px dense grid")
    start_idx = int(round(offset_px / 3.0))
    return np.arange(start_idx, xs.size, 5, dtype=int)


def _slice_stats(xs: np.ndarray, E: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    x = np.asarray(xs, dtype=np.float64)[mask]
    e = np.asarray(E, dtype=np.float64)[mask]
    n = int(e.size)
    if n == 0:
        return {
            "n_points": 0,
            "y_min_px": None,
            "y_max_px": None,
            "E_mean": None,
            "E_median": None,
            "E_std": None,
            "E_min": None,
            "E_max": None,
            "slope_per_px": None,
            "slope_frac_range_per_px": None,
            "normalized_mean": None,
        }
    e_all = np.asarray(E, dtype=np.float64)
    rng = float(e_all.max() - e_all.min())
    slope = None
    if n >= 2:
        slope = float(np.polyfit(x, e, 1)[0])
    return {
        "n_points": n,
        "y_min_px": float(x.min()),
        "y_max_px": float(x.max()),
        "E_mean": float(e.mean()),
        "E_median": float(np.median(e)),
        "E_std": float(e.std()),
        "E_min": float(e.min()),
        "E_max": float(e.max()),
        "slope_per_px": slope,
        "slope_frac_range_per_px": (slope / rng) if (slope is not None and rng > 0) else None,
        "normalized_mean": (
            float((e.mean() - float(e_all.min())) / rng) if rng > 0 else None
        ),
    }


def region_breakdown(xs: np.ndarray, E: np.ndarray) -> dict[str, Any]:
    masks = region_masks(xs)
    return {name: _slice_stats(xs, E, mask) for name, mask in masks.items()}


def c5b_metrics(module: ModuleType, analyze_res: dict[str, Any]) -> dict[str, Any]:
    """从冻结 analyze_axis 结果提取 C5b 两项及冻结判据结果。"""
    fit = analyze_res.get("fit") or {}
    lin = analyze_res.get("fit_linear") or {}
    conv_q = bool(fit.get("converged", False))
    conv_l = bool(lin.get("converged", False))
    Rq = fit.get("R")
    Rl = lin.get("R")
    cxq = fit.get("cx")
    cxl = lin.get("cx")
    r_abs = None
    r_rel_rlin = None
    r_rel_frozen = None
    cx_abs = None
    if Rq is not None and Rl is not None and np.isfinite(Rq) and np.isfinite(Rl):
        r_abs = float(abs(float(Rq) - float(Rl)))
        if float(Rl) != 0.0:
            r_rel_rlin = 100.0 * r_abs / abs(float(Rl))
        denom = max(abs(float(Rq)), abs(float(Rl)))
        if denom > 0:
            r_rel_frozen = 100.0 * r_abs / denom
    if cxq is not None and cxl is not None and np.isfinite(cxq) and np.isfinite(cxl):
        cx_abs = float(abs(float(cxq) - float(cxl)))
    r_tol_pct = float(module.FIT_STABILITY_R_TOL) * 100.0
    cx_tol_px = float(module.FIT_STABILITY_CX_TOL)
    r_ok_rlin = bool(r_rel_rlin is not None and r_rel_rlin <= r_tol_pct)
    r_ok_frozen = bool(r_rel_frozen is not None and r_rel_frozen <= r_tol_pct)
    cx_ok = bool(cx_abs is not None and cx_abs <= cx_tol_px)
    recomputed = bool(conv_q and conv_l and r_ok_frozen and cx_ok)
    frozen_flag = analyze_res.get("passes", {}).get("C5b_fit_stability")
    return {
        "R_quad": Rq,
        "R_lin": Rl,
        "cx_quad": cxq,
        "cx_lin": cxl,
        "converged_quad": conv_q,
        "converged_lin": conv_l,
        "rms_frac_quad": fit.get("rms_frac"),
        "rms_frac_lin": lin.get("rms_frac"),
        "r_abs_diff_px": r_abs,
        "r_rel_diff_pct_div_Rlin": r_rel_rlin,
        "r_rel_diff_pct_frozen_maxdenom": r_rel_frozen,
        "r_tol_pct_frozen": r_tol_pct,
        "r_ok_div_Rlin": r_ok_rlin,
        "r_ok_frozen_maxdenom": r_ok_frozen,
        "cx_abs_diff_px": cx_abs,
        "cx_tol_px_frozen": cx_tol_px,
        "cx_ok": cx_ok,
        "C5b_fit_stability_from_frozen_analyze": (
            bool(frozen_flag) if frozen_flag is not None else None
        ),
        "c5b_recomputed_consistent_with_frozen_analyze": (
            bool(frozen_flag == recomputed) if frozen_flag is not None else None
        ),
    }


def two_pass_metrics(
    module: ModuleType,
    res1: dict[str, Any],
    res2: dict[str, Any],
) -> dict[str, Any]:
    fit1 = res1.get("fit") or {}
    fit2 = res2.get("fit") or {}
    R1 = fit1.get("R")
    R2 = fit2.get("R")
    cx1 = fit1.get("cx")
    cx2 = fit2.get("cx")
    prior_pair = [float(module.PUPIL_CENTRE_PANEL[0]), float(module.PUPIL_CENTRE_PANEL[1])]
    prior_y = float(module.PUPIL_CENTRE_PANEL[1])
    prior_tol = float(module.CENTRE_PRIOR_TOL)
    R_diff = abs(float(R1) - float(R2)) if (R1 is not None and R2 is not None) else None
    cx_diff = abs(float(cx1) - float(cx2)) if (cx1 is not None and cx2 is not None) else None
    d1 = res1.get("d_star_px")
    d2 = res2.get("d_star_px")
    d_diff = abs(float(d1) - float(d2)) if (d1 is not None and d2 is not None) else None
    cx_mean = 0.5 * (float(cx1) + float(cx2)) if (cx1 is not None and cx2 is not None) else None
    return {
        "R_pass1": R1,
        "R_pass2": R2,
        "R1_over_R2": (float(R1) / float(R2)) if (R1 and R2) else None,
        "R2_over_R1": (float(R2) / float(R1)) if (R1 and R2) else None,
        "R_abs_diff_px": R_diff,
        "R_tol_px": float(module.TWO_PASS_R_TOL),
        "R_ok": bool(R_diff is not None and R_diff <= float(module.TWO_PASS_R_TOL)),
        "cx_pass1": cx1,
        "cx_pass2": cx2,
        "cx_abs_diff_px": cx_diff,
        "cx_diff_pass2_minus_pass1_px": (
            float(cx2) - float(cx1) if (cx1 is not None and cx2 is not None) else None
        ),
        "centre_prior_panel_xy": prior_pair,
        "centre_prior_y_px": prior_y,
        "centre_prior_tol_px": prior_tol,
        "cx1_dev_from_prior_px": abs(float(cx1) - prior_y) if cx1 is not None else None,
        "cx2_dev_from_prior_px": abs(float(cx2) - prior_y) if cx2 is not None else None,
        "cx_mean_px": cx_mean,
        "cx_mean_dev_from_prior_px": abs(cx_mean - prior_y) if cx_mean is not None else None,
        "cx1_prior_ok": (
            bool(abs(float(cx1) - prior_y) <= prior_tol) if cx1 is not None else None
        ),
        "cx2_prior_ok": (
            bool(abs(float(cx2) - prior_y) <= prior_tol) if cx2 is not None else None
        ),
        "d_star_pass1_px": d1,
        "d_star_pass2_px": d2,
        "d_star_diff_px": d_diff,
        "d_star_diff_pass2_minus_pass1_px": (
            float(d2) - float(d1) if (d1 is not None and d2 is not None) else None
        ),
        "d_star_tol_px": float(module.TWO_PASS_DSTAR_TOL),
        "d_star_ok": bool(d_diff is not None and d_diff <= float(module.TWO_PASS_DSTAR_TOL)),
        "dstar_level_frac": float(module.DSTAR_LEVEL_FRAC),
    }


def _crossing_at_fraction(
    module: ModuleType, xs: np.ndarray, E: np.ndarray, frac: float
) -> float | None:
    """Descending-branch crossing of E at e_min + frac*(e_max-e_min).

    Starts from the global maximum so a non-monotone high plateau near the
    left edge cannot turn the 95% crossing into xs[0]. Interpolation itself is
    still delegated to the frozen ``module._crossings`` implementation.
    """
    xs = np.asarray(xs, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    e_min = float(E.min())
    rng = float(E.max() - e_min)
    if rng <= 1e-12:
        return None
    level = e_min + float(frac) * rng
    imax = int(np.argmax(E))
    pos, _ = module._crossings(xs[imax:], E[imax:], level, level)
    return float(pos) if np.isfinite(pos) else None


def section7_coverage(
    module: ModuleType,
    xs: np.ndarray,
    E: np.ndarray,
    pass_no: int,
) -> dict[str, Any]:
    xs = np.asarray(xs, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    emax = float(E.max())
    emin = float(E.min())
    rng = emax - emin
    dstar = module.d_star_position(xs, E, float(module.DSTAR_LEVEL_FRAC))
    x95 = _crossing_at_fraction(module, xs, E, 0.95)
    x50 = _crossing_at_fraction(module, xs, E, 0.50)
    x5 = _crossing_at_fraction(module, xs, E, 0.05)
    masks = region_masks(xs)

    def _count_between(a: float | None, b: float | None) -> int | None:
        if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
            return None
        lo, hi = (a, b) if a <= b else (b, a)
        return int(np.count_nonzero((xs >= lo) & (xs <= hi)))

    n_ge_95_emax = int(np.count_nonzero(E >= 0.95 * emax)) if emax > 0 else None
    n_norm_ge_95 = (
        int(np.count_nonzero(E >= emin + 0.95 * rng)) if rng > 1e-12 else None
    )
    coverage = {
        "pass": pass_no,
        "E_min": emin,
        "E_max": emax,
        "E_range": rng,
        "n_points_total": int(xs.size),
        "region_point_counts": {k: int(v.sum()) for k, v in masks.items()},
        "plateau_region_points": int(masks["plateau_420_700"].sum()),
        "transition_region_points": int(masks["transition_824p5_1050"].sum()),
        "tail_region_points": int(masks["tail_gt_1050"].sum()),
        "high_plateau_points_ge_0p95_Emax": n_ge_95_emax,
        "normalized_ge_0p95_points": n_norm_ge_95,
        "x_95pct_of_range_px": x95,
        "x_50pct_of_range_px": x50,
        "x_5pct_of_range_px": x5,
        "d_star_px": float(dstar) if np.isfinite(dstar) else None,
        "x95_to_x50_span_px": (
            float(x50 - x95) if (x95 is not None and x50 is not None) else None
        ),
        "x50_to_x5_span_px": (
            float(x5 - x50) if (x50 is not None and x5 is not None) else None
        ),
        "points_between_x95_and_x50": _count_between(x95, x50),
        "points_between_x50_and_x5": _count_between(x50, x5),
        "x95_in_plateau_420_700": (
            bool(420.0 <= x95 <= 700.0) if x95 is not None else None
        ),
        "x95_in_transition_824p5_1050": (
            bool(824.5 <= x95 <= 1050.0) if x95 is not None else None
        ),
        "x50_in_transition_824p5_1050": (
            bool(824.5 <= x50 <= 1050.0) if x50 is not None else None
        ),
        "d_star_in_transition_824p5_1050": (
            bool(824.5 <= dstar <= 1050.0) if np.isfinite(dstar) else None
        ),
        "crossing_method": (
            "x_95pct/x_50pct/x_5pct use frozen module._crossings on the branch "
            "starting at global argmax(E), then interpolate at "
            "e_min + frac*(e_max-e_min); d_star_px uses frozen "
            "module.d_star_position on the full curve (same as frozen criteria)."
        ),
    }
    return coverage


def _delta_stats(delta: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    d = delta[mask]
    valid = np.all(np.isfinite(d), axis=1)
    d = d[valid]
    n = int(d.shape[0])
    if n == 0:
        return {
            "n_valid": 0,
            "mean_dx_px": None,
            "mean_dy_px": None,
            "median_dx_px": None,
            "median_dy_px": None,
            "mean_abs_dx_px": None,
            "mean_abs_dy_px": None,
            "median_abs_dx_px": None,
            "median_abs_dy_px": None,
            "rms_dx_px": None,
            "rms_dy_px": None,
            "max_abs_dx_px": None,
            "max_abs_dy_px": None,
        }
    dx = d[:, 0]
    dy = d[:, 1]
    return {
        "n_valid": n,
        "mean_dx_px": float(dx.mean()),
        "mean_dy_px": float(dy.mean()),
        "median_dx_px": float(np.median(dx)),
        "median_dy_px": float(np.median(dy)),
        "mean_abs_dx_px": float(np.abs(dx).mean()),
        "mean_abs_dy_px": float(np.abs(dy).mean()),
        "median_abs_dx_px": float(np.median(np.abs(dx))),
        "median_abs_dy_px": float(np.median(np.abs(dy))),
        "rms_dx_px": float(np.sqrt(np.mean(dx**2))),
        "rms_dy_px": float(np.sqrt(np.mean(dy**2))),
        "max_abs_dx_px": float(np.abs(dx).max()),
        "max_abs_dy_px": float(np.abs(dy).max()),
    }


def drift_energy_metrics(
    xs: np.ndarray,
    E1: np.ndarray,
    E2: np.ndarray,
) -> dict[str, Any]:
    xs = np.asarray(xs, dtype=np.float64)
    E1 = np.asarray(E1, dtype=np.float64)
    E2 = np.asarray(E2, dtype=np.float64)
    masks = region_masks(xs)
    ratio = np.full(E1.shape, np.nan, dtype=np.float64)
    pos = E1 > 0.0
    ratio[pos] = E2[pos] / E1[pos]

    def _one(mask: np.ndarray) -> dict[str, Any]:
        e1 = E1[mask]
        e2 = E2[mask]
        r = ratio[mask]
        rv = r[np.isfinite(r)]
        n = int(e1.size)
        if n == 0:
            return {"n_points": 0}
        return {
            "n_points": n,
            "y_min_px": float(xs[mask].min()),
            "y_max_px": float(xs[mask].max()),
            "E_pass1_mean": float(e1.mean()),
            "E_pass1_median": float(np.median(e1)),
            "E_pass2_mean": float(e2.mean()),
            "E_pass2_median": float(np.median(e2)),
            "E_pass2_minus_pass1_mean": float((e2 - e1).mean()),
            "E_pass2_minus_pass1_median": float(np.median(e2 - e1)),
            "ratio_of_means_pass2_over_pass1": (
                float(e2.mean() / e1.mean()) if e1.mean() != 0 else None
            ),
            "ratio_of_medians_pass2_over_pass1": (
                float(np.median(e2) / np.median(e1)) if np.median(e1) != 0 else None
            ),
            "pointwise_ratio_defined_when_E1_gt_0_n": int(rv.size),
            "pointwise_ratio_mean": float(rv.mean()) if rv.size else None,
            "pointwise_ratio_median": float(np.median(rv)) if rv.size else None,
            "pointwise_ratio_min": float(rv.min()) if rv.size else None,
            "pointwise_ratio_max": float(rv.max()) if rv.size else None,
            "pointwise_ratio_std": float(rv.std()) if rv.size else None,
        }

    out: dict[str, Any] = {name: _one(mask) for name, mask in masks.items()}
    out["overall"] = _one(np.ones(xs.shape, dtype=bool))
    out["note"] = (
        "ratio = E_pass2 / E_pass1 at the same boundary y; pointwise ratios only "
        "reported where E_pass1 > 0 (raw background-subtracted window energy)."
    )
    out["ratio_curve"] = [float(v) if np.isfinite(v) else None for v in ratio]
    return out


def drift_position_metrics(
    xs: np.ndarray,
    diag1: dict[str, Any],
    diag2: dict[str, Any],
    fo1: dict[str, Any],
    fo2: dict[str, Any],
    d1: float | None,
    d2: float | None,
) -> dict[str, Any]:
    xs = np.asarray(xs, dtype=np.float64)
    masks = region_masks(xs)
    all_mask = np.ones(xs.shape, dtype=bool)
    mean_dstar = (
        float(np.nanmean([d1, d2]))
        if (d1 is not None and d2 is not None and np.isfinite(d1) and np.isfinite(d2))
        else None
    )
    ds_idx = int(np.argmin(np.abs(xs - mean_dstar))) if mean_dstar is not None else None
    out: dict[str, Any] = {
        "d_star_drift": {
            "pass1_px": d1,
            "pass2_px": d2,
            "pass2_minus_pass1_px": (
                float(d2) - float(d1) if (d1 is not None and d2 is not None) else None
            ),
            "abs_diff_px": (
                float(abs(float(d2) - float(d1)))
                if (d1 is not None and d2 is not None)
                else None
            ),
        },
        "first_order_peak_cam": {
            "pass1": fo1.get("peak_cam"),
            "pass2": fo2.get("peak_cam"),
            "delta_pass2_minus_pass1": [
                float(fo2["peak_cam"][0]) - float(fo1["peak_cam"][0]),
                float(fo2["peak_cam"][1]) - float(fo1["peak_cam"][1]),
            ],
            "shift_from_zero_cam_pass1": fo1.get("shift_from_zero_cam"),
            "shift_from_zero_cam_pass2": fo2.get("shift_from_zero_cam"),
        },
    }
    coordinate_keys = (
        ("energy_centroid_xy_cam", "centroid_xy_cam"),
        ("window_peak_xy_cam", "window_peak_xy_cam"),
        ("frame_peak_xy_cam", "frame_peak_xy_cam"),
    )
    for out_key, diag_key in coordinate_keys:
        a1 = np.asarray(diag1[diag_key], dtype=np.float64)
        a2 = np.asarray(diag2[diag_key], dtype=np.float64)
        delta = a2 - a1
        entry: dict[str, Any] = {
            "definition": (
                "energy-weighted centroid of max(frame - median(frame), 0) inside the "
                "S2B1 first-order window"
                if diag_key == "centroid_xy_cam"
                else (
                    "argmax of raw frame inside the S2B1 first-order window"
                    if diag_key == "window_peak_xy_cam"
                    else "argmax of raw full frame"
                )
            ),
            "regions": {name: _delta_stats(delta, mask) for name, mask in masks.items()},
            "overall": _delta_stats(delta, all_mask),
        }
        valid = np.all(np.isfinite(delta), axis=1)
        if np.count_nonzero(valid) >= 2:
            xv = xs[valid]
            entry["overall"]["slope_dx_per_panel_px"] = float(
                np.polyfit(xv, delta[valid, 0], 1)[0]
            )
            entry["overall"]["slope_dy_per_panel_px"] = float(
                np.polyfit(xv, delta[valid, 1], 1)[0]
            )
        if ds_idx is not None:
            entry["at_boundary_nearest_mean_d_star"] = {
                "index": ds_idx,
                "y_panel_px": float(xs[ds_idx]),
                "pass1_xy": [float(v) for v in a1[ds_idx]],
                "pass2_xy": [float(v) for v in a2[ds_idx]],
                "delta_pass2_minus_pass1_xy": [float(v) for v in delta[ds_idx]],
            }
        out[out_key] = entry
    return out


def _range_summary(values: list[Any]) -> dict[str, Any]:
    finite = np.asarray(
        [float(v) for v in values if v is not None and np.isfinite(float(v))],
        dtype=np.float64,
    )
    if finite.size == 0:
        return {
            "n_finite": 0,
            "min": None,
            "max": None,
            "span_max_minus_min": None,
            "mean": None,
            "median": None,
        }
    return {
        "n_finite": int(finite.size),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "span_max_minus_min": float(finite.max() - finite.min()),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
    }


def downsample_diagnostic(
    module: ModuleType,
    xs: np.ndarray,
    pass_data_1: dict[str, Any],
    pass_data_2: dict[str, Any],
    ref_info: dict[str, Any],
) -> dict[str, Any]:
    xs = np.asarray(xs, dtype=np.float64)
    offsets_out: dict[str, Any] = {}
    for pass_no, pdata in ((1, pass_data_1), (2, pass_data_2)):
        E = np.asarray(pdata["E"], dtype=np.float64)
        stats = pdata["stats"]
        fo = pdata["first_order"]
        per_offset: dict[str, Any] = {}
        for offset in OFFSETS_PX:
            idx = downsample_indices_for_dense(xs, offset)
            xs_sub = xs[idx]
            E_sub = E[idx]
            stats_sub = [stats[int(i)] for i in idx]
            res = module.analyze_axis("y", xs_sub, E_sub, fo, ref_info, stats_sub)
            c5b = c5b_metrics(module, res)
            per_offset[str(offset)] = {
                "offset_px": offset,
                "n_points": int(xs_sub.size),
                "y_first_px": float(xs_sub[0]),
                "y_last_px": float(xs_sub[-1]),
                "R_quad": res["fit"].get("R"),
                "R_lin": res["fit_linear"].get("R"),
                "cx_quad": res["fit"].get("cx"),
                "cx_lin": res["fit_linear"].get("cx"),
                "rms_frac_quad": res["fit"].get("rms_frac"),
                "rms_frac_lin": res["fit_linear"].get("rms_frac"),
                "converged_quad": res["fit"].get("converged"),
                "converged_lin": res["fit_linear"].get("converged"),
                "fit_quad_reason": res["fit"].get("reason"),
                "fit_lin_reason": res["fit_linear"].get("reason"),
                "r_rel_diff_pct_div_Rlin": c5b["r_rel_diff_pct_div_Rlin"],
                "r_rel_diff_pct_frozen_maxdenom": c5b["r_rel_diff_pct_frozen_maxdenom"],
                "cx_abs_diff_px": c5b["cx_abs_diff_px"],
                "C5b_fit_stability": c5b["C5b_fit_stability_from_frozen_analyze"],
                "C5b_r_ok_frozen": c5b["r_ok_frozen_maxdenom"],
                "C5b_cx_ok": c5b["cx_ok"],
                "d_star_px": res.get("d_star_px"),
                "all_pass": res.get("all_pass"),
                "passes": res.get("passes"),
            }
        keys = list(per_offset.keys())

        def col(
            field: str, per_offset: dict[str, Any], keys: list[str]
        ) -> list[Any]:
            return [per_offset[k].get(field) for k in keys]

        ranges = {
            "R_quad_px": _range_summary(col("R_quad", per_offset, keys)),
            "R_lin_px": _range_summary(col("R_lin", per_offset, keys)),
            "cx_quad_px": _range_summary(col("cx_quad", per_offset, keys)),
            "cx_lin_px": _range_summary(col("cx_lin", per_offset, keys)),
            "r_rel_diff_pct_div_Rlin": _range_summary(
                col("r_rel_diff_pct_div_Rlin", per_offset, keys)
            ),
            "r_rel_diff_pct_frozen_maxdenom": _range_summary(
                col("r_rel_diff_pct_frozen_maxdenom", per_offset, keys)
            ),
            "cx_abs_diff_px": _range_summary(col("cx_abs_diff_px", per_offset, keys)),
            "d_star_px": _range_summary(col("d_star_px", per_offset, keys)),
            "rms_frac_quad": _range_summary(col("rms_frac_quad", per_offset, keys)),
            "rms_frac_lin": _range_summary(col("rms_frac_lin", per_offset, keys)),
        }
        n_c5b_pass = int(sum(1 for k in keys if per_offset[k]["C5b_fit_stability"]))
        n_all_pass = int(sum(1 for k in keys if per_offset[k]["all_pass"]))
        r_quad_span = ranges["R_quad_px"]["span_max_minus_min"]
        r_lin_span = ranges["R_lin_px"]["span_max_minus_min"]
        cx_q_span = ranges["cx_quad_px"]["span_max_minus_min"]
        cx_l_span = ranges["cx_lin_px"]["span_max_minus_min"]
        d_span = ranges["d_star_px"]["span_max_minus_min"]
        r_rel_span = ranges["r_rel_diff_pct_div_Rlin"]["span_max_minus_min"]
        r_rel_max = ranges["r_rel_diff_pct_div_Rlin"]["max"]
        cx_diff_span = ranges["cx_abs_diff_px"]["span_max_minus_min"]
        cx_diff_max = ranges["cx_abs_diff_px"]["max"]
        threshold_relations = {
            "offsets_missing_R_quad": [
                int(k) for k in keys if per_offset[k]["R_quad"] is None
            ],
            "offsets_missing_R_lin": [
                int(k) for k in keys if per_offset[k]["R_lin"] is None
            ],
            "R_quad_span_px": r_quad_span,
            "R_quad_span_vs_TWO_PASS_R_TOL_4px": (
                r_quad_span / float(module.TWO_PASS_R_TOL) if r_quad_span is not None else None
            ),
            "R_quad_span_exceeds_two_pass_r_tol": (
                bool(r_quad_span > float(module.TWO_PASS_R_TOL))
                if r_quad_span is not None
                else None
            ),
            "R_lin_span_px": r_lin_span,
            "R_lin_span_vs_TWO_PASS_R_TOL_4px": (
                r_lin_span / float(module.TWO_PASS_R_TOL) if r_lin_span is not None else None
            ),
            "R_lin_span_exceeds_two_pass_r_tol": (
                bool(r_lin_span > float(module.TWO_PASS_R_TOL))
                if r_lin_span is not None
                else None
            ),
            "cx_quad_span_px": cx_q_span,
            "cx_quad_span_vs_FIT_STABILITY_CX_TOL_40px": (
                cx_q_span / float(module.FIT_STABILITY_CX_TOL)
                if cx_q_span is not None
                else None
            ),
            "cx_lin_span_px": cx_l_span,
            "cx_lin_span_vs_FIT_STABILITY_CX_TOL_40px": (
                cx_l_span / float(module.FIT_STABILITY_CX_TOL)
                if cx_l_span is not None
                else None
            ),
            "r_rel_diff_pct_span": r_rel_span,
            "r_rel_diff_pct_max": r_rel_max,
            "r_rel_diff_pct_max_vs_FIT_STABILITY_R_TOL_10pct": (
                r_rel_max / (float(module.FIT_STABILITY_R_TOL) * 100.0)
                if r_rel_max is not None
                else None
            ),
            "any_offset_r_rel_diff_exceeds_10pct": (
                bool(r_rel_max > float(module.FIT_STABILITY_R_TOL) * 100.0)
                if r_rel_max is not None
                else None
            ),
            "cx_quad_lin_abs_diff_px_max": cx_diff_max,
            "cx_quad_lin_abs_diff_px_max_vs_40px": (
                cx_diff_max / float(module.FIT_STABILITY_CX_TOL)
                if cx_diff_max is not None
                else None
            ),
            "any_offset_cx_diff_exceeds_40px": (
                bool(cx_diff_max > float(module.FIT_STABILITY_CX_TOL))
                if cx_diff_max is not None
                else None
            ),
            "d_star_span_px": d_span,
            "d_star_span_vs_TWO_PASS_DSTAR_TOL_4px": (
                d_span / float(module.TWO_PASS_DSTAR_TOL) if d_span is not None else None
            ),
            "d_star_span_exceeds_two_pass_dstar_tol": (
                bool(d_span > float(module.TWO_PASS_DSTAR_TOL))
                if d_span is not None
                else None
            ),
            "C5b_fit_stability_pass_count": f"{n_c5b_pass}/{len(keys)}",
            "all_pass_count": f"{n_all_pass}/{len(keys)}",
        }
        offsets_out[f"pass{pass_no}"] = {
            "per_offset": per_offset,
            "ranges_across_5_offsets": ranges,
            "threshold_relations": threshold_relations,
        }
    return {
        "scope": (
            "DIAGNOSTIC ONLY: resampling the 3 px dense curve onto 5 possible 15 px "
            "start offsets; frozen criteria, thresholds and capture verdict are unchanged."
        ),
        "method": (
            "For offset in [0,3,6,9,12] px, take dense grid indices start=offset/3, "
            "stride=5 (15 px spacing), then call frozen analyze_axis on the subset."
        ),
        "offsets_px": list(OFFSETS_PX),
        "passes": offsets_out,
    }


def _parse_log_energy_checks(capture_dir: Path, recomputed: dict[str, Any]) -> dict[str, Any]:
    log_path = capture_dir / "halfplane_run.log"
    if not log_path.exists():
        return {"available": False, "reason": "halfplane_run.log missing"}
    xs = recomputed["xs"]
    text = log_path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(r"y pass([12]) 边 ([0-9.]+) E=(-?[0-9]+) sat=([0-9]+)")
    matches = pattern.findall(text)
    checked = 0
    max_abs_diff = 0.0
    mismatches: list[dict[str, Any]] = []
    for p_str, edge_str, e_str, sat_str in matches:
        p = int(p_str)
        edge = float(edge_str)
        idx = int(np.argmin(np.abs(xs - edge)))
        if abs(float(xs[idx]) - edge) > 1e-6:
            continue
        rec_e = float(recomputed["passes"][p]["E"][idx])
        log_e = float(e_str)
        diff = abs(rec_e - log_e)
        checked += 1
        max_abs_diff = max(max_abs_diff, diff)
        if diff > 0.500001:
            mismatches.append(
                {
                    "pass": p,
                    "edge": edge,
                    "index": idx,
                    "recomputed_E": rec_e,
                    "logged_E": log_e,
                    "abs_diff": diff,
                }
            )
    return {
        "available": True,
        "logged_entries_checked": checked,
        "max_abs_diff_computed_vs_logged_rounded_E": max_abs_diff,
        "mismatches": mismatches,
        "all_within_half_count": len(mismatches) == 0,
    }


def recompute_capture(module: ModuleType, capture_dir: Path, label: str) -> dict[str, Any]:
    manifest = json.loads((capture_dir / "halfplane_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((capture_dir / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((capture_dir / "config.json").read_text(encoding="utf-8"))
    lo, hi, step = [float(v) for v in manifest["method"]["sweep_y"]]
    xs = np.arange(lo, hi + 1e-9, step)
    flat = np.load(capture_dir / "references" / "flat_start.npy")
    zero_x, zero_y, zero_peak = module.S1B._peak_xy(flat)
    manifest_peak = manifest["references"]["flat_start"]["peak_xy_cam"]
    ref_info = {"zero_peak_counts": float(zero_peak)}

    passes: dict[int, dict[str, Any]] = {}
    for p in (1, 2):
        print(f"[{label}] pass {p}: reading {xs.size} frames ...", flush=True)
        tilt_ref_path = capture_dir / "references" / f"tilt_ref_y_pass{p}.npy"
        tilt_ref = np.load(tilt_ref_path)
        fo = module.S2B1._first_order_peak(tilt_ref, (float(zero_x), float(zero_y)))
        px = float(fo["peak_cam"][0])
        py = float(fo["peak_cam"][1])
        half = int(module.FIRST_ORDER_HALF)
        Es: list[float] = []
        stats: list[dict[str, Any]] = []
        centroid_xy: list[list[float]] = []
        window_peak_xy: list[list[float]] = []
        frame_peak_xy: list[list[float]] = []
        window_bounds: list[list[int]] = []
        window_base: list[float] = []
        window_peak_value: list[float] = []
        for i in range(xs.size):
            frame_path = capture_dir / "frames" / f"y_pass{p}_{i:04d}.npy"
            frame = np.load(frame_path)
            w = module.S2B1._window_energy(frame, px, py, half)
            st = module.S1B._frame_stats(frame, module.FULL_SCALE)
            Es.append(float(w["E"]))
            stats.append(
                {
                    "saturated_px": int(st["saturated_px"]),
                    "peak": float(st["peak"]),
                    "retakes": 0,
                }
            )
            x0, y0, x1, y1 = [int(v) for v in w["window"]]
            window_bounds.append([x0, y0, x1, y1])
            window_base.append(float(w["base"]))
            sub = frame[y0:y1, x0:x1].astype(np.float64)
            wgt = np.clip(sub - float(w["base"]), 0.0, None)
            s = float(wgt.sum())
            if s > 1e-12:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                ecx = float((wgt * xx).sum() / s)
                ecy = float((wgt * yy).sum() / s)
            else:
                ecx = float("nan")
                ecy = float("nan")
            centroid_xy.append([ecx, ecy])
            iy_w, ix_w = np.unravel_index(int(np.argmax(sub)), sub.shape)
            window_peak_xy.append([float(x0 + ix_w), float(y0 + iy_w)])
            window_peak_value.append(float(sub[iy_w, ix_w]))
            iy_f, ix_f = np.unravel_index(int(np.argmax(frame)), frame.shape)
            frame_peak_xy.append([float(ix_f), float(iy_f)])
            if (i + 1) % 50 == 0 or (i + 1) == xs.size:
                print(f"[{label}] pass {p}: {i + 1}/{xs.size}", flush=True)
        E_arr = np.asarray(Es, dtype=np.float64)
        analyze = module.analyze_axis("y", xs, E_arr, fo, ref_info, stats)
        passes[p] = {
            "E": E_arr,
            "stats": stats,
            "first_order": fo,
            "tilt_ref_path": str(tilt_ref_path.relative_to(ROOT)),
            "analyze": analyze,
            "diagnostics": {
                "centroid_xy_cam": centroid_xy,
                "window_peak_xy_cam": window_peak_xy,
                "frame_peak_xy_cam": frame_peak_xy,
                "window_bounds_xyxy": window_bounds,
                "window_base": window_base,
                "window_peak_value": window_peak_value,
            },
        }

    recomputed = {
        "label": label,
        "capture_dir": str(capture_dir.relative_to(ROOT)),
        "xs": xs,
        "flat_start_peak_xy_cam": [float(zero_x), float(zero_y), float(zero_peak)],
        "manifest_flat_start_peak_xy_cam": manifest_peak,
        "zero_peak_matches_manifest": bool(
            abs(float(zero_x) - float(manifest_peak[0])) < 1e-9
            and abs(float(zero_y) - float(manifest_peak[1])) < 1e-9
        ),
        "ref_info": ref_info,
        "passes": passes,
        "manifest": manifest,
        "summary": summary,
        "config": config,
    }
    recomputed["log_energy_checks"] = _parse_log_energy_checks(capture_dir, recomputed)
    recomputed["summary_validation"] = validate_against_summary(module, recomputed)
    return recomputed


def validate_against_summary(
    module: ModuleType, recomputed: dict[str, Any]
) -> dict[str, Any]:
    summary = recomputed["summary"]
    axis_s = summary.get("axis_status", {}).get("y", {})
    p1 = recomputed["passes"][1]["analyze"]
    p2 = recomputed["passes"][2]["analyze"]
    comparisons: dict[str, Any] = {}

    def _cmp(key: str, rec: Any, rep: Any) -> None:
        if rec is None or rep is None:
            comparisons[key] = {
                "recomputed": rec,
                "summary_reported": rep,
                "abs_diff": None,
                "match_within_1e-6_rel": False,
            }
            return
        diff = abs(float(rec) - float(rep))
        tol = 1e-6 * max(1.0, abs(float(rep)))
        comparisons[key] = {
            "recomputed": float(rec),
            "summary_reported": float(rep),
            "abs_diff": diff,
            "match_within_1e-6_rel": bool(diff <= tol),
        }

    _cmp("R_pass1", p1["fit"].get("R"), axis_s.get("R_pass1"))
    _cmp("R_pass2", p2["fit"].get("R"), axis_s.get("R_pass2"))
    _cmp("cx_pass1", p1["fit"].get("cx"), axis_s.get("cx_pass1"))
    _cmp("cx_pass2", p2["fit"].get("cx"), axis_s.get("cx_pass2"))
    _cmp("d_star_pass1_px", p1.get("d_star_px"), axis_s.get("d_star_pass1_px"))
    _cmp("d_star_pass2_px", p2.get("d_star_px"), axis_s.get("d_star_pass2_px"))
    rec_R_diff = (
        abs(float(p1["fit"]["R"]) - float(p2["fit"]["R"]))
        if (p1["fit"].get("R") is not None and p2["fit"].get("R") is not None)
        else None
    )
    rec_d_diff = (
        abs(float(p1["d_star_px"]) - float(p2["d_star_px"]))
        if (p1.get("d_star_px") is not None and p2.get("d_star_px") is not None)
        else None
    )
    _cmp("two_pass_diff_px", rec_R_diff, axis_s.get("two_pass_diff_px"))
    _cmp("two_pass_dstar_diff_px", rec_d_diff, axis_s.get("two_pass_dstar_diff_px"))
    prior_y = float(module.PUPIL_CENTRE_PANEL[1])
    dev1 = abs(float(p1["fit"]["cx"]) - prior_y)
    _cmp(
        "centre_deviation_px_y_pass1",
        dev1,
        summary.get("centre_deviation_px", {}).get("y"),
    )
    rep_passes = axis_s.get("passes", {})
    rec_passes = {
        "1": bool(p1.get("all_pass")),
        "2": bool(p2.get("all_pass")),
    }
    rep_fails = axis_s.get("pass_fails", {})
    rec_fails = {
        f"pass{p}.{cid}": False
        for p, res in ((1, p1), (2, p2))
        for cid, ok in res.get("passes", {}).items()
        if not ok
    }
    comparisons["passes_all_pass"] = {
        "recomputed": rec_passes,
        "summary_reported": rep_passes,
        "match": rec_passes == {str(k): bool(v) for k, v in rep_passes.items()},
    }
    comparisons["pass_fails"] = {
        "recomputed": rec_fails,
        "summary_reported": rep_fails,
        "match": rec_fails == rep_fails,
    }
    numeric_matches = [
        v["match_within_1e-6_rel"]
        for v in comparisons.values()
        if "match_within_1e-6_rel" in v
    ]
    bool_matches = [
        v["match"]
        for v in comparisons.values()
        if "match" in v
    ]
    return {
        "comparisons": comparisons,
        "all_numeric_match_within_1e-6_rel": bool(all(numeric_matches)),
        "all_bool_match": bool(all(bool_matches)),
        "all_match": bool(all(numeric_matches) and all(bool_matches)),
    }


def build_dataset_metrics(
    module: ModuleType,
    recomputed: dict[str, Any],
    *,
    is_dense: bool,
) -> dict[str, Any]:
    xs = recomputed["xs"]
    p1 = recomputed["passes"][1]
    p2 = recomputed["passes"][2]
    res1 = p1["analyze"]
    res2 = p2["analyze"]
    E1 = p1["E"]
    E2 = p2["E"]
    c5b = {
        "pass1": c5b_metrics(module, res1),
        "pass2": c5b_metrics(module, res2),
    }
    two_pass = two_pass_metrics(module, res1, res2)
    regions = {
        "region_definitions": REGION_DEFS,
        "pass1": region_breakdown(xs, E1),
        "pass2": region_breakdown(xs, E2),
        "point_counts": {
            name: int(mask.sum()) for name, mask in region_masks(xs).items()
        },
    }
    coverage = {
        "pass1": section7_coverage(module, xs, E1, 1),
        "pass2": section7_coverage(module, xs, E2, 2),
    }
    drift = {
        "energy_by_region": drift_energy_metrics(xs, E1, E2),
        "position": drift_position_metrics(
            xs,
            p1["diagnostics"],
            p2["diagnostics"],
            p1["first_order"],
            p2["first_order"],
            res1.get("d_star_px"),
            res2.get("d_star_px"),
        ),
    }
    if is_dense:
        downsampling = downsample_diagnostic(
            module, xs, p1, p2, recomputed["ref_info"]
        )
    else:
        downsampling = {
            "applicable": False,
            "reason": (
                "control 12-15 grid is already 15 px step; there is no 3 px curve to "
                "resample across start offsets."
            ),
        }
    return {
        "capture_dir": recomputed["capture_dir"],
        "n_points_per_pass": int(xs.size),
        "sweep_y_from_manifest": recomputed["manifest"]["method"]["sweep_y"],
        "sweep_edges_px": {
            "first": float(xs[0]),
            "last": float(xs[-1]),
            "step": float(np.diff(xs).mean()) if xs.size > 1 else None,
            "count": int(xs.size),
        },
        "zero_peak_xy_cam": recomputed["flat_start_peak_xy_cam"],
        "zero_peak_matches_manifest": recomputed["zero_peak_matches_manifest"],
        "first_order_peaks": {
            "pass1": p1["first_order"],
            "pass2": p2["first_order"],
        },
        "C5b": c5b,
        "two_pass": two_pass,
        "pass_verdicts_from_recomputed_analyze": {
            "pass1": {
                "passes": res1.get("passes"),
                "all_pass": res1.get("all_pass"),
                "signal": res1.get("signal"),
            },
            "pass2": {
                "passes": res2.get("passes"),
                "all_pass": res2.get("all_pass"),
                "signal": res2.get("signal"),
            },
        },
        "regions": regions,
        "section7_coverage": coverage,
        "pass1_vs_pass2_drift": drift,
        "downsampling_diagnostic": downsampling,
        "curves": {
            "xs_px": xs.tolist(),
            "E_pass1": E1.tolist(),
            "E_pass2": E2.tolist(),
            "stats_pass1_saturated_px": [s["saturated_px"] for s in p1["stats"]],
            "stats_pass2_saturated_px": [s["saturated_px"] for s in p2["stats"]],
            "centroid_xy_pass1": p1["diagnostics"]["centroid_xy_cam"],
            "centroid_xy_pass2": p2["diagnostics"]["centroid_xy_cam"],
            "window_peak_xy_pass1": p1["diagnostics"]["window_peak_xy_cam"],
            "window_peak_xy_pass2": p2["diagnostics"]["window_peak_xy_cam"],
            "frame_peak_xy_pass1": p1["diagnostics"]["frame_peak_xy_cam"],
            "frame_peak_xy_pass2": p2["diagnostics"]["frame_peak_xy_cam"],
        },
        "summary_validation": recomputed["summary_validation"],
        "log_energy_checks": recomputed["log_energy_checks"],
        "reported_summary": recomputed["summary"],
    }


def comparison_dense_vs_control(
    dense_metrics: dict[str, Any],
    control_metrics: dict[str, Any],
) -> dict[str, Any]:
    d_cov1 = dense_metrics["section7_coverage"]["pass1"]
    d_cov2 = dense_metrics["section7_coverage"]["pass2"]
    c_cov1 = control_metrics["section7_coverage"]["pass1"]
    c_cov2 = control_metrics["section7_coverage"]["pass2"]
    return {
        "point_counts": {
            "dense": dense_metrics["regions"]["point_counts"],
            "control_15px": control_metrics["regions"]["point_counts"],
        },
        "section7_transition_coverage": {
            "plateau_420_700_points_dense_vs_control": [
                d_cov1["plateau_region_points"],
                c_cov1["plateau_region_points"],
            ],
            "transition_824p5_1050_points_dense_vs_control": [
                d_cov1["transition_region_points"],
                c_cov1["transition_region_points"],
            ],
            "points_between_x95_and_x50_pass1_dense_vs_control": [
                d_cov1["points_between_x95_and_x50"],
                c_cov1["points_between_x95_and_x50"],
            ],
            "points_between_x95_and_x50_pass2_dense_vs_control": [
                d_cov2["points_between_x95_and_x50"],
                c_cov2["points_between_x95_and_x50"],
            ],
            "x95_and_x50_pass1_dense": [
                d_cov1["x_95pct_of_range_px"],
                d_cov1["x_50pct_of_range_px"],
            ],
            "x95_and_x50_pass1_control": [
                c_cov1["x_95pct_of_range_px"],
                c_cov1["x_50pct_of_range_px"],
            ],
            "d_star_pass1_dense_vs_control": [
                dense_metrics["two_pass"]["d_star_pass1_px"],
                control_metrics["two_pass"]["d_star_pass1_px"],
            ],
            "dense_covers_plateau_to_halfheight_more_points": bool(
                (d_cov1["points_between_x95_and_x50"] or 0)
                > (c_cov1["points_between_x95_and_x50"] or 0)
            ),
            "assessment": (
                "密集采集把平台(420<=y<=700)点数由 "
                f"{c_cov1['plateau_region_points']} 增至 {d_cov1['plateau_region_points']}，"
                "过渡区(824.5<=y<=1050)由 "
                f"{c_cov1['transition_region_points']} 增至 {d_cov1['transition_region_points']}；"
                "95%到50%跨度内点数 pass1 由 "
                f"{c_cov1['points_between_x95_and_x50']} 增至 "
                f"{d_cov1['points_between_x95_and_x50']}、pass2 由 "
                f"{c_cov2['points_between_x95_and_x50']} 增至 "
                f"{d_cov2['points_between_x95_and_x50']}。"
            ),
        },
        "c5b_summary": {
            "dense_pass1": dense_metrics["C5b"]["pass1"]["C5b_fit_stability_from_frozen_analyze"],
            "dense_pass2": dense_metrics["C5b"]["pass2"]["C5b_fit_stability_from_frozen_analyze"],
            "control_pass1": control_metrics["C5b"]["pass1"]["C5b_fit_stability_from_frozen_analyze"],
            "control_pass2": control_metrics["C5b"]["pass2"]["C5b_fit_stability_from_frozen_analyze"],
        },
        "two_pass_summary": {
            "dense_R_abs_diff_px": dense_metrics["two_pass"]["R_abs_diff_px"],
            "control_R_abs_diff_px": control_metrics["two_pass"]["R_abs_diff_px"],
            "dense_d_star_diff_px": dense_metrics["two_pass"]["d_star_diff_px"],
            "control_d_star_diff_px": control_metrics["two_pass"]["d_star_diff_px"],
        },
    }


def algorithm_and_sources(
    module: ModuleType,
    frozen_sha: str,
    dense_provenance: dict[str, Any] | None,
) -> dict[str, Any]:
    s2b1_path = Path(module.S2B1.__file__)
    s1b_path = Path(module.S1B.__file__)
    return {
        "frozen_script_path": str(FROZEN_PATH.relative_to(ROOT)),
        "frozen_script_sha256": frozen_sha,
        "frozen_script_sha256_matches_dense_provenance": (
            None
            if dense_provenance is None
            else bool(frozen_sha == dense_provenance.get("frozen_script_sha256"))
        ),
        "frozen_script_original_SWEEP_Y": [float(v) for v in module_original_sweep_y],
        "SWEEP_Y_assigned_for_recompute": list(DENSE_SWEEP_Y),
        "criteria_unchanged": (
            "本脚本只读取冻结常量作诊断；未修改 FIT_STABILITY_R_TOL、"
            "FIT_STABILITY_CX_TOL、TWO_PASS_R_TOL、TWO_PASS_DSTAR_TOL、"
            "CENTRE_PRIOR_TOL 等任何门限，也未改写冻结脚本文件。"
        ),
        "per_frame_E_algorithm": {
            "formula": (
                "E = sum(frame[y0:y1, x0:x1] - median(frame))；窗口由 "
                "S2B1._window_energy(frame, fo.peak_cam[0], fo.peak_cam[1], "
                "FIRST_ORDER_HALF=64) 计算，x0=max(0,int(cx)-64), "
                "x1=min(W,int(cx)+64), y0=max(0,int(cy)-64), "
                "y1=min(H,int(cy)+64)，背景为整帧中值。"
            ),
            "first_order_peak": (
                "对每个 pass 的 references/tilt_ref_y_pass{p}.npy 调用 "
                "S2B1._first_order_peak(tilt_ref, zero_peak)，zero_peak 由 "
                "references/flat_start.npy 经 S1B._peak_xy 得到（并与 "
                "halfplane_manifest.json references.flat_start.peak_xy_cam 核对一致）。"
            ),
            "E_persistence_note": (
                "冻结脚本运行时不保存每帧 E 表或逐点 analysis.json，只把每 10 个"
                "索引的 E 写入 halfplane_run.log 并把拟合汇总写入 summary.json；"
                "因此本脚本从保存的 .npy 原始帧逐帧重算 E，再用日志 E 与 summary "
                "拟合数值核对复算一致性。"
            ),
        },
        "source_functions": {
            "frozen.SWEEP_Y": {"file": str(FROZEN_PATH.relative_to(ROOT)), "line": 140},
            "frozen.FIRST_ORDER_HALF": {"file": str(FROZEN_PATH.relative_to(ROOT)), "line": 122},
            "frozen.seg_fraction": function_line_span(FROZEN_PATH, "seg_fraction"),
            "frozen._crossings": function_line_span(FROZEN_PATH, "_crossings"),
            "frozen.d_star_position": function_line_span(FROZEN_PATH, "d_star_position"),
            "frozen.fit_pupil_profile": function_line_span(FROZEN_PATH, "fit_pupil_profile"),
            "frozen.evaluate_criteria": function_line_span(FROZEN_PATH, "evaluate_criteria"),
            "frozen.analyze_axis": function_line_span(FROZEN_PATH, "analyze_axis"),
            "frozen.run_device_energy_loop": {
                "file": str(FROZEN_PATH.relative_to(ROOT)),
                "start_line": 992,
                "end_line": 1040,
                "note": "tilt ref/_first_order_peak 在 992-994；逐点 _window_energy 在 1020-1023；analyze_axis 在 1034-1039。",
            },
            "S2B1._first_order_peak": function_line_span(s2b1_path, "_first_order_peak"),
            "S2B1._window_energy": function_line_span(s2b1_path, "_window_energy"),
            "S1B._peak_xy": function_line_span(s1b_path, "_peak_xy"),
            "S1B._frame_stats": function_line_span(s1b_path, "_frame_stats"),
        },
        "s2b1_path": str(s2b1_path.relative_to(ROOT)),
        "s1b_path": str(s1b_path.relative_to(ROOT)),
        "diagnostic_metric_definitions": {
            "C5b_r_rel_diff_pct_div_Rlin": "100*|R_quad-R_lin|/|R_lin|（任务要求口径）",
            "C5b_r_rel_diff_pct_frozen_maxdenom": (
                "100*|R_quad-R_lin|/max(R_quad,R_lin)（冻结脚本 evaluate_criteria 实际口径）"
            ),
            "C5b_cx_abs_diff_px": "|cx_quad-cx_lin|；冻结门限 40 px",
            "energy_centroid_xy_cam": (
                "S2B1 一级窗内 max(frame - median(frame), 0) 加权质心 (x,y)"
            ),
            "window_peak_xy_cam": "S2B1 一级窗内原始帧最大值像素坐标 (x,y)",
            "frame_peak_xy_cam": "整帧原始最大值像素坐标 (x,y)",
            "x_95pct_of_range_px": (
                "从 E 全局峰值起沿下降支首次到达 E_min+0.95*(E_max-E_min) 处"
                "（经 frozen._crossings 插值；避免平台左侧非单调触及 95% 线）"
            ),
            "x_50pct_of_range_px": (
                "从 E 全局峰值起沿下降支首次到达 E_min+0.50*(E_max-E_min) 处"
                "（经 frozen._crossings 插值）"
            ),
            "d_star_px": (
                "frozen.d_star_position：E 降到 E_min+0.05*(E_max-E_min) 的边界位置"
            ),
        },
    }


# 供 algorithm_and_sources 引用，由 main 在加载后填充
module_original_sweep_y: tuple[float, ...] = CONTROL_SWEEP_Y


def render_figures(result: dict[str, Any], out_dir: Path, module: ModuleType) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    dense = result["datasets"]["dense1"]
    control = result["datasets"]["control_20261215"]
    xs_d = np.asarray(dense["curves"]["xs_px"], dtype=np.float64)
    E1_d = np.asarray(dense["curves"]["E_pass1"], dtype=np.float64)
    E2_d = np.asarray(dense["curves"]["E_pass2"], dtype=np.float64)
    xs_c = np.asarray(control["curves"]["xs_px"], dtype=np.float64)
    E1_c = np.asarray(control["curves"]["E_pass1"], dtype=np.float64)
    E2_c = np.asarray(control["curves"]["E_pass2"], dtype=np.float64)
    paths: list[str] = []

    def _shade(ax: Any) -> None:
        ax.axvspan(420.0, 700.0, color="#cfe8ff", alpha=0.45, label="plateau 420-700")
        ax.axvspan(824.5, 1050.0, color="#ffe3c2", alpha=0.55, label="transition 824.5-1050")
        ax.axvline(824.5, color="#888888", ls=":", lw=1.0, label="centre prior y=824.5")

    # fig01: energy curves dense vs control
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for p, (ax, Ed, Ec) in enumerate(
        ((axes[0], E1_d, E1_c), (axes[1], E2_d, E2_c)), start=1
    ):
        ax.plot(xs_d, Ed / 1e5, "-", lw=1.4, label=f"dense1 pass{p} (3 px)")
        ax.plot(xs_c, Ec / 1e5, "o", ms=3.5, alpha=0.8, label=f"control 12-15 pass{p} (15 px)")
        _shade(ax)
        cov = dense["section7_coverage"][f"pass{p}"]
        for key, style, lab in (
            ("x_95pct_of_range_px", "--", "95% range"),
            ("x_50pct_of_range_px", "-.", "50% range"),
            ("d_star_px", ":", "d* (5% remaining)"),
        ):
            val = cov.get(key)
            if val is not None:
                ax.axvline(val, color="#333333", ls=style, lw=1.1, label=f"{lab}={val:.1f}")
        ax.set_ylabel("first-order window E (1e5 counts)")
        ax.set_title(f"y half-plane energy curves, pass {p}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2, loc="best")
    axes[1].set_xlabel("boundary y0 (panel px)")
    fig.tight_layout()
    p1 = out_dir / "fig01_energy_curves_dense_vs_1215.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    paths.append(str(p1))

    # fig02: quad vs linear fits and residuals
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col")
    xbar = float(xs_d.mean())
    for p, (ax_top, ax_bot, Ed) in enumerate(
        ((axes[0, 0], axes[1, 0], E1_d), (axes[0, 1], axes[1, 1], E2_d)), start=1
    ):
        fit_q = dense["C5b"][f"pass{p}"]
        # refit via frozen functions to draw exact model curves
        res_q = module.fit_pupil_profile(xs_d, Ed, use_quad=True)
        res_l = module.fit_pupil_profile(xs_d, Ed, use_quad=False)
        ax_top.plot(xs_d, Ed / 1e5, ".", ms=3, color="#444444", label="dense E")
        for res, col, lab in ((res_q, "#d62728", "quad fit"), (res_l, "#1f77b4", "linear fit")):
            D = module.seg_fraction((xs_d - res["cx"]) / res["R"]) * res["A"] + res["c0"] + res["c1"] * (
                xs_d - xbar
            )
            if res.get("c2") is not None:
                D = D + res["c2"] * (xs_d - xbar) ** 2
            ax_top.plot(xs_d, D / 1e5, "-", lw=1.4, color=col, label=lab)
            resid = (Ed - D) / 1e5
            ax_bot.plot(xs_d, resid, "-", lw=1.1, color=col, label=f"{lab} residual")
        ax_top.set_title(
            f"pass{p}: Rq={fit_q['R_quad']:.2f}, Rl={fit_q['R_lin']:.2f}, "
            f"|dR|/Rl={fit_q['r_rel_diff_pct_div_Rlin']:.2f}%, "
            f"|dcx|={fit_q['cx_abs_diff_px']:.2f} px, "
            f"C5b={fit_q['C5b_fit_stability_from_frozen_analyze']}"
        )
        ax_top.set_ylabel("E (1e5 counts)")
        ax_bot.set_ylabel("residual (1e5 counts)")
        ax_bot.set_xlabel("boundary y0 (panel px)")
        ax_top.grid(alpha=0.25)
        ax_bot.grid(alpha=0.25)
        ax_top.legend(fontsize=8)
        ax_bot.legend(fontsize=8)
    fig.tight_layout()
    p2 = out_dir / "fig02_quad_vs_lin_fits.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    paths.append(str(p2))

    # fig03: pass1 vs pass2 drift and positions
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax = axes[0]
    ax.plot(xs_d, E1_d / 1e5, "-", label="pass1 E (1e5)")
    ax.plot(xs_d, E2_d / 1e5, "-", label="pass2 E (1e5)")
    _shade(ax)
    ax.set_ylabel("E (1e5 counts)")
    ax.set_title("pass1 vs pass2 at same boundary y")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    ratio = np.asarray(
        [
            (e2 / e1) if (e1 > 0) else np.nan
            for e1, e2 in zip(E1_d, E2_d)
        ],
        dtype=np.float64,
    )
    ax = axes[1]
    ax.plot(xs_d, ratio, "-", lw=1.2, label="E_pass2 / E_pass1 (E1>0)")
    ax.axhline(1.0, color="#666666", ls="--", lw=1.0)
    _shade(ax)
    ax.set_ylabel("ratio")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax = axes[2]
    c1 = np.asarray(dense["curves"]["centroid_xy_pass1"], dtype=np.float64)
    c2 = np.asarray(dense["curves"]["centroid_xy_pass2"], dtype=np.float64)
    w1 = np.asarray(dense["curves"]["window_peak_xy_pass1"], dtype=np.float64)
    w2 = np.asarray(dense["curves"]["window_peak_xy_pass2"], dtype=np.float64)
    ax.plot(xs_d, c2[:, 0] - c1[:, 0], "-", label="energy centroid dx (p2-p1)")
    ax.plot(xs_d, c2[:, 1] - c1[:, 1], "-", label="energy centroid dy (p2-p1)")
    ax.plot(xs_d, w2[:, 0] - w1[:, 0], "--", label="window peak dx (p2-p1)")
    ax.plot(xs_d, w2[:, 1] - w1[:, 1], "--", label="window peak dy (p2-p1)")
    dstar_mean = 0.5 * (
        dense["two_pass"]["d_star_pass1_px"] + dense["two_pass"]["d_star_pass2_px"]
    )
    ax.axvline(dstar_mean, color="#222222", ls=":", label=f"d* mean={dstar_mean:.1f}")
    _shade(ax)
    ax.set_ylabel("pass2 - pass1 (px)")
    ax.set_xlabel("boundary y0 (panel px)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p3 = out_dir / "fig03_pass_drift_and_positions.png"
    fig.savefig(p3, dpi=130)
    plt.close(fig)
    paths.append(str(p3))

    # fig04: downsampling diagnostic
    ds = dense["downsampling_diagnostic"]
    offsets = np.asarray(ds["offsets_px"], dtype=np.float64)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    for p, mk in ((1, "o"), (2, "s")):
        po = ds["passes"][f"pass{p}"]["per_offset"]
        keys = [str(int(o)) for o in offsets]
        Rq = [po[k]["R_quad"] for k in keys]
        Rl = [po[k]["R_lin"] for k in keys]
        ax.plot(offsets, Rq, marker=mk, ls="-", label=f"p{p} R_quad")
        ax.plot(offsets, Rl, marker=mk, ls="--", label=f"p{p} R_lin")
    ax.set_title("R across 5 start offsets (diagnostic)")
    ax.set_xlabel("start offset (px)")
    ax.set_ylabel("R (panel px)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for p, mk in ((1, "o"), (2, "s")):
        po = ds["passes"][f"pass{p}"]["per_offset"]
        keys = [str(int(o)) for o in offsets]
        vals = [po[k]["r_rel_diff_pct_div_Rlin"] for k in keys]
        ax.plot(offsets, vals, marker=mk, ls="-", label=f"p{p} |Rq-Rl|/Rl %")
    ax.axhline(10.0, color="#d62728", ls="--", lw=1.1, label="frozen C5b R tol 10%")
    ax.set_title("C5b R relative difference")
    ax.set_xlabel("start offset (px)")
    ax.set_ylabel("%")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for p, mk in ((1, "o"), (2, "s")):
        po = ds["passes"][f"pass{p}"]["per_offset"]
        keys = [str(int(o)) for o in offsets]
        vals = [po[k]["cx_abs_diff_px"] for k in keys]
        ax.plot(offsets, vals, marker=mk, ls="-", label=f"p{p} |cxq-cxl|")
    ax.axhline(40.0, color="#d62728", ls="--", lw=1.1, label="frozen C5b cx tol 40 px")
    ax.set_title("C5b cx absolute difference")
    ax.set_xlabel("start offset (px)")
    ax.set_ylabel("px")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for p, mk in ((1, "o"), (2, "s")):
        po = ds["passes"][f"pass{p}"]["per_offset"]
        keys = [str(int(o)) for o in offsets]
        vals = [po[k]["d_star_px"] for k in keys]
        ax.plot(offsets, vals, marker=mk, ls="-", label=f"p{p} d*")
    ax.set_title("d* across 5 start offsets (diagnostic)")
    ax.set_xlabel("start offset (px)")
    ax.set_ylabel("d* (panel px)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p4 = out_dir / "fig04_downsampling_offsets.png"
    fig.savefig(p4, dpi=130)
    plt.close(fig)
    paths.append(str(p4))

    return [str(Path(p).relative_to(ROOT)) for p in paths]


def run(args: argparse.Namespace) -> int:
    global module_original_sweep_y
    module = load_frozen_module()
    module_original_sweep_y = tuple(float(v) for v in module.SWEEP_Y)
    module.SWEEP_Y = DENSE_SWEEP_Y
    frozen_sha = sha256_file(FROZEN_PATH)
    dense_dir = Path(args.dense_dir).resolve()
    control_dir = Path(args.control_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    dense_prov_path = dense_dir / "dense_rerun_provenance.json"
    dense_prov = (
        json.loads(dense_prov_path.read_text(encoding="utf-8"))
        if dense_prov_path.exists()
        else None
    )

    print("Recomputing dense1 capture ...", flush=True)
    dense_rec = recompute_capture(module, dense_dir, "dense1")
    print("Recomputing control 12-15 capture ...", flush=True)
    control_rec = recompute_capture(module, control_dir, "control_20261215")
    dense_metrics = build_dataset_metrics(module, dense_rec, is_dense=True)
    control_metrics = build_dataset_metrics(module, control_rec, is_dense=False)

    result: dict[str, Any] = {
        "schema": "halfplane-y-dense-fit-diagnosis/1",
        "generated_utc": utc_now(),
        "scope": (
            "离线数值复算诊断：只读 data/capture 原始帧与侧车，不接设备、"
            "不获取 bench.lock；不修改冻结脚本、不修改冻结门限、不改变 12-16/12-15 "
            "采集裁决。"
        ),
        "algorithm_and_sources": algorithm_and_sources(
            module, frozen_sha, dense_prov
        ),
        "datasets": {
            "dense1": dense_metrics,
            "control_20261215": control_metrics,
        },
        "comparison_dense_vs_control": comparison_dense_vs_control(
            dense_metrics, control_metrics
        ),
    }
    result["artifacts"] = render_figures(result, out_dir, module)
    main_json = out_dir / "fit_diagnosis.json"
    result["artifacts"].insert(0, str(main_json.relative_to(ROOT)))
    write_json(main_json, result)
    # Also write two focused JSON artifacts (same numbers, easier to consume).
    write_json(
        out_dir / "dense1_metrics_20261216.json",
        {
            "schema": "halfplane-y-dense-fit-diagnosis-dataset/1",
            "generated_utc": result["generated_utc"],
            "algorithm_and_sources": result["algorithm_and_sources"],
            "dataset": dense_metrics,
        },
    )
    write_json(
        out_dir / "control_1215_metrics.json",
        {
            "schema": "halfplane-y-dense-fit-diagnosis-dataset/1",
            "generated_utc": result["generated_utc"],
            "algorithm_and_sources": result["algorithm_and_sources"],
            "dataset": control_metrics,
        },
    )
    print(f"Wrote {main_json}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dense-dir", default=str(DENSE_DIR))
    p.add_argument("--control-dir", default=str(CONTROL_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
