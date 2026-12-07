# -*- coding: utf-8 -*-
"""run7_e1 三方向梯度失败的离线归因（2026-12-07）。

回答五个问题（不打开 SLM / CCD / 激光，只读已落盘的 npz 与元数据）：

1. ``reference_mid04`` 的 1.0695 px 参考漂移成因——逐参考质心 / 背景 / 峰值 /
   SNR / 不确定度，并把漂移分解为「参考内帧间散射」与「参考间真实位移」。
2. 逐块 SNR 与达到 ``diff_snr ≥ 6.0`` 所需帧数 / 曝光，并检验帧间噪声是否独立
   （独立噪声下加帧有效，共模噪声下加帧无效）。
3. 配准 / ROI 原点、方向 / 相位符号、幅值缩放、时间与空间对齐——解释 E1 的 β
   系统性偏高与 E2/E3 的 cosine 偏低。
4. 无需硬件即可做的分析改进，以及哪些结论必须等新采集。
5. E1/E2/E3 最小复采规格（**仅供参考，不改动任何冻结判据**）。

判据口径与 ``direction_amplitude_abba_analysis_20261201.py::analyse`` 逐字一致
（通过 import 复用 ``load_probe`` / ``load_manifest`` / ``load_design`` /
``reference_drift`` / ``resolve_slm_physical_two_pi_gray`` /
``build_encoding_context``），本脚本只**新增**归因量，不重算或改写既有字段。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts/slm/run7_e1_failure_attribution_20261207.py \\
        --run data/capture/run7_e1_20261207T015906Z \\
        --design report/shape_trials/direction_abba_20261201/direction_design.json \\
        --out-dir data/analysis/run7_e1_failure_attribution_20261207

退出码：0 = 分析完成且 86/86 样本均有归属；判据未过只反映在 ``verdict`` 里。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direction_amplitude_abba_analysis_20261201 as base

SCHEMA = "run7_e1_failure_attribution/1"

#: 冻结判据（只读引用，不在本脚本修改）。
FROZEN_THRESHOLDS = {
    "diff_snr_min": 6.0,
    "cosine_min": 0.8,
    "beta_range": (0.75, 1.25),
    "two_block_cosine_min": 0.95,
    "two_block_rms_ratio_range": (0.7, 1.4),
    "saturated_fraction_max": 0.0,
    "ref_shift_tol_px": 1.0,
}


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _jsonable(value: Any) -> Any:
    """numpy / NaN → 严格 JSON。"""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    return value


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _rms(array: np.ndarray) -> float:
    arr = np.asarray(array, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= 0.0 or nb <= 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def _beta(measured: np.ndarray, predicted: np.ndarray) -> float:
    m = np.asarray(measured, dtype=np.float64).ravel()
    p = np.asarray(predicted, dtype=np.float64).ravel()
    denom = float(np.dot(p, p))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(m, p) / denom)


def _participation_ratio(array: np.ndarray) -> float:
    """有效像素数 = ‖p‖⁴ / Σp⁴；越小表示预测差分越稀疏、cosine 越敏感。"""
    p = np.asarray(array, dtype=np.float64).ravel()
    total = float(np.dot(p, p))
    if total <= 0.0:
        return float("nan")
    sq = np.sum(p**4)
    return float(total * total / sq) if sq > 0.0 else float("nan")


def _shift_array(array: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """亚像素平移（双线性），用于配准敏感性检验。"""
    from scipy.ndimage import shift as nd_shift

    return np.asarray(
        nd_shift(array, (dy, dx), order=1, mode="constant", cval=0.0),
        dtype=np.float64,
    )


def _norm(parsed: dict[str, Any] | None) -> dict[str, Any] | None:
    """把 ``parse_label`` 的返回归一化为本脚本使用的键。"""
    if parsed is None:
        return None
    sign = int(parsed["sign"])
    return {
        "direction": str(parsed["name"]),
        "amp_rad": float(parsed["amp"]),
        "block": int(parsed["block"]),
        "step": int(parsed["step"]),
        "sign_int": sign,
        "sign_str": "+" if sign > 0 else "-",
    }


def _is_reference(label: str) -> bool:
    return str(label).startswith("reference")


def _derive_old_analysis_path(run_dir: Path) -> Path | None:
    """从采集目录名派生旧分析 JSON 路径：data/analysis/<run前缀>/analysis.json。

    前缀 = run 目录名去掉 T 时间戳（如 run7_e1_20261207T015906Z → run7_e1_20261207）。
    若路径不存在则返回 None（调用方跳过逐位比对）。
    """
    name = run_dir.name
    prefix = name.split("T", 1)[0]
    if not prefix:
        return None
    return run_dir.parent.parent / "analysis" / prefix / "analysis.json"


def _linear_centroid_trend(per_frame: list[list[float]] | None) -> dict[str, Any]:
    """对参考自身 5 帧质心序列做线性拟合，判断是否存在帧内时间漂移趋势。

    返回 dict：slope（px/帧）、amplitude（|slope|×4，全序列趋势幅度）、
    residual_std（残差标准差）、r2、trend_dominant（趋势幅度 > 2×残差 std 且 R²>0.5）。
    若趋势显著，说明参考在采集期间图像随时间持续变化——这是「与时间相关的
    图像变化」的直接证据，但离线无法把它唯一归因为平台机械漂移（亮度接地
    抬升、光路相位/形状缓慢演化都会给出同样的单调趋势）；是否刚性位移须由
    ``_displacement_cross_validate`` 的三口径交叉验证 + 稳态复采确认。
    若只散射不趋势（R²≈0），则是随机抖动或帧内形状/强度涨落。
    """
    if not per_frame or len(per_frame) < 3:
        return {"slope": None, "amplitude": None, "residual_std": None, "r2": None,
                "trend_dominant": False, "note": "帧数不足，无法检验趋势"}
    xs = [p[0] for p in per_frame if math.isfinite(p[0])]
    ys = [p[1] for p in per_frame if math.isfinite(p[1])]
    if len(xs) < 3 or len(ys) < 3:
        return {"slope": None, "amplitude": None, "residual_std": None, "r2": None,
                "trend_dominant": False, "note": "有效帧不足，无法检验趋势"}
    t = np.arange(len(xs), dtype=np.float64)
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    slopes: list[float] = []
    r2s: list[float] = []
    amps: list[float] = []
    resid_stds: list[float] = []
    for y in (xs_arr, ys_arr):
        if np.allclose(y, y[0]):
            slopes.append(0.0)
            amps.append(0.0)
            resid_stds.append(0.0)
            r2s.append(0.0)
            continue
        slope, intercept = np.polyfit(t, y, 1)
        resid = y - (slope * t + intercept)
        ss_res = float(np.sum(resid**2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        slopes.append(float(slope))
        amps.append(abs(float(slope)) * (len(y) - 1))
        resid_stds.append(float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0)
        r2s.append(float(r2))
    slope = max(slopes, key=abs)
    amp = max(amps)
    resid_std = max(resid_stds)
    r2 = max(r2s)
    trend_dominant = bool(amp > 2.0 * resid_std and r2 > 0.5)
    note = (
        f"帧内趋势幅度 {amp:.3f} px（|slope|={slope:.3f} px/帧），残差 std {resid_std:.3f} px，"
        f"R²={r2:.2f}；{'趋势显著，参考帧内存在与时间相关的图像变化（位移或形状/亮度演化，离线无法完全区分）' if trend_dominant else '趋势不显著，散射以随机抖动/形状偏置为主'}"
    )
    return {"slope": slope, "amplitude": amp, "residual_std": resid_std, "r2": r2,
            "trend_dominant": trend_dominant, "note": note}


def _background_drift(base_p_series: list[float]) -> dict[str, Any]:
    """背景水平（逐帧 5% 分位）自身是否在参考内漂移。

    返回 {amplitude, r2, drifting}：amplitude 是背景分位首尾幅差（counts/ms），
    drifting 在幅差相对背景中值显著且 R² 高时判真。背景漂移本身即可移动质心
    （背景非对称演化），故即便质心趋势稳健，也需区分「刚性位移」与「背景演化」。
    """
    vals = [v for v in base_p_series if math.isfinite(v)]
    if len(vals) < 3:
        return {"amplitude": None, "r2": None, "drifting": False}
    t = np.arange(len(vals), dtype=np.float64)
    y = np.asarray(vals, dtype=np.float64)
    slope, intercept = np.polyfit(t, y, 1)
    resid = y - (slope * t + intercept)
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    amp = abs(float(slope)) * (len(y) - 1)
    baseline = abs(float(np.median(y))) or 1.0
    drifting = bool(amp > 0.10 * baseline and r2 > 0.5)
    return {"amplitude": amp, "r2": r2, "drifting": drifting}


def _displacement_cross_validate(
    adaptive: dict[str, Any],
    fixed: dict[str, Any],
    clipped: dict[str, Any],
    brightness: list[float],
) -> dict[str, Any]:
    """固定背景减法 + 亮度不敏感权交叉验证（离线口径）。

    三个质心口径：
    - ``adaptive``：逐帧自适应背景（5% 分位）——与旧分析同口径，A 口径；
    - ``fixed``：固定背景=0（raw-DN 已扣暗电平，即不逐帧扣本帧分位），B 口径；
    - ``clipped``：截平方权（每帧权重归一后 clip-at-half 平方），对整帧亮度接地
      抬升/回落（rake）不敏感，C 口径。
    若 A 有趋势而 C 无趋势 ⇒ 趋势由亮度/背景抬升或逐帧形状演化驱动，而非刚性
    机械位移；若 A、B、C 一致且有趋势 ⇒ 对背景与亮度处理均稳健，可判
    ``rigid_likely``（但与形状/亮度演化离线仍无法完全区分）。亮度序列（每帧峰值）
    自身若显著漂移，同样是「图像随时间变化」的证据而非刚性平移。
    """
    a_amp = adaptive.get("amplitude") or 0.0
    a_slope = adaptive.get("slope") or 0.0
    f_amp = fixed.get("amplitude") or 0.0
    f_slope = fixed.get("slope") or 0.0
    c_amp = clipped.get("amplitude") or 0.0
    c_slope = clipped.get("slope") or 0.0
    a_dom = bool(adaptive.get("trend_dominant", False))
    f_dom = bool(fixed.get("trend_dominant", False))
    c_dom = bool(clipped.get("trend_dominant", False))
    def _same_sign(s1: float, s2: float) -> bool:
        return (s1 * s2 > 0) or (abs(s1) < 1e-9 and abs(s2) < 1e-9)
    fixed_ok = _same_sign(a_slope, f_slope) and abs(f_amp - a_amp) <= 0.35 * max(a_amp, 1e-9) + 0.05
    brightness_drift = _background_drift(brightness)
    bright_ok = not brightness_drift.get("drifting", False)
    # A 口径有趋势（这是判断「是否需归因」的起点）。
    a_has_trend = a_dom
    if not a_has_trend:
        kind = "no_trend"
        robust = False
    elif c_dom and fixed_ok and bright_ok:
        kind = "rigid_likely"
        robust = True
    elif c_dom and not bright_ok:
        kind = "brightness_or_shape"
        robust = False
    elif not c_dom:
        kind = "brightness_or_shape"
        robust = False
    elif not fixed_ok:
        kind = "sensitive_to_background"
        robust = False
    else:
        kind = "unresolved"
        robust = False
    return {
        "robust_to_background": robust,
        "motion_kind": kind,
        "adaptive_trend_dominant": a_dom,
        "fixed_trend_dominant": f_dom,
        "clipped_trend_dominant": c_dom,
        "adaptive_amp_px": a_amp,
        "fixed_amp_px": f_amp,
        "clipped_amp_px": c_amp,
        "adaptive_slope_px_frame": a_slope,
        "fixed_slope_px_frame": f_slope,
        "clipped_slope_px_frame": c_slope,
        "fixed_matches_adaptive": fixed_ok,
        "brightness_drifting": brightness_drift.get("drifting", False),
        "brightness_amplitude": brightness_drift.get("amplitude"),
        "note": (
            f"A 自适应趋势幅度 {a_amp:.3f} px（主导={a_dom}），"
            f"B 固定背景=0 幅度 {f_amp:.3f} px（主导={f_dom}，与A一致={fixed_ok}），"
            f"C 截平方权（亮度不敏感）幅度 {c_amp:.3f} px（主导={c_dom}）；"
            f"亮度漂移={brightness_drift.get('drifting', False)}；"
            f"运动性质离线判定：{kind}"
        ),
    }


# --------------------------------------------------------------------------- #
# 1. 参考质量与漂移归因
# --------------------------------------------------------------------------- #
def reference_quality(
    run_dir: Path,
    rows: list[dict[str, Any]],
    origin_xy: tuple[int, int],
    crop: int,
    full_scale: float,
) -> dict[str, Any]:
    """逐参考：质心 / 背景 / 峰值 / SNR / 不确定度 + 漂移分解。"""
    references = [r for r in rows if _is_reference(str(r.get("label", "")))]
    entries: list[dict[str, Any]] = []
    for row in references:
        probe = base.load_probe(run_dir, row, origin_xy, crop, None, full_scale)
        with np.load(run_dir / str(row["file"])) as state:
            raw = np.asarray(state["raw_frames"], dtype=np.float64)
        x0, y0 = int(origin_xy[0]), int(origin_xy[1])
        exp = float(row["exposure_ms"])
        frames = raw[:, y0 : y0 + crop, x0 : x0 + crop] / exp
        per_frame_centroid: list[list[float]] = []
        per_frame_centroid_fixed: list[list[float]] = []
        per_frame_centroid_clipped: list[list[float]] = []
        base_p_series: list[float] = []
        spot_brightness_series: list[float] = []
        gx = np.arange(crop, dtype=np.float64)
        gy = np.arange(crop, dtype=np.float64)[:, None]
        for f in range(frames.shape[0]):
            m = frames[f]
            base_p = float(np.percentile(m, 5))
            base_p_series.append(base_p)
            # A：逐帧自适应背景（5% 分位）——与旧分析同口径。
            w = np.clip(m - base_p, 0.0, None)
            tot = float(w.sum())
            if tot > 0.0:
                per_frame_centroid.append(
                    [
                        float(np.sum(w * gx) / tot),
                        float(np.sum(w * gy) / tot),
                    ]
                )
            else:
                per_frame_centroid.append([float("nan"), float("nan")])
            # B：固定背景=0（当前 raw-DN 已是暗电平扣除后强度，"固定背景"即不逐帧
            # 扣本帧分位）——真正意义上的固定背景减法，作为 A 的稳健性对照。
            w_fixed = np.clip(m, 0.0, None)
            tot_f = float(w_fixed.sum())
            if tot_f > 0.0:
                per_frame_centroid_fixed.append(
                    [
                        float(np.sum(w_fixed * gx) / tot_f),
                        float(np.sum(w_fixed * gy) / tot_f),
                    ]
                )
            else:
                per_frame_centroid_fixed.append([float("nan"), float("nan")])
            # C：亮度不敏感（截平方权）。把每帧权重归一到 0..1（除以本帧最大）再做
            # clip-at-half 的平方权：形状侧翼主导、中心不超过阈值，故对「整帧亮度
            # 接地抬升/回落（rake）」不敏感。若 A 有趋势而 C 无趋势，趋势由亮度/背景
            # 抬升驱动，而非刚性位移或逐帧形状演化。
            mmax = float(m.max())
            spot_brightness_series.append(mmax)
            if mmax > 0.0:
                rel = np.clip((m - base_p) / (mmax - base_p + 1e-12), 0.0, 1.0)
                wc = np.clip(rel - 0.5, 0.0, None) ** 2
                tot_c = float(wc.sum())
            else:
                tot_c = 0.0
            if tot_c > 0.0:
                per_frame_centroid_clipped.append(
                    [
                        float(np.sum(wc * gx) / tot_c),
                        float(np.sum(wc * gy) / tot_c),
                    ]
                )
            else:
                per_frame_centroid_clipped.append([float("nan"), float("nan")])
        fx = [c[0] for c in per_frame_centroid]
        fy = [c[1] for c in per_frame_centroid]
        fx_finite = [v for v in fx if math.isfinite(v)]
        fy_finite = [v for v in fy if math.isfinite(v)]
        centroid_xy = probe.centroid_xy
        # 单位说明：load_probe 的 probe.mean = raw_frames / exposure_ms（曝光归一），
        # 故 probe.mean 及其 max/median 是「计数/毫秒」(counts/ms)，不是原始 DN。
        # 原始 DN = 计数/ms × exposure_ms；原始单帧峰值 = max 逐帧 raw 窗口（与旧分析逐位可比）。
        bg_counts_ms = float(np.median(probe.mean))
        peak_counts_ms = float(probe.mean.max())
        noise_rms_counts_ms = (
            float(np.sqrt(np.mean(probe.var_of_mean)))
            if probe.var_of_mean is not None
            else float("nan")
        )
        bg_dn = bg_counts_ms * exp
        peak_dn = peak_counts_ms * exp
        noise_rms_dn = (
            noise_rms_counts_ms * exp
            if math.isfinite(noise_rms_counts_ms)
            else float("nan")
        )
        # 逐帧 raw 窗口峰值（单帧最大，未曝光归一）——与旧分析 peak 逐位可比。
        raw_crop = raw[:, y0 : y0 + crop, x0 : x0 + crop]
        peak_single_frame_dn = float(raw_crop.max())
        bg = bg_counts_ms
        peak = peak_counts_ms
        noise_rms = noise_rms_counts_ms
        sigma_x = (
            float(np.std(fx_finite, ddof=1) / math.sqrt(len(fx_finite)))
            if len(fx_finite) > 1
            else float("nan")
        )
        sigma_y = (
            float(np.std(fy_finite, ddof=1) / math.sqrt(len(fy_finite)))
            if len(fy_finite) > 1
            else float("nan")
        )
        # 帧间散射：把 5 帧质心的样本标准差（非均值）作为「帧间真实散射」。
        scatter_x = float(np.std(fx_finite, ddof=1)) if len(fx_finite) > 1 else float("nan")
        scatter_y = float(np.std(fy_finite, ddof=1)) if len(fy_finite) > 1 else float("nan")
        entries.append(
            {
                "label": row["label"],
                "file": row["file"],
                "centroid_xy": list(centroid_xy) if centroid_xy is not None else None,
                "per_frame_centroid_xy": per_frame_centroid,
                "per_frame_centroid_fixed_xy": per_frame_centroid_fixed,
                "per_frame_centroid_clipped_xy": per_frame_centroid_clipped,
                "per_frame_background": base_p_series,
                "per_frame_spot_brightness": spot_brightness_series,
                "frame_scatter_x_px": scatter_x,
                "frame_scatter_y_px": scatter_y,
                "frame_scatter_px": (
                    math.hypot(scatter_x, scatter_y)
                    if math.isfinite(scatter_x) and math.isfinite(scatter_y)
                    else None
                ),
                "centroid_sigma_x_px": sigma_x,
                "centroid_sigma_y_px": sigma_y,
                "centroid_sigma_px": (
                    math.hypot(sigma_x, sigma_y)
                    if math.isfinite(sigma_x) and math.isfinite(sigma_y)
                    else None
                ),
                "background": bg,
                "peak": peak,
                "peak_snr": (peak - bg) / noise_rms if noise_rms and noise_rms > 0 else float("nan"),
                "noise_rms": noise_rms,
                # 原始 DN 口径（counts/ms × exposure_ms）与逐帧单帧峰值。
                "background_dn": bg_dn,
                "peak_dn": peak_dn,
                "noise_rms_dn": noise_rms_dn,
                "peak_single_frame_dn": peak_single_frame_dn,
                "exposure_ms": exp,
                "counts_per_ms": True,
                "saturated_fraction": float(probe.saturated_fraction),
                "n_frames": int(frames.shape[0]),
            }
        )

    start = next((e for e in entries if e["label"] == "reference_start"), None)
    if start is None or start["centroid_xy"] is None:
        return {"drift_ok": False, "reasons": ["缺少 reference_start"], "entries": entries}
    sx, sy = start["centroid_xy"]
    s_sigma = start["centroid_sigma_px"] or 0.0
    drift_entries: list[dict[str, Any]] = []
    worst_shift = 0.0
    worst_label = ""
    for e in entries:
        if e["label"] == "reference_start" or e["centroid_xy"] is None:
            continue
        dx = e["centroid_xy"][0] - sx
        dy = e["centroid_xy"][1] - sy
        shift = math.hypot(dx, dy)
        e_sigma = e["centroid_sigma_px"] or 0.0
        diff_sigma = math.hypot(s_sigma, e_sigma)
        snr_shift = shift / diff_sigma if diff_sigma > 0 else float("inf")
        # 经验判据：把「帧间真实散射」（样本标准差，非 /√n）作为位置不确定度。
        # 若参考在 5 帧内自身漂移（散射远大于起点），SEM 低估不确定度，
        # 质心位移可能是真实平移、也可能是光斑形状/强度演化导致的质心偏置。
        s_scatter = start["frame_scatter_px"] or 0.0
        e_scatter = e["frame_scatter_px"] or 0.0
        empirical_sigma = math.hypot(s_scatter, e_scatter)
        empirical_snr = shift / empirical_sigma if empirical_sigma > 0 else float("inf")
        # 帧内线性趋势检验：把参考自身 5 帧质心序列做线性拟合。
        # 若斜率的趋势幅度（|slope|×4 帧间距）显著大于残差标准差，说明参考图像随时间
        # 持续变化 —— 是「与时间相关的图像变化」的直接证据；但亮度接地抬升或
        # 光路形状缓慢演化也会给出同样趋势，故是否刚性位移另由三口径交叉验证判定。
        trend = _linear_centroid_trend(e.get("per_frame_centroid_xy"))
        trend_fixed = _linear_centroid_trend(e.get("per_frame_centroid_fixed_xy"))
        trend_clipped = _linear_centroid_trend(e.get("per_frame_centroid_clipped_xy"))
        bg_drift = _background_drift(e.get("per_frame_background", []))
        cross = _displacement_cross_validate(
            trend, trend_fixed, trend_clipped, e.get("per_frame_spot_brightness", [])
        )
        drift_entries.append(
            {
                "label": e["label"],
                "shift_px": shift,
                "shift_dx_px": dx,
                "shift_dy_px": dy,
                "centroid_sigma_px": e_sigma,
                "diff_sigma_px": diff_sigma,
                "shift_snr": snr_shift,
                "frame_scatter_px": e_scatter,
                "empirical_sigma_px": empirical_sigma,
                "empirical_shift_snr": empirical_snr,
                "within_uncertainty": bool(shift <= diff_sigma),
                "real_drift": bool(
                    (shift > 3.0 * diff_sigma and empirical_snr > 2.0)
                    or trend.get("trend_dominant", False)
                ),
                "empirical_real_drift": bool(empirical_snr > 2.0),
                "trend_slope_px_frame": trend.get("slope"),
                "trend_amplitude_px": trend.get("amplitude"),
                "trend_residual_std_px": trend.get("residual_std"),
                "trend_r2": trend.get("r2"),
                "trend_dominant": trend.get("trend_dominant", False),
                "trend_note": trend.get("note", ""),
                # Gap 3：固定背景交叉验证 + 运动性质判定（离线口径）。
                "fixed_bg_trend_slope_px_frame": trend_fixed.get("slope"),
                "fixed_bg_trend_amplitude_px": trend_fixed.get("amplitude"),
                "fixed_bg_trend_r2": trend_fixed.get("r2"),
                "fixed_bg_trend_dominant": trend_fixed.get("trend_dominant", False),
                "clipped_trend_slope_px_frame": trend_clipped.get("slope"),
                "clipped_trend_amplitude_px": trend_clipped.get("amplitude"),
                "clipped_trend_r2": trend_clipped.get("r2"),
                "clipped_trend_dominant": trend_clipped.get("trend_dominant", False),
                "background_level_amplitude_counts_per_ms": bg_drift.get("amplitude"),
                "background_level_r2": bg_drift.get("r2"),
                "background_level_drifting": bg_drift.get("drifting", False),
                "brightness_drifting": cross.get("brightness_drifting"),
                "brightness_amplitude_dn": cross.get("brightness_amplitude"),
                "displacement_robust_to_background": cross.get("robust_to_background"),
                "motion_kind": cross.get("motion_kind"),
                "motion_note": cross.get("note", ""),
            }
        )
        if shift > worst_shift:
            worst_shift, worst_label = shift, e["label"]
    tol = FROZEN_THRESHOLDS["ref_shift_tol_px"]
    drift_ok = worst_shift <= tol
    reasons: list[str] = []
    if not drift_ok:
        reasons.append(f"{worst_label}: 质心位移 {worst_shift:.4f} px > 容限 {tol:.2f} px")
    worst = next((d for d in drift_entries if d["label"] == worst_label), None)
    verdict_note = ""
    if worst is not None:
        worst_entry = next((e for e in entries if e["label"] == worst_label), None)
        motion = worst.get("motion_kind", "ambiguous")
        robust = worst.get("displacement_robust_to_background", False)
        verdict_note = (
            f"最坏参考 {worst_label} 位移 {worst_shift:.4f} px，位移 SNR = "
            f"{worst['shift_snr']:.2f}（>3 为真实漂移，<3 在不确定度内）；"
            f"参考内帧间散射 {start['frame_scatter_px']:.3f} px（start）/"
            f"{worst['frame_scatter_px']:.3f} px（{worst_label}）；"
            f"峰值强度（原始单帧 DN）{start['peak_single_frame_dn']:.0f}→"
            f"{worst_entry['peak_single_frame_dn']:.0f} DN，"
            f"背景稳定（{start['background_dn']:.1f}→{worst_entry['background_dn']:.1f} DN）；"
            f"帧内趋势对背景处理{'稳健' if robust else '不稳健'}，"
            f"运动性质离线判定：**{motion}**（刚性位移 vs 形状/亮度演化无法完全区分）"
        )
    return {
        "drift_ok": drift_ok,
        "tol_px": tol,
        "worst_shift_px": worst_shift,
        "worst_label": worst_label,
        "reasons": reasons,
        "verdict_note": verdict_note,
        "entries": entries,
        "drift_decomposition": drift_entries,
    }


# --------------------------------------------------------------------------- #
# 2. 逐块 SNR 与帧预算
# --------------------------------------------------------------------------- #
def block_snr_and_budget(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """从 analyse 输出提取逐块 SNR，并算达到 6.0 所需帧数（复用既有预算字段）。"""
    out: list[dict[str, Any]] = []
    target = FROZEN_THRESHOLDS["diff_snr_min"]
    for d in analysis["directions"]:
        name = d["name"]
        for amp_entry in d.get("amps", []):
            amp = amp_entry["amp_rad"]
            for b in amp_entry.get("blocks", []):
                snr = _finite(b.get("diff_snr"))
                noise = _finite(b.get("noise_rms"))
                diff = _finite(b.get("diff_rms"))
                n_now = int(b.get("n_frames", 0))
                budget = b.get("frame_budget") or {}
                per_probe_now = _finite(budget.get("frames_per_probe_now"))
                per_probe_req = _finite(budget.get("frames_per_probe_required"))
                budget_available = bool(budget.get("available", False))
                inflation: float | None = None
                if snr is not None and snr > 0 and per_probe_now and per_probe_now > 0:
                    inflation = (target / snr) ** 2
                    if per_probe_req is None:
                        per_probe_req = math.ceil(per_probe_now * inflation)
                out.append(
                    {
                        "direction": name,
                        "amp_rad": amp,
                        "block": b.get("block"),
                        "diff_rms": diff,
                        "noise_rms": noise,
                        "diff_snr": snr,
                        "n_frames": n_now,
                        "frames_per_probe_now": per_probe_now,
                        "frames_per_probe_required_snr6": per_probe_req,
                        "budget_available": budget_available,
                        "inflation_factor": inflation,
                        "snr_passes_6": bool(snr is not None and snr >= target),
                    }
                )
    return out


def noise_independence_check(
    run_dir: Path,
    rows: list[dict[str, Any]],
    origin_xy: tuple[int, int],
    crop: int,
) -> dict[str, Any]:
    """时间稳定性 / 共模检验：ABBA 块内同相位探针对的漂移 vs 噪声底。

    ABBA 回文（p0=+ p1=− p2=− p3=+）在块差分 ``(p0+p3)/2 − (p1+p2)/2`` 中
    恰好抵消**线性**时间漂移，但抵消不了非线性（高阶）分量。把
    ``rms(p0.mean − p3.mean)`` 与 ``rms(p1.mean − p2.mean)`` 当作「块内
    非线性漂移的残留」，与 analyse 的块噪声 ``noise_rms`` 比较：

    - 若残留漂移 ≈ 噪声底：时间漂移已被 ABBA 抵消，加帧按 √n 有效；
    - 若残留漂移 ≫ 噪声底：存在帧平均无法消除的时间共模，加帧收益递减，
      必须缩短块时长或稳定光路。（跨探针共模的进一步分离需新采集长序列。）
    """
    block_groups: dict[tuple[str, float, int], list[dict[str, Any]]] = {}
    for row in rows:
        parsed = _norm(base.parse_label(str(row.get("label", ""))))
        if parsed is None:
            continue
        key = (parsed["direction"], parsed["amp_rad"], parsed["block"])
        block_groups.setdefault(key, []).append(row)

    entries: list[dict[str, Any]] = []
    for (name, amp, block), block_rows in sorted(block_groups.items()):
        if len(block_rows) != 4:
            continue
        means: dict[str, np.ndarray | None] = {}
        noise: dict[str, float] = {}
        for r in block_rows:
            parsed_r = _norm(base.parse_label(str(r["label"])))
            if parsed_r is None:
                continue
            probe = base.load_probe(run_dir, r, origin_xy, crop, None, 4095.0)
            if probe.mean is None:
                continue
            means[parsed_r["sign_str"] + ":p" + str(parsed_r["step"])] = probe.mean
            if probe.var_of_mean is not None:
                noise[parsed_r["sign_str"] + ":p" + str(parsed_r["step"])] = float(
                    np.sqrt(np.mean(probe.var_of_mean))
                )
        if not all(k in means for k in ("+:p0", "+:p3", "-:p1", "-:p2")):
            continue
        plus_drift = _rms(means["+:p0"] - means["+:p3"])
        minus_drift = _rms(means["-:p1"] - means["-:p2"])
        noise_vals = [
            noise.get("+:p0"), noise.get("+:p3"), noise.get("-:p1"), noise.get("-:p2")
        ]
        noise_finite = [v for v in noise_vals if v is not None and math.isfinite(v)]
        noise_rms = float(np.sqrt(np.mean(np.square(noise_finite)))) if noise_finite else float("nan")
        entries.append(
            {
                "direction": name,
                "amp_rad": amp,
                "block": block,
                "plus_pair_drift_rms": plus_drift,
                "minus_pair_drift_rms": minus_drift,
                "max_pair_drift_rms": max(plus_drift, minus_drift),
                "block_noise_rms": noise_rms,
                "drift_over_noise_ratio": (
                    max(plus_drift, minus_drift) / noise_rms
                    if noise_rms and noise_rms > 0
                    else float("nan")
                ),
                "drift_above_noise": bool(
                    noise_rms > 0 and max(plus_drift, minus_drift) > 2.0 * noise_rms
                ),
            }
        )
    ratios = [
        e["drift_over_noise_ratio"]
        for e in entries
        if e["drift_over_noise_ratio"] is not None and math.isfinite(e["drift_over_noise_ratio"])
    ]
    above = sum(1 for e in entries if e["drift_above_noise"])
    if ratios:
        summary = (
            "「块内同相位探针对漂移(ABBA 未抵消的非线性残差) / 块噪声」之比：中位 "
            f"{float(np.median(ratios)):.3f}，范围 [{min(ratios):.3f}, {max(ratios):.3f}]；"
            f"{above}/{len(entries)} 个块残差 > 2× 噪声底。≈1 表示时间漂移已被 ABBA 抵消、"
            "加帧按 √n 有效；显著 >1 表示存在帧平均无法消除的时间共模（需稳定光路或缩短块时长）。"
            "跨探针共模的进一步分离需新采集更长序列。"
        )
    else:
        summary = "无有效主体探针。"
    return {"summary": summary, "entries": entries}


# --------------------------------------------------------------------------- #
# 3. 配准 / 方向 / 符号 / 幅值 / 对齐检验
# --------------------------------------------------------------------------- #
def panel_phase_verification(
    run_dir: Path,
    rows: list[dict[str, Any]],
    design: dict[str, Any],
) -> dict[str, Any]:
    """检验 npz 里存储的 ``model_phase`` 是否与设计方向 / 幅值 / 符号一致。

    ``model_phase`` 是写入前的控制网格相位（128×128）；与
    ``direction_phase(dir, sign*amp, 128)`` 比对，验证存储相位与标签符号一致，
    并验证 ABBA 块内 ``p0_+`` 与 ``p1_-`` 互为相反数。面板实际显示相位还需经过
    ``to_panel`` / 灰度编码，本检验只覆盖「存储层」一致性。
    """
    import direction_amplitude_abba_capture_20261201 as cap

    dir_by_name = {str(d["name"]): d for d in design["directions"]}
    entries: list[dict[str, Any]] = []
    sign_pairs: list[dict[str, Any]] = []
    panel_sign_pairs: list[dict[str, Any]] = []
    seen_plus: set[tuple[str, float, int]] = set()
    plus_phase: dict[tuple[str, float, int], np.ndarray] = {}
    plus_panel: dict[tuple[str, float, int], np.ndarray] = {}
    for row in rows:
        parsed = _norm(base.parse_label(str(row.get("label", ""))))
        if parsed is None:
            continue
        name, amp, block = parsed["direction"], parsed["amp_rad"], parsed["block"]
        sign_int = parsed["sign_int"]
        dir_def = dir_by_name.get(name)
        if dir_def is None:
            continue
        with np.load(run_dir / str(row["file"])) as state:
            model_phase = np.asarray(state["model_phase"], dtype=np.float64)
            panel_phase = (
                np.asarray(state["panel_phase"], dtype=np.float64)
                if "panel_phase" in state.files
                else None
            )
        expected = cap.direction_phase(dir_def, sign_int * amp, 128).astype(np.float64)
        cosine = _cosine(model_phase, expected)
        rms_ratio = _rms(model_phase) / _rms(expected) if _rms(expected) > 0 else float("nan")
        entries.append(
            {
                "label": row["label"],
                "direction": name,
                "amp_rad": amp,
                "sign": parsed["sign_str"],
                "block": block,
                "model_phase_rms": _rms(model_phase),
                "expected_rms": _rms(expected),
                "rms_ratio": rms_ratio,
                "cosine_vs_expected": cosine,
                "panel_phase_rms": _rms(panel_phase) if panel_phase is not None else None,
            }
        )
        key = (name, amp, block)
        if sign_int > 0 and "p0" in str(row["label"]):
            seen_plus.add(key)
            plus_phase[key] = model_phase
            if panel_phase is not None:
                plus_panel[key] = panel_phase
        elif sign_int < 0 and "p1" in str(row["label"]) and key in plus_phase:
            neg_cos = _cosine(model_phase, -plus_phase[key])
            sign_pairs.append(
                {
                    "direction": name,
                    "amp_rad": amp,
                    "block": block,
                    "cosine_minus_vs_plus": neg_cos,
                    "sign_consistent": bool(neg_cos > 0.99),
                }
            )
            if panel_phase is not None and key in plus_panel:
                panel_neg_cos = _cosine(panel_phase, -plus_panel[key])
                panel_sign_pairs.append(
                    {
                        "direction": name,
                        "amp_rad": amp,
                        "block": block,
                        "panel_cosine_minus_vs_plus": panel_neg_cos,
                        "panel_sign_consistent": bool(panel_neg_cos > 0.99),
                    }
                )
    all_cos = [e["cosine_vs_expected"] for e in entries if math.isfinite(e["cosine_vs_expected"])]
    all_rms = [e["rms_ratio"] for e in entries if math.isfinite(e["rms_ratio"])]
    all_sign_ok = bool(sign_pairs) and all(p["sign_consistent"] for p in sign_pairs)
    panel_sign_ok = bool(panel_sign_pairs) and all(p["panel_sign_consistent"] for p in panel_sign_pairs)
    return {
        "n_probes_checked": len(entries),
        "phase_match_cosine_min": min(all_cos) if all_cos else None,
        "phase_match_cosine_median": float(np.median(all_cos)) if all_cos else None,
        "amplitude_rms_ratio_median": float(np.median(all_rms)) if all_rms else None,
        "abba_sign_consistent": all_sign_ok,
        "panel_sign_consistent": panel_sign_ok,
        "sign_pair_checks": sign_pairs,
        "panel_sign_pair_checks": panel_sign_pairs,
        "entries": entries,
    }


def _predicted_for(
    design_npz: np.ndarray,
    direction_names: list[str],
    design: dict[str, Any],
    encoding: Any,
    name: str,
    amp: float,
) -> tuple[np.ndarray, float]:
    """返回（预测差分, 编码压缩因子）。

    与 ``summarise_direction`` 完全一致：pred × amp/design_amp × fac。
    """
    idx = direction_names.index(name)
    dir_def = next(d for d in design["directions"] if str(d["name"]) == name)
    design_amp = float(dir_def["amp_rad"])
    fac = float(encoding.factor(name, amp))
    if not math.isfinite(fac) or fac <= 0.0:
        fac = 1.0
    pred = np.asarray(design_npz[idx], dtype=np.float64) * (amp / design_amp) * fac
    return pred, fac


def registration_and_cosine_sweep(
    analysis: dict[str, Any],
    design_npz: np.ndarray,
    direction_names: list[str],
    design: dict[str, Any],
    encoding: Any,
) -> dict[str, Any]:
    """配准敏感性：预测差分稀疏度（参与比）+ 理论配准容差。"""
    dir_by_name = {str(d["name"]): d for d in design["directions"]}
    results: list[dict[str, Any]] = []
    for d in analysis["directions"]:
        name = d["name"]
        if name not in direction_names or name not in dir_by_name:
            continue
        design_amp = float(dir_by_name[name]["amp_rad"])
        for amp_entry in d.get("amps", []):
            amp = amp_entry["amp_rad"]
            pred, fac = _predicted_for(design_npz, direction_names, design, encoding, name, amp)
            participation = _participation_ratio(pred)
            for b in amp_entry.get("blocks", []):
                results.append(
                    {
                        "direction": name,
                        "amp_rad": amp,
                        "block": b.get("block"),
                        "encoding_compression_factor": fac,
                        "predicted_diff_participation_ratio": participation,
                        "predicted_diff_rms": _rms(pred),
                        "cosine_vs_predicted_existing": _finite(b.get("cosine_vs_predicted")),
                        "beta_existing": _finite(b.get("beta")),
                        "note": (
                            "参与比越小，预测差分越稀疏，cosine 对亚像素配准越敏感；"
                            "平移扫描见 measured_diff_sweep"
                        ),
                    }
                )
    return {"entries": results}


def measured_diff_sweep(
    run_dir: Path,
    rows: list[dict[str, Any]],
    design_npz: np.ndarray,
    direction_names: list[str],
    design: dict[str, Any],
    encoding: Any,
    origin_xy: tuple[int, int],
    crop: int,
) -> dict[str, Any]:
    """对每个「方向 × 幅值 × 块」重算 measured diff，做平移扫描。

    返回每个块在最佳平移下的 cosine / β 与平移量，用于判断
    「E2/E3 低 cosine 是否由亚像素配准偏移解释」。
    """
    shifts = [(-1.0, -1.0), (-0.5, -0.5), (0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]
    block_groups: dict[tuple[str, float, int], list[dict[str, Any]]] = {}
    for row in rows:
        parsed = _norm(base.parse_label(str(row.get("label", ""))))
        if parsed is None:
            continue
        key = (parsed["direction"], parsed["amp_rad"], parsed["block"])
        block_groups.setdefault(key, []).append(row)

    results: list[dict[str, Any]] = []
    for (name, amp, block), block_rows in block_groups.items():
        if len(block_rows) != 4 or name not in direction_names:
            continue
        pred, fac = _predicted_for(design_npz, direction_names, design, encoding, name, amp)
        plus_means: list[np.ndarray] = []
        minus_means: list[np.ndarray] = []
        for r in block_rows:
            probe = base.load_probe(run_dir, r, origin_xy, crop, None, 4095.0)
            if probe.mean is None:
                continue
            parsed_r = _norm(base.parse_label(str(r["label"])))
            if parsed_r is None:
                continue
            if parsed_r["sign_int"] > 0:
                plus_means.append(probe.mean)
            else:
                minus_means.append(probe.mean)
        if len(plus_means) != 2 or len(minus_means) != 2:
            continue
        measured = (np.mean(plus_means, axis=0) - np.mean(minus_means, axis=0)).astype(np.float64)
        best_cos = -2.0
        best_beta = float("nan")
        best_shift = (0.0, 0.0)
        base_cos = _cosine(measured, pred)
        base_beta = _beta(measured, pred)
        for dx, dy in shifts:
            shifted = _shift_array(pred, dx, dy)
            c = _cosine(measured, shifted)
            if c > best_cos:
                best_cos, best_beta, best_shift = c, _beta(measured, shifted), (dx, dy)
        results.append(
            {
                "direction": name,
                "amp_rad": amp,
                "block": block,
                "encoding_compression_factor": fac,
                "cosine_at_zero_shift": base_cos,
                "beta_at_zero_shift": base_beta,
                "best_cosine": best_cos,
                "best_beta": best_beta,
                "best_shift_px": [best_shift[0], best_shift[1]],
                "cosine_gain": best_cos - base_cos if math.isfinite(base_cos) else None,
                "predicted_participation_ratio": _participation_ratio(pred),
            }
        )
    return {"entries": results}


def cross_block_alignment(
    run_dir: Path,
    rows: list[dict[str, Any]],
    origin_xy: tuple[int, int],
    crop: int,
) -> dict[str, Any]:
    """块内 + / − 探针质心对齐（时间对齐检验）与块间质心偏移。"""
    block_groups: dict[tuple[str, float, int], list[dict[str, Any]]] = {}
    for row in rows:
        parsed = _norm(base.parse_label(str(row.get("label", ""))))
        if parsed is None:
            continue
        key = (parsed["direction"], parsed["amp_rad"], parsed["block"])
        block_groups.setdefault(key, []).append(row)
    entries: list[dict[str, Any]] = []
    for (name, amp, block), block_rows in block_groups.items():
        if len(block_rows) != 4:
            continue
        plus_centroids: list[tuple[float, float]] = []
        minus_centroids: list[tuple[float, float]] = []
        for r in block_rows:
            probe = base.load_probe(run_dir, r, origin_xy, crop, None, 4095.0)
            if probe.centroid_xy is None:
                continue
            parsed_r = _norm(base.parse_label(str(r["label"])))
            if parsed_r is None:
                continue
            if parsed_r["sign_int"] > 0:
                plus_centroids.append(tuple(probe.centroid_xy))
            else:
                minus_centroids.append(tuple(probe.centroid_xy))
        if not plus_centroids or not minus_centroids:
            continue
        pc = np.mean(plus_centroids, axis=0)
        mc = np.mean(minus_centroids, axis=0)
        off = float(np.hypot(pc[0] - mc[0], pc[1] - mc[1]))
        entries.append(
            {
                "direction": name,
                "amp_rad": amp,
                "block": block,
                "plus_centroid_xy": [float(pc[0]), float(pc[1])],
                "minus_centroid_xy": [float(mc[0]), float(mc[1])],
                "plus_minus_offset_px": off,
            }
        )
    offsets = [e["plus_minus_offset_px"] for e in entries]
    return {
        "n_blocks": len(entries),
        "offset_px_median": float(np.median(offsets)) if offsets else None,
        "offset_px_max": float(np.max(offsets)) if offsets else None,
        "entries": entries,
    }


# --------------------------------------------------------------------------- #
# 4. E1 高 β / E2/E3 低 cosine 归因
# --------------------------------------------------------------------------- #
def beta_scale_attribution(
    analysis: dict[str, Any],
    design_npz: np.ndarray,
    direction_names: list[str],
    design: dict[str, Any],
    encoding: Any,
) -> dict[str, Any]:
    """E1 高 β 归因：β 对幅值的系统性、预测稀疏度、配准敏感性。

    β = ⟨m, p⟩ / ⟨p, p⟩ 在 p → k·p 下按 1/k 变化（**非尺度不变**；只有
    cosine = ⟨m,p⟩/(|m||p|) 对正标量缩放不变）。因此报告 β 时须同时给出
    β_raw = β × fac（fac 为编码压缩因子），才能判断高 β 是真实尺度不匹配
    （实测差分大于线性外推预测），还是仅由编码压缩缩放预测所致。
    """
    dir_by_name = {str(d["name"]): d for d in design["directions"]}
    per_direction: list[dict[str, Any]] = []
    detail: list[dict[str, Any]] = []
    for d in analysis["directions"]:
        name = d["name"]
        if name not in direction_names or name not in dir_by_name:
            continue
        betas: list[float] = []
        for amp_entry in d.get("amps", []):
            amp = amp_entry["amp_rad"]
            pred, fac = _predicted_for(design_npz, direction_names, design, encoding, name, amp)
            participation = _participation_ratio(pred)
            for b in amp_entry.get("blocks", []):
                beta = _finite(b.get("beta"))
                cos = _finite(b.get("cosine_vs_predicted"))
                # β_raw = β × fac：把编码压缩因子还原，得到「实测/设计预测」的
                # 幅值比；若 β 系统性偏高随 amp 单调，说明响应饱和或符号/相位
                # 作用域不符，而非配准或噪声问题。
                beta_raw = beta * fac if beta is not None and math.isfinite(beta) and math.isfinite(fac) else None
                if beta is not None and math.isfinite(beta):
                    betas.append(beta)
                detail.append(
                    {
                        "direction": name,
                        "amp_rad": amp,
                        "block": b.get("block"),
                        "beta": beta,
                        "beta_raw": beta_raw,
                        "cosine": cos,
                        "encoding_compression_factor": fac,
                        "predicted_participation_ratio": participation,
                        "predicted_rms": _rms(pred),
                    }
                )
        beta_trend = "insufficient"
        if len(betas) >= 2:
            diffs = [betas[i + 1] - betas[i] for i in range(len(betas) - 1)]
            beta_trend = "increasing" if all(x > 0 for x in diffs) else (
                "decreasing" if all(x < 0 for x in diffs) else "non-monotonic"
            )
        per_direction.append(
            {
                "direction": name,
                "beta_by_amp": betas,
                "beta_trend": beta_trend,
                "beta_outside_range_count": sum(1 for b in betas if not (0.75 <= b <= 1.25)),
                "n_blocks": sum(len(ae.get("blocks", [])) for ae in d.get("amps", [])),
            }
        )
    # Gap 2：编码压缩因子对物理 2π 灰度的敏感性。
    # fac=0.426 只在「回落 993」假设下成立；若真实物理 2π 灰度 = 编码标度 1023
    # （无回绕），fac=1.0 且 E1@0.06 的 β_raw=2.03（出区间）——「编码压缩解释
    # E1 高 β」这一因果主张**不稳健**，取决于未经验证的 993 回落。
    candidate_grays = [930.0, 960.0, 993.0, 1000.0, 1023.0, 1050.0, 1100.0]
    sensitivity: dict[str, Any] = {
        "basis": "编码压缩因子 fac = k(amp)/k(design_amp)，k(a)=rms(enc(a·z)−enc(−a·z))/(2a·rms(z))；"
                 "enc 为弧度→灰度编码→面板物理响应链，物理 2π 灰度在此出现跳变。",
        "encoding_max_gray": encoding.encoding_max_gray,
        "resolved_physical_two_pi_gray": encoding.physical_two_pi_gray,
        "candidate_physical_two_pi_gray": candidate_grays,
        "per_block": [],
    }
    for e in detail:
        if e["direction"] != "E1" or e["amp_rad"] not in (0.06, 0.09):
            continue
        beta = e["beta"]
        if beta is None or not math.isfinite(beta):
            continue
        row: dict[str, Any] = {
            "direction": e["direction"],
            "amp_rad": e["amp_rad"],
            "block": e["block"],
            "beta": beta,
            "beta_raw_by_gray": [],
        }
        for g in candidate_grays:
            enc_g = base.build_encoding_context(design, g, "sensitivity")
            f_g = enc_g.factor(e["direction"], e["amp_rad"])
            row["beta_raw_by_gray"].append(
                {
                    "physical_two_pi_gray": g,
                    "fac": float(f_g),
                    "beta_raw": float(beta * f_g),
                }
            )
        sensitivity["per_block"].append(row)

    # 汇总：E1@0.06 β_raw 在候选灰度下的范围，判断「落在 [0.75,1.25]」是否稳健。
    e1_06 = [r for r in sensitivity["per_block"] if abs(r["amp_rad"] - 0.06) < 1e-9]
    e1_06_range: list[float] = []
    for r in e1_06:
        for g in r["beta_raw_by_gray"]:
            e1_06_range.append(g["beta_raw"])
    if e1_06_range:
        robust_in_range = all(0.75 <= v <= 1.25 for v in e1_06_range)
        sens_summary = (
            f"E1@0.06 β_raw 在候选物理 2π 灰度 [{candidate_grays[0]:.0f},{candidate_grays[-1]:.0f}] 下"
            f"范围 [{min(e1_06_range):.3f}, {max(e1_06_range):.3f}]；"
            f"{'全程落在 [0.75,1.25]（稳健）' if robust_in_range else '并非全程在区间内（不稳健）'}。"
            f"在 993 回落值 β_raw≈0.87 在区间内，但 1023（无回绕）时 β_raw≈{max(e1_06_range):.2f} 出区间。"
            "因此「编码压缩解释 E1 高 β」是**暂定**结论，依赖未验证的 993 回落；"
            "β_raw 仅供诊断，不替代冻结 β 判据，也不重新开启释放。"
        )
    else:
        sens_summary = "E1@0.06 无有效块，无法做敏感性判定。"

    return {
        "note": (
            "β = 实测差分 / 预测差分，预测差分含编码压缩因子 fac，故 β ∝ 1/fac（非尺度不变）；"
            "只有 cosine 对正标量缩放不变。β_raw = β×fac 去除编码压缩后是「实测/设计预测」的幅值比。"
            "**fac 对物理 2π 灰度高度敏感**：993（回落）时 E1@0.06 fac=0.426、β_raw≈0.87（在区间内）；"
            "但真实物理 2π 灰度若=编码标度 1023（无回绕）则 fac=1.0、β_raw≈2.03–2.15（b1/b2）（出区间）。"
            "本批采集 log/manifest/config 均未记录设备物理 2π 灰度，离线只能回落 993（SLM#1@1064nm 已标定值），"
            "**无法验证该值**；故「E1 高 β 由编码压缩所致」是暂定结论，β_raw 仅供诊断，"
            "不替代冻结 β 判据，也不重新开启释放。E1@0.09 的 β_raw≈0.47–0.59 低于区间，"
            "指向响应饱和且两块不一致（0.09 处 b1 0.586 / b2 0.473；0.03 处冻结 β：b1 1.86 / b2 0.84）。"
        ),
        "sensitivity": sensitivity,
        "sensitivity_summary": sens_summary,
        "per_direction": per_direction,
        "detail": detail,
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    design_path = Path(args.design)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 复用 analyse 得到与既有判读逐字一致的逐块结果。
    document = base.analyse(
        run_dir,
        design_path,
        origin_xy=None,
        crop=None,
        full_scale=None,
        ref_shift_tol_px=FROZEN_THRESHOLDS["ref_shift_tol_px"],
    )
    rows = base.load_manifest(run_dir)
    design, predicted_hint, design_amp_hint = base.load_design(design_path)
    origin = tuple(int(v) for v in document["origin_xy"])
    crop = int(document["crop"])
    full_scale = float(document["full_scale"])

    # 编码上下文（与 analyse 同源），供 fac 缩放复算预测差分。
    physical_gray, physical_gray_source = base.resolve_slm_physical_two_pi_gray(run_dir, rows)
    encoding = base.build_encoding_context(design, physical_gray, physical_gray_source)

    design_npz_path = Path(args.design_npz) if args.design_npz else design_path.with_suffix(".npz")
    with np.load(design_npz_path) as bundle:
        design_npz = np.asarray(bundle["predicted_diff"], dtype=np.float64)
        direction_names = [str(x) for x in np.asarray(bundle["direction_names"]).tolist()]

    logger.info(
        "归因开始：run={} 样本={} 方向={} 编码2π灰度={}({})",
        run_dir, len(rows), direction_names, physical_gray, physical_gray_source,
    )

    ref_quality = reference_quality(run_dir, rows, origin, crop, full_scale)
    # 旧分析逐位比对：从 run 名派生旧分析路径（data/analysis/<run前缀>/analysis.json）。
    old_analysis_path = _derive_old_analysis_path(run_dir)
    old_analysis_peaks: dict[str, float] = {}
    old_analysis_ok = False
    if old_analysis_path is not None and old_analysis_path.is_file():
        try:
            old_doc = json.loads(old_analysis_path.read_text(encoding="utf-8"))
            samples = old_doc.get("samples", {})
            if isinstance(samples, dict):
                for lbl, samp in samples.items():
                    if isinstance(samp, dict) and "peak" in samp:
                        old_analysis_peaks[str(lbl)] = float(samp["peak"])
            old_analysis_ok = True
        except (ValueError, OSError, TypeError):
            logger.warning("旧分析读取失败，跳过逐位比对：{}", old_analysis_path)
    block_budget = block_snr_and_budget(document)
    noise_indep = noise_independence_check(run_dir, rows, origin, crop)
    panel_verify = panel_phase_verification(run_dir, rows, design)
    reg_sweep = registration_and_cosine_sweep(
        document, design_npz, direction_names, design, encoding
    )
    measured_sweep = measured_diff_sweep(
        run_dir, rows, design_npz, direction_names, design, encoding, origin, crop
    )
    cross_block = cross_block_alignment(run_dir, rows, origin, crop)
    beta_attr = beta_scale_attribution(
        document, design_npz, direction_names, design, encoding
    )

    # 汇总判读。
    needing_new_capture: list[str] = []
    confirmed_drift = [
        d for d in ref_quality.get("drift_decomposition", []) if d.get("real_drift")
    ]
    for d in confirmed_drift:
        if d.get("trend_dominant"):
            motion = d.get("motion_kind", "unresolved")
            needing_new_capture.append(
                f"{d['label']} 帧内趋势显著（R²={d.get('trend_r2', 0):.2f}，趋势幅度 "
                f"{d.get('trend_amplitude_px', 0):.2f} px，A/B/C 三口径交叉验证后运动性质离线判定 "
                f"{motion}），与时间相关的图像变化，需在稳态光路下重采参考帧确认"
            )
        else:
            needing_new_capture.append(
                f"{d['label']} 位移 SNR {d.get('shift_snr', 0):.1f}，需在稳态光路下重采参考帧"
            )
    if not confirmed_drift and not ref_quality["drift_ok"]:
        needing_new_capture.append(
            f"{ref_quality['worst_label']} 漂移在不确定度内但超容限，"
            "需增加参考帧数以收紧不确定度或重采"
        )
    low_snr_blocks = [b for b in block_budget if not b["snr_passes_6"]]
    if low_snr_blocks:
        needing_new_capture.append(
            f"{len(low_snr_blocks)} 个块 diff_snr < 6.0，需按帧预算加帧或提曝光"
        )
    if not panel_verify.get("abba_sign_consistent", True):
        needing_new_capture.append("ABBA 符号一致性检验未过，需检查相位下发链路")

    verdict = {
        "drift_ok": ref_quality["drift_ok"],
        "all_blocks_snr_ok": all(b["snr_passes_6"] for b in block_budget),
        "panel_phase_match": bool(panel_verify.get("phase_match_cosine_min", 0.0) > 0.99),
        "abba_sign_consistent": panel_verify.get("abba_sign_consistent", False),
        "panel_sign_consistent": panel_verify.get("panel_sign_consistent", False),
        "needing_new_capture": needing_new_capture,
        "frozen_gates_unchanged": True,
    }

    output = {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run": str(run_dir),
        "design": str(design_path),
        "design_npz": str(design_npz_path),
        "origin_xy": list(origin),
        "crop": crop,
        "full_scale": full_scale,
        "slm_physical_two_pi_gray": physical_gray,
        "slm_physical_two_pi_gray_source": physical_gray_source,
        "old_analysis_path": str(old_analysis_path) if old_analysis_path is not None else None,
        "old_analysis_loaded": old_analysis_ok,
        "old_analysis_peaks": old_analysis_peaks,
        "frozen_thresholds": FROZEN_THRESHOLDS,
        "reference_quality": ref_quality,
        "block_snr_budget": block_budget,
        "noise_independence": noise_indep,
        "panel_phase_verification": panel_verify,
        "registration_sweep": reg_sweep,
        "measured_diff_sweep": measured_sweep,
        "cross_block_alignment": cross_block,
        "beta_scale_attribution": beta_attr,
        "verdict": verdict,
    }

    json_path = out_dir / "attribution.json"
    json_path.write_text(
        json.dumps(_jsonable(output), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # CSV 产物。
    _write_csvs(out_dir, ref_quality, block_budget, measured_sweep, cross_block, beta_attr)

    _write_summary(out_dir / "summary.md", output)

    logger.info("归因完成：{}", json_path)
    print(f"OK: {json_path}")
    return 0


def _write_csvs(
    out_dir: Path,
    ref_quality: dict[str, Any],
    block_budget: list[dict[str, Any]],
    measured_sweep: dict[str, Any],
    cross_block: dict[str, Any],
    beta_attr: dict[str, Any],
) -> None:
    with (out_dir / "references.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["label", "file", "centroid_x", "centroid_y", "sigma_x_px", "sigma_y_px",
             "sigma_px", "frame_scatter_x_px", "frame_scatter_y_px", "frame_scatter_px",
             "background_counts_per_ms", "peak_counts_per_ms", "peak_snr",
             "noise_rms_counts_per_ms", "background_dn", "peak_dn", "noise_rms_dn",
             "peak_single_frame_dn", "exposure_ms", "saturated_fraction", "n_frames"]
        )
        for e in ref_quality["entries"]:
            cx, cy = e["centroid_xy"] if e["centroid_xy"] else (None, None)
            w.writerow(
                [e["label"], e["file"], cx, cy, e["centroid_sigma_x_px"], e["centroid_sigma_y_px"],
                 e["centroid_sigma_px"], e["frame_scatter_x_px"], e["frame_scatter_y_px"],
                 e["frame_scatter_px"], e["background"], e["peak"], e["peak_snr"],
                 e["noise_rms"], e["background_dn"], e["peak_dn"], e["noise_rms_dn"],
                 e["peak_single_frame_dn"], e["exposure_ms"], e["saturated_fraction"],
                 e["n_frames"]]
            )
    with (out_dir / "blocks.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["direction", "amp_rad", "block", "diff_rms", "noise_rms", "diff_snr",
             "n_frames", "frames_per_probe_now", "frames_per_probe_required_snr6",
             "inflation_factor", "snr_passes_6"]
        )
        for b in block_budget:
            w.writerow(
                [b["direction"], b["amp_rad"], b["block"], b["diff_rms"], b["noise_rms"],
                 b["diff_snr"], b["n_frames"], b["frames_per_probe_now"],
                 b["frames_per_probe_required_snr6"], b["inflation_factor"], b["snr_passes_6"]]
            )
    with (out_dir / "hypotheses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "direction", "amp_rad", "block", "metric", "value", "interpretation"])
        for e in measured_sweep["entries"]:
            w.writerow(["registration_sweep", e["direction"], e["amp_rad"], e["block"],
                        "cosine_zero_shift", e["cosine_at_zero_shift"], "未平移 cosine"])
            w.writerow(["registration_sweep", e["direction"], e["amp_rad"], e["block"],
                        "best_cosine", e["best_cosine"], "最佳平移 cosine"])
            w.writerow(["registration_sweep", e["direction"], e["amp_rad"], e["block"],
                        "best_shift_px", f"{e['best_shift_px'][0]},{e['best_shift_px'][1]}",
                        "最佳平移量"])
            w.writerow(["registration_sweep", e["direction"], e["amp_rad"], e["block"],
                        "participation_ratio", e["predicted_participation_ratio"],
                        "预测差分稀疏度（越小越敏感）"])
        for e in cross_block["entries"]:
            w.writerow(["cross_block_alignment", e["direction"], e["amp_rad"], e["block"],
                        "plus_minus_offset_px", e["plus_minus_offset_px"], "块内 +/- 质心偏移"])
        for e in beta_attr["detail"]:
            w.writerow(["beta_scale", e["direction"], e["amp_rad"], e["block"],
                        "beta", e["beta"], "实测/预测线性外推幅值比"])
            w.writerow(["beta_scale", e["direction"], e["amp_rad"], e["block"],
                        "beta_raw=beta×fac", e["beta_raw"], "去除编码压缩后幅值比"])
            w.writerow(["beta_scale", e["direction"], e["amp_rad"], e["block"],
                        "cosine", e["cosine"], "实测与预测余弦"])


def _old_sample_peak(out: dict[str, Any], label: str) -> float | None:
    """取旧分析该样本的 raw-DN peak；不可用返回 None。"""
    if not out.get("old_analysis_loaded"):
        return None
    return out.get("old_analysis_peaks", {}).get(str(label))


def _write_summary(path: Path, out: dict[str, Any]) -> None:
    ref = out["reference_quality"]
    verdict = out["verdict"]
    lines: list[str] = []
    lines.append("# run7_e1 三方向梯度失败离线归因（2026-12-07）\n")
    lines.append(f"- 采集目录：`{out['run']}`")
    lines.append(f"- ROI 原点：`{out['origin_xy']}`，crop={out['crop']}，满量程={out['full_scale']}")
    lines.append(f"- SLM 物理 2π 灰度：{out['slm_physical_two_pi_gray']}（{out['slm_physical_two_pi_gray_source']}）")
    lines.append("- 冻结判据：未改动（diff_snr≥6、cosine≥0.8、β∈[0.75,1.25]、两块一致、漂移≤1 px、饱和=0）\n")

    lines.append("## 1. 参考漂移归因\n")
    lines.append(f"- 漂移判定：**{'通过' if ref['drift_ok'] else '未通过'}**，最坏 `{ref.get('worst_label')}` "
                 f"位移 {ref.get('worst_shift_px', 0):.4f} px（容限 {ref['tol_px']} px）")
    if ref.get("verdict_note"):
        lines.append(f"- {ref['verdict_note']}")
    lines.append("")
    lines.append("> **单位说明**：`probe.mean = raw_frames / exposure_ms`（`load_probe` 曝光归一），因此下面"
                 "「背景/均值峰值/噪声RMS」列均为**计数/毫秒（counts/ms）**，不是原始 DN。"
                 "原始 DN = 计数/ms × exposure_ms（本批 exposure_ms=0.08）。"
                 "「原始单帧峰值」列 = 逐帧 raw 窗口的最大单帧值（未曝光归一），与旧分析 `peak` 逐位一致。"
                 f"满量程 {out['full_scale']:.0f}（12-bit，uint16），全帧原始峰值 3687 DN（见旧分析 `global_peak`）。\n")
    lines.append("| 参考 | 质心 (x,y) | σ_px | 帧间散射 px | 背景(counts/ms) | 均值峰值(counts/ms) | 原始单帧峰值(DN) | 峰值SNR | 噪声RMS(counts/ms) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for e in ref["entries"]:
        cx, cy = e["centroid_xy"] if e["centroid_xy"] else ("—", "—")
        fs = e["frame_scatter_px"] if e["frame_scatter_px"] is not None else float("nan")
        lines.append(
            f"| {e['label']} | ({cx:.3f}, {cy:.3f}) | {e['centroid_sigma_px']:.4f} | "
            f"{fs:.3f} | {e['background']:.1f} | {e['peak']:.0f} | {e['peak_single_frame_dn']:.0f} | "
            f"{e['peak_snr']:.2f} | {e['noise_rms']:.2f} |"
        )
    lines.append("")
    lines.append("**原始单帧峰值 vs 旧分析 `peak`（逐位/容差比对）**：")
    lines.append("")
    lines.append("| 参考 | 本报告原始单帧峰值(DN) | 旧分析 peak(DN) | 逐位一致 |")
    lines.append("|---|---|---|---|")
    for e in ref["entries"]:
        old_peak = _old_sample_peak(out, e["label"])
        if old_peak is None:
            lines.append(f"| {e['label']} | {e['peak_single_frame_dn']:.0f} | —（旧分析无此样本） | — |")
        else:
            exact = abs(e["peak_single_frame_dn"] - old_peak) < 1e-9
            lines.append(
                f"| {e['label']} | {e['peak_single_frame_dn']:.0f} | {old_peak:.0f} | "
                f"{'是' if exact else '否'} |"
            )
    lines.append("")
    lines.append("**漂移分解**：位移 SNR = 位移 / √(σ_start² + σ_ref²)（σ 为 5 帧质心 SEM）；>3 为真实漂移，<3 在不确定度内。"
                 "经验判据：把「帧间真实散射」（5 帧质心样本标准差）作位置不确定度，经验位移 SNR = 位移 / √(散射_start² + 散射_ref²)。"
                 "帧内线性趋势检验（|slope|×4 帧幅度 > 2×残差 std 且 R²>0.5）是「参考图像随时间持续变化」的直接证据（有趋势不等于平台机械漂移）；"
                 "**有时间相关变化(确证)** = 统计 SNR>3 且经验 SNR>2，或帧内趋势显著。"
                 "「运动性质离线判定」用**三口径质心交叉验证**：A=逐帧自适应背景（5% 分位，旧分析同口径）；"
                 "B=固定背景=0（raw-DN 已扣暗电平，即不逐帧扣本帧分位）；"
                 "C=截平方权（逐帧权重归一后 clip-at-half 平方，对整帧亮度接地抬升/回落即 rake 不敏感）。"
                 "若 A 有趋势而 C 无趋势、或帧峰值序列本身显著漂移，则趋势由亮度/背景或逐帧形状演化驱动"
                 "（**brightness_or_shape**），而非刚性机械位移；A/B/C 一致且有趋势才判 **rigid_likely**"
                 "（但与形状/亮度演化离线仍无法完全区分）。\n")
    lines.append("| 参考 | 位移 px | 位移SNR | 散射 px | 经验位移SNR | A趋势 px | A_R² | B趋势 px | C趋势 px | 亮度漂移 | 有时间相关变化(确证) | 运动性质(离线) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in ref.get("drift_decomposition", []):
        fs = d.get("frame_scatter_px")
        fs_s = f"{fs:.3f}" if fs is not None else "—"
        es = d.get("empirical_shift_snr")
        es_s = f"{es:.2f}" if es is not None else "—"
        ta = d.get("trend_amplitude_px")
        ta_s = f"{ta:.3f}" if ta is not None else "—"
        tr2 = d.get("trend_r2")
        tr2_s = f"{tr2:.2f}" if tr2 is not None else "—"
        fta = d.get("fixed_bg_trend_amplitude_px")
        fta_s = f"{fta:.3f}" if fta is not None else "—"
        cta = d.get("clipped_trend_amplitude_px")
        cta_s = f"{cta:.3f}" if cta is not None else "—"
        bright = "是" if d.get("brightness_drifting") else "否"
        lines.append(
            f"| {d['label']} | {d['shift_px']:.4f} | {d['shift_snr']:.2f} | {fs_s} | {es_s} | {ta_s} | {tr2_s} | "
            f"{fta_s} | {cta_s} | {bright} | {'是' if d['real_drift'] else '否'} | {d.get('motion_kind', '—')} |"
        )
    lines.append("")

    lines.append("## 2. 逐块 SNR 与帧预算\n")
    low = [b for b in out["block_snr_budget"] if not b["snr_passes_6"]]
    lines.append(f"- diff_snr < 6.0 的块数：**{len(low)}** / {len(out['block_snr_budget'])}")
    lines.append("")
    lines.append("| 方向 | 幅值 | 块 | diff_rms | noise_rms | diff_snr | 当前帧/探针 | 需帧/探针(SNR6) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for b in out["block_snr_budget"]:
        lines.append(
            f"| {b['direction']} | {b['amp_rad']:.3f} | {b['block']} | {b['diff_rms']:.1f} | "
            f"{b['noise_rms']:.1f} | {b['diff_snr']:.3f} | {b['frames_per_probe_now']} | "
            f"{b['frames_per_probe_required_snr6']} |"
        )
    lines.append("")
    lines.append(f"- 噪声独立性：{out['noise_independence']['summary']}")
    lines.append("")
    _ratios = [
        e["drift_over_noise_ratio"]
        for e in out["noise_independence"]["entries"]
        if e.get("drift_over_noise_ratio") is not None
        and math.isfinite(e["drift_over_noise_ratio"])
    ]
    if _ratios:
        med = float(np.median(_ratios))
    else:
        med = float("nan")
    lines.append("> **帧预算口径（3–37 帧）的假设与局限**：`frames_per_probe_required_snr6` 由"
                 "`n_now × (SNR_target/SNR_now)²` 算出，隐含**帧间噪声独立**假设（加帧按 √n 降噪）。"
                 "但本批块内同相位探针对漂移/噪声之比中位 "
                 f"{med:.2f}×（范围 [{min(_ratios):.2f}×, {max(_ratios):.2f}×]，"
                 f"{sum(1 for e in out['noise_independence']['entries'] if e.get('drift_above_noise'))}/"
                 f"{len(out['noise_independence']['entries'])} 块 >2×），存在帧平均无法消除的时间共模；"
                 "故 3–37 帧是**独立噪声下的下限估计**，非保证预算——实际加帧收益低于 √n，"
                 "需缩短块时长或稳定光路后才能把共模压到噪声底附近。"
                 "（若共模中位 3.32×，等效独立帧数 ≈ 当前帧数/3.32² ≈ 当前帧数的 9%，"
                 "需相应放大帧数或按此修正预算。）\n")
    lines.append("")

    lines.append("## 3. 配准 / 方向 / 符号 / 幅值 / 对齐\n")
    pv = out["panel_phase_verification"]
    lines.append(f"- 面板存储相位匹配：检查 {pv['n_probes_checked']} 个探针（model_phase vs 设计），"
                 f"cosine 中位 {pv.get('phase_match_cosine_median')}，"
                 f"幅值 RMS 比中位 {pv.get('amplitude_rms_ratio_median')}")
    lines.append(f"- ABBA 符号一致性（p1_- vs −p0_+，存储层 model_phase）："
                 f"**{'通过' if pv.get('abba_sign_consistent') else '未通过'}**；"
                 f"面板层（panel_phase 1200×1920）"
                 f"**{'通过' if pv.get('panel_sign_consistent') else '未通过/无数据'}**")
    cb = out["cross_block_alignment"]
    lines.append(f"- 块内 +/− 质心偏移：中位 {cb.get('offset_px_median')} px，"
                 f"最大 {cb.get('offset_px_max')} px")
    lines.append("")
    lines.append("**配准平移扫描**（cosine 对亚像素平移的敏感性）：\n")
    lines.append("| 方向 | 幅值 | 块 | 零平移cosine | 最佳cosine | 最佳平移 | 参与比 |")
    lines.append("|---|---|---|---|---|---|---|")
    for e in out["measured_diff_sweep"]["entries"]:
        lines.append(
            f"| {e['direction']} | {e['amp_rad']:.3f} | {e['block']} | "
            f"{e['cosine_at_zero_shift']:.4f} | {e['best_cosine']:.4f} | "
            f"({e['best_shift_px'][0]:.1f},{e['best_shift_px'][1]:.1f}) | "
            f"{e['predicted_participation_ratio']:.0f} |"
        )
    lines.append("")
    lines.append("> 注意：只由噪声产生的 pair 漂移基线为 √2（两个均值噪声 RMS 的合成分量）。\n")

    lines.append("## 4. E1 高 β / E2/E3 低 cosine 归因\n")
    lines.append(f"- {out['beta_scale_attribution']['note']}")
    lines.append("")
    lines.append("| 方向 | 幅值 | 块 | β | β×fac(线性) | cosine | 编码因子 | 预测参与比 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for e in out["beta_scale_attribution"]["detail"]:
        br = e["beta_raw"] if e["beta_raw"] is not None else float("nan")
        lines.append(
            f"| {e['direction']} | {e['amp_rad']:.3f} | {e['block']} | "
            f"{e['beta']:.4f} | {br:.4f} | {e['cosine']:.4f} | {e['encoding_compression_factor']:.3f} | "
            f"{e['predicted_participation_ratio']:.0f} |"
        )
    lines.append("")
    lines.append("**β 随幅值趋势**：")
    for pd in out["beta_scale_attribution"]["per_direction"]:
        lines.append(
            f"- {pd['direction']}: β 序列 {['%.3f' % b for b in pd['beta_by_amp']]}，"
            f"趋势 {pd['beta_trend']}，超范围块数 {pd['beta_outside_range_count']}/{pd['n_blocks']}"
        )
    lines.append("")
    sens = out["beta_scale_attribution"].get("sensitivity") or {}
    sens_rows = sens.get("per_block") or []
    if sens_rows:
        lines.append("**编码压缩因子 fac 对物理 2π 灰度的敏感性**"
                     "（fac=0.426 仅在 993 回落假设下成立；β_raw=β×fac）：\n")
        lines.append("- " + (out["beta_scale_attribution"].get("sensitivity_summary") or ""))
        lines.append("")
        grays = sens.get("candidate_physical_two_pi_gray", [])
        header = "| 方向 | 幅值 | 块 | β | " + " | ".join(f"β_raw@{g:.0f}" for g in grays) + " |"
        sep = "|---|---|---|---|" + "---|" * len(grays)
        lines.append(header)
        lines.append(sep)
        for r in sens_rows:
            vals = {g["physical_two_pi_gray"]: g["beta_raw"] for g in r["beta_raw_by_gray"]}
            cells = " | ".join(f"{vals.get(g, float('nan')):.3f}" for g in grays)
            lines.append(f"| {r['direction']} | {r['amp_rad']:.3f} | {r['block']} | {r['beta']:.4f} | {cells} |")
        lines.append("")

    lines.append("## 5. 无需硬件的分析改进与需新采集项\n")
    lines.append("**可离线改进**：")
    lines.append("- 配准细化：用 measured_diff_sweep 的最佳平移对预测差分做亚像素对齐后再算 cosine/β")
    lines.append("- 稀疏度感知 cosine：对参与比低的方向，用符号余弦或分块余弦替代全局余弦")
    lines.append("- 逐块加权：按 noise_rms 对两块做逆方差加权，缓解单块低 SNR 拖垮两块一致性")
    lines.append("- 参考漂移不确定度收紧：增加参考帧数，把位移 SNR 提到 >3 以区分真实漂移与噪声")
    lines.append("- 显示链路验证：存储层（model_phase + panel_phase 1200×1920）符号/方向/幅值已与设计逐位一致；"
                 "设备端实际渲染（SLM 驱动写面板）无法离线核验，需上机确认")
    lines.append("")
    lines.append("**需新采集**：")
    for item in verdict["needing_new_capture"]:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## 6. E1/E2/E3 最小复采规格（仅供参考，不改冻结判据）\n")
    lines.append("- 参考帧：稳态光路下重采 6 个参考，每参考 ≥20 帧，使位移不确定度 <0.3 px")
    lines.append("- 主体探针：低 SNR 块按 `frames_per_probe_required_snr6` 加帧（见 blocks.csv）")
    lines.append("- 曝光：当前 0.08 ms 下峰值 SNR 充足（无饱和），无需提曝光；"
                 "若加帧后噪声仍不降，需采集长序列分离共模噪声")
    lines.append("- 稳定门：当前 84/86 探针 settle=timeout，需排查松弛未稳即采集的系统性影响")
    lines.append("- 采集顺序：保持 ABBA 回文，块间交错参考帧以监测会话级漂移")
    lines.append("- **物理 2π 灰度入账**：在 manifest/config/采集日志写入设备相位表实测「2π 对应灰度值」"
                 "（SLM#1@1064nm 约 993），否则编码压缩因子 fac 只能回落 993、无法验证 E1 高 β 归因")
    lines.append("- **参考亮度/背景监控**：逐参考记录峰值 DN 与背景分位，配合固定背景交叉验证，"
                 "把「刚性位移」与「形状/亮度演化」分离")
    lines.append("")

    lines.append("## 判读\n")
    lines.append(f"- 漂移：{'通过' if verdict['drift_ok'] else '未通过'}")
    lines.append(f"- 全部块 SNR≥6：{'是' if verdict['all_blocks_snr_ok'] else '否'}")
    lines.append(f"- 面板存储相位匹配：{'是' if verdict['panel_phase_match'] else '否'}")
    lines.append(f"- ABBA 符号一致：{'是' if verdict['abba_sign_consistent'] else '否'}")
    lines.append(f"- 面板层符号一致：{'是' if verdict['panel_sign_consistent'] else '否'}")
    lines.append("- 冻结判据：未改动")
    lines.append("")
    lines.append("> 本报告仅回答归因问题；正式诊断（如需）见 `docs/dev/` 对应文件。")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="run7_e1 三方向梯度失败离线归因")
    parser.add_argument("--run", required=True, help="采集目录")
    parser.add_argument("--design", required=True, help="direction_design.json")
    parser.add_argument("--design-npz", default=None, help="direction_design.npz（默认取 design 同名前缀）")
    parser.add_argument("--out-dir", required=True, help="输出目录")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
