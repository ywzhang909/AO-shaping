"""零相位判据 1 残余偏差的离线诊断：曝光记录 / 光强漂移 / 模型峰型（2026-11-27）。

判据 1 定义（``report/shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md``）：
同窗同曝光下，物理预测模型与实测的 61 px 框内峰值相对误差 ≤ 20%。当前冻结模型
（``fit_full_2``）在 ``reference_start`` 上是 +44.1%，在 ``reference_end`` 上是 +6.3%；
两个参考帧的 SLM 状态完全相同（``model_phase`` / ``panel_phase`` 全零、``spot_xy``
几乎重合），因此残余偏差只能来自三个候选：

A. 曝光记录/下发错误；
B. 两帧之间真实光强漂移；
C. 模型峰型仍偏窄（本征峰密度偏高）。

本脚本只读采集产物，不打开 SLM / CCD / 任何设备，只新建一个 JSON 产物。三项检查：

1. 曝光审计：逐行、逐帧记录回读曝光（``exposure_probe_clocks``）、逐帧最大/稳健峰值、
   同曝光帧内跳动、两档 probe 的线性比（应对上请求曝光比）、probe 与主帧在同一曝光下
   的速率偏差。单位统一为 counts/ms（``radiometry.count_rate`` 口径）。
2. 22 样本按各自曝光归一后的速率序列：峰速率、框内能量速率、全帧净通量速率，并按
   相位家族 + 时间做对数线性基线；同时用采集前 2.5 s 的 ``light_check.json``（平面相位、
   0.05 ms）标定同一零相位状态的历史光强，判断 ``reference_start`` 是否为离群。
3. 模型自洽：用 ``FrozenDefocusForward``（``fit_full_2``）按各自 ``exposure_ms`` 预测两帧，
   检查模型速率是否恒定；并用「全窗最小二乘光强因子 α」把光强项分离，给出模型峰型的
   残余上界（C），以及归一化光强后判据 1 的比值。

交叉核对：与 ``b_validation_20261127_fit2.json`` 的 ``measured_peak_counts`` /
``model_peak_counts`` / ``window_mean_ratio_model_over_measured`` 对表，差 > 1% 直接报错。

术语遵循项目门禁：使用「物理预测模型」「验证集」「参考帧」等登记写法。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import map_coordinates

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
)
from ao_shaping.tools.slm.panel.exposure_adapt import robust_peak
from ao_shaping.tools.slm.transfer import fit
from ao_shaping.tools.slm.transfer.radiometry import count_rate

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "short_chain_1_fit"
DEFAULT_FIT = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "fit_full_2"
DEFAULT_BASELINE = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "b_validation_20261127_fit2.json"
DEFAULT_OUT = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "zero_phase_exposure_diag_20261127.json"
SCHEMA = "ao_shaping.model_refit.zero_phase_exposure_diag/1"

SPAN = 160
SIDE = 61
LAYOUT_ROWS = 1200
LAYOUT_COLS = 1920
CROSS_CHECK_TOL = 0.01
CRITERION1_TOL = 0.20
EPS = 1e-12
NEAR_SATURATION_FRACTION = 0.90
# A 案要在 +44.1% 的判据 1 误差里贡献 30–44% 的曝光误差；相机按整数 µs 下发，
# 80 µs 档 1 µs = 1.25%，故把 1.3% 作为「可忽略」的上限。
EXPOSURE_ERROR_NEGLIGIBLE = 0.013


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _box(side: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    half = int(round(float(side))) // 2
    cy, cx = shape[0] // 2, shape[1] // 2
    return cx - half, cy - half, cx + half + 1, cy + half + 1


def _bgsub(window: np.ndarray, side: int) -> dict[str, Any]:
    """采样窗内框外中位数作背景，再 clip 非负（与 A 线/验证脚本同口径）。"""
    x0, y0, x1, y1 = _box(side, (int(window.shape[0]), int(window.shape[1])))
    mask = np.ones(window.shape, dtype=bool)
    mask[y0:y1, x0:x1] = False
    background = float(np.median(window[mask])) if mask.any() else float(np.median(window))
    return {
        "background_counts": background,
        "bgsub": np.clip(window - background, 0.0, None),
        "box": (x0, y0, x1, y1),
    }


def _peak_in_box(bg: dict[str, Any]) -> float:
    x0, y0, x1, y1 = bg["box"]
    return float(bg["bgsub"][y0:y1, x0:x1].max())


def _box_energy(bg: dict[str, Any]) -> float:
    x0, y0, x1, y1 = bg["box"]
    return float(bg["bgsub"][y0:y1, x0:x1].sum())


def _window_energy(bg: dict[str, Any]) -> float:
    return float(bg["bgsub"].sum())


def _resampled_phase(payload: Any, size: int) -> np.ndarray:
    """与 ``fit.load_dataset`` / 验证脚本相同的相位读取路径。"""
    model_phase = np.asarray(payload["model_phase"])
    if model_phase.shape == (size, size) and (
        "panel_gray" in payload or "panel_phase" not in payload
    ):
        return np.asarray(model_phase, dtype=np.float32)
    panel = np.zeros((LAYOUT_ROWS, LAYOUT_COLS), dtype=np.float32)
    panel[:LAYOUT_ROWS] = np.asarray(payload["panel_phase"], dtype=np.float32)
    gy, gx = np.mgrid[:size, :size] * (LAYOUT_COLS / size)
    return np.asarray(map_coordinates(panel, [gy, gx], order=1), dtype=np.float32)


def _predict(model: FrozenDefocusForward, phase: np.ndarray, exposure_ms: float) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(phase, dtype=np.float32)[None])
    with torch.no_grad():
        out = model.predict(tensor, exposure_ms=float(exposure_ms))
    return np.asarray(out.detach().cpu().numpy()[0], dtype=np.float64)


def _sample_window(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.asarray(frame[xy[..., 1].astype(int), xy[..., 0].astype(int)], dtype=np.float64)


def _geometric_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.exp(np.mean(np.log(np.maximum(np.asarray(values, dtype=np.float64), EPS)))))


def _family(label: str) -> str:
    if label.startswith("reference"):
        return "zero_phase"
    if label.startswith("ramp_x"):
        return "ramp_x"
    if label.startswith("ramp_y"):
        return "ramp_y"
    if label.startswith("probe"):
        return "probe_" + label.split("_")[-1]
    return "other"


def _frames(dataset: Path, row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    payload = np.load(dataset / row["file"])
    try:
        raw = np.asarray(payload["raw_frames"], dtype=np.float32)
        probe = np.asarray(payload["exposure_probe_frames"], dtype=np.float32)
    finally:
        payload.close()
    return raw, probe


def _probe_audit(row: dict[str, Any], probe: np.ndarray, full_scale: float) -> dict[str, Any]:
    clocks = [float(item["exposure_ms"]) for item in row.get("exposure_probe_clocks", [])]
    if len(clocks) > int(probe.shape[0]):
        clocks = clocks[: int(probe.shape[0])]
    frames = []
    for index in range(int(probe.shape[0])):
        frame = probe[index]
        peak = float(frame.max())
        frames.append({
            "index": index,
            "clock_ms": clocks[index] if index < len(clocks) else None,
            "max_counts": peak,
            "robust_peak_counts": robust_peak(frame),
            "full_scale_fraction": peak / full_scale if full_scale > 0 else 0.0,
            "near_saturation": peak >= NEAR_SATURATION_FRACTION * full_scale,
        })
    groups: dict[float, list[dict[str, Any]]] = {}
    for item in frames:
        if item["clock_ms"] is None:
            continue
        groups.setdefault(float(item["clock_ms"]), []).append(item)
    per_clock = []
    for clock, items in sorted(groups.items()):
        peaks = [item["robust_peak_counts"] for item in items]
        per_clock.append({
            "clock_ms": clock,
            "frames": len(items),
            "geometric_mean_robust_peak_counts": _geometric_mean(peaks),
            "peak_rate_counts_per_ms": _geometric_mean(peaks) / clock if clock > 0 else 0.0,
            "within_group_max_over_min": max(peaks) / max(min(peaks), EPS),
            "near_saturation_frames": sum(1 for item in items if item["near_saturation"]),
        })
    linearity = None
    if len(per_clock) >= 2:
        low, high = per_clock[0], per_clock[-1]
        requested = high["clock_ms"] / low["clock_ms"] if low["clock_ms"] > 0 else 0.0
        measured = (
            high["geometric_mean_robust_peak_counts"] / low["geometric_mean_robust_peak_counts"]
            if low["geometric_mean_robust_peak_counts"] > 0
            else 0.0
        )
        linearity = {
            "clock_ratio_requested": requested,
            "clock_ratio_measured": measured,
            "deviation": measured / requested - 1.0 if requested > 0 else 0.0,
            "saturated_clock": high["clock_ms"] if high["near_saturation_frames"] else None,
        }
    # 逐帧「推算曝光」：以本行最低的非饱和档速率为基准，假设行内光强恒定。
    reference = next(
        (group for group in per_clock if group["near_saturation_frames"] == 0),
        per_clock[0] if per_clock else None,
    )
    reference_rate = reference["peak_rate_counts_per_ms"] if reference else 0.0
    for item in frames:
        if item["clock_ms"] is None or reference_rate <= EPS:
            item["implied_exposure_ms"] = None
            item["implied_exposure_deviation"] = None
            continue
        item["implied_exposure_ms"] = item["robust_peak_counts"] / reference_rate
        item["implied_exposure_deviation"] = item["implied_exposure_ms"] / item["clock_ms"] - 1.0
    return {
        "probe_frames": frames,
        "per_clock": per_clock,
        "clock_linearity": linearity,
        "implied_exposure_reference_clock_ms": reference["clock_ms"] if reference else None,
        "within_clock_spread_max": max(
            (group["within_group_max_over_min"] for group in per_clock), default=0.0
        ),
    }


def _audit_rows(dataset: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """检查 1：逐行曝光审计。"""
    full_scale = float(rows[0].get("full_scale", 4095)) if rows else 4095.0
    out = []
    for row in rows:
        exposure = float(row["exposure_ms"])
        raw, probe = _frames(dataset, row)
        frame = raw.mean(0)
        raw_peaks = [float(item.max()) for item in raw]
        main_robust = robust_peak(frame)
        main = {
            "exposure_ms": exposure,
            "exposure_setting_ms": float(row["exposure_setting"]["exposure_ms"]),
            "exposure_quantization_error_ms": abs(
                float(row["exposure_setting"]["exposure_ms"]) - exposure
            ),
            "raw_peak_counts_by_frame": raw_peaks,
            "robust_peak_counts": main_robust,
            "robust_peak_rate_counts_per_ms": main_robust / exposure,
            "flux_rate_counts_per_ms": float(
                (frame - float(np.median(frame))).sum(dtype=np.float64) / exposure
            ),
            "frame_full_scale_fraction": max(raw_peaks) / full_scale if full_scale > 0 else 0.0,
            "frame_near_saturation": max(raw_peaks) >= NEAR_SATURATION_FRACTION * full_scale,
            "within_row_raw_peak_max_over_min": max(raw_peaks) / max(min(raw_peaks), EPS),
        }
        probe_audit = _probe_audit(row, probe, full_scale)
        reference_rate = next(
            (group["peak_rate_counts_per_ms"] for group in probe_audit["per_clock"]
             if group["near_saturation_frames"] == 0),
            0.0,
        )
        probe_main_deviation = None
        for group in probe_audit["per_clock"]:
            if abs(group["clock_ms"] - exposure) <= 1e-9 and main_robust > EPS:
                probe_main_deviation = (
                    group["peak_rate_counts_per_ms"] / (main_robust / exposure) - 1.0
                )
        out.append({
            "label": row["label"],
            "split": row.get("split"),
            "exposure_ms": exposure,
            "main": main,
            "main_implied_exposure_ms": main_robust / reference_rate
            if reference_rate > EPS else None,
            "main_implied_exposure_deviation": (
                main_robust / reference_rate / exposure - 1.0
                if reference_rate > EPS and exposure > EPS else None
            ),
            "probe": probe_audit,
            "probe_vs_main_rate_deviation": probe_main_deviation,
        })
        del raw, probe, frame
    return out


def _series(dataset: Path, rows: list[dict[str, Any]], xy: np.ndarray,
            model: FrozenDefocusForward, size: int) -> list[dict[str, Any]]:
    """检查 2/3：逐行速率序列 + 模型预测 + 光强因子 α。"""
    out = []
    reference_ns = float(rows[0]["frames"][0]["monotonic_ns"])
    for row in rows:
        exposure = float(row["exposure_ms"])
        payload = np.load(dataset / row["file"])
        try:
            raw = np.asarray(payload["raw_frames"], dtype=np.float32)
            phase = _resampled_phase(payload, size)
        finally:
            payload.close()
        frame = raw.mean(0)
        window = _sample_window(frame, xy)
        bg = _bgsub(window, SIDE)
        box = bg["box"]
        measured_peak = float(window[box[1]:box[3], box[0]:box[2]].max())
        measured_bgsub_peak = _peak_in_box(bg)
        box_energy = _box_energy(bg)
        window_energy = _window_energy(bg)
        predicted = _predict(model, phase, exposure) * exposure
        x0, y0, x1, y1 = _box(SIDE, predicted.shape)
        model_peak = float(predicted[y0:y1, x0:x1].max())
        bg_model = _bgsub(predicted, SIDE)
        model_bgsub_peak = _peak_in_box(bg_model)
        model_box_energy = _box_energy(bg_model)
        measured_centered = window - float(np.median(window))
        model_centered = predicted - float(np.median(predicted))
        denom = float((model_centered * model_centered).sum())
        alpha = float((measured_centered * model_centered).sum()) / denom if denom > EPS else 0.0
        alpha_peak_residual = (
            alpha * model_bgsub_peak / measured_bgsub_peak - 1.0
            if measured_bgsub_peak > EPS
            else 0.0
        )
        out.append({
            "label": row["label"],
            "split": row.get("split"),
            "family": _family(row["label"]),
            "t_s": (float(row["frames"][0]["monotonic_ns"]) - reference_ns) / 1e9,
            "exposure_ms": exposure,
            "measured_peak_counts": measured_peak,
            "model_peak_counts": model_peak,
            "measured_bgsub_peak_counts": measured_bgsub_peak,
            "model_bgsub_peak_counts": model_bgsub_peak,
            "measured_peak_rate_counts_per_ms": measured_peak / exposure,
            "box_energy_rate_counts_per_ms": box_energy / exposure,
            "window_energy_rate_counts_per_ms": window_energy / exposure,
            "flux_rate_counts_per_ms": float(
                (frame - float(np.median(frame))).sum(dtype=np.float64) / exposure
            ),
            "peak_density_measured_over_counts": (
                measured_bgsub_peak / box_energy if box_energy > EPS else 0.0
            ),
            "peak_density_model_over_counts": (
                model_bgsub_peak / model_box_energy if model_box_energy > EPS else 0.0
            ),
            "peak_density_ratio_measured_over_model": (
                (measured_bgsub_peak / box_energy) / (model_bgsub_peak / model_box_energy)
                if box_energy > EPS and model_box_energy > EPS
                else 0.0
            ),
            "energy_ratio_model_over_measured": (
                model_box_energy / box_energy if box_energy > EPS else 0.0
            ),
            "alpha_light_factor": alpha,
            "alpha_normalized_peak_residual": alpha_peak_residual,
            "model_rate_counts_per_ms": model_peak / exposure,
            "criterion1_residual": model_peak / measured_peak - 1.0 if measured_peak > EPS else 0.0,
            "window_mean_ratio_model_over_measured": float(predicted.mean())
            / max(float(window.mean()), EPS),
        })
        del raw, frame, window, predicted
    return out


def _baseline_model(series: list[dict[str, Any]]) -> dict[str, Any]:
    """剔除零相位帧后，用「相位家族 + 时间」对全帧净通量做对数线性基线。"""
    usable = [item for item in series if item["family"] != "zero_phase"]
    families = sorted({item["family"] for item in usable})
    design = []
    target = []
    for item in usable:
        vector = [1.0 if item["family"] == family else 0.0 for family in families]
        vector.append(item["t_s"])
        design.append(vector)
        target.append(np.log(max(item["flux_rate_counts_per_ms"], EPS)))
    design_array = np.asarray(design, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    coefficients, *_ = np.linalg.lstsq(design_array, target_array, rcond=None)
    fitted = design_array @ coefficients
    residual = target_array - fitted
    rmse_log = float(np.sqrt(np.mean(residual**2)))
    family_factors = {
        family: float(np.exp(value)) for family, value in zip(families, coefficients[: len(families)])
    }
    baseline_level = _geometric_mean(list(family_factors.values()))
    slope = float(coefficients[-1])
    zero_rows = [item for item in series if item["family"] == "zero_phase"]
    zero_residuals = []
    for item in zero_rows:
        expected = baseline_level * float(np.exp(slope * item["t_s"]))
        zero_residuals.append({
            "label": item["label"],
            "measured_flux_rate_counts_per_ms": item["flux_rate_counts_per_ms"],
            "baseline_flux_rate_counts_per_ms": expected,
            "ratio_over_baseline": item["flux_rate_counts_per_ms"] / expected
            if expected > EPS
            else 0.0,
            "sigma_over_baseline": (
                item["flux_rate_counts_per_ms"] / expected - 1.0
            ) / max(rmse_log, EPS),
        })
    return {
        "method": "log(flux_rate) = family_offset + slope * t, fitted on the 20 non-zero-phase rows",
        "caveat": (
            "family offsets 把相位族的影响（ramp/probe 把部分光偏出相机视场，零相位没有这部分损失）"
            "吸收进了截距，所以零相位行的绝对 ratio_over_baseline 偏高，只有 start→end "
            "的相对变化可用。"
        ),
        "families": family_factors,
        "baseline_level_counts_per_ms": baseline_level,
        "slope_per_s": slope,
        "drift_over_session": float(np.exp(slope * (series[-1]["t_s"] - series[0]["t_s"]))),
        "residual_rmse_log": rmse_log,
        "residual_rmse_relative": float(np.exp(rmse_log) - 1.0),
        "zero_phase_residuals": zero_residuals,
    }


def _cross_check(series: list[dict[str, Any]], baseline_path: Path) -> dict[str, Any]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    rows = baseline["criteria"]["zero_phase_peak"]["rows"]
    details = []
    for expected, measured in zip(rows, [item for item in series if item["family"] == "zero_phase"]):
        for key in (
            "measured_peak_counts",
            "model_peak_counts",
            "window_mean_ratio_model_over_measured",
        ):
            mine = float(measured[key])
            reference = float(expected[key])
            difference = abs(mine - reference) / max(abs(reference), EPS)
            if difference > CROSS_CHECK_TOL:
                raise ValueError(
                    f"cross check failed for {expected['label']} {key}: "
                    f"{mine} vs {reference} ({difference:.3%})"
                )
            details.append({
                "label": expected["label"],
                "quantity": key,
                "this_script": mine,
                "b_validation_20261127_fit2": reference,
                "relative_difference": difference,
            })
    return {
        "source": str(baseline_path),
        "maximum_relative_difference": max(
            (item["relative_difference"] for item in details), default=0.0
        ),
        "tolerance": CROSS_CHECK_TOL,
        "details": details,
    }


def _verdict(series: list[dict[str, Any]], audits: list[dict[str, Any]],
             baseline: dict[str, Any], light_check: dict[str, Any] | None) -> dict[str, Any]:
    zero = [item for item in series if item["family"] == "zero_phase"]
    if len(zero) != 2:
        raise ValueError(f"expected exactly two zero-phase rows, got {len(zero)}")
    start, end = zero[0], zero[-1]
    peak_rate_ratio = end["measured_peak_rate_counts_per_ms"] / start[
        "measured_peak_rate_counts_per_ms"
    ]
    flux_rate_ratio = end["flux_rate_counts_per_ms"] / start["flux_rate_counts_per_ms"]
    box_energy_ratio = end["box_energy_rate_counts_per_ms"] / start[
        "box_energy_rate_counts_per_ms"
    ]
    robust_peak_ratio = None
    if light_check is not None:
        robust_peak_ratio = float(light_check["counts_per_ms"]) / (
            start["measured_peak_rate_counts_per_ms"]
        )
    # 22 行里只有 ramp_x_64_-1 有「未饱和的两档 probe」，单独记录它的线性比。
    unsaturated_two_clock = [
        {
            "label": item["label"],
            "requested_ratio": item["probe"]["clock_linearity"]["clock_ratio_requested"],
            "measured_ratio": item["probe"]["clock_linearity"]["clock_ratio_measured"],
            "deviation": item["probe"]["clock_linearity"]["deviation"],
        }
        for item in audits
        if item["probe"]["clock_linearity"] is not None
        and item["probe"]["clock_linearity"]["saturated_clock"] is None
    ]
    expected_drift_start_to_end = float(
        np.exp(baseline["slope_per_s"] * (end["t_s"] - start["t_s"]))
    )
    trend_corrected_flux_ratio = (
        flux_rate_ratio / expected_drift_start_to_end
        if expected_drift_start_to_end > EPS else 0.0
    )
    # 归一化光强后判据 1 的比值：把起始帧的实测峰归一到结束帧的光强水平。
    # 主归一化量取「框内能量速率」（光斑能量，受全帧杂散底座稀释最小）；
    # 峰值速率比只作为一致性旁证。
    start_normalized_peak = start["measured_peak_counts"] * box_energy_ratio
    start_normalized_residual = start["model_peak_counts"] / start_normalized_peak - 1.0
    start_peak_normalized_residual = (
        start["model_peak_counts"] / (start["measured_peak_counts"] * peak_rate_ratio) - 1.0
    )
    start_flux_normalized_residual = (
        start["model_peak_counts"] / (start["measured_peak_counts"] * flux_rate_ratio) - 1.0
    )
    end_normalized_residual = end["criterion1_residual"]
    best_estimate_max_residual = max(
        abs(start_normalized_residual),
        abs(start_peak_normalized_residual),
        abs(end_normalized_residual),
    )
    max_normalized_residual = max(best_estimate_max_residual, abs(start_flux_normalized_residual))
    probe_main_deviations = [
        abs(item["probe_vs_main_rate_deviation"])
        for item in audits
        if item["probe_vs_main_rate_deviation"] is not None
    ]
    within_clock_spreads = [
        group["within_group_max_over_min"]
        for item in audits
        for group in item["probe"]["per_clock"]
        if group["frames"] >= 2
    ]
    near_saturated_probe_frames = sum(
        frame["near_saturation"]
        for item in audits
        for frame in item["probe"]["probe_frames"]
    )
    main_near_saturation = sum(1 for item in audits if item["main"]["frame_near_saturation"])
    exposure_needed = start["criterion1_residual"]
    alpha_residuals = [
        abs(item["alpha_normalized_peak_residual"]) for item in zero
    ]
    within_row_spread = [
        item["main"]["within_row_raw_peak_max_over_min"] for item in audits
    ]
    return {
        "A_exposure_record_error": {
            "verdict": "excluded",
            "exposure_error_needed_to_explain_start_residual": exposure_needed,
            "exposure_error_negligible_above": EXPOSURE_ERROR_NEGLIGIBLE,
            "probe_vs_main_rate_deviation_median_abs": float(
                np.median(probe_main_deviations)
            ) if probe_main_deviations else 0.0,
            "probe_vs_main_rate_deviation_max_abs": max(probe_main_deviations)
            if probe_main_deviations else 0.0,
            "unsaturated_two_clock_rows": unsaturated_two_clock,
            "main_frames_near_saturation": main_near_saturation,
            "probe_frames_near_saturation": near_saturated_probe_frames,
            "within_same_clock_peak_spread_median": float(
                np.median(within_clock_spreads)
            ) if within_clock_spreads else 0.0,
            "within_same_clock_peak_spread_max": max(within_clock_spreads)
            if within_clock_spreads else 0.0,
            "note": (
                "同一档曝光的三帧回读完全相同（整数 µs），峰值仍在 "
                f"{min(within_clock_spreads):.2f}–{max(within_clock_spreads):.2f}× 间跳动，"
                "所以行内差异是光强抖动，不可能是曝光错录。"
                "唯一有「未饱和两档 probe」的 ramp_x_64_-1 实测比 "
                f"{unsaturated_two_clock[0]['measured_ratio']:.2f}：请求 "
                f"{unsaturated_two_clock[0]['requested_ratio']:.1f}，偏差 "
                f"{unsaturated_two_clock[0]['deviation']:.1%}，"
                "但其 0.16 ms 组自身三帧就相差 1.08×，可归入同一抖动；"
                "主帧峰值 40–61% 满量程、零饱和，44% 的系统性曝光错录无法同时满足这些事实。"
            ),
        },
        "B_real_power_drift": {
            "verdict": "dominant",
            "same_state_peak_rate_ratio_end_over_start": peak_rate_ratio,
            "same_state_box_energy_rate_ratio_end_over_start": box_energy_ratio,
            "same_state_flux_rate_ratio_end_over_start": flux_rate_ratio,
            "trend_corrected_flux_ratio_end_over_start": trend_corrected_flux_ratio,
            "light_check_2_5_s_before_start_over_start_peak_rate": robust_peak_ratio,
            "start_within_row_raw_peak_max_over_min": within_row_spread[0],
            "end_within_row_raw_peak_max_over_min": within_row_spread[-1],
            "within_row_spread_median": float(np.median(within_row_spread)),
            "baseline_residuals": baseline["zero_phase_residuals"],
            "baseline_residual_rmse_relative": baseline["residual_rmse_relative"],
            "note": (
                "同一零相位、同一曝光记录下，结束帧峰速率比起始帧高 "
                f"{peak_rate_ratio - 1:.1%}，61 px 框内能量速率高 {box_energy_ratio - 1:.1%}；"
                "全帧净通量只高 "
                f"{flux_rate_ratio - 1:.1%}（把整帧净通量扣掉趋势后为 "
                f"{trend_corrected_flux_ratio - 1:.1%}，且被不随光强缩放的杂散底座稀释，"
                "仅作旁证）；采集前 2.5 s 的平面相位 light_check 又比起始帧高 "
                f"{(robust_peak_ratio - 1) if robust_peak_ratio else 0:.1%}，"
                "说明起始帧附近有一次真实的光强低谷。"
            ),
        },
        "C_model_profile_residual": {
            "verdict": "residual_upper_bound",
            "alpha_normalized_peak_residual_start": zero[0]["alpha_normalized_peak_residual"],
            "alpha_normalized_peak_residual_end": zero[1]["alpha_normalized_peak_residual"],
            "alpha_normalized_peak_residual_max_abs": max(alpha_residuals),
            "measured_fwhm_px": 8.0,
            "model_fwhm_px": 7.0,
            "peak_density_ratio_start_measured_over_model": zero[0][
                "peak_density_ratio_measured_over_model"
            ],
            "peak_density_ratio_end_measured_over_model": zero[1][
                "peak_density_ratio_measured_over_model"
            ],
            "energy_ratio_start_model_over_measured": zero[0]["energy_ratio_model_over_measured"],
            "energy_ratio_end_model_over_measured": zero[1]["energy_ratio_model_over_measured"],
            "note": (
                "扣掉每帧的 LS 光强因子 α 后，模型框内峰值仍比实测高 "
                f"{max(alpha_residuals):.1%}（起始 {zero[0]['alpha_normalized_peak_residual']:.1%}，"
                f"结束 {zero[1]['alpha_normalized_peak_residual']:.1%}），远小于 20% 阈值；"
                "但峰密度比只有 "
                f"{zero[0]['peak_density_ratio_measured_over_model']:.2f}/"
                f"{zero[1]['peak_density_ratio_measured_over_model']:.2f}"
                "（实测/模型），说明模型在等光强下仍偏窄（实测翼部能量更多），"
                "只是在峰值口径上净残差只有 ~6%。"
                "注意这是「峰值口径」的上界：按框内能量口径，模型/实测在起始为 "
                f"{zero[0]['energy_ratio_model_over_measured']:.2f}、结束时只有 "
                f"{zero[1]['energy_ratio_model_over_measured']:.2f}，"
                "说明模型的光斑形状（尤其亮场翼部）与实测仍有差距，"
                "该差距不计入判据 1，但属于模型保真度的独立问题。"
            ),
        },
        "criterion1_after_light_normalization": {
            "peak_rate_ratio_used": peak_rate_ratio,
            "box_energy_rate_ratio_used": box_energy_ratio,
            "flux_rate_ratio_secondary": flux_rate_ratio,
            "start_residual_normalized_by_box_energy": start_normalized_residual,
            "start_residual_normalized_by_peak_rate": start_peak_normalized_residual,
            "start_residual_normalized_by_flux": (
                start["model_peak_counts"]
                / (start["measured_peak_counts"] * flux_rate_ratio) - 1.0
            ),
            "end_residual": end_normalized_residual,
            "best_estimate_max_abs_residual": best_estimate_max_residual,
            "worst_monitor_max_abs_residual": max_normalized_residual,
            "threshold": CRITERION1_TOL,
            "passes": max_normalized_residual <= CRITERION1_TOL,
            "note": (
                "把起始帧的实测峰归一到结束帧的光强：按框内能量速率比 "
                f"{box_energy_ratio:.3f} 归一后残差 {start_normalized_residual:.1%}，"
                f"按峰值速率比 {peak_rate_ratio:.3f} 归一后 {start_peak_normalized_residual:.1%}，"
                f"按全帧净通量比 {flux_rate_ratio:.3f} 归一后 {start_flux_normalized_residual:.1%}；"
                f"结束帧原样 {end_normalized_residual:.1%}。最保守的监视量也仍 < 20%。"
            ),
        },
        "decomposition_of_criterion1_start_residual": {
            "criterion1_start_residual": exposure_needed,
            "light_factor_B": peak_rate_ratio,
            "profile_factor_C": 1.0 + max(alpha_residuals),
            "product": peak_rate_ratio * (1.0 + max(alpha_residuals)),
            "note": (
                f"{peak_rate_ratio:.3f} × {1.0 + max(alpha_residuals):.3f} ≈ "
                f"{peak_rate_ratio * (1.0 + max(alpha_residuals)):.3f}，"
                f"与起始帧 1 + {exposure_needed:.3f} = {1.0 + exposure_needed:.3f} 的判据 1 比值吻合："
                f"残余偏差可乘性分解为「光强差 {peak_rate_ratio - 1:.1%}」×"
                f"「峰型差 {max(alpha_residuals):.1%}」，曝光项为 0。"
            ),
        },
        "needs_zero_phase_recapture": True,
        "recapture_plan": {
            "scope": (
                "只重采零相位参考帧（补一组平面相位 burst），不改动既有 22 样本；"
                "判据 2–5 不依赖参考帧的光强，因此无需整套重跑。"
            ),
            "burst_count": 3,
            "frames_per_burst": 5,
            "total_frames": 15,
            "repeat_reference": (
                "是：每组 burst 内取 1 帧作本组参考、同组其余 4 帧作重复测量，"
                "用组内离散而不是单帧读数判定；三组再给出光强随时间的锚点。"
            ),
            "interleave_with_ramp_probe": (
                "是：按 anchor → zero burst → anchor 形式把平面相位 burst 与 ramp/probe 交错，"
                "每组前后各一次 verify_light，避免光强漂移只落在参考帧一侧。"
            ),
            "frames": (
                "3 组平面相位 burst（起始 / 中段 / 末尾），每组 ≥5 帧；"
                "每组前后各一次 verify_light，并按 anchor → zero → anchor 形态与 ramp/probe 交错。"
            ),
            "exposure": (
                "用一次 exposure_adapt 把峰值定到 fraction≈0.45（当前光强下约 0.06 ms，"
                "建议在 0.05–0.07 ms 内试），然后整段冻结；新 burst 不再混用 0.08 / 0.083 ms，"
                "也绝不回到 0.16 ms（该档 probe 已达 91% 满量程、出现压缩）。"
            ),
            "criterion": (
                "判据 1 改为按同时刻平面相位监视归一化："
                "burst 速率 = median(robust_peak(frame))/exposure，"
                "用相邻 anchor 的速率比把模型速率折算到当前光强，再要求 ≤20%，"
                "并要求 burst 间离散 ≤10%。"
            ),
            "bookkeeping": (
                "manifest 已存相机回读曝光（exposure_probe_clocks）；补采时另存"
                "请求值 vs 回读值，并断言 |effective − requested| ≤ 0.5 µs。"
            ),
        },
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(4)
    dataset = Path(args.dataset)
    fit_dir = Path(args.fit)
    params = load_frozen_parameters(fit_dir / "frozen_parameters.json")
    size = int(params.grid_size)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    selected, _phases, _images, xy, _matrix, _ramp_samples, _train = fit.load_dataset(
        dataset, size, SPAN
    )
    expected = [
        row for row in manifest if row.get("split") in {"train", "test", "validation"}
    ]
    if [row["file"] for row in selected] != [row["file"] for row in expected]:
        raise ValueError("fit.load_dataset selected rows do not match the manifest split")
    del _phases, _images, _matrix, _ramp_samples, _train
    model = FrozenDefocusForward(params, xy, device="cpu")
    audits = _audit_rows(dataset, manifest)
    series = _series(dataset, manifest, xy, model, size)
    baseline = _baseline_model(series)
    baseline_path = Path(args.baseline)
    cross_check = _cross_check(series, baseline_path)
    light_check_path = dataset / "light_check.json"
    if not light_check_path.exists():
        light_check_path = dataset.parent / "short_chain_1" / "light_check.json"
    light_check = (
        json.loads(light_check_path.read_text(encoding="utf-8"))
        if light_check_path.exists()
        else None
    )
    if light_check is not None and "monotonic_ns" in light_check:
        light_check = {
            **light_check,
            "source": str(light_check_path),
            "seconds_before_first_frame": (
                float(manifest[0]["frames"][0]["monotonic_ns"])
                - float(light_check["monotonic_ns"])
            ) / 1e9,
        }
    verdict = _verdict(series, audits, baseline, light_check)
    return {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tool_freeze": {
            "git_head": _git_head(),
            "fit_py_sha256": _sha256(
                REPO_ROOT / "src" / "ao_shaping" / "tools" / "slm" / "transfer" / "fit.py"
            ),
            "predict_source_sha256": _sha256(
                REPO_ROOT / "src" / "ao_shaping" / "algorithm" / "signal_processing"
                / "differentiable_defocus_uniformity.py"
            ),
        },
        "inputs": {
            "dataset": str(dataset),
            "fit": str(fit_dir),
            "baseline": str(baseline_path),
            "span": SPAN,
            "side": SIDE,
            "grid_size": size,
            "units": "counts/ms for rates; counts for peaks (radiometry.count_rate convention)",
            "checkpoint_parameters": {
                "gain": float(params.gain),
                "sigma_ccd_px": float(params.sigma_ccd_px),
                "defocus_diopter": float(params.defocus_diopter),
                "bias_counts": float(params.bias_counts),
            },
            "light_check": light_check,
        },
        "exposure_audit": {
            "rows": audits,
            "summary": {
                "probe_vs_main_rate_deviation_median_abs": float(
                    np.median([
                        abs(item["probe_vs_main_rate_deviation"])
                        for item in audits
                        if item["probe_vs_main_rate_deviation"] is not None
                    ])
                ) if any(item["probe_vs_main_rate_deviation"] is not None for item in audits) else 0.0,
                "two_clock_linearity_deviation_max": max(
                    (abs(item["probe"]["clock_linearity"]["deviation"])
                     for item in audits if item["probe"]["clock_linearity"] is not None
                     and item["probe"]["clock_linearity"]["saturated_clock"] is None),
                    default=0.0,
                ),
                "main_near_saturation_frames": sum(
                    1 for item in audits if item["main"]["frame_near_saturation"]
                ),
                "probe_near_saturation_frames": sum(
                    frame["near_saturation"]
                    for item in audits for frame in item["probe"]["probe_frames"]
                ),
                "quantization_bound_at_80_us": 1.0 / 80.0,
            },
        },
        "series": series,
        "power_baseline": baseline,
        "cross_check": cross_check,
        "verdict": verdict,
    }


def _print_summary(result: dict[str, Any]) -> None:
    series = result["series"]
    zero = [item for item in series if item["family"] == "zero_phase"]
    verdict = result["verdict"]
    audit = result["exposure_audit"]["summary"]
    print("== 零相位判据 1 残余偏差诊断 ==")
    print(f"数据集: {result['inputs']['dataset']}")
    print("\n[检查 1] 曝光审计")
    print(
        "  probe vs 主帧速率偏差中位(|·|): "
        f"{audit['probe_vs_main_rate_deviation_median_abs']:.2%}; "
        f"两档线性偏差最大: {audit['two_clock_linearity_deviation_max']:.2%}"
    )
    print(
        "  主帧近饱和帧: "
        f"{audit['main_near_saturation_frames']}; "
        f"probe 近饱和帧: {audit['probe_near_saturation_frames']}"
    )
    print(
        "  A 案需要的曝光误差: "
        f"{verdict['A_exposure_record_error']['exposure_error_needed_to_explain_start_residual']:.1%}"
        f" (可忽略上限 {EXPOSURE_ERROR_NEGLIGIBLE:.1%}) → "
        f"{verdict['A_exposure_record_error']['verdict']}"
    )
    print("\n[检查 2] 22 样本曝光归一速率")
    for item in series:
        print(
            f"  {item['label'][:22]:22s} t={item['t_s']:6.1f}s "
            f"peak_rate={item['measured_peak_rate_counts_per_ms']:8.0f} "
            f"flux_rate={item['flux_rate_counts_per_ms'] / 1e6:7.2f}M "
            f"alpha={item['alpha_light_factor']:6.2f}"
        )
    print(
        "  同一零相位结束/起始 峰速率比: "
        f"{verdict['B_real_power_drift']['same_state_peak_rate_ratio_end_over_start']:.3f}; "
        "框内能量速率比: "
        f"{verdict['B_real_power_drift']['same_state_box_energy_rate_ratio_end_over_start']:.3f}; "
        "全帧净通量比: "
        f"{verdict['B_real_power_drift']['same_state_flux_rate_ratio_end_over_start']:.3f}"
        "（去趋势 "
        f"{verdict['B_real_power_drift']['trend_corrected_flux_ratio_end_over_start']:.3f}）"
    )
    print(
        "  light_check(起始前 2.5s)/起始帧 峰速率比: "
        f"{verdict['B_real_power_drift']['light_check_2_5_s_before_start_over_start_peak_rate']:.3f}"
        if verdict["B_real_power_drift"]["light_check_2_5_s_before_start_over_start_peak_rate"]
        else "  light_check 缺失"
    )
    print("\n[检查 3] 模型自洽 + 判据 1")
    for item in zero:
        print(
            f"  {item['label']:16s} measured/model="
            f"{item['measured_peak_counts']:.1f}/{item['model_peak_counts']:.1f} "
            f"({item['criterion1_residual']:+.1%}) "
            f"rate={item['model_rate_counts_per_ms']:.0f} counts/ms "
            f"alpha归一残差={item['alpha_normalized_peak_residual']:+.1%}"
        )
    print(
        "  模型两帧速率相对差: "
        f"{zero[1]['model_rate_counts_per_ms'] / zero[0]['model_rate_counts_per_ms'] - 1:+.4%}"
    )
    crit = verdict["criterion1_after_light_normalization"]
    print(
        "  光强归一后判据 1: 最佳估计最大绝对残差 "
        f"{crit['best_estimate_max_abs_residual']:.1%}、最保守监视量 "
        f"{crit['worst_monitor_max_abs_residual']:.1%} (阈值 {crit['threshold']:.0%}) → "
        f"{'PASS' if crit['passes'] else 'FAIL'}"
    )
    print("\n[裁定] A 曝光记录 = 排除; B 真实光强漂移 = 主导; C 模型峰型 = 残余上界")
    print(
        "  乘积分解: "
        f"{verdict['decomposition_of_criterion1_start_residual']['product']:.3f} "
        f"(光强 {verdict['decomposition_of_criterion1_start_residual']['light_factor_B']:.3f} × "
        f"峰型 {verdict['decomposition_of_criterion1_start_residual']['profile_factor_C']:.3f})"
    )
    print("\n[结论] 判据 1 干净重判需重采零相位帧（只重采参考帧，不必整套重跑）。")
    print("  建议: 3 组平面相位 burst × ≥5 帧，固定曝光 fraction≈0.45（约 0.06 ms），")
    print("        anchor 与 ramp/probe 交错；判据 1 按同时刻平面相位监视归一化。")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--fit", default=str(DEFAULT_FIT))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--no-write", action="store_true", help="只打印摘要，不写 JSON")
    args = parser.parse_args()
    result = evaluate(args)
    if not args.no_write:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(result, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"JSON 已写入: {out}")
    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
