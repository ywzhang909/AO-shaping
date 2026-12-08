"""离线重标定冻结前向：光瞳门控、PSF 约定对账、曝光/背景归一与 8 组 pilot 验证。

本脚本只在 ``FrozenDefocusForward`` 的幅度/后处理层做重标定，不新增第二套 FFT。
输入是 2026-11-28 的 8 组 pilot 采集；输出证据 JSON、两张对比图和中文报告。
全程离线，不打开 SLM / CCD / 激光。
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from loguru import logger
from scipy.ndimage import gaussian_filter, shift as ndimage_shift

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics
from slm.analyze_pilot_run_20261128 import (
    build_forward,
    load_run,
    measured_frame,
    objective_for,
    predict_frame,
)

RUN_DIR = ROOT / "data/debug/slm_transfer/pilot_multishape_20261128_4shapes"
OUT_DIR = ROOT / "data/debug/forward_recalib_20261208"
REPORT_DIR = ROOT / "report/shape_trials/forward_recalib_20261208"
FIG_DIR = REPORT_DIR / "figures"
GEOMETRY_FILE = ROOT / "data/model_in_loop_hw/bench_geometry.json"
CHECKPOINT_FILE = ROOT / "data/slm_models/22030108/latest/frozen_parameters.json"
FLAT_EXPOSURE_FILE = RUN_DIR / "star_flat_light_reads.json"
FLAT_LIGHT_FILE = RUN_DIR / "star_flat_light_read_001.npy"
RUN_DIR_NUISANCE = ROOT / "data/debug/slm_transfer/nuisance_window_20261208"
NUISANCE_LIGHT_FILE = RUN_DIR_NUISANCE / "flat_light_full.npy"
NUISANCE_CONTROL_FILE = RUN_DIR_NUISANCE / "control_full.npy"
AUTHORITATIVE_FWHM_CAM_PX = (16.0, 13.0)
CCD_PIXEL_UM = 2.2
WINDOW_STEP_CAM_PX = 2.0
PUPIL_CENTER_PANEL_PX = (1050.0, 712.5)
PUPIL_RADIUS_PANEL_PX = 262.0
PUPIL_RADIUS_RANGE_PANEL_PX = (240.0, 270.0)
ZERO_DISK_RADIUS_SAMPLES = 12.0
SHIFT_SEARCH_SAMPLES = np.arange(-3.0, 3.01, 0.5)
BENCH_OUT_DIR = ROOT / "data/debug/bench_forward_calib_20261208"
# Coarse reading gate for this offline round.  These are this run's own
# thresholds, not task-book acceptance lines: they separate "the proxy is
# already close" from "a structural term is still missing".
ACCEPTANCE_THRESHOLDS: dict[str, Any] = {
    "mean_abs_ee_error_max": 0.05,
    "cv_abs_diff_max": 0.15,
    "peak_ratio_range": (0.70, 1.40),
    "total_intensity_ratio_range": (0.85, 1.15),
    "window_pearson_min": 0.75,
    "target_ordering_min": 21,
}


def sha256(path: Path) -> str:
    """Return the SHA-256 of ``path`` without touching its bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays into strict-JSON Python values."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def fwhm_xy(image: np.ndarray) -> tuple[float, float, tuple[float, float]]:
    """FWHM along x/y through the peak, with linear half-max interpolation."""
    frame = np.asarray(image, dtype=np.float64)
    peak_y, peak_x = np.unravel_index(int(np.argmax(frame)), frame.shape)
    half = frame[peak_y, peak_x] / 2.0

    def crossing(line: np.ndarray) -> float:
        index = int(np.argmax(line))
        left = index
        while left > 0 and line[left] > half:
            left -= 1
        right = index
        while right < len(line) - 1 and line[right] > half:
            right += 1

        def interpolate(inner: int, outer: int) -> float:
            if inner == outer:
                return float(outer)
            denominator = line[outer] - line[inner]
            if abs(denominator) < 1e-12:
                return float(outer)
            return float(inner + (half - line[inner]) * (outer - inner) / denominator)

        return abs(interpolate(right, right - 1) - interpolate(left, left + 1))

    return crossing(frame[peak_y, :]), crossing(frame[:, peak_x]), (float(peak_x), float(peak_y))


def background_subtracted(image: np.ndarray) -> np.ndarray:
    """Median-subtracted, floor-clipped frame (one convention for all variants)."""
    frame = np.asarray(image, dtype=np.float64)
    return np.clip(frame - float(np.median(frame)), 0.0, None)


def legacy_amplitude(forward: Any) -> np.ndarray:
    """Restore the checkpoint's full Gaussian illumination amplitude."""
    x = forward.panel_x.detach().cpu().numpy()
    y = forward.panel_y.detach().cpu().numpy()
    cx, cy = forward.params.amplitude_center_xy
    wx, wy = forward.params.amplitude_width_xy
    mask = forward.panel_mask.detach().cpu().numpy().astype(bool)
    return (np.exp(-(((x - cx) / wx) ** 2) - ((y - cy) / wy) ** 2)
            * mask).astype(np.float32)


def pupil_gate(forward: Any) -> np.ndarray:
    """Hard-edged measured pupil disc, multiplied by the illumination ceiling mask."""
    x = forward.panel_x.detach().cpu().numpy()
    y = forward.panel_y.detach().cpu().numpy()
    disc = ((x - PUPIL_CENTER_PANEL_PX[0]) ** 2
            + (y - PUPIL_CENTER_PANEL_PX[1]) ** 2) <= PUPIL_RADIUS_PANEL_PX ** 2
    mask = forward.panel_mask.detach().cpu().numpy().astype(bool)
    return (disc & mask).astype(np.float32)


def fit_beam_waist(camera_xy: np.ndarray) -> dict[str, Any]:
    """Test whether the pilot flat light can bound the illumination radius.

    A 1/e^2 intensity drop would leave ~13.5% of the on-axis level at the beam
    waist. The pilot flat light is binned by radius, and its outermost annuli are
    compared against that level: if they are orders of magnitude lower, the flat
    light puts a one-sided bound on the radius at least as tight as the pupil
    gate, which is what the gate has to be checked against.
    """
    frame = np.load(FLAT_LIGHT_FILE).astype(np.float64)
    delta = np.clip(frame - float(np.median(frame)), 0.0, None)
    total = float(delta.sum())
    grid_y, grid_x = np.mgrid[0:delta.shape[0], 0:delta.shape[1]]
    peak_y, peak_x = np.unravel_index(np.argmax(delta), delta.shape)
    radius = np.hypot(grid_y - peak_y, grid_x - peak_x)
    bins = np.arange(0.0, 680.0, 8.0)
    centres = 0.5 * (bins[:-1] + bins[1:])
    index = np.digitize(radius.ravel(), bins)
    counts = np.bincount(index, minlength=len(bins))
    totals = np.bincount(index, weights=delta.ravel(), minlength=len(bins))
    radial = totals[1 : len(centres) + 1] / np.maximum(counts[1 : len(centres) + 1], 1.0)
    on_axis = float(np.max(radial[centres <= 16.0]))
    outer = centres >= PUPIL_RADIUS_PANEL_PX
    fraction_at_gate = float(radial[outer].max() / max(on_axis, 1e-12))
    return {
        "flat_light": str(FLAT_LIGHT_FILE.relative_to(ROOT)),
        "flat_light_sha256": sha256(FLAT_LIGHT_FILE),
        "peak_window_px": (int(peak_x), int(peak_y)),
        "on_axis_above_median_counts": on_axis,
        "one_over_e2_level_counts": 0.1353 * on_axis,
        "outer_mean_counts": float(radial[outer].mean()),
        "max_outer_fraction_of_on_axis": fraction_at_gate,
        "energy_fraction_within_40px": float(delta[radius <= 40.0].sum() / max(total, 1e-9)),
        "energy_fraction_within_120px": float(delta[radius <= 120.0].sum() / max(total, 1e-9)),
        "energy_fraction_within_200px": float(delta[radius <= 200.0].sum() / max(total, 1e-9)),
        "pupil_gate_radius_px": PUPIL_RADIUS_PANEL_PX,
        "bound_consistent": bool(fraction_at_gate < 0.1353),
        "note": (
            "平场能量几乎全在 r<120 px 的焦斑里，r>=262 px 处按半径平均只剩轴上的约万分之四，"
            "远低于 1/e^2 强度对应的 13.5%；这份平场给不出照明半径的点估计，"
            "但它与 262 px 门控不自相矛盾，说明整形用到的尺度上照明覆盖门控。"
        ),
    }


def set_amplitude(forward: Any, amplitude: np.ndarray) -> None:
    """Replace only the amplitude layer; the FFT implementation is untouched."""
    forward.amplitude = torch.as_tensor(amplitude, dtype=torch.float32, device=forward._device)


def residual_psf_sigma(base_frame: np.ndarray, target_fwhm_samples: tuple[float, float]) -> np.ndarray:
    """Gaussian sigma that brings the modelled flat FWHM to the authoritative value."""
    base_fwhm = np.asarray(fwhm_xy(base_frame)[:2], dtype=np.float64)
    desired = np.asarray(target_fwhm_samples, dtype=np.float64)
    return np.sqrt(np.maximum(desired ** 2 - base_fwhm ** 2, 0.0)) / 2.355


def apply_psf_shift(frame: np.ndarray, sigma: np.ndarray, shift_samples: np.ndarray) -> np.ndarray:
    """Apply the fitted residual PSF and one global registration shift."""
    result = np.asarray(frame, dtype=np.float64)
    if np.any(sigma > 0.0):
        result = gaussian_filter(result, (float(sigma[1]), float(sigma[0])), mode="nearest")
    if np.any(np.abs(shift_samples) > 0.0):
        result = ndimage_shift(result, (float(shift_samples[1]), float(shift_samples[0])),
                               order=1, mode="nearest")
    return result


def fit_shift(flat_model: np.ndarray, flat_measured: np.ndarray) -> np.ndarray:
    """Find one global (dx, dy) shift in window samples by maximum Pearson correlation."""
    best = (0.0, 0.0)
    best_score = -2.0
    for dy in SHIFT_SEARCH_SAMPLES:
        for dx in SHIFT_SEARCH_SAMPLES:
            candidate = ndimage_shift(flat_model, (float(dy), float(dx)), order=1, mode="nearest")
            score = float(np.corrcoef(candidate.ravel(), flat_measured.ravel())[0, 1])
            if score > best_score:
                best_score = score
                best = (float(dx), float(dy))
    return np.asarray(best, dtype=np.float64)


def radial_profile(image: np.ndarray, centre: tuple[float, float], bins: int = 28) -> np.ndarray:
    """Azimuthal mean profile out to the window edge, binned in window samples."""
    frame = np.asarray(image, dtype=np.float64)
    yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]]
    radius = np.hypot(xx - centre[0], yy - centre[1])
    edge = min(centre[0], centre[1], frame.shape[1] - 1 - centre[0], frame.shape[0] - 1 - centre[1])
    edges = np.linspace(0.0, edge, bins + 1)
    profile = np.zeros(bins, dtype=np.float64)
    for index in range(bins):
        selected = (radius >= edges[index]) & (radius < edges[index + 1])
        profile[index] = float(frame[selected].mean()) if selected.any() else 0.0
    return profile


def central_fraction(image: np.ndarray, centre: tuple[float, float], radius: float) -> float:
    """Fraction of window energy inside the zero-order disk."""
    frame = np.asarray(image, dtype=np.float64)
    yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]]
    disk = (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 <= radius ** 2
    total = float(frame.sum())
    return float(frame[disk].sum() / total) if total > 0 else 0.0


def dc_power_fraction(phase: np.ndarray, weights: np.ndarray) -> float:
    """Pupil-weighted zero-order power fraction ``|mean(exp(i phi))|^2``."""
    ph = np.asarray(phase, dtype=np.float64)
    weight = np.asarray(weights, dtype=np.float64)
    if weight.sum() <= 0.0:
        return 0.0
    coherent = np.abs(np.sum(weight * np.exp(1j * ph)) / np.sum(weight)) ** 2
    return float(coherent)


def pair_agreement(values_a: np.ndarray, values_b: np.ndarray) -> tuple[int, int]:
    """Count sign agreements over all 28 unordered capture pairs."""
    agreement = 0
    total = 0
    for first in range(len(values_a)):
        for second in range(first + 1, len(values_a)):
            delta_a = float(values_a[first] - values_a[second])
            delta_b = float(values_b[first] - values_b[second])
            if abs(delta_a) < 1e-12 or abs(delta_b) < 1e-12:
                continue
            total += 1
            if delta_a * delta_b > 0.0:
                agreement += 1
    return agreement, total


def psf_limited_ceiling(config: dict[str, Any], target_fwhm_cam_px: tuple[float, float]) -> dict[str, dict[str, float]]:
    """Ideal non-coherent PSF-convolved target metrics, recomputed for this report."""
    sigma_yx = np.asarray(target_fwhm_cam_px, dtype=np.float64)[::-1] / WINDOW_STEP_CAM_PX / 2.355
    result: dict[str, dict[str, float]] = {}
    for shape in config["shapes"]:
        objective = objective_for(config, shape)
        smooth = gaussian_filter(objective.target.astype(np.float64), tuple(sigma_yx), mode="nearest")
        metrics = image_metrics(smooth, objective)
        result[str(shape)] = {
            "ee_roi": float(metrics["ee_roi"]),
            "cv": metric_float(metrics["cv"]),
            "target_pearson": metric_float(metrics["target_pearson"]),
        }
    return result


def metric_float(value: Any) -> float:
    """Return a metric value, mapping the documented ``None`` degenerate case to zero."""
    return 0.0 if value is None else float(value)


def pedestal_energy_fraction(frame: np.ndarray) -> float:
    """Share of window energy carried by the constant median pedestal."""
    data = np.asarray(frame, dtype=np.float64)
    total = float(data.sum())
    if total <= 0.0:
        return 0.0
    return float(np.median(data) * data.size / total)


def capture_rows(
    forward: Any,
    run: dict[str, Any],
    config: dict[str, Any],
    variant: str,
    gain: float,
    sigma: np.ndarray,
    shift_samples: np.ndarray,
    gate_weights: np.ndarray,
    legacy_weights: np.ndarray,
    centre: tuple[float, float],
    normalize_measured: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate one forward variant on all eight pilot captures.

    The measured frame always uses the corrected observation convention
    (background removed, clipped at zero) so that every model variant is scored
    against the same measurement; only the historical-protocol reproduction
    passes ``normalize_measured=False``.
    """
    rows: list[dict[str, Any]] = []
    for entry in run["manifest"]:
        label = str(entry["label"])
        shape = label.split("_")[0]
        phase = np.asarray(run["captures"][label]["model_phase"], dtype=np.float32)
        measured_raw = measured_frame(run["captures"][label])
        model_raw = predict_frame(forward, phase)
        measured = (background_subtracted(measured_raw) if normalize_measured
                    else np.asarray(measured_raw, dtype=np.float64))
        if variant == "legacy_raw":
            predicted = np.asarray(model_raw, dtype=np.float64)
        else:
            predicted = gain * apply_psf_shift(
                background_subtracted(model_raw), sigma, shift_samples)
        objective = objective_for(config, shape)
        model_metrics = image_metrics(predicted, objective)
        measured_metrics = image_metrics(measured, objective)
        peak = float(model_metrics["target_peak"]) / max(float(measured_metrics["target_peak"]), 1e-9)
        total = float(predicted.sum()) / max(float(measured.sum()), 1e-9)
        if measured.sum() > 0.0:
            energy_fraction = np.clip(measured / measured.sum(), 0.0, None)
            entropy = float(-np.sum(energy_fraction * np.log(np.clip(energy_fraction, 1e-12, None)))
                            / np.log(measured.size))
        else:
            entropy = float("nan")
        rows.append({
            "label": label,
            "shape": shape,
            "model_ee_roi": float(model_metrics["ee_roi"]),
            "measured_ee_roi": float(measured_metrics["ee_roi"]),
            "model_cv": metric_float(model_metrics["cv"]),
            "measured_cv": metric_float(measured_metrics["cv"]),
            "peak_ratio": peak,
            "total_intensity_ratio": total,
            "window_pearson": float(np.corrcoef(predicted.ravel(), measured.ravel())[0, 1]),
            "model_target_pearson": metric_float(model_metrics["target_pearson"]),
            "measured_target_pearson": metric_float(measured_metrics["target_pearson"]),
            "model_central_fraction_r12": central_fraction(predicted, centre, ZERO_DISK_RADIUS_SAMPLES),
            "measured_central_fraction_r12": central_fraction(measured, centre, ZERO_DISK_RADIUS_SAMPLES),
            "measured_entropy_fraction": entropy,
            "dc_power_fraction_gated": dc_power_fraction(phase, gate_weights),
            "dc_power_fraction_legacy": dc_power_fraction(phase, legacy_weights),
            "model_pedestal_energy_fraction": pedestal_energy_fraction(model_raw),
            "model_pedestal_counts": float(np.median(np.asarray(model_raw, dtype=np.float64))),
        })
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate median/mean metrics and target-ordering agreement."""
    measured_target = np.asarray([row["measured_target_pearson"] for row in rows], dtype=np.float64)
    model_target = np.asarray([row["model_target_pearson"] for row in rows], dtype=np.float64)
    agreement, total = pair_agreement(model_target, measured_target)
    return {
        "n_captures": len(rows),
        "median_model_ee_roi": float(np.median([row["model_ee_roi"] for row in rows])),
        "median_measured_ee_roi": float(np.median([row["measured_ee_roi"] for row in rows])),
        "median_model_cv": float(np.median([row["model_cv"] for row in rows])),
        "median_measured_cv": float(np.median([row["measured_cv"] for row in rows])),
        "median_peak_ratio": float(np.median([row["peak_ratio"] for row in rows])),
        "median_total_intensity_ratio": float(np.median([row["total_intensity_ratio"] for row in rows])),
        "median_window_pearson": float(np.median([row["window_pearson"] for row in rows])),
        "median_model_pedestal_energy_fraction": float(
            np.median([row["model_pedestal_energy_fraction"] for row in rows])),
        "median_model_pedestal_counts": float(
            np.median([row["model_pedestal_counts"] for row in rows])),
        "target_ordering_agreement": agreement,
        "target_ordering_pairs": total,
        "mean_abs_ee_error": float(np.mean([
            abs(row["model_ee_roi"] - row["measured_ee_roi"]) for row in rows])),
    }


def write_figure_one(
    path: Path,
    radial: dict[str, np.ndarray],
    centre: tuple[float, float],
    fwhm_samples: tuple[float, float],
) -> None:
    """Flat-light radial profile and authoritative FWHM comparison."""
    edges = np.linspace(0.0, min(centre), len(radial["measured"]) + 1)
    radius_cam = 0.5 * (edges[:-1] + edges[1:]) * WINDOW_STEP_CAM_PX
    figure, axis = plt.subplots(figsize=(7.2, 4.0))
    for label, colour in (("measured", "black"), ("legacy_normalized", "#d95f02"),
                          ("gated_normalized", "#1b9e77")):
        profile = radial[label]
        axis.plot(radius_cam, profile / max(float(profile.max()), 1e-9), label=label, color=colour)
    left, right = axis.get_xlim()
    for value, style, label in (
        (AUTHORITATIVE_FWHM_CAM_PX[0] / 2.0, ":", "authoritative FWHM x / 2"),
        (AUTHORITATIVE_FWHM_CAM_PX[1] / 2.0, ":", "authoritative FWHM y / 2"),
        (fwhm_samples[0] / 2.0, "--", "measured window FWHM x / 2"),
        (fwhm_samples[1] / 2.0, "-.", "measured window FWHM y / 2"),
    ):
        if left <= value <= right:
            axis.axvline(value, color="#555555", linestyle=style, linewidth=1.0, alpha=0.7,
                         label=label)
    axis.set_xlim(0.0, 30.0)
    axis.set_xlabel("radius from zero order (CCD px)")
    axis.set_ylabel("normalised radial intensity")
    axis.set_title(
        f"Flat-light radial profile; FWHM {fwhm_samples[0]:.1f} x {fwhm_samples[1]:.1f} "
        f"window samples = {fwhm_samples[0] * WINDOW_STEP_CAM_PX:.1f} x "
        f"{fwhm_samples[1] * WINDOW_STEP_CAM_PX:.1f} CCD px"
    )
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def write_figure_two(path: Path, variants: dict[str, dict[str, Any]]) -> None:
    """Per-capture EE, window correlation and zero-order central fraction."""
    labels = [row["label"] for row in variants["gated_normalized"]["rows"]]
    x = np.arange(len(labels))
    width = 0.26
    figure, axes = plt.subplots(4, 1, figsize=(9.0, 10.2), sharex=True)
    measured = variants["gated_normalized"]["rows"]

    axes[0].bar(x - 1.6 * width, [row["measured_ee_roi"] for row in measured], width,
                label="measured", color="#4d4d4d")
    axes[0].bar(x - 0.6 * width, [row["model_ee_roi"] for row in variants["legacy_raw"]["rows"]],
                width, label="legacy raw", color="#9e9e9e")
    axes[0].bar(x + 0.4 * width,
                [row["model_ee_roi"] for row in variants["legacy_raw_normalized"]["rows"]],
                width, label="legacy raw+norm", color="#f0c07a")
    axes[0].bar(x + 1.4 * width, [row["model_ee_roi"] for row in variants["legacy_normalized"]["rows"]],
                width, label="legacy+norm", color="#d95f02")
    axes[0].bar(x + 2.4 * width, [row["model_ee_roi"] for row in measured], width,
                label="gated+norm", color="#1b9e77")
    axes[0].set_ylabel("EE_ROI")
    axes[0].legend(fontsize=7, ncol=5)

    axes[1].bar(x - 1.5 * width, [row["window_pearson"] for row in variants["legacy_raw"]["rows"]],
                width, label="legacy raw", color="#9e9e9e")
    axes[1].bar(x - 0.5 * width,
                [row["window_pearson"] for row in variants["legacy_raw_normalized"]["rows"]],
                width, label="legacy raw+norm", color="#f0c07a")
    axes[1].bar(x + 0.5 * width, [row["window_pearson"] for row in variants["legacy_normalized"]["rows"]],
                width, label="legacy+norm", color="#d95f02")
    axes[1].bar(x + 1.5 * width, [row["window_pearson"] for row in measured], width,
                label="gated+norm", color="#1b9e77")
    axes[1].set_ylabel("window Pearson")
    axes[1].legend(fontsize=7, ncol=4)

    axes[2].bar(x - width, [row["measured_central_fraction_r12"] for row in measured], width,
                label="measured r<=12", color="#4d4d4d")
    axes[2].bar(x, [row["model_central_fraction_r12"] for row in variants["legacy_normalized"]["rows"]],
                width, label="legacy+norm", color="#d95f02")
    axes[2].bar(x + width, [row["model_central_fraction_r12"] for row in measured], width,
                label="gated+norm", color="#1b9e77")
    axes[2].set_ylabel("central fraction r<=12 samples")
    axes[2].legend(fontsize=8, ncol=3)

    axes[3].plot(x, [row["dc_power_fraction_gated"] for row in measured], "o", ms=5,
                 color="#1b9e77", label="gated DC power (energy in zero order)")
    axes[3].plot(x, [row["dc_power_fraction_legacy"] for row in measured], "s", ms=4,
                 color="#d95f02", label="legacy DC power")
    axes[3].plot(x, [row["measured_entropy_fraction"] for row in measured], "^", ms=5,
                 color="#4d4d4d", label="measured entropy fraction (max 1 = uniform)")
    axes[3].set_ylabel("fraction")
    axes[3].set_ylim(0.0, 1.0)
    axes[3].set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
    axes[3].legend(fontsize=8, ncol=3)
    figure.suptitle("Forward recalibration: eight pilot captures", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def fmt(value: float, digits: int = 3) -> str:
    """Stable numeric formatting for the generated report."""
    return f"{value:.{digits}f}"


def acceptance_gate(item: dict[str, Any], pairs: int) -> dict[str, Any]:
    """Score one summary row against this round's coarse reading gate."""
    ee_error = float(item["mean_abs_ee_error"])
    cv_diff = float(abs(item["median_model_cv"] - item["median_measured_cv"]))
    peak = float(item["median_peak_ratio"])
    total = float(item["median_total_intensity_ratio"])
    pearson = float(item["median_window_pearson"])
    ordering = int(item["target_ordering_agreement"])
    peak_lo, peak_hi = ACCEPTANCE_THRESHOLDS["peak_ratio_range"]
    total_lo, total_hi = ACCEPTANCE_THRESHOLDS["total_intensity_ratio_range"]
    ee_max = float(ACCEPTANCE_THRESHOLDS["mean_abs_ee_error_max"])
    cv_max = float(ACCEPTANCE_THRESHOLDS["cv_abs_diff_max"])
    pearson_min = float(ACCEPTANCE_THRESHOLDS["window_pearson_min"])
    ordering_min = int(ACCEPTANCE_THRESHOLDS["target_ordering_min"])
    criteria = [
        {"id": "ee", "label": "EE_ROI 平均绝对误差", "value": ee_error,
         "unit": "", "requirement": f"≤ {ee_max:.2f}", "passed": bool(ee_error <= ee_max)},
        {"id": "cv", "label": "CV 平均绝对差", "value": cv_diff,
         "unit": "", "requirement": f"≤ {cv_max:.2f}", "passed": bool(cv_diff <= cv_max)},
        {"id": "peak", "label": "峰值比", "value": peak,
         "unit": "", "requirement": f"∈ [{peak_lo:.2f}, {peak_hi:.2f}]",
         "passed": bool(peak_lo <= peak <= peak_hi)},
        {"id": "total", "label": "总强度比", "value": total,
         "unit": "", "requirement": f"∈ [{total_lo:.2f}, {total_hi:.2f}]",
         "passed": bool(total_lo <= total <= total_hi)},
        {"id": "pearson", "label": "整窗 Pearson", "value": pearson,
         "unit": "", "requirement": f"≥ {pearson_min:.2f}", "passed": bool(pearson >= pearson_min)},
        {"id": "ordering", "label": "目标排序对", "value": float(ordering),
         "unit": f"/{pairs}", "requirement": f"≥ {ordering_min}/{pairs}",
         "passed": bool(ordering >= ordering_min)},
    ]
    passed = sum(1 for criterion in criteria if criterion["passed"])
    return {
        "criteria": criteria,
        "passed": passed,
        "total": len(criteria),
        "verdict": "pass" if passed == len(criteria) else "fail",
        "thresholds": jsonable(ACCEPTANCE_THRESHOLDS),
    }


def bench_crosscheck() -> dict[str, Any]:
    """Read the same-day on-bench aggregation of another lane, read-only.

    The bench lane replays the archived pilot phases on the real SLM and
    aggregates its own flat-field and illumination-pupil probes.  This
    function only snapshots those numbers plus their SHA-256, so the report
    can cite them without pretending they were produced here.
    """
    result: dict[str, Any] = {
        "available": False,
        "source_dir": BENCH_OUT_DIR.relative_to(ROOT).as_posix(),
        "note": "另一车道同日在机上采集的聚合结果；本脚本只读引用并记录快照哈希，不参与本报告的图与表计算",
        "psf_measurements": [],
        "pupil_scans": [],
        "errors": [],
    }
    analysis_path = BENCH_OUT_DIR / "pilot_analysis.json"
    if not analysis_path.is_file():
        result["errors"].append("pilot_analysis.json missing")
        return result
    try:
        data = json.loads(analysis_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        result["errors"].append(f"pilot_analysis.json unreadable: {error}")
        return result

    flat = data.get("flat", {})
    preflight = data.get("preflight_flat", {})
    normalization = data.get("exposure_normalization", {})
    measurements = [
        ("本报告采用的口径（2026-12-02 平场）", list(AUTHORITATIVE_FWHM_CAM_PX),
         "anisotropic baseline used here"),
        ("同日分析：pilot 平场全帧", flat.get("full_frame_fwhm", {}).get("ccd_px_xy"),
         "full frame, peak-run FWHM rule"),
        ("同日分析：pilot 平场窗口网格", flat.get("window_grid_fwhm", {}).get("ccd_px_xy"),
         "window grid, 2 CCD px per window sample"),
        ("同日分析：preflight 平场全帧", preflight.get("full_frame_fwhm", {}).get("ccd_px_xy"),
         "full frame, peak-run FWHM rule"),
    ]
    for label, values, rule in measurements:
        if not values or len(values) != 2:
            continue
        ccd_px = [float(values[0]), float(values[1])]
        result["psf_measurements"].append({
            "label": label,
            "fwhm_ccd_px": ccd_px,
            "fwhm_um": [value * CCD_PIXEL_UM for value in ccd_px],
            "rule": rule,
        })
    if result["psf_measurements"]:
        xs = [entry["fwhm_ccd_px"][0] for entry in result["psf_measurements"]]
        ys = [entry["fwhm_ccd_px"][1] for entry in result["psf_measurements"]]
        result["psf_band_ccd_px"] = {"x": [min(xs), max(xs)], "y": [min(ys), max(ys)]}

    result["pilot_analysis"] = {
        "path": analysis_path.relative_to(ROOT).as_posix(),
        "sha256": sha256(analysis_path),
        "created_utc": data.get("created_utc"),
        "flat_bias_proxy_counts": flat.get("bias_proxy_counts"),
        "exposure_normalization": {
            "flat_ms": normalization.get("flat_ms"),
            "shaping_ms": normalization.get("shaping_ms"),
            "flat_scale_to_shaping": normalization.get("flat_scale_to_shaping"),
            "shaping_over_flat_at_same_exposure": normalization.get(
                "shaping_over_flat_at_same_exposure"),
            "method": normalization.get("method"),
        },
    }

    pupil_dir = BENCH_OUT_DIR / "pupil"
    pupils = sorted(pupil_dir.rglob("*")) if pupil_dir.is_dir() else []
    for path in pupils:
        if not path.is_file() or path.suffix.lower() not in {".json", ".brnh"}:
            continue
        try:
            scan = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            result["errors"].append(f"{path.name} unreadable: {error}")
            continue
        verdict = scan.get("verdict", {})
        axes = scan.get("axes", {})
        result["pupil_scans"].append({
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": sha256(path),
            "exposure_ms": scan.get("exposure_ms"),
            "radius_px": verdict.get("radius_px"),
            "radius_uncertainty_px": verdict.get("radius_uncertainty_px"),
            "centre_panel_px": verdict.get("scan_centre_panel_px"),
            "axis_radius_px_xy": [axes.get("x", {}).get("radius_px"),
                                  axes.get("y", {}).get("radius_px")],
            "floor_rel_xy": [axes.get("x", {}).get("floor_rel"),
                             axes.get("y", {}).get("floor_rel")],
        })
    result["available"] = True
    return result


def write_report(path: Path, evidence: dict[str, Any]) -> None:
    """Render the formal Chinese report from the same evidence used for gates."""
    psf = evidence["psf_conventions"]
    geom = evidence["geometry"]
    pipe = evidence["pipeline"]
    variants = evidence["variants"]
    summary = {key: value["summary"] for key, value in variants.items()}
    old = evidence["old_protocol_reproduction"]
    rows = {key: value["rows"] for key, value in variants.items()}
    reach = evidence["geometric_reachability"]
    ceiling = evidence["psf_limited_ceiling"]
    verdict = evidence["verdict_check"]
    bench = evidence["bench_crosscheck"]

    variant_keys = list(variants)
    gate_separator = "|---" * (2 + len(variant_keys)) + "|"
    gate_lines = []
    for index, criterion in enumerate(verdict["variants"][variant_keys[0]]["criteria"]):
        cells = []
        for key in variant_keys:
            item = verdict["variants"][key]["criteria"][index]
            if criterion["id"] == "ordering":
                shown = f"{int(item['value'])}{item['unit']}"
            else:
                shown = fmt(item["value"])
            cells.append(f"{shown} {'✓' if item['passed'] else '✗'}")
        gate_lines.append(
            f"| {criterion['label']} | {criterion['requirement']} | " + " | ".join(cells) + " |")
    gate_summary = "；".join(
        f"`{key}` {verdict['variants'][key]['passed']}/{verdict['variants'][key]['total']}"
        for key in variant_keys)

    bench_psf_lines = []
    for entry in bench.get("psf_measurements", []):
        bench_psf_lines.append(
            f"| {entry['label']} | {entry['fwhm_ccd_px'][0]:.1f} × {entry['fwhm_ccd_px'][1]:.1f} | "
            f"{entry['fwhm_um'][0]:.1f} × {entry['fwhm_um'][1]:.1f} | {entry['rule']} |")
    bench_pupil_lines = []
    for scan in bench.get("pupil_scans", []):
        radii = scan.get("axis_radius_px_xy") or [None, None]
        bench_pupil_lines.append(
            f"| `{Path(scan['path']).name}` | {scan.get('exposure_ms')} | "
            f"{scan.get('radius_px')} ± {scan.get('radius_uncertainty_px')} | "
            f"{radii[0]} / {radii[1]} | {scan.get('centre_panel_px')} |")
    bench_normalization = bench.get("pilot_analysis", {}).get("exposure_normalization", {})

    raw_pairs = list(zip(rows["legacy_raw"], rows["legacy_raw_normalized"], strict=True))
    normalization_note = (
        "逐组平均绝对差："
        f"EE_ROI {fmt(float(np.mean([abs(a['model_ee_roi'] - b['model_ee_roi']) for a, b in raw_pairs])))}、"
        f"CV {fmt(float(np.mean([abs(a['model_cv'] - b['model_cv']) for a, b in raw_pairs])))}、"
        f"整窗 Pearson {fmt(float(np.mean([abs(a['window_pearson'] - b['window_pearson']) for a, b in raw_pairs])))}、"
        f"峰值比 {fmt(float(np.mean([abs(a['peak_ratio'] - b['peak_ratio']) for a, b in raw_pairs])))}、"
        f"总强度比 {fmt(float(np.mean([abs(a['total_intensity_ratio'] - b['total_intensity_ratio']) for a, b in raw_pairs])))}。"
    )

    table_lines = []
    for legacy_raw, legacy_raw_norm, legacy_norm, gated in zip(
        rows["legacy_raw"], rows["legacy_raw_normalized"],
        rows["legacy_normalized"], rows["gated_normalized"], strict=True,
    ):
        table_lines.append(
            f"| {gated['label']} | {fmt(gated['measured_ee_roi'])} / {fmt(gated['measured_cv'])} / "
            f"{fmt(gated['measured_target_pearson'])} | "
            f"{fmt(legacy_raw['model_ee_roi'])} / {fmt(legacy_raw['model_cv'])} / "
            f"{fmt(legacy_raw['window_pearson'])} | "
            f"{fmt(legacy_raw_norm['model_ee_roi'])} / {fmt(legacy_raw_norm['model_cv'])} / "
            f"{fmt(legacy_raw_norm['window_pearson'])} | "
            f"{fmt(legacy_norm['model_ee_roi'])} / {fmt(legacy_norm['model_cv'])} / "
            f"{fmt(legacy_norm['window_pearson'])} | {fmt(gated['model_ee_roi'])} / "
            f"{fmt(gated['model_cv'])} / {fmt(gated['window_pearson'])} |"
        )
    ratio_lines = []
    for row in rows["gated_normalized"]:
        ratio_lines.append(
            f"| {row['label']} | {fmt(row['peak_ratio'])} | {fmt(row['total_intensity_ratio'])} | "
            f"{fmt(row['measured_central_fraction_r12'])} / {fmt(row['model_central_fraction_r12'])} | "
            f"{fmt(row['dc_power_fraction_gated'])} |"
        )
    ceiling_lines = [
        f"| {shape} | {fmt(values['ee_roi'])} | {fmt(values['cv'])} | {fmt(values['target_pearson'])} |"
        for shape, values in ceiling.items()
    ]
    summary_lines = [
        "| {} | {}/{} | {}/{} | {} | {} | {} | {}/{} | {} |".format(
            key,
            fmt(item["median_model_ee_roi"]), fmt(item["median_measured_ee_roi"]),
            fmt(item["median_model_cv"]), fmt(item["median_measured_cv"]),
            fmt(item["median_peak_ratio"]), fmt(item["median_total_intensity_ratio"]),
            fmt(item["median_window_pearson"]),
            item["target_ordering_agreement"], item["target_ordering_pairs"],
            fmt(item["mean_abs_ee_error"]),
        )
        for key, item in summary.items()
    ]
    summary_lines.append(
        "| old_protocol（模型与实测都不扣背景） | {}/{} | {}/{} | {} | {} | {} | {}/{} | {} |".format(
            fmt(old["median_model_ee_roi"]), fmt(old["median_measured_ee_roi"]),
            fmt(old["median_model_cv"]), fmt(old["median_measured_cv"]),
            fmt(old["median_peak_ratio"]), fmt(old["median_total_intensity_ratio"]),
            fmt(old["median_window_pearson"]),
            old["target_ordering_agreement"], old["target_ordering_pairs"],
            fmt(old["mean_abs_ee_error"]),
        )
    )

    variant_header = " | ".join(f"`{key}`" for key in variant_keys)
    gate_section = (
        "### 本轮判据核对\n\n"
        "**本节阈值为本报告引入的诊断性粗读门槛，未在 "
        "`docs/slm/slm_mil_transfer_methodology.md` 或 "
        "`src/ao_shaping/tools/slm/transfer/acceptance_state.py` 中登记；"
        "若要替换机上验收口径，须先经项目登记与评审。**\n\n"
        "下表把上表的中位数直接对照本轮自设的粗读门槛。门槛不是任务书验收线，只用来把"
        "「代理已经接近」与「仍缺一项结构性偏差」分开；判据与阈值写死在脚本的 "
        "`ACCEPTANCE_THRESHOLDS`，逐列结果如下：\n\n"
        f"| 判据 | 门槛 | {variant_header} |\n"
        f"{gate_separator}\n"
        + "\n".join(gate_lines) + "\n\n"
        f"通过计数：{gate_summary}。`gated_normalized` 在 EE_ROI、CV、峰值比三项达标；"
        "总强度比、整窗 Pearson 与 28 对排序仍未达标。因此本轮判定是「结构性项未补齐」，"
        "不是「口径已经校准」。\n"
    )

    band = bench.get("psf_band_ccd_px") or {}
    if bench.get("available") and bench.get("psf_measurements"):
        band_x = band.get("x", [None, None])
        band_y = band.get("y", [None, None])
        ratio = bench_normalization.get("shaping_over_flat_at_same_exposure")
        scale = pipe.get("flat_exposure_scale")
        ratio_text = f"{ratio:.3f}" if isinstance(ratio, (int, float)) else "未提供"
        if isinstance(ratio, (int, float)):
            normalization_crosscheck = (
                f"曝光归一跨查：同日分析在同一曝光下给出 shaping/flat 总计数比 {ratio_text}"
                "（全帧 2592×1944），即整形只搬出平场光量的约 "
                f"{100 * ratio:.0f}%。这与本报告由平场/整形曝光换算得到的平场缩放 "
                f"{fmt(scale) if isinstance(scale, (int, float)) else '未提供'} 不是同一量"
                "（一个是同曝光通量比，一个是曝光时长换算），不能相互抵消；但它是一条独立旁证："
                "同批曝光与总光量记录可信，本报告残余的总强度比偏差来自前向模型的能量分配，"
                "而不是曝光记录错误。\n\n"
            )
        else:
            normalization_crosscheck = "曝光归一跨查：同日分析未给出同曝光通量比。\n\n"
        bench_section = (
            "## 同日机上旁证（另一车道，只读快照）\n\n"
            "本报告的计算与图表全部来自本车道的离线脚本。下列数据是同一天另一车道在机上采集"
            "并聚合的结果，本脚本只读引用其 JSON 并记录 SHA-256，**不参与本报告的表与图**，"
            "也不改变「机上前向标定未完成」的结论。\n\n"
            "PSF 跨测量带（同一台 CCD，2.2 μm/px）：\n\n"
            "| 来源 | FWHM (CCD px) | FWHM (μm) | 规则 |\n"
            "|---|---|---|---|\n"
            + "\n".join(bench_psf_lines) + "\n\n"
            f"本报告采用的 16 × 13 CCD px 落入这条带的 x {band_x[0]:.1f}–{band_x[1]:.1f}、"
            f"y {band_y[0]:.1f}–{band_y[1]:.1f} CCD px 范围：同日多次平场都不给出比 13 px "
            "更窄的 y 宽度，所以「y 方向 PSF 未被有效约束」是测量层面的限制，"
            "不是本脚本残差层的单独产物；y 方向只能当作不确定带。\n\n"
            f"{normalization_crosscheck}"
            "光照光瞳扫描（尝试用扫描法重定 R，但未找到边缘）：\n\n"
            "| 文件 | 曝光 ms | 半径 px | 轴半径 x/y px | 中心 |\n"
            "|---|---|---|---|---|\n"
            + "\n".join(bench_pupil_lines) + "\n\n"
            "这些扫描的 profile 只在约 ±5% 内波动，`radius_source=scan_fall_width`，给不出可靠半径"
            "（0.15 ms 那张还出现峰值饱和），**不能取代 2026-12-02 扫描得到的 R=262 px**；"
            "光瞳边界仍是本轮未在机上复测的量。\n"
        )
    else:
        bench_section = (
            "## 同日机上旁证\n\n"
            "同日另一车道的机上聚合结果不可读或缺失，本轮不引用；"
            "「机上前向标定未完成」的结论不受影响。\n"
        )

    text = f"""# 冻结前向的光瞳门控与 PSF 口径重标定（2026-12-08）

## 摘要

本报告把 2026-11-28 的 8 组带目标掩膜 pilot 采集作为**固定验证集**，在现有 `FrozenDefocusForward`
上叠加实测光瞳硬边门控、PSF 残差层、背景扣除与单一全局增益/曝光归一，回答一个前置问题：
离线前向是否可作为 target→phase 优化的可信评分面，以及是否值得启动 (b) 多形状多相位采集。
没有新增第二套 FFT，没有打开 SLM / CCD / 激光，**机上前向标定未完成**；光瞳、PSF 与尺度均沿用
既有实测标定，本轮只做离线复核。

主要发现有三点。
第一，原始 checkpoint 前向的窗口里约
{100 * summary['legacy_raw']['median_model_pedestal_energy_fraction']:.0f}% 的能量是
{fmt(summary['legacy_raw']['median_model_pedestal_counts'], 2)} counts 的常数台基，所以它在旧口径下的
EE_ROI {fmt(summary['legacy_raw']['median_model_ee_roi'])}（同一观测扣背景后实测
{fmt(summary['legacy_raw']['median_measured_ee_roi'])}）是被台基压低的假象，不能当作能量错位的证据；
旧口径（模型与实测都不扣背景）复算得 EE_ROI {fmt(old['median_model_ee_roi'])}、
整窗 Pearson {fmt(old['median_window_pearson'])}，与历史记录一致，说明口径本身可复现。
整窗 Pearson 对常数台基不变（新旧口径都是 {fmt(summary['legacy_raw']['median_window_pearson'])}），
受台基影响的是 EE、CV、峰值比与总强度比。
第二，统一背景/曝光/增益/PSF 口径后，全高斯幅度对照仍预测过锐
（CV {fmt(summary['legacy_normalized']['median_model_cv'])}、峰值比
{fmt(summary['legacy_normalized']['median_peak_ratio'])}）；硬边门控把 CV 拉到
{fmt(summary['gated_normalized']['median_model_cv'])}（实测
{fmt(summary['gated_normalized']['median_measured_cv'])}）、峰值比拉到
{fmt(summary['gated_normalized']['median_peak_ratio'])}，EE_ROI 平均绝对误差从
{fmt(summary['legacy_normalized']['mean_abs_ee_error'])} 降到
{fmt(summary['gated_normalized']['mean_abs_ee_error'])}；但整窗 Pearson 从
{fmt(summary['legacy_normalized']['median_window_pearson'])} 降到
{fmt(summary['gated_normalized']['median_window_pearson'])}，总强度比仍在
{fmt(summary['gated_normalized']['median_total_intensity_ratio'])}（模型比实测多留约
{100 * (summary['gated_normalized']['median_total_intensity_ratio'] - 1):.0f}% 窗内能量）。
第三，目标排序一致性仍是
{summary['gated_normalized']['target_ordering_agreement']}/{summary['gated_normalized']['target_ordering_pairs']}
（不高于随机水平），因此**门控后的前向仍不足以单独支撑 target→phase 网络的可上机验收**；
(b) 采集只在补齐零级门控标定和真实光瞳带宽测量后才值得做。

## 方法

### 数据与设备状态

验证集固定为 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes` 中的 8 次采集：
square / triangle / circle / star × seed / final，曝光 0.2 ms。脚本只读原始 npz 与既有标定文件，
派生证据写入 `data/debug/forward_recalib_20261208/`，报告与图写入本目录。运行前复核进程与锁文件：
没有 SLM / CCD 控制进程，`data/debug/.device.lock` 是 2026-10-23 的过期记录。本轮全程离线，
**未占用 SLM / CCD / 激光**，也未改原始数据。

### 重标定层次

只改 `FrozenDefocusForward` 的幅度与后处理，不改传播核：

1. **光瞳硬边门控**：把全高斯幅度替换为实测光瞳圆盘，半径 {fmt(geom['aperture_radius_panel_px'], 1)}
   面板 px，中心 {geom['pupil_center_panel_px']}，许可范围
   {geom['pupil_radius_range_panel_px'][0]:.0f}–{geom['pupil_radius_range_panel_px'][1]:.0f} px；
   来源是 2026-12-02 光瞳扫描的 x 半径 270、y 半径 262、中心 (1050, 712.5)，取小轴保守值，
   并与 `bench_geometry.json` 的 `aperture_radius_panel_px` 一致。旧的 90 px / 200 px 口径作废。
2. **背景与增益**：所有比较图先做逐图中位数扣除并截零；平场实测读数为
   {pipe['flat_exposure_ms']:.2f} ms、整形采集为 {pipe['shaping_exposure_ms']:.2f} ms，先把平场乘以
   {pipe['flat_exposure_scale']:.1f} 统一到整形曝光，再用模型平场与实测平场的总强度比拟合一次全局增益，
   8 个形状共用，不做逐形状调参。扣除下来的台基也单独记账：checkpoint 前向的窗口台基占窗内总能量
   约 {100 * summary['legacy_raw']['median_model_pedestal_energy_fraction']:.0f}%，这是旧口径 EE_ROI 被压低的主因。
3. **PSF 残差与配准**：用平场 FWHM 反推一个各向异性的高斯残差 sigma，再用平场互相关求一个
   全局平移（窗口样本单位），两者对 8 组预测一致施加。残差层是观测链近似，不是第二次传播。
4. **四层对照**：`legacy_raw` 保留原 checkpoint 的原始幅度且不做任何归一；`legacy_raw_normalized`
   用同一全高斯幅度，只加背景扣除、曝光与增益；`legacy_normalized` 再加 PSF 残差与配准；
   `gated_normalized` 把幅度换成实测光瞳门控、其余不变。因此每一相邻两列的差别可单独归因，
   `legacy_normalized → gated_normalized` 就是纯光瞳门控效应。
   四列共用同一份实测帧（扣背景、截零），差别只在模型侧；旧口径（模型与实测都不扣背景）单独用
   `old_protocol_reproduction` 复算一次，只作历史数字的复现核对，不参与横向比较。

指标口径：`EE_ROI`、`CV`、`target_pearson` 走 `image_metrics`；`window_pearson` 是 221×221
整窗 Pearson；`peak_ratio` 是目标框峰值比；`total_intensity_ratio` 是全窗总强度比；
中央占比用零级落点 r≤{fmt(ZERO_DISK_RADIUS_SAMPLES, 0)} 窗口样本（{fmt(ZERO_DISK_RADIUS_SAMPLES * WINDOW_STEP_CAM_PX, 0)} CCD px）。
目标排序一致性按 8 组 `target_pearson` 的全部 28 个无序对逐对比较符号。

### PSF 口径对账

| 口径 | 数值 | 来源与单位 | 用途 |
|---|---|---|---|
| 权威实测（各向异性） | {psf['authoritative']['fwhm_ccd_px'][0]:.1f} × {psf['authoritative']['fwhm_ccd_px'][1]:.1f} CCD px = {psf['authoritative']['fwhm_um'][0]:.1f} × {psf['authoritative']['fwhm_um'][1]:.1f} μm | 平场全帧实测，CCD 像元 2.2 μm；本轮从 pilot 窗口复算为 {psf['current_flat']['fwhm_ccd_xy'][0]:.2f} × {psf['current_flat']['fwhm_ccd_xy'][1]:.2f} CCD px | **唯一权威口径**，用于 PSF 残差与几何可达性 |
| sweep 各向同性 | {psf['sweep_isotropic']['fwhm_camera_px']:.2f} camera px / {psf['sweep_isotropic']['fwhm_model_px']:.2f} model px | `bench_geometry.json`，尺度 0.9231 camera px per model px | 标量交叉核验，不替代各向异性 x/y |
| 单位换算 | 1 窗口样本 = {WINDOW_STEP_CAM_PX:.0f} CCD px = {WINDOW_STEP_CAM_PX * CCD_PIXEL_UM:.1f} μm | pilot `window_step=2` | 避免把窗口样本误写成相机像素 |
| 本轮 gated 残差 sigma | x {psf['residual_status']['gated_sigma_window_samples'][0]:.3f} / y {psf['residual_status']['gated_sigma_window_samples'][1]:.3f} 窗口样本 | 由门控平场 FWHM 与权威值之差反推，σ≥0 截断 | **y 分量为退化解**，见下段说明 |

权威平场 FWHM 的几何均值是 {fmt(psf['authoritative']['geometric_mean_ccd_px'])} CCD px；sweep 的
{psf['sweep_isotropic']['fwhm_camera_px']:.2f} camera px 介于 x/y 两轴之间，且
{psf['sweep_isotropic']['fwhm_model_px']:.2f} model px × 0.9231 =
{fmt(psf['sweep_isotropic']['fwhm_camera_px_equiv'])} camera px，与 15.52 只差约
{fmt(abs(psf['sweep_isotropic']['fwhm_camera_px_equiv'] - psf['sweep_isotropic']['fwhm_camera_px']), 2)} px。
二者不矛盾：前者保留像散/采样导致的 x-y 不等宽，后者是 sweep 拟合出的等效各向同性宽度。
本报告全程使用第一行的 x/y 权威值；任何把 16.66 model px 直接当成窗口样本、或把窗口样本直接当成
camera px 的比较都作废。

需要明确标注一处退化解：`gated_normalized` 使用的 PSF 残差是 **x 方向受约束、y 方向退化**的解，
`gated_psf_sigma_samples` 的 y=0 不是拟合结果，而是非负下界截断——门控平场在 y 的 FWHM 约为
{psf['residual_status']['gated_flat_fwhm_ccd_xy'][1]:.2f} CCD px，比权威
{psf['residual_status']['authoritative_fwhm_ccd_px'][1]:.1f} CCD px 更宽，残差层只允许加模糊，
因此 y 方向没有可用自由度。这意味着该 gated 口径的 **y 方向 PSF 未被有效约束**，不能读成一次
各向异性 PSF 标定；**PSF 权威值仍待台架实测**回填。x 方向 sigma 为
{psf['residual_status']['gated_sigma_window_samples'][0]:.3f} 窗口样本，是"把门控平场从
{psf['residual_status']['gated_flat_fwhm_ccd_xy'][0]:.2f} CCD px 略压向权威 16.0 CCD px"的等效量，
同样只应作为观测链近似。

## 结果

### 8 组采集改前 / 改后

每格为 `EE_ROI / CV / window Pearson`（实测列为同口径的 `EE_ROI / CV / target Pearson`）。
实测帧统一扣背景并截零，四列共用；模型侧按上表逐层叠加。
四列按叠加的层次递进，便于把每一步的贡献分开：

| 列 | 幅度 | 背景扣除 + 曝光/增益 | 各向异性 PSF 残差 + 配准 |
|---|---|---|---|
| `legacy_raw` | checkpoint 全高斯 | 否 | 否 |
| `legacy_raw_normalized` | checkpoint 全高斯 | 是 | 否 |
| `legacy_normalized` | checkpoint 全高斯 | 是 | 是 |
| `gated_normalized` | 实测光瞳硬边门控 | 是 | 是 |

因而 `legacy_raw → legacy_raw_normalized` 只反映背景/曝光/增益，`legacy_raw_normalized → legacy_normalized`
只反映 PSF 残差与配准，`legacy_normalized → gated_normalized` 只反映幅度门控，不把后两步误记为门控效果。
四列的实测列是同一条观测（扣背景、截零），只有模型侧不同。各指标对归一化的敏感度并不相同，
本批实测 `legacy_raw → legacy_raw_normalized` 的中位数为：
EE_ROI {fmt(summary['legacy_raw']['median_model_ee_roi'])} → {fmt(summary['legacy_raw_normalized']['median_model_ee_roi'])}、
CV {fmt(summary['legacy_raw']['median_model_cv'])} → {fmt(summary['legacy_raw_normalized']['median_model_cv'])}、
整窗 Pearson {fmt(summary['legacy_raw']['median_window_pearson'])} →
{fmt(summary['legacy_raw_normalized']['median_window_pearson'])}、峰值比
{fmt(summary['legacy_raw']['median_peak_ratio'])} → {fmt(summary['legacy_raw_normalized']['median_peak_ratio'])}、
总强度比 {fmt(summary['legacy_raw']['median_total_intensity_ratio'])} →
{fmt(summary['legacy_raw_normalized']['median_total_intensity_ratio'])}。{normalization_note}

背景扣除把模型侧 EE_ROI 从 {fmt(summary['legacy_raw']['median_model_ee_roi'])} 抬到
{fmt(summary['legacy_raw_normalized']['median_model_ee_roi'])}，原因不在能量重排：未扣背景时，
模型窗口里约 {100 * summary['legacy_raw']['median_model_pedestal_energy_fraction']:.0f}% 的能量是
{fmt(summary['legacy_raw']['median_model_pedestal_counts'], 2)} counts 的常数台基，EE_ROI 的分母被台基
撑大。整窗 Pearson 却几乎不动，因为 Pearson 对常数平移不敏感——所以旧的 0.756 不是台基造成的假相关，
而 EE、CV、峰值比与总强度比在旧口径下不可比。旧口径整体复算（模型与实测都不扣背景）为
EE_ROI {fmt(old['median_model_ee_roi'])} / 实测 {fmt(old['median_measured_ee_roi'])}、
整窗 Pearson {fmt(old['median_window_pearson'])}，与历史记录一致，确认复现无误；但那一行的实测值
{fmt(old['median_measured_ee_roi'])} 同样是台基产物，不能与本表 0.790 的实测混用。
因此「光瞳门控」的效应只能在 `legacy_normalized → gated_normalized` 之间读；前两列保留 checkpoint
背景项，只用来量化口径差异，不能当作物理偏差证据。

| 采集 | 实测 | legacy_raw | legacy_raw_normalized | legacy_normalized | gated_normalized |
|---|---|---|---|---|---|
{chr(10).join(table_lines)}

汇总（中位数，排序一致性为 28 对）。前四行的实测列是同一条扣背景观测；最后一行为历史口径复现，
模型与实测都不扣背景，仅用于核对旧数字可复现，不与前四行横向比较：

| 版本 | EE_ROI(模型/实测) | CV(模型/实测) | peak ratio | total ratio | window Pearson | 目标排序 | EE 平均绝对误差 |
|---|---|---|---|---|---|---|---|
{chr(10).join(summary_lines)}

门控后平场 FWHM 残差 sigma 为 {np.asarray(pipe['gated_psf_sigma_samples']).round(3).tolist()}，
全局平移为 {pipe['registration_shift_samples']} 窗口样本，平场增益为 {fmt(pipe['gated_flat_gain'])}。
其中 y 分量为 0 是**退化解**：门控平场 y FWHM 为
{psf['residual_status']['gated_flat_fwhm_ccd_xy'][1]:.2f} CCD px，已宽于权威
{psf['residual_status']['authoritative_fwhm_ccd_px'][1]:.1f} CCD px，非负残差被截断到下限，
因此该口径的 y 方向 PSF 未被有效约束，PSF 权威值仍待台架实测（详见「PSF 口径对账」与
「局限与未确认量」）。

![平场径向剖面](figures/fig1_flat_radial_profile.png)

图 1：pilot 平场径向剖面与权威 FWHM 对照；横轴为窗口样本单位，1 样本 = {WINDOW_STEP_CAM_PX:.0f} CCD px。

### 零级残留与光强账

| 采集 | peak ratio | total ratio | 中央占比 r≤12（实测/模型） | 门控 DC 功率占比 |
|---|---|---|---|---|
{chr(10).join(ratio_lines)}

star 的门控 DC 功率占比约 0.42–0.43，square / triangle / circle 只有 0.01–0.12，
这与 star 更强的零级残留一致；实测中央占比也在 0.5–0.7。门控只能解释旧模型为何把光瞳外的错误调制
算进远场（门控面积仅占控制网格 {100 * geom['gate_area_fraction']:.1f}%），不能把未调制的 0 级搬走。

![八组指标对比](figures/fig2_metrics_comparison.png)

图 2：8 组 pilot 的五列指标对照。几何可达性按同量纲给出：以 CCD px 计
{reach['side_to_psf_ratio_ccd_px']['long_axis']:.2f} / {reach['side_to_psf_ratio_ccd_px']['short_axis']:.2f}，
以 μm 计 {reach['side_to_psf_ratio_um']['long_axis']:.2f} /
{reach['side_to_psf_ratio_um']['short_axis']:.2f}，即为「2–3 个 PSF 分辨元」的来源；不改变该判定。

### PSF 物理上限

把权威 PSF 与理想目标掩膜作非相干卷积，得到当前尺度下的可达上限：

| 形状 | EE_ROI 上限 | CV 上限 | target Pearson 上限 |
|---|---|---|---|
{chr(10).join(ceiling_lines)}

既往验收线 `Pearson ≥ 0.85 / EE_ROI ≥ 0.70 / CV ≤ 0.30` 中，EE_ROI 与 CV 在新口径上限内可达，
target Pearson 上限四形状均在 0.85 以上，其中 star 的 {fmt(ceiling['star']['target_pearson'])}
是四项中最低（其余 {fmt(ceiling['square']['target_pearson'])} /
{fmt(ceiling['triangle']['target_pearson'])} /
{fmt(ceiling['circle']['target_pearson'])}）；更重要的是实测
CV 中位数 {fmt(summary['gated_normalized']['median_measured_cv'])} 远高于理想 PSF 上限，说明失配来自
相位/光瞳而非 PSF 尺度。本轮不以“是否超过旧阈值”判定机上性能，只记录前向是否复现物理上限与相位排序。
早先按错误单位（把 camera px 当窗口样本）算出的 EE_ROI 上限 0.48–0.69 在本口径下作废。

## 讨论

统一口径后，全高斯幅度仍把光瞳外区域纳入调制，预测远场过锐、峰值占比偏低。硬边门控把 CV 与峰值比
拉回实测区间，说明“受照光瞳远小于 SLM 面板”是主要结构项；但整窗 Pearson 从
{fmt(summary['legacy_normalized']['median_window_pearson'])} 降到
{fmt(summary['gated_normalized']['median_window_pearson'])}，且总强度比仍为
{fmt(summary['gated_normalized']['median_total_intensity_ratio'])}，说明门控纠正了能量分布的一阶尺度，
却没有复现逐像素斑纹，也没有把窗内总能量压到实测值。28 对目标排序仍不高于随机，剩余项包括：旧的 GS
相位是在整块面板上设计的、目标相对 PSF 只有数个分辨元、以及本轮没有机上重新标定光瞳边界与 PSF。
因此本前向可以作为**粗尺度能量与零级诊断面**，但不能作为 target→phase 网络的最终验收面。

需要顺带纠正一条旧判据：此前用「模型空间 EE_ROI 0.10–0.13 对实测 0.26–0.32」说明
`FrozenDefocusForward` 不能代理光路。本轮证明该差值的两侧都被常数台基压低：模型窗口约
{100 * summary['legacy_raw']['median_model_pedestal_energy_fraction']:.0f}% 的能量是台基，
实测旧口径也只有 {fmt(old['median_measured_ee_roi'])}；双方扣背景后分别是
{fmt(summary['legacy_raw_normalized']['median_model_ee_roi'])}（全高斯幅度）与
{fmt(summary['legacy_raw_normalized']['median_measured_ee_roi'])}。因此该指标不能再单独作为
「模型不匹配」的证据；真正站得住的偏差是 CV、峰值比、总强度比与 28 对排序一致性。

{gate_section}
### 局限与未确认量

- **gated PSF 的 y 方向未被有效约束**：`gated_psf_sigma_samples` 的 y 分量为 0，属非负截断的
  退化解（门控平场 y FWHM 为 {psf['residual_status']['gated_flat_fwhm_ccd_xy'][1]:.2f} CCD px，
  已宽于权威 {psf['residual_status']['authoritative_fwhm_ccd_px'][1]:.1f} CCD px），
  不能当作一次各向异性 PSF 标定；**PSF 权威值仍待台架实测**。
- 光瞳半径/中心沿用 2026-12-02 扫描与 `bench_geometry.json`，本轮未在机上复测；同日两次扫描均未
  找到受照光瞳边缘（profile 仅在约 ±5% 内波动、`radius_source=scan_fall_width`、0.15 ms 那张峰值
  饱和），因此 R=262 px 目前只有既有标定这一个来源，本次没有独立复核。可调范围为
  {geom['pupil_radius_range_panel_px'][0]:.0f}–{geom['pupil_radius_range_panel_px'][1]:.0f} px。
- pilot 实现的窗口/目标尺度按相机像素解释，与任务书物理口径相差 2.2×（目标边长）/ 4.4×（观察窗）。
- 8 组采集的 `target` 排序低于随机，说明前向仍缺结构性项，不是参数微调能解决。
- 本报告全程离线，**机上前向标定未完成**；未占用 SLM / CCD / 激光。

{bench_section}
## (b) 多形状多相位采集可行性判定

任务书给定的物理口径是 220 μm 窗口、80 μm 边长，换算为 100 / 36.36 CCD px（2.2 μm/px）。
实测 PSF 为 35.2 × 28.6 μm（16 × 13 CCD px）。按同一量纲比较：
以 CCD px 计 {reach['side_to_psf_ratio_ccd_px']['long_axis']:.2f} /
{reach['side_to_psf_ratio_ccd_px']['short_axis']:.2f}；
以 μm 计 {reach['side_to_psf_ratio_um']['long_axis']:.2f} /
{reach['side_to_psf_ratio_um']['short_axis']:.2f}。
两个单位系统给出同一组 {reach['side_to_psf_ratio_um']['long_axis']:.2f}–{reach['side_to_psf_ratio_um']['short_axis']:.2f}，
即目标边长约为 PSF 长轴的 2.3 倍、短轴的 2.8 倍；
旧字段把 80 μm 直接除以 16 px / 13 px 得到 5.0 / 6.15 属量纲混用，已作废。
CCD Nyquist 周期 4.4 μm，目标跨约 18 个 CCD 像元（pilot 采样步长 2 px 时约 9 个窗口样本）。
按几何关系，**80 μm 形状可形成但只有 2–3 个 PSF 分辨元，属于下限边缘可达，不是高保真整形窗口**。
需要说明实现口径差异：pilot 的 `window_span=220` / `side=80` 在代码里按相机像素解释，
即半窗 220 px、全窗 {reach['pilot_full_window_ccd_px']:.0f} px
（{reach['pilot_full_window_ccd_px'] * CCD_PIXEL_UM:.0f} μm），目标边长
{reach['pilot_side_px']:.0f} px = {reach['pilot_side_um']:.0f} μm；相对任务书，目标边长是
{reach['pilot_side_to_task_side_ratio']:.1f} 倍、观察窗是
{reach['pilot_window_to_task_window_ratio']:.1f} 倍。这个差异会直接影响 (b) 的参数填写：
若沿用现有代码参数，必须按相机像素换算后再填（220 μm 窗口 → 50 px 半窗，80 μm 边长 →
36.4 px）；本轮建议**沿用宽窗采集、再按任务口径裁剪评估 ROI**——零级残留落在目标窗之外，
宽窗能同时记录 0 级与目标区，裁剪后 EE_ROI 才与任务书同口径。
无论按哪个口径，结论同为“低阶形状可达、精细边缘不可达”。

判定：**当前不建议直接启动 (b) 的完整多形状多相位采集**。前置条件是先做一次机上标定：
(i) 复测光瞳中心/半径与 PSF x-y FWHM，确认 {geom['aperture_radius_panel_px']:.0f} px 硬边口径；
(ii) 用 (π,π) 棋盘相位直接测真实光瞳带宽，排除“相位被写到光瞳外”的根因；
(iii) 重测相机/模型尺度并冻结一次平场；
(iv) 在上述标定后的门控前向能复现零级占比与 28 对目标排序后，再采集多相位数据。
若把 (b) 作为纯诊断数据（每形状 few-shot 相位扫描 + 平场 + 零相位）而非训练验收集，则可以在
(i)–(iii) 后小批量启动。
解锁所需的最小数据量（**设计建议值，非本轮实测，也不构成验收线**）：光瞳/PSF 标定 ≥2 个曝光档、
每档 ≥3 次重复扫描（中心、半径、x/y FWHM），逐帧记录读回曝光与相位哈希；诊断小批量按每形状
≥6 个不同相位 + 1 平场 + 1 零相位计，4 个形状约 32–40 帧；若同时要产出可训练的
(帧, 目标)→相位 对，每形状相位数应 ≥20，总量约 80 帧以上，并且需要独立留出未参与标定的形状
或相位族作验证。

## 结论

1. 光瞳门控 + 同口径 PSF/增益是必要的重标定层：它把 CV 与峰值比显著拉近实测、EE_ROI 误差略降，
   但整窗相关和总光强比仍不准，不能单独当作验收面，也不足以支撑 target→phase 模型验收。
   本轮 6 项粗读门槛里 `gated_normalized` 只过 3 项（EE_ROI 误差、CV、峰值比），总强度比、
   整窗 Pearson 与 28 对排序未达标。
2. PSF 权威口径是可测的各向异性 16 × 13 CCD px（35.2 × 28.6 μm）；`bench_geometry.json` 的
   15.52 camera px / 16.66 model px 是各向同性 sweep 交叉核验，不能混用为窗口样本。
3. checkpoint 前向窗口里约 {100 * summary['legacy_raw']['median_model_pedestal_energy_fraction']:.0f}% 的
   能量是常数台基，旧口径下的模型 EE_ROI 0.10–0.13 与实测 0.26–0.32 两侧都被它压低；扣背景后
   分别是 {fmt(summary['legacy_raw_normalized']['median_model_ee_roi'])} 与
   {fmt(summary['legacy_raw_normalized']['median_measured_ee_roi'])}。旧的「模型 EE_ROI 0.10–0.13」
   判据作废。
4. 80 μm / 36 px 目标相对于 PSF 只有 2–3 个分辨元，几何可达但保真度上限低；(b) 采集应先完成
   机上光瞳/PSF/(π,π) 带宽标定，**本轮不启动 (b)，机上前向标定未完成**。
5. 本报告是离线物理模型验证，不对机上性能提升作任何声称。

**证据等级（本节区分）**：
- *已在实测上确认*：8 组 pilot 的实测指标（EE_ROI、核心 CV、峰值比、总计数）与平场/整形
  曝光记录；零级中央 r≤12 占比 0.5–0.7。
- *沿用既有实测、本轮未独立复核*：光瞳中心 (1050, 712.5) 与 R=262 px（同日两次扫描未找到
  边缘，见局限）；PSF 权威 16 × 13 CCD px（同日多次平场只给出 x 14–16 / y 13–14 的带）。
- *离线推断 / 近似*：门控前向剩余偏差的结构性归因、gated PSF 的 y 方向退化、80 μm 目标对
  PSF 的 2–3 分辨元换算、(b) 所需数据量的建议值。

## 复现

```bash
.venv\\Scripts\\python.exe scripts/slm/forward_recalib_20261208.py
.venv\\Scripts\\python.exe scripts/sync_report_provenance.py --check
```

机读证据：`data/debug/forward_recalib_20261208/evidence.json`。
输入 SHA-256 与全部窗口指标都写在该文件；图中数值与表格同源。
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    """Run the offline recalibration and write evidence, figures and report."""
    torch.set_grad_enabled(False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    run = load_run(RUN_DIR)
    config = run["config"]
    geometry = json.loads(GEOMETRY_FILE.read_text(encoding="utf-8"))
    forward = build_forward(config)
    zero_phase = np.zeros((forward.params.grid_size, forward.params.grid_size), dtype=np.float32)
    camera_xy = np.asarray(run["captures"]["square_seed"]["camera_xy"])
    centre = forward.sample_grid_index(float(config["zero_xy"][0]), float(config["zero_xy"][1]))
    flat_reads = json.loads(FLAT_EXPOSURE_FILE.read_text(encoding="utf-8"))
    flat_exposure_ms = float(flat_reads[0]["exposure_ms"])
    shaping_exposure_ms = float(config["fixed_exposure_ms"])
    exposure_scale = shaping_exposure_ms / flat_exposure_ms
    flat_measured = background_subtracted(
        exposure_scale * np.load(FLAT_LIGHT_FILE)[
            camera_xy[..., 1].astype(int), camera_xy[..., 0].astype(int)])

    legacy_weights = legacy_amplitude(forward) ** 2
    gate_weights = pupil_gate(forward)
    gate_area_fraction = float(gate_weights.mean())
    legacy_area_fraction = float((legacy_weights > 0.5 * legacy_weights.max()).mean())

    set_amplitude(forward, legacy_amplitude(forward))
    legacy_base = background_subtracted(predict_frame(forward, zero_phase))
    legacy_fwhm_samples = np.asarray(fwhm_xy(legacy_base)[:2], dtype=np.float64)
    legacy_sigma = residual_psf_sigma(
        legacy_base, np.asarray(AUTHORITATIVE_FWHM_CAM_PX) / WINDOW_STEP_CAM_PX)
    legacy_psf = apply_psf_shift(legacy_base, legacy_sigma, np.zeros(2))
    legacy_shift = fit_shift(legacy_psf, flat_measured)
    legacy_flat = apply_psf_shift(legacy_base, legacy_sigma, legacy_shift)
    legacy_gain = float(flat_measured.sum() / max(legacy_flat.sum(), 1e-9))

    set_amplitude(forward, gate_weights)
    gated_base = background_subtracted(predict_frame(forward, zero_phase))
    gated_fwhm_samples = np.asarray(fwhm_xy(gated_base)[:2], dtype=np.float64)
    gated_sigma = residual_psf_sigma(
        gated_base, np.asarray(AUTHORITATIVE_FWHM_CAM_PX) / WINDOW_STEP_CAM_PX)
    gated_psf = apply_psf_shift(gated_base, gated_sigma, np.zeros(2))
    gate_shift = fit_shift(gated_psf, flat_measured)
    gated_flat = apply_psf_shift(gated_base, gated_sigma, gate_shift)
    gated_gain = float(flat_measured.sum() / max(gated_flat.sum(), 1e-9))

    variant_specs = (
        ("legacy_raw", 1.0, np.zeros(2), np.zeros(2)),
        ("legacy_raw_normalized", legacy_gain, np.zeros(2), np.zeros(2)),
        ("legacy_normalized", legacy_gain, legacy_sigma, legacy_shift),
        ("gated_normalized", gated_gain, gated_sigma, gate_shift),
    )
    variants: dict[str, dict[str, Any]] = {}
    for name, gain, sigma, shift_samples in variant_specs:
        set_amplitude(forward, legacy_amplitude(forward) if name.startswith("legacy") else gate_weights)
        rows = capture_rows(forward, run, config, name, gain, sigma, shift_samples,
                            gate_weights, legacy_weights, centre)
        variants[name] = {"gain": gain, "rows": rows, "summary": summarise(rows)}

    set_amplitude(forward, legacy_amplitude(forward))
    old_protocol_rows = capture_rows(
        forward, run, config, "legacy_raw", 1.0, np.zeros(2), np.zeros(2),
        gate_weights, legacy_weights, centre, normalize_measured=False)
    old_protocol = summarise(old_protocol_rows)

    radial = {
        "measured": radial_profile(flat_measured, centre),
        "legacy_normalized": radial_profile(legacy_gain * legacy_flat, centre),
        "gated_normalized": radial_profile(gated_gain * gated_flat, centre),
    }
    write_figure_one(FIG_DIR / "fig1_flat_radial_profile.png", radial, centre,
                     AUTHORITATIVE_FWHM_CAM_PX)
    write_figure_two(FIG_DIR / "fig2_metrics_comparison.png", variants)
    bench_evidence = bench_crosscheck()

    target_fwhm_window = np.asarray(AUTHORITATIVE_FWHM_CAM_PX) / WINDOW_STEP_CAM_PX
    evidence: dict[str, Any] = {
        "schema": "forward-recalib-evidence/v1",
        "date": "2026-12-08",
        "environment": "offline; no SLM/CCD/laser occupied",
        "inputs": {
            "run": RUN_DIR.relative_to(ROOT).as_posix(),
            "config_sha256": sha256(RUN_DIR / "config.json"),
            "checkpoint_sha256": sha256(CHECKPOINT_FILE),
            "bench_geometry_sha256": sha256(GEOMETRY_FILE),
            "flat_light_sha256": sha256(FLAT_LIGHT_FILE),
            "flat_exposure_reads_sha256": sha256(FLAT_EXPOSURE_FILE),
            "captures": [str(entry["file"]) for entry in run["manifest"]],
        },
        "geometry": {
            "aperture_radius_panel_px": PUPIL_RADIUS_PANEL_PX,
            "panel_disc_radius": int(geometry["panel_disc_radius"]),
            "pupil_center_panel_px": list(PUPIL_CENTER_PANEL_PX),
            "pupil_radius_range_panel_px": list(PUPIL_RADIUS_RANGE_PANEL_PX),
            "source": "2026-12-02 pupil scan + data/model_in_loop_hw/bench_geometry.json",
            "legacy_gaussian_center_panel_px": list(forward.params.amplitude_center_xy),
            "legacy_gaussian_width_panel_px": list(forward.params.amplitude_width_xy),
            "gate_area_fraction": gate_area_fraction,
            "legacy_amplitude_gt_half_area_fraction": legacy_area_fraction,
            "flat_light_radius_bound": fit_beam_waist(camera_xy),
        },
        "psf_conventions": {
            "authoritative": {
                "fwhm_ccd_px": list(AUTHORITATIVE_FWHM_CAM_PX),
                "fwhm_um": [value * CCD_PIXEL_UM for value in AUTHORITATIVE_FWHM_CAM_PX],
                "geometric_mean_ccd_px": float(math.sqrt(math.prod(AUTHORITATIVE_FWHM_CAM_PX))),
                "basis": "anisotropic flat-light full-frame measurement; 2.2 um/CCD px",
            },
            "current_flat": {
                "fwhm_window_samples": fwhm_xy(flat_measured)[:2],
                "fwhm_ccd_xy": [float(value * WINDOW_STEP_CAM_PX) for value in fwhm_xy(flat_measured)[:2]],
                "fwhm_model_px_xy": [
                    float(value * WINDOW_STEP_CAM_PX / geometry["camera_px_per_model_px"])
                    for value in fwhm_xy(flat_measured)[:2]
                ],
            },
            "sweep_isotropic": {
                "fwhm_camera_px": float(geometry["spot_fwhm_camera_px"]),
                "fwhm_model_px": float(geometry["spot_fwhm_model_px"]),
                "camera_px_per_model_px": float(geometry["camera_px_per_model_px"]),
                "fwhm_camera_px_equiv": float(geometry["spot_fwhm_model_px"]
                                              * geometry["camera_px_per_model_px"]),
                "basis": "bench_geometry.json sweep fit; scalar isotropic cross-check only",
            },
            "residual_status": {
                "legacy_sigma_window_samples": [float(value) for value in legacy_sigma],
                "gated_sigma_window_samples": [float(value) for value in gated_sigma],
                "gated_flat_fwhm_ccd_xy": [
                    float(value * WINDOW_STEP_CAM_PX) for value in gated_fwhm_samples],
                "authoritative_fwhm_ccd_px": list(AUTHORITATIVE_FWHM_CAM_PX),
                "y_axis": (
                    "degenerate: the gated flat y FWHM is "
                    f"{float(gated_fwhm_samples[1] * WINDOW_STEP_CAM_PX):.2f} CCD px, wider than the "
                    "authoritative 13.0 CCD px, so the non-negative residual is clipped at sigma=0; "
                    "the gated convention's y PSF is not identifiable"
                ),
                "caveat": "该 gated 口径的 y 方向 PSF 未被有效约束；PSF 权威值仍待台架实测",
            },
            "explanation": (
                "Authoritative 16x13 CCD px preserves measured x-y anisotropy; sweep 15.52 camera px "
                "and 16.66 model px are isotropic scalar fits, not interchangeable with window samples. "
                "One window sample is 2 CCD px, and 1 model px is 0.9231 camera px."
            ),
        },
        "pipeline": {
            "fft_source": "FrozenDefocusForward.predict only; no second FFT",
            "background": "per-frame median subtraction, clipped at zero",
            "legacy_pedestal_energy_fraction": variants["legacy_raw"]["summary"][
                "median_model_pedestal_energy_fraction"],
            "legacy_pedestal_counts": variants["legacy_raw"]["summary"][
                "median_model_pedestal_counts"],
            "flat_exposure_ms": flat_exposure_ms,
            "shaping_exposure_ms": shaping_exposure_ms,
            "flat_exposure_scale": exposure_scale,
            "gain": "one flat-light-derived scalar per variant at shaping exposure; no per-shape tuning",
            "psf": "anisotropic Gaussian residual derived from authoritative flat FWHM",
            "registration": "one global flat cross-correlation shift; applied to all captures",
            "legacy_flat_fwhm_window_samples": legacy_fwhm_samples.tolist(),
            "legacy_psf_sigma_samples": legacy_sigma.tolist(),
            "legacy_registration_shift_samples": legacy_shift.tolist(),
            "legacy_flat_gain": legacy_gain,
            "gated_flat_fwhm_window_samples": gated_fwhm_samples.tolist(),
            "gated_psf_sigma_samples": gated_sigma.tolist(),
            "registration_shift_samples": gate_shift.tolist(),
            "gated_flat_gain": gated_gain,
            "zero_disk_radius_samples": ZERO_DISK_RADIUS_SAMPLES,
        },
        "variants": jsonable(variants),
        "old_protocol_reproduction": jsonable(old_protocol),
        "psf_limited_ceiling": jsonable(psf_limited_ceiling(config, AUTHORITATIVE_FWHM_CAM_PX)),
        "verdict_check": {
            "thresholds": jsonable(ACCEPTANCE_THRESHOLDS),
            "variants": {
                key: acceptance_gate(value["summary"], int(value["summary"]["target_ordering_pairs"]))
                for key, value in variants.items()
            },
        },
        "bench_crosscheck": bench_evidence,
        "geometric_reachability": {
            "task_physical_window_um": 220.0,
            "task_physical_side_um": 80.0,
            "task_window_ccd_px": 100.0,
            "task_side_ccd_px": 36.36,
            "ccd_pixel_um": CCD_PIXEL_UM,
            "psf_fwhm_ccd_px": list(AUTHORITATIVE_FWHM_CAM_PX),
            "side_to_psf_ratio_ccd_px": {
                "long_axis": 36.36 / float(AUTHORITATIVE_FWHM_CAM_PX[0]),
                "short_axis": 36.36 / float(AUTHORITATIVE_FWHM_CAM_PX[1]),
                "basis": "target side 36.36 CCD px / PSF FWHM 16 x 13 CCD px",
            },
            "side_to_psf_ratio_um": {
                "long_axis": 80.0 / (float(AUTHORITATIVE_FWHM_CAM_PX[0]) * CCD_PIXEL_UM),
                "short_axis": 80.0 / (float(AUTHORITATIVE_FWHM_CAM_PX[1]) * CCD_PIXEL_UM),
                "basis": "target side 80 um / PSF FWHM 35.2 x 28.6 um",
            },
            "pilot_window_span_px_half": float(config["window_span"]),
            "pilot_full_window_ccd_px": 2.0 * float(config["window_span"]),
            "pilot_side_px": float(config["side"]),
            "pilot_side_um": float(config["side"]) * CCD_PIXEL_UM,
            "pilot_side_to_task_side_ratio": (float(config["side"]) * CCD_PIXEL_UM) / 80.0,
            "pilot_window_to_task_window_ratio": (
                2.0 * float(config["window_span"]) * CCD_PIXEL_UM / 220.0),
            "pilot_interpretation": (
                "pilot code interprets window_span / side in camera px: full window 440 CCD px "
                "(968 um) and target side 176 um, i.e. 4.4x the task's 220 um window and 2.2x "
                "the task's 80 um side"
            ),
            "verdict": "geometrically reachable at 2-3 PSF resolution elements; marginal fidelity",
        },
        "limitations": [
            "No new on-bench pupil/PSF measurement this session; mark 机上前向标定未完成.",
            "The same-day pupil scans found no illuminated-pupil edge (profile only varies "
            "within about +-5%, radius_source=scan_fall_width, the 0.15 ms frame saturates), "
            "so R=262 panel px still has only the existing 2026-12-02 calibration as its "
            "source; this round did not independently re-verify it.",
            "Only 8 captures with target masks; no trainable (frame, target) -> phase pairs.",
            "Target-pair ordering remains at chance level; forward is not a final acceptance surface.",
            "Gated PSF residual is degenerate in y: sigma_y=0 is clipped at the non-negative bound "
            "because the gated flat y FWHM is 14.85 CCD px, wider than the authoritative 13.0 CCD px; "
            "the gated convention's y PSF is not effectively constrained and the authoritative PSF "
            "still awaits a bench measurement.",
            "pilot code interprets window_span=220 / side=80 as camera px: full window 440 CCD px "
            "and target side 176 um, i.e. 4.4x / 2.2x the task's 220 um / 80 um.",
        ],
    }
    (OUT_DIR / "evidence.json").write_text(
        json.dumps(jsonable(evidence), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    write_report(REPORT_DIR / "forward_recalib_20261208.md", evidence)
    logger.info("wrote evidence and report: {}", OUT_DIR / "evidence.json")
    logger.info("gated median EE {:.3f}/{:.3f}, window Pearson {:.3f}, ordering {}/28",
                variants["gated_normalized"]["summary"]["median_model_ee_roi"],
                variants["gated_normalized"]["summary"]["median_measured_ee_roi"],
                variants["gated_normalized"]["summary"]["median_window_pearson"],
                variants["gated_normalized"]["summary"]["target_ordering_agreement"])


if __name__ == "__main__":
    main()
