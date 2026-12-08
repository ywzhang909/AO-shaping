#!/usr/bin/env python3
"""Audit whether offline target->phase training is bench-validatable.

Reads the four-shape pilot captures without modifying them and writes:
* measured-versus-frozen-forward metrics for all seed/final captures;
* display-path identity checks (model phase -> panel phase -> panel gray);
* measured PSF size and an ideal-PSF-convolved physical ceiling per shape;
* exposure-normalised shaped/flat flux ratios;
* comparison figures used by the companion report.

Run from the repository root with the project virtual environment.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import center_of_mass
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
    recentre_window,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics
from ao_shaping.tools.slm.transfer.device import resolve_device
from slm.analyze_pilot_run_20261128 import (
    load_run,
    measured_frame,
    objective_for,
    predict_frame,
)

SHAPES = ("square", "triangle", "circle", "star")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("data/debug/slm_transfer/pilot_multishape_20261128_4shapes"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/debug/target_phase_readiness_20261208")
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("report/shape_trials/target_phase_readiness_20261208"),
    )
    return parser.parse_args()


def normalised(image: np.ndarray) -> np.ndarray:
    return np.asarray(image, dtype=np.float64) / max(float(np.max(image)), 1e-12)


def window_pearson(predicted: np.ndarray, measured: np.ndarray) -> float:
    return float(np.corrcoef(normalised(predicted).ravel(), normalised(measured).ravel())[0, 1])


def measured_psf(run_dir: Path) -> tuple[np.ndarray, dict[str, float]]:
    flat = np.load(run_dir / "star_flat_light_read_001.npy").astype(np.float64)
    flat = np.clip(flat - np.median(flat), 0.0, None)
    row, col = np.unravel_index(np.argmax(flat), flat.shape)
    half = 40
    psf = flat[row - half : row + half + 1, col - half : col + half + 1]
    threshold = 0.5 * float(flat[row, col])
    # FWHM is the central contiguous threshold run containing the peak.
    row_above = flat[row, :] >= threshold
    col_above = flat[:, col] >= threshold
    left = col
    while left > 0 and row_above[left - 1]:
        left -= 1
    right = col
    while right < row_above.size - 1 and row_above[right + 1]:
        right += 1
    up = row
    while up > 0 and col_above[up - 1]:
        up -= 1
    down = row
    while down < col_above.size - 1 and col_above[down + 1]:
        down += 1
    fwhm_x = float(right - left + 1)
    fwhm_y = float(down - up + 1)
    return psf / psf.sum(), {
        "peak_xy": [int(col), int(row)],
        "threshold": threshold,
        "fwhm_ccd_px_xy": [fwhm_x, fwhm_y],
        "fwhm_um_xy": [fwhm_x * 2.2, fwhm_y * 2.2],
    }


def physical_ceiling(
    psf: np.ndarray, objective: Any, target: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    # CCD flat-light frames are 2.2 um/px; pilot camera_xy windows are 2.0 um/px.
    size = psf.shape[0]
    axis = np.arange(size, dtype=np.float64)
    spline = RectBivariateSpline(axis, axis, psf, kx=1, ky=1)
    resampled = spline(axis * 2.2 / 2.0, axis * 2.2 / 2.0)
    resampled = np.clip(resampled, 0.0, None)
    resampled /= resampled.sum()
    ideal = fftconvolve(np.asarray(target, dtype=np.float64), resampled, mode="same")
    com_y, com_x = center_of_mass(ideal)
    core_y, core_x = center_of_mass(objective.core.astype(np.float64))
    shift = (int(round(core_y - com_y)), int(round(core_x - com_x)))
    ideal = np.roll(ideal, shift, axis=(0, 1))
    return image_metrics(ideal, objective), ideal


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = args.output_dir.resolve()
    report_dir = args.report_dir.resolve()
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data = load_run(run_dir)
    config = data["config"]
    frozen_raw = json.loads(Path(config["checkpoint"]).read_text(encoding="utf-8"))
    camera_xy = recentre_window(
        tuple(config["zero_xy"]),
        half_span_px=float(config.get("window_span", 220.0)),
        step_px=float(config.get("window_step", 2.0)),
    )
    parameters = FrozenDefocusParameters.from_dicts(
        frozen_raw,
        frozen_raw["ramp_matrix"],
        grid_size=frozen_raw["grid_size"],
        fft_size=frozen_raw["fft_size"],
        pixel_samples=frozen_raw["pixel_samples"],
    )
    forward = FrozenDefocusForward(
        parameters.effective_parameters(), camera_xy, device=resolve_device(None)
    )
    forward.exposure_ms = float(config["fixed_exposure_ms"])
    psf, psf_info = measured_psf(run_dir)
    rows: list[dict[str, Any]] = []
    ceilings: dict[str, dict[str, float]] = {}
    ideals: dict[str, np.ndarray] = {}
    for shape in SHAPES:
        objective = objective_for(config, shape)
        ceiling, ideal = physical_ceiling(psf, objective, data["captures"][f"{shape}_seed"]["target"])
        ceilings[shape] = ceiling
        ideals[shape] = ideal
        for arm in ("seed", "final"):
            capture = data["captures"][f"{shape}_{arm}"]
            measured = measured_frame(capture)
            predicted = predict_frame(forward, np.asarray(capture["model_phase"]))
            measured_metrics = image_metrics(measured, objective)
            predicted_metrics = image_metrics(predicted, objective)
            panel_repeat = np.repeat(np.repeat(capture["model_phase"], 5, axis=0), 5, axis=1)
            rows.append(
                {
                    "shape": shape,
                    "arm": arm,
                    "measured": measured_metrics,
                    "predicted": predicted_metrics,
                    "window_pearson": window_pearson(predicted, measured),
                    "predicted_over_measured_total_intensity": float(
                        predicted.sum() / measured.sum()
                    ),
                    "predicted_over_measured_peak_intensity": float(
                        predicted.max() / measured.max()
                    ),
                    "panel_repeat_max_abs_rad": float(
                        np.max(np.abs(capture["panel_phase"] - panel_repeat[:1200, :1920]))
                    ),
                    "exposure_ms": float(config["fixed_exposure_ms"]),
                }
            )
    final_rows = [row for row in rows if row["arm"] == "final"]
    flux_rows: dict[str, float] = {}
    flat = np.load(run_dir / "star_flat_light_read_001.npy").astype(np.float64)
    flat = np.clip(flat - np.median(flat), 0.0, None)
    flat_flux = float(flat.sum()) / 0.05
    for shape in SHAPES:
        capture = data["captures"][f"{shape}_final"]
        raw = np.clip(capture["raw_frames"].astype(np.float64) - np.median(capture["raw_frames"]), 0, None)
        shaped_flux = float(raw.mean(axis=0).sum()) / float(config["fixed_exposure_ms"])
        flux_rows[shape] = shaped_flux / flat_flux
    rank_agreement = {}
    for metric in ("target_pearson", "ee_roi", "cv"):
        agree = 0
        total = 0
        for index, left in enumerate(rows):
            for right in rows[index + 1 :]:
                predicted_order = np.sign(left["predicted"][metric] - right["predicted"][metric])
                measured_order = np.sign(left["measured"][metric] - right["measured"][metric])
                agree += int(predicted_order == measured_order)
                total += 1
        rank_agreement[metric] = {"agree": agree, "total": total, "fraction": agree / total}
    evidence = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(run_dir),
        "source_checkpoint": str(config["checkpoint"]),
        "hardware_access": "none; offline analysis only",
        "psf": psf_info,
        "frozen_forward_rows": rows,
        "physical_ceiling": ceilings,
        "exposure_normalised_shaped_over_flat_flux": flux_rows,
        "rank_agreement": rank_agreement,
        "acceptance_draft": {"target_pearson_min": 0.85, "ee_roi_min": 0.70, "cv_max": 0.30},
        "acceptance_ceiling_failures": {
            shape: [
                metric
                for metric, passed in (
                    ("target_pearson", ceilings[shape]["target_pearson"] >= 0.85),
                    ("ee_roi", ceilings[shape]["ee_roi"] >= 0.70),
                    ("cv", ceilings[shape]["cv"] <= 0.30),
                )
                if not passed
            ]
            for shape in SHAPES
        },
    }
    evidence_path = output_dir / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(4, 4, figsize=(12, 11), constrained_layout=True)
    for row_index, shape in enumerate(SHAPES):
        row = next(row for row in final_rows if row["shape"] == shape)
        capture = data["captures"][f"{shape}_final"]
        measured = measured_frame(capture)
        predicted = predict_frame(forward, np.asarray(capture["model_phase"]))
        target = capture["target"]
        images = (target, ideals[shape], normalised(predicted), normalised(measured))
        titles = (
            "Target",
            f"Ideal PSF ceiling\nEE={ceilings[shape]['ee_roi']:.3f}",
            f"Frozen prediction\nEE={row['predicted']['ee_roi']:.3f}",
            f"Measured\nEE={row['measured']['ee_roi']:.3f}",
        )
        for col_index, (image, title) in enumerate(zip(images, titles, strict=True)):
            axis = axes[row_index, col_index]
            axis.imshow(image, cmap="inferno", origin="upper")
            axis.contour(target, levels=[0.5], colors="cyan", linewidths=0.5)
            axis.set_title(f"{shape}: {title}" if col_index == 0 else title, fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
    fig.savefig(figure_dir / "target_ceiling_prediction_measured.png", dpi=160)
    plt.close(fig)

    metric_names = ("target_pearson", "ee_roi", "cv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    x = np.arange(len(SHAPES))
    for axis, metric in zip(axes, metric_names, strict=True):
        measured_values = [next(row for row in final_rows if row["shape"] == shape)["measured"][metric] for shape in SHAPES]
        predicted_values = [next(row for row in final_rows if row["shape"] == shape)["predicted"][metric] for shape in SHAPES]
        ceiling_values = [ceilings[shape][metric] for shape in SHAPES]
        axis.bar(x - 0.25, measured_values, width=0.25, label="Measured")
        axis.bar(x, predicted_values, width=0.25, label="Frozen prediction")
        axis.bar(x + 0.25, ceiling_values, width=0.25, label="Ideal ceiling")
        axis.set_xticks(x, SHAPES, rotation=25)
        axis.set_title(metric)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.savefig(figure_dir / "measured_predicted_ceiling_metrics.png", dpi=160)
    plt.close(fig)
    print(f"wrote {evidence_path}")
    print(f"wrote {figure_dir / 'target_ceiling_prediction_measured.png'}")
    print(f"wrote {figure_dir / 'measured_predicted_ceiling_metrics.png'}")


if __name__ == "__main__":
    main()
