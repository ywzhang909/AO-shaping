"""离线迁移误差适配原语的单测（纯数值，不碰设备、不读存档帧）。"""
from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
)
from ao_shaping.tools.slm.transfer.transfer_gap import (
    evaluate_frozen_gate,
    exposure_summary,
    frozen_metrics_from_frame,
    fwhm_from_frame,
    pedestal_estimate,
    pupil_phase_fraction,
    sample_window,
)


def _square_objective() -> ShapeObjective:
    target = np.zeros((41, 41), dtype=np.float32)
    target[15:26, 15:26] = 1.0
    return ShapeObjective(target)


def test_pedestal_estimate_uses_border_median():
    frame = np.full((40, 60), 16.0)
    frame[18:22, 28:32] = 4000.0
    assert pedestal_estimate(frame, border_px=4) == pytest.approx(16.0)


def test_sample_window_rejects_out_of_bounds():
    frame = np.arange(100, dtype=float).reshape(10, 10)
    xy = np.zeros((3, 3, 2))
    xy[..., 0] = [[1, 2, 3], [1, 2, 3], [1, 2, 3]]
    xy[..., 1] = [[1, 1, 1], [2, 2, 2], [3, 3, 3]]
    assert sample_window(frame, xy).shape == (3, 3)
    xy[0, 0, 0] = 10
    with pytest.raises(ValueError, match="越界"):
        sample_window(frame, xy)


def test_frozen_metrics_use_frozen_denominator_not_window_sum():
    objective = _square_objective()
    frame = np.zeros((41, 41), dtype=float)
    frame[18:23, 18:23] = 100.0
    xy = np.stack(
        np.meshgrid(np.arange(41), np.arange(41), indexing="xy"), axis=-1
    ).astype(float)
    m = frozen_metrics_from_frame(frame, xy, objective, frozen_total_energy=10000.0)
    sampled = frame[xy[..., 1].astype(int), xy[..., 0].astype(int)]
    reference = image_metrics(sampled, objective)
    assert m["core_cv"] == pytest.approx(float(reference["cv"]))
    assert m["target_pearson"] == pytest.approx(float(reference["target_pearson"]))
    assert m["ee_roi"] == pytest.approx(float(sampled[objective.box].sum() / 10000.0))
    assert m["ee_roi"] != pytest.approx(m["window_denominator_ee_roi"])


def test_frozen_metrics_reject_bad_denominator():
    objective = _square_objective()
    xy = np.stack(
        np.meshgrid(np.arange(41), np.arange(41), indexing="xy"), axis=-1
    ).astype(float)
    with pytest.raises(ValueError, match="frozen_total_energy"):
        frozen_metrics_from_frame(np.zeros((41, 41)), xy, objective, frozen_total_energy=0.0)


def test_evaluate_frozen_gate_boundaries():
    metrics = {"ee_roi": 0.5, "core_cv": 1.5, "target_pearson": 0.5}
    gate = evaluate_frozen_gate(metrics)
    assert gate["joint_pass"] is True
    assert all(gate["per_metric"].values())
    gate = evaluate_frozen_gate({"ee_roi": 0.49, "core_cv": 1.5, "target_pearson": 0.5})
    assert gate["per_metric"]["ee_roi_pass"] is False
    assert gate["joint_pass"] is False


def test_exposure_summary_counts_saturation():
    frame = np.full((20, 20), 10.0)
    frame[0, 0] = 4095.0
    frame[0, 1] = 4095.0
    summary = exposure_summary(frame)
    assert summary["saturation_px"] == 2
    assert summary["peak"] == 4095.0
    assert summary["pedestal"] == pytest.approx(10.0)


def test_fwhm_from_frame_gaussian():
    yy, xx = np.mgrid[-40:41, -40:41]
    sigma = 3.0
    frame = 1000.0 * np.exp(-(xx**2 + yy**2) / (2 * sigma**2)) + 16.0
    out = fwhm_from_frame(frame, centre=(40.0, 40.0))
    expected = 2 * np.sqrt(2 * np.log(2)) * sigma
    assert out["fwhm_x_px"] == pytest.approx(expected, abs=1.0)
    assert out["fwhm_y_px"] == pytest.approx(expected, abs=1.0)


def test_pupil_phase_fraction():
    phase = np.zeros((100, 100))
    yy, xx = np.mgrid[0:100, 0:100]
    phase[(xx - 50) ** 2 + (yy - 50) ** 2 <= 10**2] = 3.0
    assert pupil_phase_fraction(phase, centre_xy=(50, 50), radius_px=10) == pytest.approx(1.0)
    assert pupil_phase_fraction(phase, centre_xy=(0, 0), radius_px=5) == pytest.approx(0.0)
