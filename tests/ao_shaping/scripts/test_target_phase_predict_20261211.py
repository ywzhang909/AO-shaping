from __future__ import annotations

import numpy as np
import pytest

from scripts.slm.target_phase_predict_20261211 import (
    PANEL_SHAPE,
    frozen_metrics,
    gray993,
    load_plate,
    panel_grid,
)


def test_gray993_is_periodic_and_full_range() -> None:
    phase = np.array([-8.3, -0.001, 0, 1.0, 6.28, 30.0])
    assert np.array_equal(gray993(phase), gray993(phase + 4 * np.pi))
    assert gray993(phase).dtype == np.uint16
    assert gray993(phase).max() <= 993


def test_plate_roundtrip_and_corruption(tmp_path) -> None:
    phase = np.full(PANEL_SHAPE, -0.5, dtype=np.float64)
    pp, gp = tmp_path / "phase.npy", tmp_path / "gray.npy"
    np.save(pp, phase)
    np.save(gp, gray993(phase))
    loaded, gray = load_plate(pp, gp)
    np.testing.assert_array_equal(loaded, phase)
    np.testing.assert_array_equal(gray, gray993(phase))
    gray[0, 0] += 1
    np.save(gp, gray)
    with pytest.raises(ValueError, match="不一致"):
        load_plate(pp, gp)


def test_panel_grid_uses_circular_mean() -> None:
    panel = np.full(PANEL_SHAPE, np.pi - 0.01)
    panel[:, 1::2] = -np.pi + 0.01
    grid = panel_grid(panel, 384)
    assert abs(grid[0, 0]) > 3
    assert np.all(grid[240:] == 0)


def test_metrics_preserve_reference_denominators_and_area() -> None:
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective

    yy, xx = np.mgrid[:21, :21]
    xy = np.stack((2 * xx, 2 * yy), axis=-1).astype(float)
    target = np.zeros((21, 21), dtype=np.float32)
    target[5:16, 5:16] = 1
    reference = np.full((45, 45), 10, dtype=np.uint16)
    image = np.full((21, 21), 20.0)
    obj = ShapeObjective(target)
    image[obj.core] += np.arange(obj.core.sum()) % 3
    result = frozen_metrics(image, target, reference, xy)
    assert result["sample_area_ccd_px2"] == 4
    assert result["core_denominator_reference_mean"] == 10
    assert result["core_cv"] == pytest.approx(image[obj.core].std() / 10)
    assert result["ee_roi"] == pytest.approx(image[obj.box].sum() * 4 / reference.sum())


def test_reference_zero_is_rejected() -> None:
    yy, xx = np.mgrid[:21, :21]
    xy = np.stack((xx, yy), axis=-1).astype(float)
    target = np.zeros((21, 21), dtype=np.float32)
    target[5:16, 5:16] = 1
    with pytest.raises(ValueError, match="禁止回退"):
        frozen_metrics(np.ones((21, 21)), target, np.zeros((21, 21), dtype=np.uint16), xy)
