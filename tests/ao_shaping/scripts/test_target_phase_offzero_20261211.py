"""离轴几何及冻结指标口径的回归验收，不占设备。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.slm.target_phase_inversion_bench_capture_20261211 import (
    CaptureHardStop,
    _group_metrics,
    _read_frame,
)
from scripts.slm.target_phase_offzero_geometry_20261211 import camera_window, geometry_report
from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective


def test_target_box_is_inside_full_sensor_and_clear_of_zero_disc() -> None:
    report = geometry_report(camera_window())
    assert report["target_inside_full_ccd"]
    assert report["software_window_inside_full_ccd"]
    assert not report["zero_disc_target_box_overlap"]
    assert report["target_box_to_zero_disc_clearance_px"] == pytest.approx(80.68)


def test_overlapping_target_is_rejected() -> None:
    with pytest.raises(ValueError, match="zero_disc_target_box_overlap"):
        geometry_report(camera_window((1234.12, 1106.51)), centre_xy=(1234.12, 1106.51))


def test_core_cv_uses_shape_flat_mean_and_ee_uses_frozen_full_frame() -> None:
    yy, xx = np.mgrid[:21, :21]
    xy = np.stack((xx, yy), axis=-1).astype(float)
    target = np.zeros((21, 21), dtype=np.float32)
    target[3:18, 3:18] = 1
    obj = ShapeObjective(target)
    frame = (xx + 2 * yy + 20).astype(np.uint16)
    frozen = {"total_energy": 10000.0, "flat_core_mean_by_shape": {"cross": 7.0},
              "flat_centroid_xy": [4.0, 4.0], "zero_order_radius_px": 1.0,
              "dark_level_estimated": 1.0}
    row = _group_metrics(frame, xy, obj, frozen, "cross")
    assert row["cv"] == pytest.approx(frame[obj.core].std() / 7.0)
    assert row["ee_roi"] == pytest.approx(frame[obj.box].sum() / 10000.0)
    assert row["cv"] != pytest.approx(row["legacy_per_frame_cv"])
    scaled = _group_metrics(frame * 2, xy, obj, frozen, "cross")
    assert scaled["cv"] == pytest.approx(row["cv"] * 2)
    assert scaled["target_pearson"] == pytest.approx(row["target_pearson"])


def test_cropped_camera_frame_is_rejected() -> None:
    cam = SimpleNamespace(get_numpy_image=lambda **_: np.zeros((100, 100), dtype=np.uint16))
    with pytest.raises(CaptureHardStop, match="原生全幅"):
        _read_frame(cam)
