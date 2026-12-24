from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ao_shaping.gui.mosquito_tracker.spot_detector import (
    SpotDetector,
    SpotDetectorConfig,
    component_circularity,
    to_gray_uint8,
)


def test_empty_frame_and_empty_mask_early_return() -> None:
    detector = SpotDetector()
    assert detector.detect(np.zeros((32, 32), np.uint8)) == []

    frame = np.zeros((64, 64), np.uint8)
    frame[10:16, 10:16] = 255
    empty_mask = np.zeros((64, 64), np.uint8)
    assert detector.detect(frame, foreground_mask=empty_mask) == []
    assert len(detector.detect(frame)) == 1


def test_fixed_threshold_and_otsu_threshold() -> None:
    cfg = SpotDetectorConfig(
        threshold=150.0,
        blur_sigma=0.0,
        close_kernel=0,
        min_area=4.0,
        min_area_frac=None,
        max_area_frac=None,
        local_threshold_frac=None,
        spatial_weight_scale=None,
        min_circularity=0.0,
    )
    single = np.full((48, 48), 50, np.uint8)
    single[10:16, 10:16] = 120
    assert SpotDetector(cfg).detect(single) == []
    otsu_spots = SpotDetector(replace(cfg, threshold=None)).detect(single)
    assert len(otsu_spots) == 1
    assert otsu_spots[0].bbox[:2] == (10, 10)

    frame = np.full((48, 48), 50, np.uint8)
    frame[10:16, 10:16] = 120
    frame[30:36, 30:36] = 220
    fixed_spots = SpotDetector(cfg).detect(frame)
    assert len(fixed_spots) == 1
    assert fixed_spots[0].bbox[:2] == (30, 30)
    assert fixed_spots[0].peak >= 220.0

    low_spots = SpotDetector(replace(cfg, threshold=100.0)).detect(frame)
    assert len(low_spots) == 2


def test_circularity_and_saturation_relaxation() -> None:
    square = np.zeros((8, 8), bool)
    square[2:6, 2:6] = True
    assert component_circularity(square) > 0.7

    frame_low = np.full((32, 32), 100, np.uint8)
    frame_sat = np.full((32, 32), 255, np.uint8)
    mask = np.zeros((32, 32), np.uint8)
    mask[10:12, 10:18] = 255
    cfg = SpotDetectorConfig(
        threshold=10.0,
        blur_sigma=0.0,
        close_kernel=0,
        min_area=4.0,
        min_area_frac=None,
        max_area_frac=None,
        min_circularity=0.4,
        local_threshold_frac=None,
        spatial_weight_scale=None,
        saturation_level=250.0,
        saturated_relax_frac=0.5,
        saturated_circularity_factor=0.7,
    )
    detector = SpotDetector(cfg)
    assert detector.detect(frame_low, foreground_mask=mask) == []
    spots = detector.detect(frame_sat, foreground_mask=mask)
    assert len(spots) == 1
    assert spots[0].saturated_frac == 1.0


def test_weighted_centroid_accuracy() -> None:
    frame = np.zeros((24, 24), np.uint8)
    values = [30, 30, 30, 30, 230]
    for offset, value in enumerate(values):
        frame[10, 10 + offset] = value
    cfg = SpotDetectorConfig(
        threshold=0.0,
        blur_sigma=0.0,
        close_kernel=0,
        min_area=4.0,
        min_area_frac=None,
        max_area_frac=None,
        min_circularity=0.0,
        local_threshold_frac=None,
        spatial_weight_scale=None,
    )
    spots = SpotDetector(cfg).detect(frame)
    assert len(spots) == 1
    spot = spots[0]
    expected_x = (30.0 * (10 + 11 + 12 + 13) + 230.0 * 14) / 350.0
    assert math.isclose(spot.x, expected_x, abs_tol=1e-5)
    assert math.isclose(spot.y, 10.0, abs_tol=1e-5)
    assert spot.area == 5.0
    assert math.isclose(spot.mean, 70.0, abs_tol=1e-5)


def test_gray_conversion_accepts_color_and_float() -> None:
    color = np.zeros((4, 4, 3), np.uint8)
    color[:, :, 2] = 255
    gray = to_gray_uint8(color)
    assert gray.shape == (4, 4)
    assert gray.dtype == np.uint8
    float_gray = to_gray_uint8(np.full((3, 3), 300.0))
    assert float_gray.dtype == np.uint8
    assert int(float_gray.max()) == 255
