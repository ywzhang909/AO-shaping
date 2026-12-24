from __future__ import annotations

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.scene_analysis import (
    SceneAnalysisConfig,
    SceneAnalyzer,
    label_components,
)


def _paint_spot(
    frame: np.ndarray,
    cx: int,
    cy: int,
    radius: int = 3,
    background: float = 40.0,
    peak: float = 255.0,
) -> None:
    size = 2 * radius + 1
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rr = np.hypot(xx - radius, yy - radius)
    patch = background + (peak - background) * np.exp(-((rr / 2.0) ** 2))
    frame[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1] = np.clip(
        patch, 0, 255
    ).astype(np.uint8)


def test_label_components_prunes_inconsistently_small_labels() -> None:
    mask = np.zeros((40, 40), np.uint8)
    mask[5:10, 5:10] = 255
    mask[20, 20] = 255
    labeled = label_components(mask, min_area=4.0)
    valid = labeled.valid_labels()
    assert len(valid) == 1
    assert int(labeled.stats[valid[0], cv2.CC_STAT_AREA]) == 25
    assert int(np.count_nonzero(labeled.mask)) == 25
    assert int(labeled.mask[20, 20]) == 0
    invalid = [
        label
        for label in range(1, labeled.count)
        if label not in valid
    ]
    assert len(invalid) == 1
    assert int(labeled.stats[invalid[0], cv2.CC_STAT_AREA]) == 0

    labeled.invalidate(valid[0])
    assert not labeled.mask.any()
    assert labeled.valid_labels() == []


def test_spot_and_foreign_classification_with_fast_foreign_path() -> None:
    frame = np.full((128, 128), 50, np.uint8)
    _paint_spot(frame, 23, 23, radius=3, background=50.0, peak=255.0)
    frame[70:110, 70:110] = 100
    mask = np.zeros((128, 128), np.uint8)
    mask[20:27, 20:27] = 255
    mask[70:110, 70:110] = 255

    result = SceneAnalyzer().detect(frame, mask)
    assert len(result.spots) == 1
    assert len(result.foreign) == 1
    assert len(result.objects) == 2
    assert result.foreign[0].bbox == (70, 70, 40, 40)
    assert result.foreign[0].radial_contrast is not None
    assert int(np.count_nonzero(result.spot_mask)) == 49
    assert result.labeled is not None
    assert len(result.labeled.valid_labels()) == 2

    fast = SceneAnalyzer(SceneAnalysisConfig(detailed_foreign=False)).detect(
        frame, mask
    )
    assert len(fast.foreign) == 1
    foreign = fast.foreign[0]
    assert foreign.bbox == (70, 70, 40, 40)
    assert foreign.radial_contrast is None
    assert abs(foreign.cx - 89.5) < 1.0
    assert abs(foreign.cy - 89.5) < 1.0


def test_no_mask_path_runs_full_spot_detection() -> None:
    frame = np.full((96, 96), 50, np.uint8)
    _paint_spot(frame, 40, 40, radius=3, background=50.0, peak=255.0)
    result = SceneAnalyzer().detect(frame)
    assert len(result.spots) == 1
    assert result.foreign == []
    assert result.local_added == 0
    assert result.mask is not None
    assert not result.mask.any()


def test_local_top_hat_trigger_threshold_and_dedup() -> None:
    frame = np.full((120, 120), 40, np.uint8)
    _paint_spot(frame, 20, 20, radius=3, background=40.0, peak=255.0)
    _paint_spot(frame, 90, 30, radius=3, background=40.0, peak=255.0)
    frame[50:110, 50:120] = 70

    spot_only_mask = np.zeros((120, 120), np.uint8)
    spot_only_mask[17:24, 17:24] = 255
    cfg = SceneAnalysisConfig(
        local_fg_frac=0.05,
        local_top_hat=11,
        local_min_contrast=45.0,
        local_dedup_px=6.0,
    )
    analyzer = SceneAnalyzer(cfg)
    low = analyzer.detect(frame, spot_only_mask)
    assert len(low.spots) == 1
    assert low.local_added == 0

    full_mask = spot_only_mask.copy()
    full_mask[50:110, 50:120] = 255
    triggered = analyzer.detect(frame, full_mask)
    assert triggered.local_added == 1
    assert len(triggered.spots) == 2
    xs = sorted(spot.x for spot in triggered.spots)
    assert abs(xs[0] - 20.0) < 2.0
    assert abs(xs[1] - 90.0) < 2.0
    for spot in triggered.spots:
        assert not (abs(spot.x - 20.0) < 0.5 and abs(spot.y - 20.0) < 0.5) or spot is triggered.spots[0]
    duplicates = [
        spot
        for spot in triggered.spots
        if abs(spot.x - 20.0) <= 1.0 and abs(spot.y - 20.0) <= 1.0
    ]
    assert len(duplicates) == 1
