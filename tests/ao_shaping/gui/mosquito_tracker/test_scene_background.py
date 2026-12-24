from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.scene_background import (
    Mog2Background,
    SceneBackground,
    SceneBackgroundConfig,
    SelectiveMeanBackground,
    fixed_camera_diff,
    gray_stats,
    increment_saturated,
    is_illumination_jump,
)


def test_selective_mean_contamination_saturation_and_slow_absorption() -> None:
    cfg = SceneBackgroundConfig(
        mode="mean",
        fixed_camera=False,
        jump_threshold=0.0,
        jump_std_threshold=0.0,
        alpha=0.5,
        fast_alpha=0.8,
        diff_gate=10.0,
        update_gate=20.0,
        stable_frames=3,
        morph_kernel=0,
        min_fg_area=0,
    )
    engine = SelectiveMeanBackground(cfg)
    base = np.full((24, 24), 100, np.uint8)
    for _ in range(3):
        out = engine.apply(base)
        assert out.dtype == np.uint8
        assert not out.any()

    slow = engine.background_image
    assert slow is not None
    assert np.allclose(slow, 100.0)

    spot_frame = base.copy()
    spot_frame[8:12, 8:12] = 220
    for step in range(4):
        out = engine.apply(spot_frame)
        assert np.all(out[8:12, 8:12] == 255)
        assert np.count_nonzero(out) == 16
        assert np.allclose(slow[0, 0], 100.0)
        if step < 2:
            assert np.allclose(slow[8:12, 8:12], 100.0)

    # 连续 4 帧强前景：第 3 帧起达 stable_frames，以 0.1*alpha=0.05 极慢吸收
    assert np.allclose(slow[8:12, 8:12], 111.7, atol=1e-2)
    assert 106.0 < float(slow[8, 8]) < 220.0


def test_increment_saturated_counter_and_mask() -> None:
    counter = np.zeros((4, 4), np.uint16)
    increment_saturated(counter, amount=40000)
    increment_saturated(counter, amount=40000)
    assert int(counter.min()) == 65535
    assert int(counter.max()) == 65535

    masked = np.zeros((4, 4), np.uint16)
    mask = np.zeros((4, 4), np.uint8)
    mask[0, 0] = 255
    increment_saturated(masked, mask=mask, amount=7)
    assert int(masked[0, 0]) == 7
    assert int(masked.sum()) == 7


def test_fixed_camera_diff_and_frozen_background() -> None:
    frame = np.full((6, 6), 10, np.uint8)
    frame[0, 0] = 50
    frame[1, 1] = 20
    background = np.full((6, 6), 10, np.uint8)
    mask = np.zeros((6, 6), np.uint8)
    mask[0, 0] = 1
    mask[1, 1] = 1
    diff = fixed_camera_diff(frame, background, threshold=15.0, mask=mask)
    assert diff[0, 0] == 255
    assert diff[1, 1] == 0
    assert int(np.count_nonzero(diff)) == 1

    cfg = SceneBackgroundConfig(
        mode="mean",
        fixed_camera=True,
        jump_threshold=0.0,
        jump_std_threshold=0.0,
        diff_gate=15.0,
        morph_kernel=0,
        min_fg_area=0,
    )
    engine = SelectiveMeanBackground(cfg)
    base = np.full((20, 20), 80, np.uint8)
    assert not engine.apply(base).any()
    assert not engine.apply(base).any()
    changed = base.copy()
    changed[5:8, 5:8] = 100
    out = engine.apply(changed)
    assert np.all(out[5:8, 5:8] == 255)
    assert int(np.count_nonzero(out)) == 9
    frozen = engine.background_image
    assert frozen is not None
    assert np.all(frozen == 80)


def test_illumination_jump_resets_and_rebuilds() -> None:
    assert is_illumination_jump(50.0, 10.0, 80.0, 10.0)
    assert not is_illumination_jump(50.0, 10.0, 60.0, 10.0)

    cfg = SceneBackgroundConfig(
        mode="mean",
        jump_threshold=20.0,
        jump_std_threshold=0.0,
        alpha=0.5,
        morph_kernel=0,
        min_fg_area=0,
    )
    engine = SelectiveMeanBackground(cfg)
    dark = np.full((40, 40), 50, np.uint8)
    bright = np.full((40, 40), 120, np.uint8)
    assert gray_stats(dark) == (50.0, 0.0)
    for _ in range(3):
        assert not engine.apply(dark).any()
    assert engine.jump_events == 0

    out1 = engine.apply(bright)
    assert engine.jump_events == 1
    assert engine.rebuilding
    assert not out1.any()
    out2 = engine.apply(bright)
    assert not engine.rebuilding
    assert not out2.any()
    out3 = engine.apply(bright)
    assert not out3.any()
    rebuilt = engine.background_image
    assert rebuilt is not None
    assert np.allclose(rebuilt, 120.0)


def test_mode_exclusivity_and_mog2_detect_only() -> None:
    with pytest.raises(ValueError):
        SceneBackground(SceneBackgroundConfig(mode="mog2", fixed_camera=True))
    with pytest.raises(ValueError):
        SelectiveMeanBackground(SceneBackgroundConfig(mode="mog2"))
    none_bg = SceneBackground(SceneBackgroundConfig(mode="none"))
    assert not none_bg.apply(np.full((8, 8), 100, np.uint8)).any()

    cfg = SceneBackgroundConfig(
        mode="mog2",
        history=10,
        var_threshold=25.0,
        detect_shadows=False,
        learning_rate=0.5,
        morph_kernel=0,
        min_fg_area=0,
    )
    mog = Mog2Background(cfg)
    base = np.full((32, 32), 50, np.uint8)
    for _ in range(5):
        mog.apply(base)
    before = mog.background_image
    assert before is not None
    before_copy = before.copy()
    changed = np.full((32, 32), 120, np.uint8)

    frozen_by_flag = mog.apply(changed, learn=False)
    after_flag = mog.background_image
    assert after_flag is not None
    assert np.array_equal(after_flag, before_copy)
    assert int(np.count_nonzero(frozen_by_flag)) > 900

    frozen_by_lr = mog.apply(changed, learning_rate=0.0)
    after_lr = mog.background_image
    assert after_lr is not None
    assert np.array_equal(after_lr, before_copy)
    assert int(np.count_nonzero(frozen_by_lr)) > 900

    mog.apply(changed, learn=True, learning_rate=1.0)
    after_learn = mog.background_image
    assert after_learn is not None
    assert not np.array_equal(after_learn, before_copy)
