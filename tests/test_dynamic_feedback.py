from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import shift

from ao_shaping.algorithm.signal_processing.dynamic_feedback import (
    MAX_MISMATCH,
    MAX_SHIFT_PX,
    Motion,
    Tracker,
    estimate,
)


def _image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.exp(-((np.arange(96)[None] - 48) ** 2 / 180.0 + (np.arange(96)[:, None] - 48) ** 2 / 180.0))
    base += rng.normal(0, 0.02, base.shape)
    return base.astype(np.float32)


@pytest.mark.parametrize(
    ('dx', 'dy', 'gain'),
    ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0), (-2.5, 3.5, 1.2)),
)
def test_estimate_recovers_translation_and_gain(dx: float, dy: float, gain: float) -> None:
    source = _image(1)
    measured = shift(source, (dy, dx), order=1, mode='nearest') * gain
    motion = estimate(source, measured)
    assert motion.valid
    assert np.hypot(motion.dx - dx, motion.dy - dy) < 0.3
    assert abs(motion.gain - gain) < 0.03


def test_estimate_rejects_large_shift() -> None:
    motion = estimate(
        _image(1), shift(_image(1), (MAX_SHIFT_PX + 0.5, 0.0), order=1, mode='nearest')
    )
    assert not motion.valid


def test_noise_and_occlusion_have_different_residuals() -> None:
    reference = _image(1)
    noisy = estimate(reference, _image(2))
    assert noisy.valid and np.hypot(noisy.dx, noisy.dy) < 0.1
    damaged = reference.copy()
    damaged[:, 40:56] = 0
    damaged_motion = estimate(reference, damaged)
    assert damaged_motion.mismatch > MAX_MISMATCH
    assert not damaged_motion.valid
    assert not estimate(reference, np.ones_like(reference)).valid
    assert not estimate(reference, shift(reference, (4, -3.5))).valid


def test_estimate_accepts_photometric_change_and_rejects_structural_change() -> None:
    reference = _image(1)
    moved = shift(reference, (1.5, -2.0), order=1, mode='nearest')
    photometric = estimate(reference, moved * 1.2 + 0.05)
    assert photometric.valid
    assert abs(photometric.gain - 1.2) < 0.03
    # 增删一块结构即使在 5 px 以内且拟合可压低增益，也不得被当作有效运动。
    structural = moved.copy()
    structural[30:60, 30:52] += 0.8
    changed = estimate(reference, structural)
    assert changed.mismatch > MAX_MISMATCH
    assert not changed.valid


def test_tracker_shrinks_toward_prior_and_stops_after_streak() -> None:
    tracker = Tracker()
    motion = Motion(-2.0, 1.0, 1.0, 0.0, 0.2, True)
    radius = 0.8
    correction = tracker.update(motion, True, inherit=True, adaptive=False, switched=False, radius=radius)[:2]
    prior = 25.0 + 0.25
    noise = max(radius**2, 0.01)
    weight = prior / (prior + noise)
    expected = weight * np.array([2.0, -1.0])
    assert np.allclose(correction, expected, atol=1e-6)
    adaptive = Tracker()
    for _ in range(2):
        adaptive.update(motion, True, inherit=True, adaptive=True, switched=False, radius=0.5)
    third = adaptive.update(motion, True, inherit=True, adaptive=True, switched=False, radius=0.5)
    assert third[2] is True


def test_tracker_state_reset_on_invalid_motion() -> None:
    tracker = Tracker(x=3.0, y=-3.0, variance=0.5, streak=2)
    correction, correction_y, stop = tracker.update(
        Motion(valid=False), True, inherit=True, adaptive=False, switched=False, radius=0.5
    )
    assert (correction, correction_y, stop) == (0.0, 0.0, False)
