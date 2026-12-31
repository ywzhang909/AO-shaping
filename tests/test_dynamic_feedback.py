from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.ndimage import shift

from ao_shaping.algorithm.signal_processing.dynamic_feedback import (
    MAX_MISMATCH,
    MAX_SHIFT_PX,
    MAX_SIGMA_PX,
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
    assert motion.confident()
    assert np.isfinite(motion.sigma_px) and motion.sigma_px < 0.05


def test_estimate_rejects_large_shift_and_marks_it_shift_like() -> None:
    source = _image(1)
    motion = estimate(source, shift(source, (MAX_SHIFT_PX + 0.5, 0.0), order=1, mode='nearest'))
    assert not motion.valid
    assert motion.mismatch <= MAX_MISMATCH
    assert motion.shift_like
    assert not motion.confident()


def test_noise_and_occlusion_have_different_residuals() -> None:
    reference = _image(1)
    noisy = estimate(reference, _image(2))
    assert noisy.valid and np.hypot(noisy.dx, noisy.dy) < 0.1
    damaged = reference.copy()
    damaged[:, 40:56] = 0
    damaged_motion = estimate(reference, damaged)
    assert damaged_motion.mismatch > MAX_MISMATCH
    assert not damaged_motion.valid
    assert not damaged_motion.shift_like
    assert not damaged_motion.confident()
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


def test_quadrant_inconsistency_marks_uncertain_estimate() -> None:
    reference = _image(1)
    tampered = reference.copy()
    tampered[48:, :] = shift(tampered[48:, :], (0.0, 3.0), order=1, mode='nearest')
    motion = estimate(reference, tampered)
    assert motion.mismatch <= MAX_MISMATCH
    assert motion.valid
    assert motion.sigma_px > MAX_SIGMA_PX
    assert not motion.confident()


def test_tracker_applies_confident_motion_and_stops_only_when_settled() -> None:
    tracker = Tracker()
    motion = Motion(-2.0, 1.0, 1.0, 0.0, 0.2, True, 0.01)
    action = tracker.update(motion, True, adaptive=True)
    assert action.kind == 'apply' and action.confident and not action.stop
    assert math.isclose(action.dx, 2.0, abs_tol=1e-4)
    assert math.isclose(action.dy, -1.0, abs_tol=1e-4)
    # 残余位移仍大时，即使质量门连续通过也不得停止
    assert not tracker.update(motion, True, adaptive=True).stop
    assert tracker.pass_streak == 0
    settled = Motion(-0.2, 0.1, 1.0, 0.0, 0.2, True, 0.01)
    assert not tracker.update(settled, True, adaptive=True).stop
    second = tracker.update(settled, True, adaptive=True)
    assert second.kind == 'stop' and second.stop
    # 固定反馈模式不因连续通过而提前停止
    fixed = Tracker()
    fixed.update(settled, True, adaptive=False)
    assert not fixed.update(settled, True, adaptive=False).stop


def test_tracker_stop_tolerance_is_configurable() -> None:
    loose = Tracker(stop_max_px=2.5)
    motion = Motion(-2.0, 1.0, 1.0, 0.0, 0.2, True, 0.01)
    loose.update(motion, True, adaptive=True)
    assert loose.update(motion, True, adaptive=True).stop
    tight = Tracker(stop_max_px=0.1)
    settled = Motion(-0.2, 0.1, 1.0, 0.0, 0.2, True, 0.01)
    for _ in range(3):
        assert not tight.update(settled, True, adaptive=True).stop


def test_tracker_switch_resets_confirmation_but_not_state() -> None:
    tracker = Tracker()
    motion = Motion(0.2, 0.0, 1.0, 0.0, 0.1, True, 0.01)
    assert not tracker.update(motion, True, adaptive=True).stop
    # 切换目标后必须重新积累确认，不能沿用上一目标的通过计数
    after_switch = tracker.update(motion, True, adaptive=True, switched=True)
    assert not after_switch.stop
    assert after_switch.kind == 'apply'


def test_tracker_fallback_beyond_gate_holds_on_structure_and_ablation() -> None:
    tracker = Tracker()
    beyond = Motion(6.0, 8.0, 1.0, 0.0, 0.05, False, 0.01)
    fallback = tracker.update(beyond, False, adaptive=True)
    assert fallback.kind == 'fallback' and not fallback.confident
    assert math.isclose(math.hypot(fallback.dx, fallback.dy), 2.0, abs_tol=1e-6)
    assert fallback.dx < 0 and fallback.dy < 0

    structural = Motion(1.0, 1.0, 1.0, 0.0, 0.9, False, 0.01)
    held = tracker.update(structural, False, adaptive=True)
    assert held.kind == 'hold' and held.dx == 0.0 and held.dy == 0.0
    # 关闭残差门控的消融会把结构性变化误当越界位移做限幅修正
    naive = tracker.update(structural, False, adaptive=True, gating=False)
    assert naive.kind == 'fallback'
    assert math.isclose(math.hypot(naive.dx, naive.dy), min(math.hypot(1.0, 1.0), 2.0), abs_tol=1e-6)


def test_tracker_low_sigma_confidence_gate_holds() -> None:
    tracker = Tracker(sigma_limit=0.1)
    motion = Motion(-2.0, 1.0, 1.0, 0.0, 0.2, True, 0.5)
    action = tracker.update(motion, True, adaptive=True)
    assert action.kind == 'hold' and not action.confident and not action.stop
    assert tracker.pass_streak == 0
