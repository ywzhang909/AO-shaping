'''暗场扣减 DarkFieldSubtractor 与 BaseCamera.dark_subtractor (离线, 无设备)。'''

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ao_shaping.drivers.ccd.base import BaseCamera
from ao_shaping.drivers.ccd.dark_frames import DarkFrame
from ao_shaping.tools.ccd.dark_subtract import (
    DarkFieldSubtractor,
    same_exposure,
    subtract_dark,
)


def _dark(exposure_ms: float, mean: np.ndarray) -> DarkFrame:
    return DarkFrame(
        exposure_ms=float(exposure_ms),
        mean=mean.astype(np.float32),
        std=None,
        frames=3,
        full_scale=4095.0,
        entry=SimpleNamespace(captured_at='2026-12-11T00:00:00+00:00', bit_depth=12),
    )


class _FakeCam:
    serial_number = 'SN-TEST'

    def __init__(self, darks):
        self._darks = list(darks)
        self.calls = []

    def get_dark_frame(self, exposure_ms, *, rel_tol=0.02, allow_nearest=False):
        self.calls.append((float(exposure_ms), allow_nearest))
        for d in self._darks:
            if same_exposure(d.exposure_ms, exposure_ms, rel_tol=rel_tol):
                return d
        if allow_nearest and self._darks:
            return min(self._darks, key=lambda d: abs(d.exposure_ms - exposure_ms))
        return None


def _frame() -> np.ndarray:
    return np.array([[100, 5], [300, 0]], dtype=np.uint16)


def _mean() -> np.ndarray:
    return np.array([[10.0, 8.0], [250.5, 1.0]], dtype=np.float32)


def test_subtract_dark_matches_hand_computed_clip():
    expected = np.clip(_frame().astype(np.float32) - _mean(), 0.0, None)
    got = subtract_dark(_frame(), _mean())
    assert got.dtype == np.float32
    assert np.array_equal(got, expected)


def test_negative_residual_is_clipped_to_zero():
    got = subtract_dark(_frame(), _mean())
    # 5 - 8 = -3 -> 0
    assert got[0, 1] == 0.0
    assert np.all(got >= 0.0)


def test_shape_mismatch_raises_instead_of_truncating():
    with pytest.raises(ValueError, match='不一致'):
        subtract_dark(np.zeros((2, 3), dtype=np.uint16), _mean())


def test_exact_match_subtractor_is_bitwise_equal_and_not_extrapolated():
    cam = _FakeCam([_dark(20.0, _mean())])
    sub = DarkFieldSubtractor.from_camera(cam, 20.0)
    assert sub is not None
    assert sub.extrapolated is False
    expected = np.clip(_frame().astype(np.float32) - _mean(), 0.0, None)
    assert np.array_equal(sub.subtract(_frame()), expected)
    assert cam.calls == [(20.0, False)]


def test_miss_returns_none_and_never_falls_back_silently():
    cam = _FakeCam([_dark(10.0, _mean())])
    assert DarkFieldSubtractor.from_camera(cam, 20.0) is None
    assert cam.calls == [(20.0, False)]


def test_nearest_only_when_explicitly_allowed_and_flagged():
    cam = _FakeCam([_dark(10.0, _mean())])
    sub = DarkFieldSubtractor.from_camera(cam, 20.0, allow_nearest=True)
    assert sub is not None
    assert sub.extrapolated is True
    assert sub.provenance()['extrapolated'] is True
    assert sub.exposure_ms == 10.0
    assert cam.calls == [(20.0, True)]


def test_provenance_fields():
    cam = _FakeCam([_dark(20.0, _mean())])
    prov = DarkFieldSubtractor.from_camera(cam, 20.0).provenance()
    assert prov['serial'] == 'SN-TEST'
    assert prov['exposure_ms'] == 20.0
    assert prov['extrapolated'] is False
    assert prov['frames'] == 3
    assert prov['captured_at'] == '2026-12-11T00:00:00+00:00'
    assert prov['bit_depth'] == 12
    assert prov['full_scale'] == 4095.0


@pytest.mark.parametrize('bad', [0.0, -1.0, float('nan'), float('inf')])
def test_from_camera_rejects_non_positive_or_non_finite_exposure(bad):
    with pytest.raises(ValueError):
        DarkFieldSubtractor.from_camera(_FakeCam([]), bad)


def test_base_camera_dark_subtractor_delegates_to_from_camera():
    # BaseCamera.dark_subtractor 只依赖 serial_number / get_dark_frame, 用假对象验证委托。
    cam = _FakeCam([_dark(20.0, _mean())])
    sub = BaseCamera.dark_subtractor(cam, 20.0)
    assert isinstance(sub, DarkFieldSubtractor)
    assert cam.calls == [(20.0, False)]
