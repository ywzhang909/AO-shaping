"""issue #247: SLM 面板平移写入可微前向的离线契约测试（不占设备）。"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ndimage = pytest.importorskip("scipy.ndimage")

from ao_shaping.algorithm.signal_processing.zernike_coefficient_optimizer import (
    ZernikeCoefficientOptimizer,
    shift_phase_torch,
)

REGION = 32


def _phase() -> np.ndarray:
    return np.random.default_rng(0).standard_normal((REGION, REGION))


@pytest.mark.parametrize("sx,sy", [(0, 0), (3, 0), (0, -4), (5, 7), (-6, 2)])
def test_shift_phase_torch_matches_scipy(sx: int, sy: int) -> None:
    p = _phase()
    ref = ndimage.shift(p, shift=(sy, sx), order=0, mode="constant", cval=0.0)
    got = shift_phase_torch(torch.tensor(p), sx, sy).numpy()
    np.testing.assert_array_equal(got, ref)


def _opt(shift):
    return ZernikeCoefficientOptimizer(
        n_orders=2, region=REGION, device="cpu", dtype="float64", slm_shift=shift
    )


def _forward(opt, phase: torch.Tensor) -> torch.Tensor:
    coeffs = torch.zeros(opt._n_coeffs, dtype=torch.float64)
    amp = torch.ones((REGION, REGION), dtype=torch.float64)
    return opt.far_field_intensity_tensor(coeffs, phase, amp)


@pytest.mark.parametrize("shift", [None, (0, 0)])
def test_shift_off_is_bitwise_identity(shift) -> None:
    p = torch.tensor(_phase())
    assert _opt(shift).slm_shift is None
    np.testing.assert_array_equal(
        _forward(_opt(shift), p).numpy(), _forward(_opt(None), p).numpy()
    )


def test_shift_equals_preshifted_phase_and_keeps_grad() -> None:
    p = torch.tensor(_phase(), requires_grad=True)
    shifted = _forward(_opt((3, -2)), p)
    pre = shift_phase_torch(p.detach(), 3, -2)
    np.testing.assert_allclose(
        shifted.detach().numpy(), _forward(_opt(None), pre).numpy(), atol=1e-12
    )
    shifted.sum().backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("bad", [(1,), (1.5, 0), (True, 0), (REGION, 0), "ab"])
def test_shift_validation(bad) -> None:
    with pytest.raises(ValueError):
        _opt(bad)
