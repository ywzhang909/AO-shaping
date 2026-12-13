"""未调制 0 级复场接入可微前向的测试 (纯 torch/numpy, 无硬件)。

固定下来的契约 (issue #247 验收口径):
* 默认关闭时, 前向与引入本特性之前**逐位相同**;
* 启用后 0 级与调制场在**复场层相干叠加**, 总能量增量 = ``absolute_amplitude²``;
* 0 级被相机离焦 / 光路倾斜正确作用 (叠加发生在误差项**之前**);
* 梯度只流向相位 (系数), 且有限;
* :meth:`forward_intensity` 与 :meth:`far_field_intensity_tensor` 落在同一前向,
  串行多个系数逐位一致。
"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.zernike_coefficient_optimizer import (
    ZernikeCoefficientOptimizer,
    apply_zero_order_field_overlay,
)
from ao_shaping.utils.wavefront.model_error_terms import ModelErrorTerms
from ao_shaping.utils.wavefront.zero_order_calibration import ZeroOrderCalibration

torch = pytest.importorskip("torch")

REGION = 32
ORDERS = 4
SIDE = REGION


def _optimizer(**kwargs) -> ZernikeCoefficientOptimizer:
    options = {
        "n_orders": ORDERS,
        "region": REGION,
        "dtype": "float64",
        "device": "cpu",
        "lr": 0.05,
        "max_iterations": 20,
    }
    options.update(kwargs)
    return ZernikeCoefficientOptimizer(**options)


def _template(amplitude: float, sigma: float = 2.0) -> ZeroOrderCalibration:
    """能量归一化高斯 0 级, 中心在网格中央。"""
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float64)
    yy -= SIDE / 2.0
    xx -= SIDE / 2.0
    real = np.exp(-((xx**2 + yy**2) / (2.0 * sigma**2)))
    real /= np.sqrt(np.sum(real**2))
    return ZeroOrderCalibration(
        template_real=real,
        template_imag=np.zeros_like(real),
        center_xy=(SIDE / 2.0, SIDE / 2.0),
        absolute_amplitude=amplitude,
        uncertainty_px=0.2,
    )


def _phase(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.2, (REGION, REGION))


def _amplitude() -> np.ndarray:
    return np.ones((REGION, REGION), dtype=np.float64)


def _torch_inputs(coefficients: np.ndarray, phase: np.ndarray, amp: np.ndarray):
    return (
        torch.as_tensor(coefficients, dtype=torch.float64),
        torch.as_tensor(phase, dtype=torch.float64),
        torch.as_tensor(amp, dtype=torch.float64),
    )


# ---------------------------------------------------------------------------
# default off / identity contract
# ---------------------------------------------------------------------------


class TestDefaultOff:
    def test_default_is_none(self) -> None:
        assert _optimizer().zero_order_calibration is None

    def test_none_overlay_returns_the_same_tensor(self) -> None:
        field = torch.ones((SIDE, SIDE), dtype=torch.complex128)
        out = apply_zero_order_field_overlay(field, None)
        assert out is field

    def test_rejected_calibration_is_identity(self) -> None:
        field = (
            torch.arange(SIDE * SIDE, dtype=torch.float64).reshape(SIDE, SIDE)
            + 1j * torch.ones((SIDE, SIDE), dtype=torch.float64)
        )
        cal = _template(1.0)
        rejected = ZeroOrderCalibration(
            template_real=cal.template_real,
            template_imag=cal.template_imag,
            center_xy=cal.center_xy,
            absolute_amplitude=cal.absolute_amplitude,
            uncertainty_px=cal.uncertainty_px,
            reject_reason="coherent_overlap",
        )
        assert apply_zero_order_field_overlay(field, rejected) is field

    def test_zero_amplitude_is_identity(self) -> None:
        field = torch.ones((SIDE, SIDE), dtype=torch.complex128)
        out = apply_zero_order_field_overlay(field, _template(0.0))
        assert torch.equal(out, field)

    def test_forward_is_bit_identical_after_setting_none(self) -> None:
        opt = _optimizer()
        coeffs = np.zeros(opt.n_coefficients)
        phase = _phase()
        before = opt.forward_intensity(coeffs, phase, source_amplitude=_amplitude())
        opt.set_zero_order_calibration(None)
        after = opt.forward_intensity(coeffs, phase, source_amplitude=_amplitude())
        assert np.array_equal(before, after)

    def test_enabling_changes_the_forward(self) -> None:
        opt = _optimizer()
        coeffs = np.zeros(opt.n_coefficients)
        phase = _phase()
        before = opt.forward_intensity(coeffs, phase, source_amplitude=_amplitude())
        opt.set_zero_order_calibration(_template(0.5))
        after = opt.forward_intensity(coeffs, phase, source_amplitude=_amplitude())
        assert not np.array_equal(before, after)


# ---------------------------------------------------------------------------
# overlay arithmetic and coherent energy
# ---------------------------------------------------------------------------


class TestOverlay:
    def test_adds_amplitude_times_template(self) -> None:
        field = torch.zeros((SIDE, SIDE), dtype=torch.complex128)
        cal = _template(0.7)
        out = apply_zero_order_field_overlay(field, cal)
        template = torch.as_tensor(
            cal.template_real, dtype=torch.float64
        ) + 1j * torch.as_tensor(cal.template_imag, dtype=torch.float64)
        expected = 0.7 * template
        assert torch.allclose(out, expected, atol=1e-12)

    def test_zero_order_alone_carries_amplitude_squared(self) -> None:
        """空复场 + 0 级 → 总能量正好 ``amp²`` (模板能量归一)。"""
        for value in (0.25, 0.5, 1.0):
            out = apply_zero_order_field_overlay(
                torch.zeros((SIDE, SIDE), dtype=torch.complex128),
                _template(value),
            )
            assert torch.isclose(
                torch.sum(out.abs() ** 2),
                torch.tensor(value**2, dtype=torch.float64),
                rtol=1e-12,
                atol=1e-14,
            )

    def test_coherent_superposition_identity(self) -> None:
        """``Σ|F+z|² = Σ|F|² + amp² + 2·Re⟨F, z⟩`` (复场相干叠加, 不做强度相减)。"""
        rng = np.random.default_rng(7)
        field = torch.as_tensor(
            rng.normal(0.0, 1.0, (SIDE, SIDE))
            + 1j * rng.normal(0.0, 1.0, (SIDE, SIDE)),
            dtype=torch.complex128,
        )
        cal = _template(0.5)
        z = 0.5 * (
            torch.as_tensor(cal.template_real, dtype=torch.float64)
            + 1j * torch.as_tensor(cal.template_imag, dtype=torch.float64)
        )
        lhs = torch.sum(apply_zero_order_field_overlay(field, cal).abs() ** 2)
        rhs = (
            torch.sum(field.abs() ** 2)
            + 0.25
            + 2.0 * torch.real(torch.sum(field.conj() * z))
        )
        assert torch.isclose(lhs, rhs, rtol=1e-12, atol=1e-10)

    def test_zero_order_does_not_change_far_corner(self) -> None:
        """0 级是中心高斯, 远离中心处强度几乎不变。"""
        opt = _optimizer()
        coeffs = np.zeros(opt.n_coefficients)
        phase = _phase()
        amp = _amplitude()
        base = opt.forward_intensity(coeffs, phase, source_amplitude=amp)
        opt.set_zero_order_calibration(_template(0.5))
        with_zero = opt.forward_intensity(coeffs, phase, source_amplitude=amp)
        assert np.isclose(with_zero[0, 0], base[0, 0], rtol=1e-8, atol=1e-12)


# ---------------------------------------------------------------------------
# ordering: the zero order sees defocus / path tilt
# ---------------------------------------------------------------------------


class TestErrorTermOrdering:
    def test_path_tilt_shifts_the_zero_order(self) -> None:
        """光路倾斜平移整个焦面图样 (含 0 级); 叠加在误差项之前才正确。"""
        geometry = {
            "wavelength_m": 1064e-9,
            "focal_length_m": 0.2,
            "far_field_pitch_m": 2.2e-6,
        }
        opt = _optimizer(error_terms=ModelErrorTerms(tilt_x_rad=2e-4, **geometry))
        coeffs = np.zeros(opt.n_coefficients)
        phase = np.zeros((REGION, REGION))
        amp = _amplitude()
        opt.set_zero_order_calibration(_template(1.0))
        intensity = opt.forward_intensity(coeffs, phase, source_amplitude=amp)
        peak_y, peak_x = np.unravel_index(np.argmax(intensity), intensity.shape)
        # Tilt translates the whole pattern; the zero-order peak must leave the
        # optical-axis pixel.
        assert (peak_x, peak_y) != (SIDE // 2, SIDE // 2)


# ---------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------


class TestGradient:
    def test_gradient_is_finite_with_and_without_calibration(self) -> None:
        for cal in (None, _template(0.5)):
            opt = _optimizer(zero_order_calibration=cal)
            coeffs = torch.zeros(opt.n_coefficients, dtype=torch.float64, requires_grad=True)
            phase_t, amp_t = (
                torch.as_tensor(_phase(), dtype=torch.float64),
                torch.as_tensor(_amplitude(), dtype=torch.float64),
            )
            intensity = opt.far_field_intensity_tensor(coeffs, phase_t, amp_t)
            intensity.sum().backward()
            assert coeffs.grad is not None
            assert torch.all(torch.isfinite(coeffs.grad))
            assert torch.any(coeffs.grad != 0.0)

    def test_multiple_candidates_backward_independently(self) -> None:
        opt = _optimizer(zero_order_calibration=_template(0.5))
        phase_t = torch.as_tensor(_phase(), dtype=torch.float64)
        amp_t = torch.as_tensor(_amplitude(), dtype=torch.float64)
        rng = np.random.default_rng(1)
        grads = []
        for _ in range(3):
            coeffs = torch.tensor(
                rng.normal(0.0, 0.1, opt.n_coefficients),
                dtype=torch.float64,
                requires_grad=True,
            )
            opt.far_field_intensity_tensor(coeffs, phase_t, amp_t).sum().backward()
            grads.append(coeffs.grad.detach().clone())
        for grad in grads:
            assert torch.all(torch.isfinite(grad))


# ---------------------------------------------------------------------------
# batch == serial (one forward, two entry points)
# ---------------------------------------------------------------------------


class TestBatchSerial:
    def test_tensor_and_numpy_forward_agree_serially(self) -> None:
        opt = _optimizer(zero_order_calibration=_template(0.5))
        phase = _phase()
        amp = _amplitude()
        rng = np.random.default_rng(2)
        for _ in range(3):
            coeffs = rng.normal(0.0, 0.2, opt.n_coefficients)
            numpy_intensity = opt.forward_intensity(
                coeffs, phase, source_amplitude=amp
            )
            coeffs_t, phase_t, amp_t = _torch_inputs(coeffs, phase, amp)
            tensor_intensity = opt.far_field_intensity_tensor(
                coeffs_t, phase_t, amp_t
            ).detach().numpy()
            assert np.allclose(numpy_intensity, tensor_intensity, atol=1e-12)

    def test_batch_over_candidates_matches_serial(self) -> None:
        opt = _optimizer(zero_order_calibration=_template(0.5))
        phase = _phase()
        amp = _amplitude()
        rng = np.random.default_rng(3)
        candidates = [rng.normal(0.0, 0.2, opt.n_coefficients) for _ in range(4)]
        serial = np.stack(
            [opt.forward_intensity(c, phase, source_amplitude=amp) for c in candidates]
        )
        batched = np.stack(
            [
                opt.far_field_intensity_tensor(
                    *_torch_inputs(c, phase, amp)
                ).detach().numpy()
                for c in candidates
            ]
        )
        assert np.array_equal(serial, batched)


# ---------------------------------------------------------------------------
# construction / setter guards
# ---------------------------------------------------------------------------


class TestGuards:
    def test_wrong_template_grid_is_refused_at_construction(self) -> None:
        bad = _template(0.5)
        bad = ZeroOrderCalibration(
            template_real=bad.template_real[:-1],
            template_imag=bad.template_imag[:-1],
            center_xy=bad.center_xy,
            absolute_amplitude=bad.absolute_amplitude,
            uncertainty_px=bad.uncertainty_px,
        )
        # Re-normalise the cropped template so the only failure is the grid.
        energy = np.sqrt(
            np.sum(bad.template_real**2 + bad.template_imag**2)
        )
        bad = ZeroOrderCalibration(
            template_real=bad.template_real / energy,
            template_imag=bad.template_imag / energy,
            center_xy=bad.center_xy,
            absolute_amplitude=bad.absolute_amplitude,
            uncertainty_px=bad.uncertainty_px,
        )
        with pytest.raises(ValueError, match="must match the far-field grid"):
            _optimizer(zero_order_calibration=bad)

    def test_setter_refuses_wrong_grid(self) -> None:
        opt = _optimizer()
        bad = _template(0.5)
        bad = ZeroOrderCalibration(
            template_real=bad.template_real[:-1],
            template_imag=bad.template_imag[:-1],
            center_xy=bad.center_xy,
            absolute_amplitude=bad.absolute_amplitude,
            uncertainty_px=bad.uncertainty_px,
        )
        energy = np.sqrt(np.sum(bad.template_real**2 + bad.template_imag**2))
        bad = ZeroOrderCalibration(
            template_real=bad.template_real / energy,
            template_imag=bad.template_imag / energy,
            center_xy=bad.center_xy,
            absolute_amplitude=bad.absolute_amplitude,
            uncertainty_px=bad.uncertainty_px,
        )
        with pytest.raises(ValueError, match="must match the far-field grid"):
            opt.set_zero_order_calibration(bad)

    def test_setter_refuses_wrong_type(self) -> None:
        with pytest.raises(ValueError, match="ZeroOrderCalibration"):
            _optimizer().set_zero_order_calibration(object())
