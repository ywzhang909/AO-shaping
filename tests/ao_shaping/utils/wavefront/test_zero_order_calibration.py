"""未调制 0 级复场标定容器的纯 numpy 测试 (无硬件, 无 torch)。

固定下来的契约:
* 模板必须是**能量归一化**的二维复场 (``Σ|template|² = 1``);
* ``absolute_amplitude == 0`` / 全零模板 / 任一 ``reject_reason`` 都是**恒等**
  (禁用), 叠加时逐位不变;
* 保存 / 装载往返逐位一致。
"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.utils.wavefront.zero_order_calibration import (
    ZeroOrderCalibration,
    load_zero_order_calibration,
    save_zero_order_calibration,
)

SIDE = 16


def _gaussian_template(
    side: int = SIDE, sigma: float = 2.0, cx: float = 0.0, cy: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """能量归一化的实数高斯模板, 返回 ``(real, imag)``。"""
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float64)
    yy -= side / 2.0
    xx -= side / 2.0
    amp = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2)))
    amp /= np.sqrt(np.sum(amp**2))
    return amp, np.zeros_like(amp)


def _calibration(**overrides) -> ZeroOrderCalibration:
    real, imag = _gaussian_template()
    options = {
        "template_real": real,
        "template_imag": imag,
        "center_xy": (float(SIDE / 2), float(SIDE / 2)),
        "absolute_amplitude": 0.5,
        "uncertainty_px": 0.3,
        "reject_reason": None,
    }
    options.update(overrides)
    return ZeroOrderCalibration(**options)


# ---------------------------------------------------------------------------
# construction / validation
# ---------------------------------------------------------------------------


def test_valid_calibration_roundtrips_template() -> None:
    cal = _calibration()
    template = cal.template_complex
    assert template.shape == (SIDE, SIDE)
    assert np.isclose(np.sum(np.abs(template) ** 2), 1.0)
    assert not cal.is_identity


def test_template_must_be_energy_normalized() -> None:
    real, imag = _gaussian_template()
    with pytest.raises(ValueError, match="energy-normalized"):
        _calibration(template_real=real * 2.0)


def test_template_must_be_finite_2d() -> None:
    real, imag = _gaussian_template()
    with pytest.raises(ValueError, match="finite 2-D"):
        _calibration(template_real=real.reshape(-1))


def test_template_real_and_imag_must_share_shape() -> None:
    real, imag = _gaussian_template()
    with pytest.raises(ValueError, match="share shape"):
        _calibration(template_imag=imag[:, :-1])


def test_amplitude_and_uncertainty_must_be_finite_non_negative() -> None:
    with pytest.raises(ValueError, match="absolute_amplitude"):
        _calibration(absolute_amplitude=-1.0)
    with pytest.raises(ValueError, match="uncertainty_px"):
        _calibration(uncertainty_px=float("nan"))


def test_unknown_reject_reason_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown reject_reason"):
        _calibration(reject_reason="looks_bad")


# ---------------------------------------------------------------------------
# identity semantics
# ---------------------------------------------------------------------------


def test_zero_amplitude_is_identity() -> None:
    assert _calibration(absolute_amplitude=0.0).is_identity


def test_all_zero_template_is_refused_by_constructor() -> None:
    zeros = np.zeros((SIDE, SIDE), dtype=np.float64)
    with pytest.raises(ValueError, match="energy-normalized"):
        _calibration(template_real=zeros, template_imag=zeros.copy())


@pytest.mark.parametrize(
    "reason", ["saturation", "coherent_overlap", "drift", "unsupported_shape"]
)
def test_every_reject_reason_disables_the_calibration(reason: str) -> None:
    assert _calibration(reject_reason=reason).is_identity


# ---------------------------------------------------------------------------
# serialisation
# ---------------------------------------------------------------------------


def test_save_load_roundtrip_is_bit_exact(tmp_path) -> None:
    cal = _calibration()
    path = save_zero_order_calibration(cal, tmp_path / "zero.npz")
    loaded = load_zero_order_calibration(path)
    assert np.array_equal(loaded.template_real, cal.template_real)
    assert np.array_equal(loaded.template_imag, cal.template_imag)
    assert loaded.center_xy == cal.center_xy
    assert loaded.absolute_amplitude == cal.absolute_amplitude
    assert loaded.uncertainty_px == cal.uncertainty_px
    assert loaded.reject_reason is None


def test_save_load_preserves_reject_reason(tmp_path) -> None:
    cal = _calibration(reject_reason="drift")
    path = cal.save(tmp_path / "zero_drift.npz")
    loaded = load_zero_order_calibration(path)
    assert loaded.reject_reason == "drift"
    assert loaded.is_identity


def test_save_appends_npz_suffix(tmp_path) -> None:
    cal = _calibration()
    path = cal.save(tmp_path / "no_suffix")
    assert path.suffix == ".npz"
    assert path.exists()


def test_to_dict_carries_scalars_but_not_arrays() -> None:
    payload = _calibration().to_dict()
    assert payload["center_xy"] == [float(SIDE / 2), float(SIDE / 2)]
    assert payload["absolute_amplitude"] == 0.5
    assert payload["uncertainty_px"] == 0.3
    assert payload["reject_reason"] is None
    assert "template_real" not in payload
