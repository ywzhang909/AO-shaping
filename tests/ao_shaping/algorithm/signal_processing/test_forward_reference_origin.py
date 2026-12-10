"""会话平场相机锚点：离线验证重采样、回退与相位梯度。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.gui.slm.closed_loop_shaping import OnlineTransferAdapter


def _params() -> FrozenDefocusParameters:
    return FrozenDefocusParameters(
        defocus_diopter=0.35, origin_xy=(18.0, 14.0),
        amplitude_center_xy=(960.0, 600.0), amplitude_width_xy=(260.0, 260.0),
        residual_noll_radians={}, gain=1.7, background=0.02, sigma_ccd_px=1.5,
        ramp_matrix=((465.146, 7174.691), (-7533.176, -30.278)),
        fft_size=64, pixel_samples=2, grid_size=16,
        registration_shift_ccd_px=(0.5, -1.0),
    )


def _xy() -> np.ndarray:
    xx, yy = np.meshgrid(np.arange(8, 25, 2), np.arange(6, 23, 2))
    return np.stack((xx, yy), axis=-1)


def _flat() -> np.ndarray:
    frame = np.ones((32, 40))
    frame[20, 12] = 100.0
    return frame


def test_reference_peak_rebuilds_sampling_and_preserves_gradient() -> None:
    import torch

    params = _params()
    forward = FrozenDefocusForward(params, _xy(), device="cpu")
    phase = torch.zeros((16, 16), requires_grad=True)
    before = forward.predict(phase).detach().clone()
    assert forward.align_reference_frame(_flat()) == (12.0, 20.0)
    expected = FrozenDefocusForward(
        replace(params, origin_xy=(12.0, 20.0)), _xy(), device="cpu"
    )
    prediction = forward.predict(phase)
    assert torch.equal(prediction, expected.predict(phase))
    assert not torch.equal(before, prediction)
    prediction.square().sum().backward()
    assert torch.isfinite(phase.grad).all()
    assert torch.any(phase.grad != 0)
    assert params.origin_xy == (18.0, 14.0)


def test_constructor_reference_matches_late_session_alignment() -> None:
    import torch

    early = FrozenDefocusForward(
        _params(), _xy(), device="cpu", reference_frame=_flat()
    )
    late = FrozenDefocusForward(_params(), _xy(), device="cpu")
    late.align_reference_frame(_flat())
    phase = torch.zeros((16, 16))
    assert early.params.origin_xy == (12.0, 20.0)
    assert torch.equal(early.predict(phase), late.predict(phase))


@pytest.mark.parametrize("reference", [None, np.ones((3, 4)), np.full((3, 4), np.nan)])
def test_missing_reference_keeps_checkpoint_origin(reference: np.ndarray | None) -> None:
    forward = FrozenDefocusForward(
        _params(), _xy(), device="cpu", reference_frame=reference
    )
    assert forward.params.origin_xy == _params().origin_xy


def test_adapter_preserves_session_reference_across_model_rebuilds(tmp_path, monkeypatch) -> None:
    import ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity as module

    monkeypatch.setattr(module, "load_frozen_parameters", lambda _: _params())
    adapter = OnlineTransferAdapter(
        checkpoint=tmp_path, session_dir=tmp_path / "session", span=8, device="cpu"
    )
    assert adapter.forward(_xy()).params.origin_xy == _params().origin_xy
    flat = _flat()
    adapter.set_reference_frame(flat)
    flat[:] = 0
    assert adapter.forward(_xy()).params.origin_xy == (12.0, 20.0)
    # 与晋级后的缓存失效一致；重建时必须携带当前会话参考，而非源数据集参考。
    adapter._active_forward = None
    assert adapter.forward(_xy() + 1).params.origin_xy == (12.0, 20.0)
