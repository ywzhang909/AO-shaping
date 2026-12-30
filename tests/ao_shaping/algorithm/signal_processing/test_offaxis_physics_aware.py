"""离线离散灰度测试。所有数值均为合成夹具，不代表设备标定。"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ao_shaping.algorithm.signal_processing.offaxis_physics_aware import (  # noqa: E402
    PHYSICAL_TWO_PI_GRAY,
    GrayLut,
    LocalGrayCandidates,
    SparseGrayField,
    TorchGrayLut,
    far_field_intensity,
    far_field_intensity_loss,
    gumbel_softmax_hard,
    make_demo_8bit_gray_lut,
    offaxis_physics_loss,
    pupil_intensity_loss,
)


@pytest.fixture
def lut() -> TorchGrayLut:
    data = GrayLut(
        np.array([0, 256, 993, 1023]),
        np.array([1.0, 0.75, 0.5, 0.25]),
        np.array([0.0, 1.7, 2 * np.pi, 6.5]),
        bit_depth=10,
        provenance="synthetic fixture",
        is_measured=False,
    )
    return TorchGrayLut(data, dtype=torch.float64, allow_unmeasured=True)


@pytest.fixture
def layer(lut: TorchGrayLut) -> SparseGrayField:
    candidates = LocalGrayCandidates.from_support_indices(
        (3, 4),
        [0, 6, 11],
        [[993, 256], [1023, 993], [0, 1023]],
        background_gray=256,
    )
    return SparseGrayField(lut, candidates)


def test_sparse_hard_values(layer: SparseGrayField, lut: TorchGrayLut) -> None:
    assert layer.logits.shape == (3, 2)
    out = layer(generator=torch.Generator().manual_seed(5))
    assert torch.equal(
        out.one_hot, torch.nn.functional.one_hot(out.selected_candidate_index, 2)
    )
    replay = layer(generator=torch.Generator().manual_seed(5))
    assert torch.equal(replay.gray_image, out.gray_image)
    assert out.complex_field.requires_grad
    codes = out.gray_image.numpy()
    positions = lut.lut.positions_for(codes)
    expected = lut.lut.amplitude[positions] * np.exp(1j * lut.lut.phase_rad[positions])
    np.testing.assert_allclose(out.complex_field.detach().numpy(), expected, atol=1e-14)
    assert codes[0, 1] == 256
    assert codes[0, 0] in (993, 256)
    assert codes[1, 2] in (1023, 993)


def test_deterministic_integer_codes(layer: SparseGrayField) -> None:
    assert PHYSICAL_TWO_PI_GRAY == 993
    with torch.no_grad():
        layer.logits[2, 1] = 1
    out = layer.infer()
    assert out.gray_image.dtype == torch.long
    assert out.gray_image.flatten()[[0, 6, 11]].tolist() == [993, 1023, 1023]
    assert not out.complex_field.requires_grad
    layer.eval()
    assert torch.equal(layer().gray_image, out.gray_image)
    assert torch.equal(layer.infer().complex_field, out.complex_field)


@pytest.mark.parametrize("loss_fn", [pupil_intensity_loss, far_field_intensity_loss])
def test_independent_gradients(layer: SparseGrayField, loss_fn) -> None:
    field = layer(tau=0.8, generator=torch.Generator().manual_seed(7)).complex_field
    loss_fn(field, torch.zeros(3, 4)).backward()
    grad = layer.logits.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    torch.testing.assert_close(grad.sum(-1), torch.zeros_like(grad[:, 0]))


def test_joint_loss_and_fft(layer: SparseGrayField) -> None:
    field = layer(generator=torch.Generator().manual_seed(3)).complex_field
    far = far_field_intensity(field, shift=True)
    torch.testing.assert_close(far.sum(), field.abs().square().sum())
    target = torch.zeros_like(far)
    mask = torch.zeros_like(far)
    mask[0, 0] = 1
    loss = offaxis_physics_loss(
        field,
        pupil_mask=mask,
        pupil_target=target,
        far_field_target=target,
        far_shift=True,
        far_field_weight=0.1,
    )
    torch.testing.assert_close(
        loss, field[0, 0].abs().pow(4) + 0.1 * far.square().mean()
    )
    loss.backward()
    assert layer.logits.grad.abs().sum() > 0


def test_optimization_reduces_deterministic_error(lut: TorchGrayLut) -> None:
    candidates = LocalGrayCandidates.from_support_mask(torch.ones(2, 2), [0, 993])
    layer = SparseGrayField(lut, candidates)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.25)
    generator = torch.Generator().manual_seed(42)
    target = torch.full((2, 2), 0.25)
    before = pupil_intensity_loss(layer.infer().complex_field, target)
    for _ in range(20):
        optimizer.zero_grad()
        loss = pupil_intensity_loss(layer(generator=generator).complex_field, target)
        loss.backward()
        optimizer.step()
    after = pupil_intensity_loss(layer.infer().complex_field, target)
    assert after < before and after.item() == pytest.approx(0.0)
    assert (layer.infer().gray_image == 993).all()


@pytest.mark.parametrize("tau", [0, -1, float("nan"), float("inf")])
def test_bad_temperature(tau: float) -> None:
    with pytest.raises(ValueError, match="tau"):
        gumbel_softmax_hard(torch.zeros(1, 2), tau)


@pytest.mark.parametrize(
    "support,codes",
    [
        ([0.5], [0]),
        ([-1], [0]),
        ([4], [0]),
        ([1, 1], [0]),
        ([0], [0, 0]),
        ([0], [1.2]),
        ([0], [1]),
        ([0], [1024]),
    ],
)
def test_invalid_indices_or_missing_lut_entries(
    lut: TorchGrayLut, support, codes
) -> None:
    with pytest.raises(ValueError):
        SparseGrayField(
            lut, LocalGrayCandidates.from_support_indices((2, 2), support, codes)
        )


def test_demo_requires_explicit_opt_in() -> None:
    demo = make_demo_8bit_gray_lut()
    assert demo.max_gray_code == 255 and not demo.is_measured
    with pytest.raises(ValueError, match="allow_unmeasured"):
        TorchGrayLut(demo)
    with pytest.raises(ValueError):
        demo.positions_for(993)


def test_missing_amplitude_is_not_filled(tmp_path) -> None:
    path = tmp_path / "phase_only.npz"
    np.savez(path, g_values=[0, 993], phi=[0, 2 * np.pi])
    with pytest.raises(ValueError, match="amplitude"):
        GrayLut.from_npz(path)
