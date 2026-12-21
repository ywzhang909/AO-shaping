"""Offline tests for the 2026-12-21 input-domain alignment and adapter knobs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "phase_retrieval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))

from scripts.phase_retrieval import (
    bench_recover_analysis_20261220 as bench,
    frozen_probe_phases as probes,
    input_alignment_20261221 as align,
)


def _frame(seed: int = 3, shape: tuple[int, int] = (64, 64)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(15.0, 4.0, size=shape).astype(np.float32)


def _peak_frame(seed: int = 5, shape: tuple[int, int] = (64, 64)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = rng.uniform(14.0, 16.0, size=shape)
    centre = (shape[0] // 2, shape[1] // 2)
    frame[centre[0] - 1 : centre[0] + 4, centre[1] - 1 : centre[1] + 4] += 900.0
    return frame.astype(np.float32)


# ---------------------------------------------------------------- 扣台基


def test_subtract_pedestal_uses_reference_not_frame_median() -> None:
    frame = _peak_frame()
    background = np.full_like(frame, 15.0)
    out = align.subtract_pedestal(frame, background)
    # Clipped residual: exactly frame - 15 where the frame beat the pedestal.
    above = frame >= 15.0
    np.testing.assert_allclose(
        out[above], frame[above] - 15.0, rtol=0, atol=1e-4
    )
    assert out.dtype == np.float32
    assert float(out.min()) == 0.0
    # Using the frame's own median instead of the black reference would keep the
    # pixel mass of the low tail; the reference floor is what the ablation needs.
    assert np.count_nonzero(out == 0.0) > 0


def test_subtract_pedestal_clips_and_validates() -> None:
    frame = _frame()
    background = np.full_like(frame, 10_000.0)
    assert np.all(align.subtract_pedestal(frame, background) == 0.0)
    with pytest.raises(ValueError, match="shapes differ"):
        align.subtract_pedestal(frame, background[:10])
    bad = frame.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        align.subtract_pedestal(bad, background)


# ---------------------------------------------------------------- scaling


def test_domain_scale_is_linear_and_hits_domain_bounds() -> None:
    frame = _peak_frame()
    scaled, params = align.domain_scale(frame, domain_min=0.0, domain_max=1.0)
    assert scaled.dtype == np.float32
    assert float(scaled.min()) == pytest.approx(0.0)
    assert float(scaled.max()) == pytest.approx(1.0)
    # Pure gain: scaled == alpha * frame + beta with beta = 0 for a zero-min frame.
    np.testing.assert_allclose(
        scaled, params["alpha"] * frame + params["beta"], rtol=1e-5, atol=1e-6
    )
    assert params["alpha"] > 0.0


def test_domain_scale_rejects_negative_or_constant_maps() -> None:
    frame = _peak_frame()
    frame[0, 0] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        align.domain_scale(frame)
    with pytest.raises(ValueError, match="constant"):
        align.domain_scale(np.ones((8, 8), dtype=np.float32))


# ---------------------------------------------------------------- pupil gate


def test_pupil_gate_zeros_outside_disk() -> None:
    frame = _peak_frame()
    gated, params = align.pupil_gate(frame, radius_frac=0.5)
    disk = align.pupil_disk(frame.shape, 0.5)
    assert np.all(gated[~disk] == 0.0)
    np.testing.assert_array_equal(gated[disk], frame[disk].astype(np.float32))
    assert params["pupil_px"] == int(np.count_nonzero(disk))
    assert 0.0 < params["energy_retained"] <= 1.0


def test_pupil_disk_matches_probe_geometry_on_model_grid() -> None:
    disk = align.pupil_disk((probes.MODEL_GRID, probes.MODEL_GRID), probes.PUPIL_FRAC)
    np.testing.assert_array_equal(disk, probes._coordinates()[2])
    with pytest.raises(ValueError, match="radius_frac"):
        align.pupil_disk((16, 16), 0.75)


# ---------------------------------------------------------------- pipeline


def test_align_far_field_is_reproducible_and_records_params() -> None:
    frame = _peak_frame()
    background = np.full_like(frame, 15.0)
    first = align.align_far_field(frame, background=background)
    second = align.align_far_field(frame, background=background)
    np.testing.assert_array_equal(first.array, second.array)
    assert first.sha256 == second.sha256
    assert first.steps == ("pedestal", "scale", "gate")
    payload = first.to_dict()
    for key in ("alpha", "beta", "src_min", "src_max"):
        assert key in payload["params"]["scale"]
    assert payload["params"]["background_median"] == pytest.approx(15.0)
    assert payload["max"] == pytest.approx(1.0)


def test_align_far_field_step_order_is_canonical() -> None:
    frame = _peak_frame()
    background = np.full_like(frame, 15.0)
    a = align.align_far_field(frame, background=background, steps=("scale", "pedestal"))
    b = align.align_far_field(frame, background=background, steps=("pedestal", "scale"))
    np.testing.assert_array_equal(a.array, b.array)


def test_align_far_field_status_quo_and_guards() -> None:
    frame = _peak_frame()
    empty = align.align_far_field(frame, steps=align.STATUS_QUO)
    np.testing.assert_array_equal(empty.array, frame)
    with pytest.raises(ValueError, match="black-reference"):
        align.align_far_field(frame, steps=("pedestal",))
    with pytest.raises(ValueError, match="unknown alignment steps"):
        align.align_far_field(frame, steps=("gamma",))


def test_legacy_normalise_intensity_unchanged() -> None:
    """The frozen analysis keeps its own scaling; alignment must not replace it."""
    frame = _peak_frame()
    legacy = bench.normalise_intensity(frame)
    assert float(legacy.max()) == pytest.approx(1.0)
    # Pure max-scaling: no pedestal removal, so the floor stays where the data is.
    np.testing.assert_allclose(
        legacy, frame / float(frame.max()), rtol=1e-6, atol=1e-7
    )
    assert float(legacy.min()) > 0.0
    assert legacy.dtype == np.float32


# ---------------------------------------------------------------- adapter knobs


def _adapter(**kwargs):
    from ml.phase_retrieval.adapters import FourierGSNetAdapter

    return FourierGSNetAdapter(seed=22, num_layers=1, device="cpu", **kwargs)


def test_adapter_defaults_preserve_frozen_behaviour() -> None:
    adapter = _adapter()
    assert adapter.init_amplitude == "uniform"
    assert adapter.pupil_clamp_max == 2.0
    with pytest.raises(ValueError, match="init_amplitude"):
        _adapter(init_amplitude="banana")
    with pytest.raises(ValueError, match="pupil_clamp_max"):
        _adapter(pupil_clamp_max=0.0)


def test_adapter_measured_init_has_unit_mean_source_amplitude() -> None:
    measured = align.domain_scale(_peak_frame())[0]
    gs_int = _adapter(init_amplitude="measured")._measured_init_intensity(measured)
    assert gs_int.shape == (1,) + measured.shape
    amp = gs_int.numpy().astype(np.float64) ** 0.5
    assert float(amp.mean()) == pytest.approx(1.0, rel=1e-5)
    assert float(gs_int.min()) >= 0.0


def test_adapter_measured_init_requires_measurement() -> None:
    adapter = _adapter(init_amplitude="measured")
    with pytest.raises(ValueError, match="requires the measurement"):
        adapter._build(16, None, known_source=False, measurement=None)


def test_adapter_recover_records_knobs_in_meta() -> None:
    # ``Condition_UNet`` hardcodes a 256 grid, so the adapter only accepts that
    # size; build a map at the grid the frozen weights were trained on.
    grid = probes.MODEL_GRID
    measured = align.domain_scale(_peak_frame(shape=(grid, grid)))[0]
    result = _adapter(init_amplitude="measured", pupil_clamp_max=None).recover_phase(measured)
    assert result.meta["init_amplitude"] == "measured"
    assert result.meta["pupil_clamp_max"] is None
    assert result.phase.shape == measured.shape


def test_upstream_pupil_clamp_is_parameterised() -> None:
    import torch

    from ml.phase_retrieval.ports.gsnet_upstream import GSNet_Fourier

    args = object()
    grid = probes.MODEL_GRID
    gen = gs = torch.zeros(1, grid, grid)
    gs_int = torch.ones(1, grid, grid)
    assert GSNet_Fourier(gen, gs, gs_int, args, num_layers=1).input_layer.pupil_clamp_max == 2.0
    assert (
        GSNet_Fourier(gen, gs, gs_int, args, num_layers=1, pupil_clamp_max=None)
        .input_layer.pupil_clamp_max
        is None
    )
    # The clamp bound changes the returned phase, but only when the pupil
    # intensity actually reaches it: on training-domain-scale input (peak/mean
    # ~3) the clamp is inert, which is itself worth pinning down. A large-scale
    # input -- the real bench regime this knob exists for -- must differ.
    grid = probes.MODEL_GRID
    torch.manual_seed(0)
    default = GSNet_Fourier(gen, gs, gs_int, args, num_layers=2)
    free = GSNet_Fourier(gen, gs, gs_int, args, num_layers=2, pupil_clamp_max=None)
    free.load_state_dict(default.state_dict())
    with torch.no_grad():
        in_domain = torch.rand(grid, grid) * 2.0
        assert torch.allclose(default(in_domain), free(in_domain), atol=1e-5)
        off_domain = torch.rand(grid, grid) * 500.0
        assert not torch.allclose(default(off_domain), free(off_domain), atol=1e-5)


# ---------------------------------------------------------------- freeze-3


def test_freeze3_reports_the_three_frozen_metrics() -> None:
    from scripts.phase_retrieval.input_domain_ablation_20261221 import freeze3

    truth = probes.known_phases()["zern"]
    measured = bench.simulate_far_field(truth)
    out = freeze3(truth, measured, known_phase=truth)
    for key in (
        "ee_roi_model",
        "ee_roi_measured",
        "core_cv_model",
        "core_cv_measured",
        "target_pearson_model",
        "model_pearson_vs_truth_far",
    ):
        assert key in out
    assert out["target_pearson_model"] == pytest.approx(1.0, abs=1e-6)
    assert out["model_pearson_vs_truth_far"] == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="shape mismatch"):
        freeze3(truth, measured[:10, :10])
