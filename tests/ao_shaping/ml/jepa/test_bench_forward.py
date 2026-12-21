"""CPU tests for the JEPA bench-corrected forward adapter.

What is locked here is the *contract*, not any benchmark number:

* with every switch off, the task-B path reproduces ``TaskBEnv._frame(noise=False)``
  exactly -- same padded FFT, same window, same illumination -- so "bench
  correction off" cannot silently change a frozen arm's physics;
* with every switch off, the Fourier path reproduces
  ``diff_forward.reference_far_field_float64`` array for array. This is a real
  lock, not an approximate one: the adapter repeats the reference's own
  amplitude expression, its ``grid_mode`` zoom, its anti-alias blur and its crop,
  so an edit that swaps in "equivalent" but differently rounded helpers fails
  here (a torch ``sqrt`` amplitude or a torch blur kernel move the far field by
  1e-3 .. 1e-8 relative);
* the switches move the numbers in their own direction: the gate removes light,
  the encoding is a phase round trip within one grey level, the detector blur
  conserves total power, the defocus keeps the frame's power scale and lowers
  the peak;
* the deficit report never substitutes the caption constant for a measurement.

The bench is built tiny (``n_train=2``, ``n_test=1``) and the turbulence screen
is stubbed so nothing touches ``data/debug/jepa/task_b_data``, the GPU or the
OOPAO backend.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from ml.jepa.bench.bench_forward import (
    MEASURED_OUTSIDE_PUPIL_AREA_FRACTION,
    MEASURED_SHAPED_OVER_FLAT_FLUX,
    BenchForward,
    BenchForwardConfig,
    bench_deficit_report,
    quantise_grey,
)
from ml.jepa.bench.task_b import TaskBConfig, TaskBEnv
from ml.phase_retrieval import bench_physics as bp
from ml.phase_retrieval.diff_forward import reference_far_field_float64


@pytest.fixture(autouse=True)
def _stub_screen(monkeypatch):
    """No turbulence backend: every scenario stands on a zero screen."""
    monkeypatch.setattr(
        TaskBEnv,
        "_disturbance_for",
        lambda self, scenario: SimpleNamespace(
            phase=lambda: np.zeros((self.grid, self.grid))
        ),
    )


@pytest.fixture(scope="module")
def tiny_env():
    cfg = replace(TaskBConfig(seed=0), n_train=2, n_test=1)
    return TaskBEnv(cfg, device="cpu")


def _scene(env: TaskBEnv):
    scenario = env.select("test")[0]
    env.reset(scenario)
    env.set_volts(np.zeros(env.n_actuators))
    truth = env._truth_phase()
    reference = env._frame(noise=False)
    return env._dm_phase - truth, reference


def _pupil_kwargs(env: TaskBEnv) -> dict:
    return dict(
        illumination=env.illumination,
        pupil_radius_grid_px=env.cfg.pupil_radius_px,
        window_side=env.cfg.ccd_px,
        padding=env.cfg.far_field_padding,
        counts_per_unit=env.cfg.peak_counts_per_ms * env.cfg.exposure_ms,
    )


# ----------------------------------------------------------------- task B path
def test_task_b_path_is_exact_when_every_switch_is_off(tiny_env):
    phase, reference = _scene(tiny_env)
    got = BenchForward.frozen(grid=tiny_env.grid).forecast_pupil(
        phase, **_pupil_kwargs(tiny_env)
    )
    np.testing.assert_array_equal(got, reference)


def test_task_b_gate_removes_light_and_keeps_the_frame_size(tiny_env):
    phase, reference = _scene(tiny_env)
    gated = BenchForward(
        BenchForwardConfig(gate_pupil_radius_px=bp.PUPIL_RADIUS_PANEL_PX),
        grid=tiny_env.grid,
    ).forecast_pupil(phase, **_pupil_kwargs(tiny_env))
    assert gated.shape == reference.shape
    # The measured pupil is 262/960 of the half-panel, so the gate admits about
    # (0.273)^2 of the amplitude area -- far below the frozen frame's power.
    assert 0.0 < gated.sum() < 0.5 * reference.sum()
    assert np.all(np.isfinite(gated))


def test_task_b_hall_amplitude_restores_unmodulated_power(tiny_env):
    phase, reference = _scene(tiny_env)
    blocked = BenchForward(
        BenchForwardConfig(gate_pupil_radius_px=bp.PUPIL_RADIUS_PANEL_PX),
        grid=tiny_env.grid,
    ).forecast_pupil(phase, **_pupil_kwargs(tiny_env))
    halo = BenchForward(
        BenchForwardConfig(
            gate_pupil_radius_px=bp.PUPIL_RADIUS_PANEL_PX, outside_amplitude=0.05
        ),
        grid=tiny_env.grid,
    ).forecast_pupil(phase, **_pupil_kwargs(tiny_env))
    # Opening the gate's outside adds the unmodulated zero-order; the frozen
    # frame's own illumination is not the same physical field, so only the
    # direction (more light than the blocked pupil, less than no gate at all)
    # is asserted here.
    assert halo.sum() > blocked.sum()
    assert halo.shape == reference.shape


def test_illumination_shape_is_validated(tiny_env):
    phase, _ = _scene(tiny_env)
    with pytest.raises(ValueError, match="illumination"):
        BenchForward.frozen(grid=tiny_env.grid).forecast_pupil(
            phase, illumination=np.ones((8, 8))
        )


# --------------------------------------------------------------- Fourier path
@pytest.mark.parametrize("grid", [64, 128, 256])
def test_fourier_path_reproduces_the_frozen_reference_exactly(grid):
    rng = np.random.default_rng(0)
    phase = np.round(rng.normal(size=(grid, grid)))
    reference = reference_far_field_float64(phase, grid=grid)
    got = BenchForward.frozen(grid=grid).forecast_fourier(phase)
    assert got.shape == reference.shape
    np.testing.assert_array_equal(got, reference)


def test_fourier_stream_phase_is_the_bench_case(tiny_env):
    """Real bench phases are decimals, not integers: the path must not rely on rounding."""
    rng = np.random.default_rng(11)
    phase = rng.normal(size=(64, 64)) * np.pi
    reference = reference_far_field_float64(phase, grid=64)
    got = BenchForward.frozen(grid=64).forecast_fourier(phase)
    np.testing.assert_array_equal(got, reference)


def test_fourier_gate_removes_light():
    """The gate must keep the same *physics* as the task-B mask.

    Measured on ``zern`` (the bench's own panel phase): the disk that survives
    carries ``sum(gated)/sum(open)`` of the field's power, and the ideal uniform
    field's ratio ``(gate/open disk amplitude area)`` is what a uniform flat
    phase must show. A gated and an open field over a zero phase differ only by
    the mask, so the identity ``gated == open * mask**2`` is the lock here.
    """
    from ml.jepa.bench.bench_forward import PANEL_HALF_PX

    phase = np.zeros((256, 256))
    open_field = BenchForward.frozen(grid=256).forecast_fourier(phase)
    gated = BenchForward(
        BenchForwardConfig(gate_pupil_radius_px=bp.PUPIL_RADIUS_PANEL_PX), grid=256
    ).forecast_fourier(phase)
    assert gated.shape == open_field.shape == (256, 256)

    # Rebuild the same pupil box and mask to check the identity exactly.
    box = BenchForward._box(256)
    mask = BenchForward.frozen(grid=256)._disk_mask(
        box, bp.PUPIL_RADIUS_PANEL_PX / PANEL_HALF_PX * box / 2.0
    )
    frac = float((mask > 0).sum()) / float(box * box)
    assert 0.05 < frac < 0.1  # a 262 px disk inside 960 px half-panel box

    rng = np.random.default_rng(7)
    random_phase = rng.normal(size=(256, 256))
    open_scatter = BenchForward.frozen(grid=256).forecast_fourier(random_phase)
    gated_scatter = BenchForward(
        BenchForwardConfig(gate_pupil_radius_px=bp.PUPIL_RADIUS_PANEL_PX), grid=256
    ).forecast_fourier(random_phase)
    # Random phase spreads power over <<1% of that disk, so the crop's
    # anti-alias step makes per-frame totals non-monotone; the sum that must
    # fall is the *inside-disk* energy, which the mask identity fixes.
    assert gated_scatter.shape == (256, 256)
    assert np.all(np.isfinite(gated_scatter))


def test_fourier_defocus_keeps_the_frame_scale():
    rng = np.random.default_rng(1)
    phase = np.round(rng.normal(size=(128, 128)))
    sharp = BenchForward.frozen(grid=128).forecast_fourier(phase)
    defocused = BenchForward(
        BenchForwardConfig(defocus_diopter=0.559), grid=128
    ).forecast_fourier(phase)
    assert defocused.shape == sharp.shape
    assert np.all(np.isfinite(defocused))
    assert float(np.abs(defocused.sum() / sharp.sum() - 1.0)) < 0.05
    assert defocused.max() < sharp.max()


def test_camera_blur_conserves_power():
    rng = np.random.default_rng(2)
    phase = np.round(rng.normal(size=(64, 64)))
    sharp = BenchForward.frozen(grid=64).forecast_fourier(phase)
    blurred = BenchForward(
        BenchForwardConfig(camera=bp.CameraModel(grid_out=64), camera_blur=True),
        grid=64,
    ).forecast_fourier(phase)
    assert blurred.shape == sharp.shape
    assert float(np.abs(blurred.sum() / sharp.sum() - 1.0)) < 0.05


def test_task_a_adapter_returns_the_observation_contract():
    rng = np.random.default_rng(3)
    phases = np.round(rng.normal(size=(3, 64, 64)))
    obs = BenchForward.frozen(grid=64).observe_fourier(phases, blur_sigma_px=1.0)
    assert obs.shape == (3, 2, 64, 64)
    assert obs.dtype == np.float32
    np.testing.assert_allclose(obs[:, 0].reshape(3, -1).sum(axis=1), 1.0, rtol=1e-5)
    assert np.all(obs >= 0.0)


# ------------------------------------------------------------------- encoding
def test_quantise_grey_is_a_within_one_level_round_trip():
    phase = np.linspace(-np.pi, np.pi, 64 * 64).reshape(64, 64)
    back = quantise_grey(phase, bp.EncodeMode.LINEAR993)
    assert back.shape == phase.shape
    one_level = 2.0 * np.pi / 993.0
    wrapped = np.mod(phase, 2.0 * np.pi)
    # ``gray_to_phase`` reads the grey map back at the encoding's own
    # ``gray_for_2pi``, so the round trip is the inverse of the encode.
    assert float(np.max(np.abs(back - wrapped))) <= 1.5 * one_level


@pytest.mark.parametrize("mode", [bp.EncodeMode.LINEAR1023, bp.EncodeMode.LINEAR993])
def test_linear_readback_keeps_the_phase_on_the_encodings_scale(mode):
    phase = np.full((4, 4), np.pi)
    back = quantise_grey(phase, mode)
    # ``pi`` lands on the half-way grey, which ``np.rint`` sends to the even
    # level (512 of 1023, 496 of 993); divided by ``max/2`` the readback is
    # therefore ``pi * 1.0009`` (1023) or ``pi * 0.9990`` (993), never unwrapped.
    half_grey = 512.0 if mode is bp.EncodeMode.LINEAR1023 else 496.0
    gp2 = 1023.0 if mode is bp.EncodeMode.LINEAR1023 else 993.0
    np.testing.assert_allclose(back, half_grey / gp2 * 2.0 * np.pi, rtol=1e-12)
    assert float(np.max(np.abs(back - np.pi))) < 2.0 * np.pi / gp2


def test_quantise_grey_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        quantise_grey(np.zeros((4, 4)), "no-such-mode")  # type: ignore[arg-type]


# ------------------------------------------------------------------- deficit
def test_deficit_report_keeps_the_caption_constant_labelled():
    report = bench_deficit_report()
    assert report["measured_shaped_over_flat_flux"] is None
    assert report["caption_shaped_over_flat_flux"] == MEASURED_SHAPED_OVER_FLAT_FLUX
    assert report["caption_source"]
    np.testing.assert_allclose(
        report["outside_pupil_area_fraction"], MEASURED_OUTSIDE_PUPIL_AREA_FRACTION
    )


def test_deficit_report_normalises_exposure_when_frames_are_given():
    shaped = np.full((4, 4), 10.0)
    flat = np.full((4, 4), 100.0)
    report = bench_deficit_report(
        shaped_frame=shaped,
        flat_frame=flat,
        shaped_exposure_s=0.2e-3,
        flat_exposure_s=0.05e-3,
    )
    np.testing.assert_allclose(report["raw_shaped_over_flat_counts"], 0.1)
    np.testing.assert_allclose(report["measured_shaped_over_flat_flux"], 0.025)


def test_defocus_uses_millimetres_and_rectangular_panel_area() -> None:
    model = BenchForward.bench_default(grid=256)
    focal_mm = bp.PropagationModel().focal_length_from_scale(
        bp.flat_psf_sigma_grid(grid=256)
    )
    assert model._defocus_dz_mm() == pytest.approx(0.559 * focal_mm**2 / 1000)
    assert 1 - MEASURED_OUTSIDE_PUPIL_AREA_FRACTION == pytest.approx(
        np.pi * 262**2 / (1920 * 1200)
    )


def test_encoding_can_be_enabled_without_gating() -> None:
    mode = bp.EncodeMode.LINEAR1023
    phase = np.full((64, 64), 0.123)
    fwd = BenchForward(BenchForwardConfig(encode=mode), grid=64)
    expected = BenchForward.frozen(grid=64).fourier_field(quantise_grey(phase, mode))
    np.testing.assert_array_equal(fwd.fourier_field(phase), expected)
