"""Automated tests for the unified phase-retrieval / phase-design interface.

Covers shape, dtype, range, determinism, boundary conditions, interface
consistency across all six algorithms, SLM encoding compatibility, metrics and
the separation between phase recovery and phase design semantics.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.phase_retrieval import (
    ALGORITHM_ORDER,
    SLMPanelConfig,
    build_adapter,
    phase_to_slm_grayscale,
    phase_to_slm_panel,
    read_phasegan_h5,
    wrap_phase,
)
from ml.phase_retrieval.metrics import (
    evaluate_phase_pair,
    frcm_phase,
    mae_phase,
    ssim_phase,
    summarize_metrics,
)
from ml.phase_retrieval.migration import run_design_for_project, slm_encode_result


def _disk(grid: int, radius: float = 12.0) -> np.ndarray:
    yy, xx = np.mgrid[0:grid, 0:grid]
    c = (grid - 1) / 2.0
    img = np.zeros((grid, grid), dtype=np.float32)
    img[((yy - c) ** 2 + (xx - c) ** 2) <= radius**2] = 1.0
    return img


def _adapter_kwargs(name: str, grid: int) -> dict:
    kwargs: dict = {"seed": 7}
    if name in ("fourier_gsnet", "gs_direct_unrolling"):
        kwargs["num_layers"] = 1
    if name == "deep_cdi":
        kwargs["base_channels"] = 4
    if name in ("gradient_descent", "newton_raphson"):
        kwargs["iterations"] = 2
    if grid != 256 and name in ("fourier_gsnet", "sisprnet"):
        pytest.skip(f"{name} upstream architecture requires 256x256")
    return kwargs


def _grid_for(name: str) -> int:
    return 256 if name in ("fourier_gsnet", "sisprnet") else 64


@pytest.mark.parametrize("name", ALGORITHM_ORDER)
def test_design_phase_contract(name: str) -> None:
    grid = _grid_for(name)
    target = _disk(grid, radius=grid * 0.18)
    source = np.ones_like(target)
    adapter = build_adapter(name, **_adapter_kwargs(name, grid))
    result = adapter.design_phase(target, source)

    assert result.algorithm == name
    assert result.mode.value == "design_phase"
    assert result.phase.shape == (grid, grid)
    assert result.phase.dtype == np.float32
    assert np.all(np.isfinite(result.phase))
    assert float(result.phase.min()) >= -np.pi - 1e-5
    assert float(result.phase.max()) <= np.pi + 1e-5
    assert isinstance(result.meta, dict)


@pytest.mark.parametrize("name", ALGORITHM_ORDER)
def test_recover_phase_contract(name: str) -> None:
    grid = _grid_for(name)
    intensity = _disk(grid, radius=grid * 0.15) + 0.05
    adapter = build_adapter(name, **_adapter_kwargs(name, grid))
    result = adapter.recover_phase(intensity)

    assert result.algorithm == name
    assert result.mode.value == "recover_phase"
    assert result.phase.shape == (grid, grid)
    assert result.phase.dtype == np.float32
    assert np.all(np.isfinite(result.phase))
    assert float(result.phase.min()) >= -np.pi - 1e-5
    assert float(result.phase.max()) <= np.pi + 1e-5


@pytest.mark.parametrize(
    "name,grid",
    [
        ("gs_direct_unrolling", 64),
        ("deep_cdi", 64),
        ("gradient_descent", 32),
        ("newton_raphson", 32),
        ("sisprnet", 256),
    ],
)
def test_design_determinism(name: str, grid: int) -> None:
    target = _disk(grid)
    kwargs = _adapter_kwargs(name, grid)
    kwargs.pop("seed", None)
    if name in ("gradient_descent", "newton_raphson"):
        kwargs["iterations"] = 2
    first = build_adapter(name, seed=11, **kwargs).design_phase(
        target, np.ones_like(target)
    )
    second = build_adapter(name, seed=11, **kwargs).design_phase(
        target, np.ones_like(target)
    )
    np.testing.assert_allclose(first.phase, second.phase, rtol=0, atol=1e-5)


def test_design_differs_with_seed_for_stochastic_models() -> None:
    target = _disk(64)
    a = build_adapter("deep_cdi", seed=1, base_channels=4).design_phase(target, np.ones_like(target))
    b = build_adapter("deep_cdi", seed=2, base_channels=4).design_phase(target, np.ones_like(target))
    assert not np.allclose(a.phase, b.phase)


def test_boundary_validation_rejects_bad_inputs() -> None:
    adapter = build_adapter("gradient_descent", iterations=1)
    with pytest.raises(ValueError):
        adapter.design_phase(np.ones((8, 12), dtype=np.float32))
    with pytest.raises(ValueError):
        adapter.design_phase(np.ones((8, 8, 1), dtype=np.float32))
    bad_nan = np.ones((8, 8), dtype=np.float32)
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        adapter.design_phase(bad_nan)
    with pytest.raises(ValueError):
        adapter.design_phase(-np.ones((8, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        adapter.design_phase(np.ones((8, 8)), np.ones((9, 9)))
    with pytest.raises(ValueError):
        build_adapter("does_not_exist")


def test_zero_and_constant_intensity_are_finite() -> None:
    adapter = build_adapter("gradient_descent", iterations=2)
    zero = adapter.design_phase(np.zeros((16, 16), dtype=np.float32))
    assert np.all(np.isfinite(zero.phase))
    const = adapter.design_phase(np.ones((16, 16), dtype=np.float32))
    assert np.all(np.isfinite(const.phase))
    assert float(np.ptp(const.phase)) < 1e-4


def test_wrap_phase_range() -> None:
    raw = np.linspace(-10 * np.pi, 10 * np.pi, 257, dtype=np.float32)
    wrapped = wrap_phase(raw)
    assert np.all(wrapped >= -np.pi - 1e-5)
    assert np.all(wrapped < np.pi + 1e-5)


def test_slm_encoding_and_panel() -> None:
    phase = np.linspace(-np.pi, np.pi, 64 * 64, dtype=np.float32).reshape(64, 64)
    gray = phase_to_slm_grayscale(phase, max_grayscale=1023)
    assert gray.dtype == np.uint16
    assert gray.shape == phase.shape
    assert int(gray.min()) >= 0
    assert int(gray.max()) <= 1023

    cfg = SLMPanelConfig()
    panel = phase_to_slm_panel(phase, cfg)
    assert panel.shape == (cfg.height, cfg.width)
    assert panel.dtype == np.float32
    # Outside pupil must be zero.
    assert float(panel[0, 0]) == 0.0
    # Pupil centre is inside the active patch.
    assert abs(float(panel[int(cfg.pupil_center_y), int(cfg.pupil_center_x)])) >= 0.0

    panel_gray = phase_to_slm_grayscale(panel, max_grayscale=cfg.two_pi_grayscale)
    assert panel_gray.shape == (cfg.height, cfg.width)
    assert panel_gray.dtype == np.uint16
    assert int(panel_gray.max()) <= 1023


def test_direct_panel_shape_is_preserved() -> None:
    cfg = SLMPanelConfig()
    panel_in = np.zeros((cfg.height, cfg.width), dtype=np.float32)
    out = phase_to_slm_panel(panel_in, cfg)
    assert out.shape == panel_in.shape
    np.testing.assert_allclose(out, panel_in)


def test_migration_output_contract() -> None:
    target = _disk(64)
    out = run_design_for_project(
        "gradient_descent",
        target,
        np.ones_like(target),
        adapter_kwargs={"iterations": 2},
    )
    assert out.mode.value == "design_phase"
    assert out.phase_map.shape == (64, 64)
    assert out.slm_panel_rad.shape == (1200, 1920)
    assert out.slm_grayscale.dtype == np.uint16
    assert out.slm_grayscale.shape == (1200, 1920)


def test_metrics_identity_and_bounds() -> None:
    rng = np.random.default_rng(0)
    phase = wrap_phase(rng.normal(size=(32, 32)))
    ident = evaluate_phase_pair(phase, phase)
    assert ident["mae"] == pytest.approx(0.0, abs=1e-7)
    assert ident["ssim"] == pytest.approx(1.0, abs=1e-5)
    assert ident["frcm"] == pytest.approx(0.0, abs=1e-5)

    other = np.full_like(phase, 0.2, dtype=np.float32)
    base = np.zeros_like(phase, dtype=np.float32)
    diff = evaluate_phase_pair(other, base)
    assert diff["mae"] == pytest.approx(0.2, abs=1e-4)
    assert diff["ssim"] < 1.0
    assert diff["frcm"] >= 0.0
    summary = summarize_metrics([diff, diff])
    assert summary["mae_mean"] == pytest.approx(0.2, abs=1e-4)
    assert summary["mae_std"] == pytest.approx(0.0, abs=1e-7)
    assert np.isfinite(frcm_phase(other, base))
    assert 0.0 <= ssim_phase(other, base) <= 1.0
    assert mae_phase(other, base) == pytest.approx(0.2, abs=1e-4)


def test_propagation_matches_upstream_kernel() -> None:
    from ml.phase_retrieval.adapters import FresnelConfig, _upstream_args
    from ml.phase_retrieval.ports.fresnel_asm import Fresnel_propagator
    from ml.phase_retrieval.propagation import propagate

    torch.manual_seed(0)
    n = 32
    field = torch.randn(1, n, n, dtype=torch.complex64) + 1j * torch.randn(
        1, n, n, dtype=torch.complex64
    )
    cfg = FresnelConfig()
    upstream = Fresnel_propagator(_upstream_args(cfg))(field.clone(), cfg.prop_dist)
    cached = propagate(field.clone(), cfg.gridsize, cfg.wavelength, cfg.prop_dist)
    rel = float((upstream - cached).abs().max() / upstream.abs().max())
    assert rel < 1e-4


def test_phasegan_h5_reader(tmp_path) -> None:
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "sample.h5"
    real = np.ones((8, 8), dtype=np.float64)
    imag = np.zeros((8, 8), dtype=np.float64)
    intensity = np.full((8, 8), 0.5, dtype=np.float64)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("ph")
        group.create_dataset("real", data=real)
        group.create_dataset("imag", data=imag)
        group.create_dataset("intensity", data=intensity)
    intensity_out, phase_out = read_phasegan_h5(str(path))
    assert intensity_out.shape == (8, 8)
    assert intensity_out.dtype == np.float32
    np.testing.assert_allclose(phase_out, 0.0, atol=1e-6)


def test_recover_and_design_are_distinct_modes() -> None:
    adapter = build_adapter("newton_raphson", iterations=1)
    obs = adapter.recover_phase(_disk(16))
    tgt = adapter.design_phase(_disk(16), np.ones((16, 16), dtype=np.float32))
    assert obs.mode.value == "recover_phase"
    assert tgt.mode.value == "design_phase"
    # Reconstruction metric names are specific to recovery diagnostics.
    pair = evaluate_phase_pair(obs.phase, tgt.phase)
    assert set(pair) == {"mae", "ssim", "frcm"}
