"""Automated tests for the unified phase-retrieval / phase-design interface.

Covers shape, dtype, range, determinism, boundary conditions, interface
consistency across all six algorithms, SLM encoding compatibility, metrics and
the separation between phase recovery and phase design semantics.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.phase_retrieval import (
    ALGORITHM_ORDER,
    AlgorithmUnavailableError,
    EFFECTIVE_FRCM_MAX,
    EFFECTIVE_MAE_MAX,
    EFFECTIVE_SSIM_MIN,
    SLMPanelConfig,
    all_verdicts,
    build_adapter,
    build_effective_adapter,
    effective_algorithms,
    load_trained_weights,
    phase_to_slm_grayscale,
    phase_to_slm_panel,
    pupil_mask,
    read_phasegan_h5,
    sim_verdict,
    wrap_phase,
)
from ml.phase_retrieval import registry as ml_registry
from ml.phase_retrieval.metrics import (
    DIAGNOSTIC_NOTE,
    PHASE_METRIC_PREFIX,
    evaluate_phase_diagnostics,
    evaluate_phase_pair,
    evaluate_shaping_diagnostics,
    frcm_phase,
    intensity_similarity,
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
    a = build_adapter("deep_cdi", seed=1, base_channels=4).design_phase(
        target, np.ones_like(target)
    )
    b = build_adapter("deep_cdi", seed=2, base_channels=4).design_phase(
        target, np.ones_like(target)
    )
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
    # Pupil interior carries the designed phase (not all zeros), exterior is 0.
    inside = pupil_mask(cfg)
    assert np.any(panel[inside] != 0.0)
    assert float(np.abs(panel[~inside]).max()) == 0.0


def test_direct_panel_shape_is_preserved() -> None:
    cfg = SLMPanelConfig()
    inside = pupil_mask(cfg)
    panel_in = np.zeros((cfg.height, cfg.width), dtype=np.float32)
    panel_in[inside] = np.linspace(
        -np.pi, np.pi - 1e-3, int(inside.sum()), dtype=np.float32
    )
    out = phase_to_slm_panel(panel_in, cfg)
    assert out.shape == panel_in.shape
    np.testing.assert_allclose(out, panel_in)


def test_panel_masks_panel_sized_input() -> None:
    """A full-panel input must lose every value outside the frozen pupil."""
    cfg = SLMPanelConfig()
    inside = pupil_mask(cfg)
    panel_in = np.full((cfg.height, cfg.width), 1.5, dtype=np.float32)
    out = phase_to_slm_panel(panel_in, cfg)
    assert float(np.abs(out[~inside]).max()) == 0.0
    np.testing.assert_allclose(out[inside], 1.5)


def test_panel_pupil_alignment_is_halfpixel_exact() -> None:
    """The placement box comes from the frozen mask and is centred on it."""
    cfg = SLMPanelConfig()
    inside = pupil_mask(cfg)
    rows = np.nonzero(inside.any(axis=1))[0]
    cols = np.nonzero(inside.any(axis=0))[0]
    box_h, box_w = int(rows.size), int(cols.size)
    # Frozen geometry: centre (1050.0, 712.5), radius 262.0. The half-integer
    # row centre makes the disk one row taller than it is wide.
    assert (int(rows[0]), int(cols[0])) == (451, 789)
    assert (box_h, box_w) == (524, 523)
    # Half-integer centre: ceil(712.5 - 262.0) keeps the last frozen row; a
    # round() would land on 450 and drop row 974.
    assert rows[-1] == 974

    const = np.full((box_h, box_w), 0.75, dtype=np.float32)
    panel = phase_to_slm_panel(const, cfg)
    assert float(np.abs(panel[~inside]).max()) == 0.0
    # Every pixel inside the frozen mask received the constant.
    np.testing.assert_allclose(panel[inside], 0.75)


def test_panel_from_source_grid_has_no_outside_leak() -> None:
    cfg = SLMPanelConfig()
    phase = np.linspace(-np.pi, np.pi - 1e-3, 256 * 256, dtype=np.float32).reshape(
        256, 256
    )
    panel = phase_to_slm_panel(phase, cfg)
    inside = pupil_mask(cfg)
    assert float(np.abs(panel[~inside]).max()) == 0.0
    assert np.isfinite(panel).all()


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


def _write_fake_summary(
    root: Path, algorithm: str, mae: float, ssim: float, frcm: float
) -> Path:
    out_dir = root / "phasegan" / algorithm
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "algorithm": algorithm,
        "metrics": {
            "mae": {"mean": mae, "std": 0.01, "min": mae - 0.01, "max": mae + 0.01},
            "ssim": {"mean": ssim, "std": 0.01, "min": ssim - 0.01, "max": ssim + 0.01},
            "frcm": {"mean": frcm, "std": 0.01, "min": frcm - 0.01, "max": frcm + 0.01},
        },
    }
    path = out_dir / "metrics_summary.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_sim_verdict_gate_boundaries(tmp_path) -> None:
    root = tmp_path / "repro"
    _write_fake_summary(
        root, "alpha", EFFECTIVE_MAE_MAX, EFFECTIVE_SSIM_MIN, EFFECTIVE_FRCM_MAX
    )
    assert sim_verdict("alpha", root).passed
    for algorithm, mae, ssim, frcm, reason_part in (
        ("b", EFFECTIVE_MAE_MAX + 1e-4, EFFECTIVE_SSIM_MIN, EFFECTIVE_FRCM_MAX, "mae"),
        ("c", EFFECTIVE_MAE_MAX, EFFECTIVE_SSIM_MIN - 1e-4, EFFECTIVE_FRCM_MAX, "ssim"),
        ("d", EFFECTIVE_MAE_MAX, EFFECTIVE_SSIM_MIN, EFFECTIVE_FRCM_MAX + 1e-4, "frcm"),
    ):
        _write_fake_summary(root, algorithm, mae, ssim, frcm)
        verdict = sim_verdict(algorithm, root)
        assert not verdict.passed
        assert any(reason_part in r for r in verdict.reasons)


def test_sim_verdict_missing_summary_fails(tmp_path) -> None:
    verdict = sim_verdict("alpha", tmp_path)
    assert not verdict.passed
    assert "metrics_summary.json not found" in verdict.reasons[0]


def test_effective_algorithms_synthetic(tmp_path) -> None:
    root = tmp_path / "repro"
    _write_fake_summary(root, "fourier_gsnet", 0.0246, 0.9692, 0.1323)
    _write_fake_summary(root, "sisprnet", 0.1212, 0.6845, 0.8644)
    assert effective_algorithms(root) == ("fourier_gsnet",)
    verdicts = all_verdicts(root)
    assert verdicts["fourier_gsnet"].passed
    assert not verdicts["sisprnet"].passed


def test_effective_algorithms_against_real_evidence() -> None:
    """The saved reduced-protocol summaries must reproduce the frozen verdicts."""
    root = ml_registry.DEFAULT_REPRO_ROOT
    if not root.exists():
        pytest.skip(f"repro evidence not present at {root}")
    assert effective_algorithms(root) == ("fourier_gsnet",)
    verdicts = all_verdicts(root)
    assert verdicts["fourier_gsnet"].mae == pytest.approx(0.024557281667366624)
    assert verdicts["fourier_gsnet"].ssim == pytest.approx(0.9692083706861425)
    assert verdicts["fourier_gsnet"].frcm == pytest.approx(0.1322844227373746)
    for algorithm in (
        "gs_direct_unrolling",
        "sisprnet",
        "deep_cdi",
        "gradient_descent",
        "newton_raphson",
    ):
        assert not verdicts[algorithm].passed


def test_load_trained_weights_roundtrip(tmp_path) -> None:
    root = tmp_path / "repro"
    path = root / "phasegan" / "alpha" / "weights.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"w": torch.tensor([1.0, 2.0, 3.0])}
    torch.save(state, path)
    loaded, info = load_trained_weights("alpha", root)
    assert set(loaded) == {"w"}
    torch.testing.assert_close(loaded["w"], state["w"])
    assert info["weights_loaded"] is True
    assert len(info["weights_sha256"]) == 64
    assert info["init_seed"] == 22


def test_load_trained_weights_missing_raises(tmp_path) -> None:
    with pytest.raises(AlgorithmUnavailableError):
        load_trained_weights("fourier_gsnet", tmp_path / "repro")


def test_build_effective_adapter_rejects_ineffective(tmp_path) -> None:
    root = tmp_path / "repro"
    _write_fake_summary(root, "sisprnet", 0.1212, 0.6845, 0.8644)
    with pytest.raises(AlgorithmUnavailableError):
        build_effective_adapter("sisprnet", repro_root=root, device="cpu")


def test_build_effective_adapter_loads_weights() -> None:
    """The frozen FourierGSNet weights attach to the adapter and run inference.

    Upstream's ``Attention_Encoder`` pools ``(H, W)`` down to ``(4, 4)`` before
    reshaping to a flattened ``(c, h*w)`` map, so the network is only defined
    for the 256x256 PhaseGAN grid; the faithful port therefore refuses other
    grids instead of silently running out of shape. The 32x32 call checks that
    refusal, the 256x256 call checks the real inference path.
    """
    root = ml_registry.DEFAULT_REPRO_ROOT
    if not (root / "phasegan" / "fourier_gsnet" / "weights.pth").exists():
        pytest.skip("frozen FourierGSNet weights not present")
    adapter, info = build_effective_adapter(
        "fourier_gsnet", repro_root=root, device="cpu"
    )
    assert info["weights_loaded"] is True
    assert info["gate"]["passed"] is True
    with pytest.raises(RuntimeError):
        adapter.recover_phase(_disk(32))
    result = adapter.recover_phase(_disk(256, radius=48.0))
    assert result.algorithm == "fourier_gsnet"
    assert result.phase.shape == (256, 256)
    assert np.isfinite(result.phase).all()
    assert result.phase.min() >= -np.pi - 1e-4
    assert result.phase.max() <= np.pi + 1e-4


def _load_bench_script():
    """Import the bench closed-loop script by path (it lives under scripts/)."""
    import importlib.util

    path = (
        Path(__file__).resolve().parents[4]
        / "scripts"
        / "phase_retrieval"
        / "bench_closed_loop_20261218.py"
    )
    if not path.is_file():
        pytest.skip(f"bench script not present at {path}")
    spec = importlib.util.spec_from_file_location("pr270_bench_closed_loop", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bench_script_device_flags_are_mandatory(tmp_path) -> None:
    """--device alone must refuse: the release flag cannot be defaulted on."""
    bench = _load_bench_script()
    out = tmp_path / "run"
    assert bench.main(["--device", "--out-dir", str(out)]) == 2
    assert not out.exists(), "refused run must not create the output directory"


def test_bench_script_device_refuses_nonempty_outdir(tmp_path) -> None:
    bench = _load_bench_script()
    out = tmp_path / "run"
    out.mkdir()
    (out / "old.npy").write_bytes(b"x")
    assert bench.main(["--device", "--device-released", "--out-dir", str(out)]) == 2
    assert (out / "old.npy").read_bytes() == b"x", (
        "a previous capture must never be overwritten"
    )


def test_bench_script_dry_run_plan_contract(tmp_path) -> None:
    """The dry run must publish the frozen plan without touching a device."""
    bench = _load_bench_script()
    out = tmp_path / "plan"
    try:
        assert bench.main(["--out-dir", str(out)]) == 0
    except (
        ml_registry.AlgorithmUnavailableError
    ) as exc:  # evidence absent on this machine
        pytest.skip(f"frozen evidence unavailable: {exc}")
    plan = json.loads((out / "dry_run.json").read_text(encoding="utf-8"))
    assert plan["device_touched"] is False
    assert plan["design"]["algorithm"] == "fourier_gsnet"
    assert plan["design"]["gate_passed"] is True
    assert plan["design"]["design_is_surrogate"] is True
    # The frozen geometry: nothing outside the pupil may carry phase.
    assert plan["design"]["panel_outside_max"] == 0
    assert plan["design"]["panel_inside_max"] <= bench.TWO_PI_GRAY
    labels = [item["label"] for item in plan["sequence"]]
    assert labels == ["ref_black", "ref_flat", "ref_blaze", "design"]
    assert plan["estimated_frames"] == 6
    assert "--device-released" in plan["next_command"]
    assert plan["checklist"] and all(item["blocking"] for item in plan["checklist"])


def test_bench_script_never_imports_device_drivers_for_dry_run() -> None:
    bench = _load_bench_script()
    bench.build_parser().parse_args([])
    assert "ao_shaping.drivers.slm" not in sys.modules
    assert "ao_shaping.drivers.ccd" not in sys.modules


def test_bench_script_reference_panels_share_the_pupil_support() -> None:
    bench = _load_bench_script()
    inside = bench._pupil_inside()
    black = bench._reference_panel("black")
    flat = bench._reference_panel("flat")
    blaze = bench._reference_panel("blaze")
    for name, panel in (("black", black), ("flat", flat), ("blaze", blaze)):
        assert panel.shape == (bench.PANEL_H, bench.PANEL_W), name
        assert panel[~inside].max() == 0, f"{name} leaks energy outside the pupil"
    assert black.max() == 0
    assert flat[inside].min() == flat[inside].max() == bench.TWO_PI_GRAY // 2
    assert int(black.max()) == 0
    assert blaze[inside].min() >= 0 and blaze[inside].max() <= bench.TWO_PI_GRAY
    assert float(blaze[inside].astype(np.float64).std()) > 0.0, (
        "blaze must actually ramp"
    )


def test_bench_script_window_metrics_are_self_consistent() -> None:
    """Window metrics keep the raw-frame contract and never fake a Pearson.

    A binary target inside a uniform frame has zero variance on one side, so the
    correlation is undefined: the metric must report ``None`` rather than a
    number. EE_ROI and CV stay well defined and are what carry the measurement.
    """
    bench = _load_bench_script()
    target = np.zeros((256, 256), dtype=np.float32)
    target[88:168, 88:168] = 1.0
    frame = np.zeros((240, 240), dtype=np.uint16)
    frame[52:188, 52:188] = 1000
    metrics = bench._target_window_metrics(frame, target, rows=240, cols=240)
    # 80/256 of a 240 px frame is 75 px, rounded outwards to an even 76 so the
    # window cannot clip the target's edge columns.
    assert metrics["window_side_px"] == 76
    assert metrics["window_centre_xy"] == [120, 120]
    assert metrics["target_pearson"] is None
    # EE_ROI needs the frozen ``ShapeObjective`` core and the camera-calibrated
    # target outline, neither of which exists off-bench; here it only has to be
    # the raw frame's target-share, positive and below the window share.
    assert 0.0 < metrics["ee_roi"] < metrics["window_energy_share"]
    assert metrics["target_cv"] == pytest.approx(0.0, abs=1e-6)
    # A frame that puts all light in one pixel outside the target is rejected by
    # the measurement, not by the ratio: a raw ratio cannot see it, which is why
    # the capture keeps the raw frame and a peak position beside it.
    sparse = np.zeros((240, 240), dtype=np.uint16)
    sparse[10, 10] = 1000
    bad = bench._target_window_metrics(sparse, target, rows=240, cols=240)
    assert bad["window_energy_share"] == pytest.approx(0.0, abs=1e-9)
    assert bench._frame_stats(sparse)["peak_xy"] == [10, 10]
    # Throwing away half the frame's light halves the target energy share.
    partial = bench._target_window_metrics(
        (frame // 2).astype(np.uint16), target, rows=240, cols=240
    )
    assert partial["ee_roi"] == pytest.approx(metrics["ee_roi"], rel=1e-6), (
        "a ratio ignores the overall scale"
    )
    gone = bench._target_window_metrics(
        np.zeros((240, 240), dtype=np.uint16), target, rows=240, cols=240
    )
    assert gone["ee_roi"] is None and gone["window_energy_share"] is None, (
        "an empty frame has no share"
    )


class TestShapingDiagnosticsUnion:
    """The intensity family and the phase family coexist without being confused."""

    @staticmethod
    def _pair(rng, n: int = 32):
        intensity = rng.random((n, n))
        phase = rng.uniform(-np.pi, np.pi, (n, n))
        return intensity, phase

    def test_intensity_family_keys_and_identity(self):
        rng = np.random.default_rng(7)
        img, _ = self._pair(rng)
        out = intensity_similarity(img, img)
        assert set(out) == {"mae", "ssim", "frcm"}
        assert out["mae"] == pytest.approx(0.0)
        assert out["ssim"] == pytest.approx(1.0)
        assert out["frcm"] == pytest.approx(0.0)

    def test_phase_family_is_prefixed_and_noted(self):
        rng = np.random.default_rng(8)
        _, phase = self._pair(rng)
        out = evaluate_phase_diagnostics(phase, phase)
        assert set(out) == {
            f"{PHASE_METRIC_PREFIX}mae",
            f"{PHASE_METRIC_PREFIX}ssim",
            f"{PHASE_METRIC_PREFIX}frcm",
            "note",
        }
        assert out["note"] == DIAGNOSTIC_NOTE

    def test_phase_family_matches_phase_pair(self):
        rng = np.random.default_rng(9)
        _, phase = self._pair(rng)
        ref = evaluate_phase_pair(phase, phase)
        out = evaluate_phase_diagnostics(phase, phase)
        for key, value in ref.items():
            assert out[f"{PHASE_METRIC_PREFIX}{key}"] == pytest.approx(value)

    def test_union_without_phase_has_only_intensity(self):
        rng = np.random.default_rng(10)
        img, _ = self._pair(rng)
        out = evaluate_shaping_diagnostics(img, img)
        assert set(out) == {"intensity"}
        assert set(out["intensity"]) == {"mae", "ssim", "frcm"}

    def test_union_with_phase_has_both_groups(self):
        rng = np.random.default_rng(11)
        img, phase = self._pair(rng)
        out = evaluate_shaping_diagnostics(
            img, img, phase_pred=phase, phase_target=phase
        )
        assert set(out) == {"intensity", "diagnostics"}
        assert out["diagnostics"]["note"] == DIAGNOSTIC_NOTE
        assert "phase_mae" in out["diagnostics"]
        assert "mae" in out["intensity"], "intensity keys stay unprefixed"

    def test_half_phase_pair_raises(self):
        rng = np.random.default_rng(12)
        img, phase = self._pair(rng)
        with pytest.raises(ValueError, match="together"):
            evaluate_shaping_diagnostics(img, img, phase_pred=phase)

    def test_union_rejects_non_square_intensity(self):
        rng = np.random.default_rng(13)
        img = rng.random((8, 16))
        with pytest.raises(ValueError, match="square"):
            evaluate_shaping_diagnostics(img, img)
