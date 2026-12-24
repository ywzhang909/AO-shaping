"""Unit tests for the offline GS/DL routes benchmark.

Tests are self-contained: they build small synthetic arrays on the fly and do
not require the generated dataset npz files (only the optional split test
inspects them when present).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import bench
import routes
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
)
from ao_shaping.utils.wavefront.fraunhofer import focal_field, focal_intensity

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def system() -> bench.OpticalSystem:
    config = bench.load_config()
    sysm = bench.OpticalSystem(config, device=DEVICE)
    sysm._test_config = config  # type: ignore[attr-defined]
    return sysm


def test_forward_matches_manual_fft(system: bench.OpticalSystem) -> None:
    n = system.n
    gen = torch.Generator(device="cpu").manual_seed(7)
    phase = (torch.rand(n, n, generator=gen) * 2 * math.pi).to(DEVICE)
    got = system.intensity(phase)
    field = system.amplitude * torch.exp(1j * (phase * system.mask))
    expected = focal_field(field, n).abs().pow(2)
    assert torch.allclose(got, expected, rtol=1e-5, atol=1e-5)
    # ortho FFT: total intensity equals pupil energy
    assert abs(float(got.sum()) - system.pupil_energy) < 1e-2 * system.pupil_energy


def test_pupil_gate_mask_contract(system: bench.OpticalSystem) -> None:
    assert system.pupil_pixels == 237
    assert int(system.mask.sum().item()) == 237
    # pupil amplitude is zero outside the gate
    outside = system.amplitude.abs() * (1.0 - system.mask)
    assert float(outside.max()) < 1e-6
    # phase outside the pupil is ignored by the forward
    n = system.n
    phase_a = torch.zeros(n, n, device=DEVICE)
    phase_b = torch.where(system.mask > 0.5, torch.full((n, n), 0.7, device=DEVICE),
                          torch.full((n, n), 5.0, device=DEVICE))
    ia = system.intensity(torch.where(system.mask > 0.5, phase_a, torch.zeros_like(phase_a)))
    ib = system.intensity(phase_b)
    assert torch.allclose(ia, ib, rtol=1e-5, atol=1e-5)


def test_shape_targets_all_valid() -> None:
    n = 64
    for shape in bench.ALL_SHAPES:
        rng = np.random.default_rng(bench.derive_seed(20261225, "test_shape", shape))
        mask = bench.shape_mask(shape, rng, n)
        obj = ShapeObjective(mask)  # must not raise
        assert float(mask.max()) == 1.0
        assert obj.box.sum() > 0 and obj.core.sum() > 0


def test_aberration_screen_rms_and_support(system: bench.OpticalSystem) -> None:
    mask_bool = system.mask_bool.cpu().numpy()
    for family in ("zernike", "turbulence"):
        for strength in (0.3, 0.6, 1.2):
            rng = np.random.default_rng(bench.derive_seed(20261225, "test_aber", family, strength))
            screen = bench.aberration_screen(family, strength, rng, mask_bool)
            on_pupil = screen[mask_bool]
            assert abs(float(on_pupil.mean())) < 1e-4
            rms = float(np.sqrt(np.mean(on_pupil ** 2)))
            assert abs(rms - strength) < 1e-3
            assert float(np.abs(screen[~mask_bool]).max()) == 0.0


def test_split_design_two_axis_extrapolation() -> None:
    cfg = bench.load_config()
    sp = cfg["splits"]
    seen = set(sp["seen_shapes"])
    unseen = set(sp["unseen_shapes"])
    assert seen.isdisjoint(unseen)
    assert set(sp["seen_strengths"]).isdisjoint({sp["ood_strength"]})
    assert sp["sets"]["test_ood_shape"]["shapes"] == "unseen"
    assert sp["sets"]["test_ood_strength"]["strengths"] == "ood"
    # different seed payload per split -> no pixel/variant leakage by construction
    s_a = bench.derive_seed(cfg["seed"], "shape", "train", "square", 0)
    s_b = bench.derive_seed(cfg["seed"], "shape", "test_id", "square", 0)
    assert s_a != s_b
    assert bench.derive_seed(cfg["seed"], "shape", "train", "square", 0) == s_a


def test_dataset_splits_if_generated() -> None:
    meta_path = bench.DATASET_DIR / "meta.json"
    if not meta_path.exists():
        pytest.skip("dataset not generated in this checkout")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = bench.load_config()
    seen = set(cfg["splits"]["seen_shapes"])
    unseen = set(cfg["splits"]["unseen_shapes"])
    assert set(meta["splits"]["train"]["shapes"]) == seen
    assert set(meta["splits"]["test_id"]["shapes"]) == seen
    assert set(meta["splits"]["test_ood_shape"]["shapes"]) == unseen
    train_strengths = np.asarray(meta["splits"]["train"]["strengths"], dtype=np.float64)
    assert np.allclose(np.sort(train_strengths), [0.3, 0.6], atol=1e-5)
    ood_strengths = np.asarray(meta["splits"]["test_ood_strength"]["strengths"], dtype=np.float64)
    assert np.allclose(ood_strengths, [1.2], atol=1e-5)


def test_preprocess_consistency(system: bench.OpticalSystem) -> None:
    raw = torch.rand(4, 64, 64, generator=torch.Generator().manual_seed(1)) + 0.1
    x = routes.network_input(raw)
    assert torch.allclose(x.amax(dim=(-2, -1)), torch.ones(4), atol=1e-6)
    assert torch.allclose(x, routes.network_input(raw.clone()))


def test_model_shapes_and_layer_counts(system: bench.OpticalSystem) -> None:
    cfg = system._test_config  # type: ignore[attr-defined]
    net = routes.build_model("dd", cfg)
    convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
    deconvs = [m for m in net.modules() if isinstance(m, torch.nn.ConvTranspose2d)]
    assert len(convs) == 12
    assert len(deconvs) == 3
    assert tuple(convs[0].kernel_size) == (5, 5)
    for conv in convs[1:]:
        assert tuple(conv.kernel_size) == (3, 3)
    x = torch.rand(2, 64, 64, device=DEVICE)
    net = net.to(DEVICE)
    y = net(x)
    assert tuple(y.shape) == (2, 64, 64)
    assert 1_000_000 <= sum(p.numel() for p in net.parameters()) <= 1_300_000

    hybrid = routes.build_model("hybrid", cfg).to(DEVICE)
    assert tuple(hybrid(x).shape) == (2, 64, 64)
    assert sum(p.numel() for p in hybrid.parameters()) < 100_000


def test_metrics_identity_and_measurement_error() -> None:
    target = bench.shape_mask("square", np.random.default_rng(3), 64)
    frame = target / target.max()
    obj = ShapeObjective(target)
    m = image_metrics(frame, obj)
    assert abs(m["target_pearson"] - 1.0) < 1e-9
    assert abs(m["ee_roi"] - 1.0) < 1e-6
    assert m["cv"] is not None and abs(m["cv"]) < 1e-6
    rng = np.random.default_rng(4)
    img = rng.random((64, 64))
    assert bench.measurement_error(img, img) == 0.0
    assert bench.measurement_error(img * 3.0, img * 3.0) == 0.0
    assert bench.measurement_error(img, img + 0.5) > 0.0


def test_phasor_and_measurement_loss_properties(system: bench.OpticalSystem) -> None:
    n = system.n
    gen = torch.Generator(device="cpu").manual_seed(11)
    phi = (torch.rand(4, n, n, generator=gen) * 2 * math.pi - math.pi).to(DEVICE)
    i_meas = system.intensity(phi).detach()
    # zero measurement loss at exact phase
    assert float(routes.measurement_loss(system, phi, i_meas)) < 1e-4
    # piston-free phasor loss is zero when phases differ by a constant
    shift = phi + 1.234
    assert float(routes.phasor_loss(phi, shift, system.mask)) < 1e-6
    # wrapped 2pi difference is also zero loss
    assert float(routes.phasor_loss(phi, phi + 2 * math.pi, system.mask)) < 1e-6


def test_gs_projection_reduces_intensity_error(system: bench.OpticalSystem) -> None:
    n = system.n
    rng = np.random.default_rng(5)
    target = bench.shape_mask("circle", rng, n)
    t_target = torch.as_tensor(target, device=DEVICE)
    phi_cmd = system.gs_random(t_target, iters=100, seed=3)
    ab = torch.as_tensor(
        bench.aberration_screen("zernike", 0.6, np.random.default_rng(6),
                                system.mask_bool.cpu().numpy()),
        device=DEVICE,
    )
    phi_true = (phi_cmd + ab) * system.mask
    with torch.no_grad():
        i_meas = system.intensity(phi_true)
    phi_short = system.gs_random(i_meas, iters=5, seed=9)
    phi_long = system.gs_random(i_meas, iters=200, seed=9)
    err_short = bench.measurement_error(system.intensity(phi_short).cpu().numpy(),
                                        i_meas.cpu().numpy())
    err_long = bench.measurement_error(system.intensity(phi_long).cpu().numpy(),
                                       i_meas.cpu().numpy())
    assert err_long < err_short


def test_phase_rms_piston_invariant() -> None:
    mask = torch.zeros(8, 8)
    mask[2:6, 2:6] = 1.0
    a = torch.zeros(8, 8)
    b = torch.full((8, 8), 2.0)
    assert bench.phase_rms(a, b, mask) < 1e-5
