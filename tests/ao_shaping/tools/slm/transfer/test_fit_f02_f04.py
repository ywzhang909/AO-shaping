"""F02/F04 lane regression: checkpoint reload/prediction parity and
differential-response supervision in the transfer fit path.

F02 (checkpoint reload must restore layout/grid/phase_gain/registration_scale
and frozen parameters; identical-checkpoint predictions must agree; missing or
empirical response matrices must fail closed) and F04 (differential supervision
must enter the *differentiable* loss; noise weights only from repeated frames;
wrong directions must not be judged usable) are contract tests over
``build_fit_model``, the differential helpers and the checkpoint guard.

These are offline contract tests only: they exercise code paths and contracts
on synthetic known-truth data, and never claim device success, measured gains,
or frozen-threshold changes.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# F02: checkpoint guard (fail-closed on missing / empirical response matrices)
# ---------------------------------------------------------------------------

def _write_frozen(tmp_path: Path) -> Path:
    """A minimal legal physical checkpoint directory."""
    ckpt = tmp_path / "frozen"
    ckpt.mkdir()
    params = dict(
        defocus_diopter=0.02, origin_xy=[128.0, 128.0],
        amplitude_center_xy=[960.0, 600.0], amplitude_width_xy=[300.0, 260.0],
        residual_noll_radians={str(j): 0.0 for j in range(5, 12)},
        gain=1.0, background=0.0, sigma_ccd_px=0.0,
        ramp_matrix=[[0.0, 5000.0], [-5000.0, 0.0]],
        grid_size=32, fft_size=256, pixel_samples=1,
    )
    (ckpt / "frozen_parameters.json").write_text(
        json.dumps(params, indent=2), encoding="utf-8")
    return ckpt


def test_checkpoint_guard_accepts_frozen_parameters_dir(tmp_path):
    from ao_shaping.tools.slm.transfer.fit import _require_physical_checkpoint

    ckpt = _write_frozen(tmp_path)
    assert _require_physical_checkpoint(ckpt) == ckpt


def test_checkpoint_guard_accepts_standalone_parameters_json(tmp_path):
    from ao_shaping.tools.slm.transfer.fit import _require_physical_checkpoint

    ckpt = _write_frozen(tmp_path)
    standalone = tmp_path / "params.json"
    standalone.write_bytes((ckpt / "frozen_parameters.json").read_bytes())
    assert _require_physical_checkpoint(standalone) == standalone


def test_checkpoint_guard_rejects_missing(tmp_path):
    from ao_shaping.tools.slm.transfer.fit import _require_physical_checkpoint

    with pytest.raises(FileNotFoundError):
        _require_physical_checkpoint(tmp_path / "does_not_exist")


def test_checkpoint_guard_rejects_empty_dir(tmp_path):
    from ao_shaping.tools.slm.transfer.fit import _require_physical_checkpoint

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        _require_physical_checkpoint(empty)


def test_checkpoint_guard_rejects_empirical_probe_dir(tmp_path):
    """A capture_response/response output is a measured camera response, not a
    physical model; it must be rejected, not silently warm-started."""
    from ao_shaping.tools.slm.transfer.fit import _require_physical_checkpoint

    emp = tmp_path / "empirical_response"
    emp.mkdir()
    (emp / "config.json").write_text("{}", encoding="utf-8")
    (emp / "probe_0_probe.npz").write_bytes(b"npz")
    with pytest.raises(ValueError, match="empirical response-matrix"):
        _require_physical_checkpoint(emp)


def test_checkpoint_guard_rejects_empirical_arrays_dir(tmp_path):
    from ao_shaping.tools.slm.transfer.fit import _require_physical_checkpoint

    emp = tmp_path / "empirical_arrays"
    emp.mkdir()
    (emp / "config.json").write_text("{}", encoding="utf-8")
    (emp / "aE2_arrays.npz").write_bytes(b"npz")
    with pytest.raises(ValueError, match="empirical response-matrix"):
        _require_physical_checkpoint(emp)


def test_checkpoint_guard_rejects_hdf5_response_matrix(tmp_path):
    from ao_shaping.tools.slm.transfer.fit import _require_physical_checkpoint

    matrix = tmp_path / "response_matrix.h5"
    matrix.write_bytes(b"hdf5")
    with pytest.raises(ValueError, match="empirical response-matrix"):
        _require_physical_checkpoint(matrix)


# ---------------------------------------------------------------------------
# F02: build_fit_model config round-trip and identical-checkpoint determinism
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic(tmp_path):
    pytest.importorskip("torch")
    from ao_shaping.tools.slm.transfer.simulation import generate_dataset

    dataset = tmp_path / "synthetic"
    checkpoint = generate_dataset(dataset, power=1.0, count=6)
    return dataset, Path(checkpoint)


def _build(dataset, checkpoint, **overrides):
    from ao_shaping.tools.slm.transfer.fit import build_fit_model

    return build_fit_model(
        dataset, checkpoint, span=120, device="cpu",
        adaptation="full", radiometry="exposure", **overrides)


def test_build_fit_model_nondefault_config_overrides_checkpoint(synthetic):
    """F02: explicit overrides must land in the model and in the parameters that
    the checkpoint writer exports, not the checkpoint's own defaults (the export
    path dropped these four fields once)."""
    from ao_shaping.tools.slm.transfer.fit import fit_loss

    dataset, checkpoint = synthetic
    comps = _build(dataset, checkpoint, command_panel_layout="center_padded",
                   grid_size=32, phase_gain=0.25, registration_scale=1.3)
    model = comps.model
    assert model.phase_gain == pytest.approx(0.25)
    assert model.registration_scale == pytest.approx(1.3)
    assert model.command_panel_layout == "center_padded"
    assert int(model.size) == 32
    # The writer serializes fit_loss's entry["parameters"]: these four must
    # survive there so a reloaded checkpoint restores them (round-trip).
    _, entry, _ = fit_loss(model, comps)
    params = entry["parameters"]
    assert params["phase_gain"] == pytest.approx(0.25)
    assert params["registration_scale"] == pytest.approx(1.3)
    assert params["command_panel_layout"] == "center_padded"
    assert params["grid_size"] == 32


def test_build_fit_model_identical_checkpoint_prediction_parity(synthetic):
    """F02: two models built from the same checkpoint must predict identically
    (regression: an earlier parity experiment compared nominal override to a
    fitted checkpoint; the correct contract is this determinism, diff == 0.0)."""
    dataset, checkpoint = synthetic
    a = _build(dataset, checkpoint)
    b = _build(dataset, checkpoint)
    pa = a.model.prediction().detach().numpy()
    pb = b.model.prediction().detach().numpy()
    assert pa.shape == pb.shape
    assert float(np.abs(pa - pb).max()) == 0.0


# ---------------------------------------------------------------------------
# F04: differential label parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,expected", [
    ("aE2_amp0.090_b02_p0_+", ("aE2_amp0.090_b02_p0", "+")),
    ("aE2_amp0.090_b02_p0_-", ("aE2_amp0.090_b02_p0", "-")),
    ("ramp_x_64_1", None),
    ("reference_start", None),
    ("aE2_amp0.090_b02_p0", None),
    ("plain_+", ("plain", "+")),
])
def test_differential_label_parts(label, expected):
    from ao_shaping.tools.slm.transfer.fit import _differential_label_parts

    assert _differential_label_parts(label) == expected


# ---------------------------------------------------------------------------
# F04: supervision assembly, weighting and direction verdicts
# ---------------------------------------------------------------------------

def _rows_labels(labels):
    return [dict(label=lab, file=f"{lab}.npz", split="train") for lab in labels]


def _images(count, size=64):
    x = np.arange(size, dtype=float)
    sig = np.exp(-((x - 30) ** 2) / 50.0)
    imgs = []
    for i in range(count):
        imgs.append(np.broadcast_to(sig, (1, size)) * (i + 1))
    return np.stack(imgs)


def test_differential_unmatched_sign_yields_none():
    from ao_shaping.tools.slm.transfer.fit import build_differential_supervision

    rows = _rows_labels(["aE2_+", "ramp_x_64_1", "reference_start"])
    assert build_differential_supervision(rows, _images(3), {}) is None


def test_differential_no_complete_pair_yields_none():
    from ao_shaping.tools.slm.transfer.fit import build_differential_supervision

    rows = _rows_labels(["ramp_x_64_1", "reference_start", "probe_000_a"])
    assert build_differential_supervision(rows, _images(3), {}) is None


def test_differential_validation_pair_does_not_leak_into_training():
    from ao_shaping.tools.slm.transfer.fit import build_differential_supervision

    labels = ["a_+", "a_-", "b_+", "b_-"]
    rows = [dict(label=l, file=f"{l}.npz", split="train") for l in labels]
    rows[2]["split"] = "validation"
    rows[3]["split"] = "validation"
    train = np.array([True, True, False, False])
    noise = {f"{l}.npz": 0.1 for l in labels}
    d = build_differential_supervision(rows, _images(4), noise, train=train)
    assert d is not None
    assert [p["key"] for p in d["pairs"]] == ["a"]


def test_differential_weights_only_from_repeated_frames():
    """F04: noise weights come only from repeated frames; absent repeats mean
    unweighted (1.0), never an invented noise value."""
    from ao_shaping.tools.slm.transfer.fit import build_differential_supervision

    labels = ["a_+", "a_-", "b_+", "b_-"]
    rows = _rows_labels(labels)
    train = np.array([True, True, True, True])
    # a has repeats (noise 0.1 each -> pair var 0.02 -> weight 50),
    # b has no repeats (None -> indeterminate -> unweighted weight 1).
    noise = {"a_+.npz": 0.1, "a_-.npz": 0.1,
             "b_+.npz": None, "b_-.npz": None}
    d = build_differential_supervision(rows, _images(4), noise, train=train)
    by_key = {p["key"]: p for p in d["pairs"]}
    assert set(by_key) == {"a", "b"}
    # Inverse-variance weighting puts far more mass on the measured-repeat pair.
    assert by_key["a"]["weight"] == pytest.approx(50.0 / 25.5)
    assert by_key["b"]["weight"] == pytest.approx(1.0 / 25.5)
    assert by_key["a"]["weight"] > by_key["b"]["weight"]


def test_differential_all_no_repeat_unweighted():
    from ao_shaping.tools.slm.transfer.fit import build_differential_supervision

    labels = ["a_+", "a_-", "b_+", "b_-"]
    rows = _rows_labels(labels)
    train = np.array([True] * 4)
    noise = {f"{l}.npz": None for l in labels}
    d = build_differential_supervision(rows, _images(4), noise, train=train)
    for p in d["pairs"]:
        assert p["weight"] == pytest.approx(1.0)


def test_differential_correct_and_wrong_direction_verdicts():
    """F04: correct direction is usable (cosine>=0.8, beta in [0.75,1.25]); a
    reversed differential is penalized (1-cos>1) and reported unusable."""
    pytest.importorskip("torch")
    import torch
    from ao_shaping.tools.slm.transfer.fit import (
        build_differential_supervision, differential_supervision_term,
    )

    x = np.arange(64, dtype=float)
    sig = np.exp(-((x - 30) ** 2) / 50.0)
    labels = ["a_+", "a_-", "b_+", "b_-"]
    rows = _rows_labels(labels)
    imgs = np.stack([sig, np.zeros(64), sig, np.zeros(64)])
    noise = {f"{l}.npz": 0.1 for l in labels}
    d = build_differential_supervision(rows, imgs, noise)

    pred = np.zeros((4, 64))
    pred[0] = 0.9 * sig      # a: correct direction, beta ~0.9
    pred[1] = 0.0
    pred[2] = -sig           # b: reversed direction, cosine ~ -1
    pred[3] = 0.0
    pt = torch.as_tensor(pred, dtype=torch.float32)
    term, verdicts = differential_supervision_term(pt, d)
    by_key = {v["key"]: v for v in verdicts}
    assert by_key["a"]["usable"] is True
    assert by_key["b"]["usable"] is False
    assert by_key["b"]["direction_cosine"] < 0
    # Reversed direction penalized (1 - cos > 1), not rewarded.
    assert float(term.detach()) == pytest.approx(0.25)


def test_differential_zero_cosine_penalty():
    """An orthogonal differential (cos=0) contributes 1-cos=1 to the mean,
    scaled by the configured weight (0.25) in the differentiable objective."""
    pytest.importorskip("torch")
    import torch
    from ao_shaping.tools.slm.transfer.fit import (
        build_differential_supervision, differential_supervision_term,
    )

    x = np.arange(64, dtype=float)
    sig = np.sin(2 * np.pi * x / 64.0)   # centered dot with orth is exactly 0
    orth = np.cos(2 * np.pi * x / 64.0)
    rows = _rows_labels(["a_+", "a_-"])
    imgs = np.stack([sig, np.zeros(64)])
    d = build_differential_supervision(rows, imgs,
                                       {"a_+.npz": 0.1, "a_-.npz": 0.1})
    pred = np.stack([orth, np.zeros(64)])
    pt = torch.as_tensor(pred, dtype=torch.float32)
    term, verdicts = differential_supervision_term(pt, d)
    assert float(term.detach()) == pytest.approx(0.25)
    assert verdicts[0]["usable"] is False
