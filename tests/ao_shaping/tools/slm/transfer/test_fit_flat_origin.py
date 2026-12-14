"""issue #247 item 5: flat-peak camera-origin alignment in the transfer fit path.

``build_fit_model(flat_frame=...)`` must take the model/camera origin (and with it
the camera sampling grid) from the peak of a full flat frame instead of the
reference-row spot centroid, which a shaped/corrected frame biases.  ``None`` must
keep the historical reference-row origin bit-for-bit, so an existing refit still
reproduces itself.

These are offline contract tests on the synthetic known-truth dataset: they prove
the wiring and the fail-closed behaviour, not device alignment or measured gain.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

FRAME_SHAPE = (256, 256)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    pytest.importorskip("torch")
    from ao_shaping.tools.slm.transfer.simulation import generate_dataset

    dataset = tmp_path_factory.mktemp("flat_origin") / "synthetic"
    checkpoint = generate_dataset(dataset, power=1.0, count=6)
    return dataset, Path(checkpoint)


def _build(dataset, checkpoint, **overrides):
    from ao_shaping.tools.slm.transfer.fit import build_fit_model

    return build_fit_model(
        dataset, checkpoint, span=120, device="cpu",
        adaptation="full", radiometry="exposure", **overrides)


def _reference_spot(dataset) -> list[float]:
    rows = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    row = next(r for r in rows if r["label"] == "reference_start")
    return [float(v) for v in row["spot_xy"]]


def _flat(peak_xy, shape=FRAME_SHAPE) -> np.ndarray:
    """A flat frame with a single bright peak plus an off-peak background lobe."""
    frame = np.zeros(shape, dtype=np.float64)
    row, col = int(peak_xy[1]), int(peak_xy[0])
    frame[row, col] = 1.0
    frame[max(0, row - 60), max(0, col - 60)] = 0.4
    return frame


def test_default_origin_is_the_reference_row_bit_for_bit(synthetic):
    dataset, checkpoint = synthetic
    default = _build(dataset, checkpoint)
    explicit_none = _build(dataset, checkpoint, flat_frame=None)

    assert default.origin_source == "reference_row"
    np.testing.assert_allclose(default.measured_origin, _reference_spot(dataset))
    np.testing.assert_array_equal(
        default.model.origin.detach().numpy(),
        explicit_none.model.origin.detach().numpy(),
    )
    np.testing.assert_array_equal(
        default.model.prediction().detach().numpy(),
        explicit_none.model.prediction().detach().numpy(),
    )


def test_flat_peak_reanchors_origin_and_sampling_grid(synthetic):
    dataset, checkpoint = synthetic
    base = _build(dataset, checkpoint)
    peak = (134.0, 122.0)
    aligned = _build(dataset, checkpoint, flat_frame=_flat(peak))

    assert aligned.origin_source == "flat_peak"
    np.testing.assert_allclose(aligned.measured_origin, peak)
    np.testing.assert_allclose(aligned.model.origin.detach().numpy(), peak)
    # The grid is re-anchored, not relabelled: predictions at the same phases move.
    assert not np.allclose(
        base.model.prediction().detach().numpy(),
        aligned.model.prediction().detach().numpy(),
    )


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros(FRAME_SHAPE),                       # no contrast: cannot locate
        np.full(FRAME_SHAPE, np.nan),                # non-finite
        np.zeros(FRAME_SHAPE[0]),                    # not a 2D camera frame
    ],
    ids=["constant", "non-finite", "1d"],
)
def test_unlocatable_flat_frame_fails_closed(synthetic, frame):
    dataset, checkpoint = synthetic
    with pytest.raises(ValueError):
        _build(dataset, checkpoint, flat_frame=frame)


def test_load_flat_frame_file_reads_npz_and_npy_and_rejects_bad_input(tmp_path):
    from ao_shaping.tools.slm.transfer.fit import load_flat_frame_file

    frame = np.random.default_rng(0).random(FRAME_SHAPE)
    np.savez_compressed(tmp_path / "flat.npz", frame=frame,
                        spot_xy=np.asarray([1.0, 2.0]), exposure_ms=np.asarray(0.5))
    np.save(tmp_path / "flat.npy", frame)

    np.testing.assert_array_equal(load_flat_frame_file(tmp_path / "flat.npz"), frame)
    np.testing.assert_array_equal(load_flat_frame_file(tmp_path / "flat.npy"), frame)

    with pytest.raises(FileNotFoundError):
        load_flat_frame_file(tmp_path / "missing.npz")

    np.save(tmp_path / "bad.npy", np.zeros(8))
    with pytest.raises(ValueError):
        load_flat_frame_file(tmp_path / "bad.npy")

    (tmp_path / "broken.npz").write_bytes(b"not an npz")
    with pytest.raises(ValueError):
        load_flat_frame_file(tmp_path / "broken.npz")


def test_fit_flat_frame_uses_only_a_captured_reference_frame(tmp_path):
    from ao_shaping.tools.slm.transfer.optical_probe import FLAT_FRAME_FILE
    from ao_shaping.tools.slm.transfer.workflow import _fit_flat_frame

    assert _fit_flat_frame(tmp_path) is None
    flat = tmp_path / FLAT_FRAME_FILE
    np.savez_compressed(flat, frame=np.ones(FRAME_SHAPE, dtype=np.float32))
    assert _fit_flat_frame(tmp_path) == flat


def test_fit_stage_hands_the_captured_flat_frame_to_the_fitter(tmp_path, monkeypatch):
    """issue #247: the workflow fit stage must pass the session's flat frame down,
    so the production refit takes its camera origin from the flat peak."""
    from ao_shaping.tools.slm.transfer import fit as fit_module
    from ao_shaping.tools.slm.transfer.optical_probe import FLAT_FRAME_FILE
    from ao_shaping.tools.slm.transfer.workflow import TransferSession, run_session

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "manifest.json").write_text("[]", encoding="utf-8")
    flat = dataset / FLAT_FRAME_FILE
    np.savez_compressed(flat, frame=_flat((134.0, 122.0)))
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text("{}", encoding="utf-8")
    config = TransferSession(tmp_path / "run", dataset=dataset, checkpoint=checkpoint)

    captured: dict = {}

    class _Reached(Exception):
        """Stops the session right after the fit stage's arguments are captured."""

    def fake_fit(args):
        captured.update(vars(args))
        raise _Reached

    monkeypatch.setattr(fit_module, "fit", fake_fit)
    with pytest.raises(_Reached):
        run_session(config, offline=True)

    assert captured["flat_frame"] == flat


def _fit_args(tmp_path, dataset, checkpoint, out, **overrides):
    values = dict(dataset=dataset, checkpoint=checkpoint, out=out,
                  iterations=0, span=120, adaptation="full", radiometry="exposure",
                  device="cpu")
    values.update(overrides)
    return SimpleNamespace(**values)


def test_fit_records_flat_peak_origin_in_provenance_and_checkpoint(synthetic, tmp_path):
    from ao_shaping.tools.slm.transfer import fit as fit_module

    dataset, checkpoint = synthetic
    peak = (134.0, 122.0)
    np.savez_compressed(tmp_path / "flat.npz", frame=_flat(peak))
    flat_path = tmp_path / "flat.npz"

    aligned_out = tmp_path / "fit_aligned"
    fit_module.fit(_fit_args(tmp_path, dataset, checkpoint, aligned_out,
                             flat_frame=flat_path))
    provenance = json.loads((aligned_out / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["origin_source"] == "flat_peak"
    assert provenance["flat_frame"] == str(flat_path.resolve())
    np.testing.assert_allclose(provenance["measured_origin"], peak)
    written = json.loads(
        (aligned_out / "frozen_parameters.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(written["origin"], peak, atol=1e-3)

    # The checkpoint origin stays available only for historical comparison.
    historical_out = tmp_path / "fit_historical"
    fit_module.fit(_fit_args(tmp_path, dataset, checkpoint, historical_out))
    historical = json.loads(
        (historical_out / "provenance.json").read_text(encoding="utf-8"))
    assert historical["origin_source"] == "reference_row"
    assert historical["flat_frame"] is None
    np.testing.assert_allclose(historical["measured_origin"], _reference_spot(dataset))
