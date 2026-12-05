"""Regression: ``fit()``'s checkpoint writer must not duplicate ``grid_size``.

``fit_loss`` puts ``grid_size`` / ``phase_gain`` / ``registration_scale`` /
``command_panel_layout`` into ``entry["parameters"]`` so a promoted checkpoint
keeps the physical-model configuration. The ``frozen_parameters.json`` writer
then splatted ``best["parameters"]`` with another ``grid_size=`` keyword, which
raised ``TypeError: got multiple values for keyword argument 'grid_size'`` only
at the very end of an otherwise-complete fit (2026-12-03 1920 delivery refit).
This pins the merge-not-splat behaviour.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def synthetic_capture(tmp_path):
    pytest.importorskip("torch")
    from ao_shaping.tools.slm.transfer.simulation import generate_dataset

    dataset = tmp_path / "synthetic"
    checkpoint = generate_dataset(dataset, power=1.0, count=6)
    return dataset, Path(checkpoint)


def test_fit_writes_checkpoint_without_duplicate_grid_size(synthetic_capture):
    from ao_shaping.tools.slm.transfer.fit import fit

    dataset, checkpoint = synthetic_capture
    out = dataset / "fit_out"
    fit(SimpleNamespace(
        dataset=dataset, checkpoint=checkpoint, out=out,
        span=120, iterations=2, adaptation="full", device="cpu",
        radiometry="exposure",
    ))

    params = json.loads((out / "frozen_parameters.json").read_text(encoding="utf-8"))
    # The synthetic checkpoint's own grid, carried through the write unchanged.
    assert params["grid_size"] == 32
    # Physical-model configuration exported from fit_loss, not lost to the merge.
    assert params["command_panel_layout"]
    assert "phase_gain" in params
    assert "registration_scale" in params
    # The writer still owns the geometry/raster fields it always did.
    assert "ramp_matrix" in params
    assert params["fft_size"] == 256
