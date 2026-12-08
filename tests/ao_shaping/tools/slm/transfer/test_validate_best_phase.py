"""最终最优相位侧车持久化（纯离线）。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from ao_shaping.tools.slm.transfer import optical_probe, validate


class _Forward:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, phase):
        return torch.from_numpy(self.prediction[None])


def test_final_best_phase_sidecar_contains_measurement_and_prediction(tmp_path):
    anchored = tmp_path / "anchored"
    fit = tmp_path / "fit"
    anchored.mkdir()
    raw = np.arange(2 * 11 * 11, dtype=np.float32).reshape(2, 11, 11)
    np.savez_compressed(anchored / "capture_0000.npz", raw_frames=raw)
    phase = np.full((8, 8), 0.25, np.float32)
    prediction = np.full((11, 11), 7.0, np.float32)
    args = SimpleNamespace(
        out=anchored, best_phase_sidecar_dir=fit, zero_xy=(10.0, 20.0),
    )
    assert validate._save_best_phase_sidecar(
        args=args, best=phase, final={"file": "capture_0000.npz"},
        exposure=0.05, forward=_Forward(prediction), torch=torch,
    ) is True
    loaded = optical_probe.load_best_phase_frame(fit)
    assert loaded is not None
    assert np.array_equal(loaded["phase_grid"], phase)
    assert np.array_equal(loaded["frame"], raw.mean(0))
    assert np.array_equal(loaded["prediction"], prediction)
    assert loaded["exposure_ms"] == 0.05
    assert loaded["zero_xy"] == (10.0, 20.0)


def test_final_best_phase_sidecar_is_opt_in(tmp_path):
    args = SimpleNamespace(out=tmp_path)
    assert validate._save_best_phase_sidecar(
        args=args, best=None, final={}, exposure=0.05, forward=None, torch=torch,
    ) is False
