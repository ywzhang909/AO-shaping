"""退化的上一次最优相位作为额外训练探针并入采集。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ao_shaping.tools.slm.transfer import capture


def test_best_phase_probe_is_train_and_precedes_reference_end():
    grid = np.full((8, 8), 0.25, np.float32)
    rows = list(capture.probes(8, 0, 1, best_phase_grid=grid))
    assert rows[-2][0:2] == ("probe_best_phase", "train")
    assert np.array_equal(rows[-2][2], grid)
    assert rows[-1][0] == "reference_end"


def test_best_phase_probe_falls_back_to_default_frame_budget():
    args = SimpleNamespace(frames=7, frames_by_label={})
    assert capture._cap_probe_frames(args, "probe_best_phase") == 7
    assert capture._cap_probe_frames(args, "reference_start") == 7
    args.frames_by_label = {"probe_best_phase": 3}
    assert capture._cap_probe_frames(args, "probe_best_phase") == 3
