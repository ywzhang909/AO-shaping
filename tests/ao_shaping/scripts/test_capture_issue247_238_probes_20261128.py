# -*- coding: utf-8 -*-
"""Offline guards for scripts/slm/capture_issue247_238_probes_20261128.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "slm" / "capture_issue247_238_probes_20261128.py"


def _load():
    spec = importlib.util.spec_from_file_location("cap_247_238", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cap_247_238"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load()


class _Args:
    def __init__(self, stages="ALL"):
        self.stages = stages
        self.out = "data/debug/issue247_238_probes_20261128"
        self.slm_number = 1
        self.cam_type = "daheng"
        self.cam_id = 0
        self.exposure_ms = 0.087
        self.frames = 2
        self.settle_s = 0.5
        self.wait_until_idle = 120.0
        self.post_acquire_delay_s = 210.0


# --------------------------------------------------------------------------- #
# plan / CLI
# --------------------------------------------------------------------------- #


def test_dry_run_plan_all_stages(mod, capsys):
    rc = mod.main([])
    assert rc == mod.EXIT_OK
    printed = capsys.readouterr().out
    payload = json.loads(printed)
    assert payload["schema"] == mod.PLAN_SCHEMA
    assert payload["stages_selected"] == ["P", "X"]
    assert payload["two_pi_gray_scale"] > 0
    labels = [s["name"] for s in payload["stages"]]
    assert labels == ["panel_routing_reprobe", "crosstalk_probe"]


def test_plan_stage_subset_p(mod):
    args = _Args("P")
    plan = mod.plan(args)
    assert plan["stages_selected"] == ["P"]
    assert plan["stages"][0]["sequence"] == list(mod.P_SEQUENCE)


def test_plan_stage_subset_x(mod):
    args = _Args("X")
    plan = mod.plan(args)
    assert plan["stages_selected"] == ["X"]
    assert plan["stages"][0]["probes"] == ["flat", "single_pi", "block3_pi"]


def test_selected_stages_rejects_empty(mod):
    with pytest.raises(ValueError):
        mod.selected_stages(_Args("Z"))


# --------------------------------------------------------------------------- #
# X 探针灰度几何
# --------------------------------------------------------------------------- #


def test_x_flat_is_zero_gray(mod):
    gray = mod.x_probe_gray("flat")
    assert gray.shape == mod.DEFAULT_PANEL_SHAPE
    assert gray.dtype == np.uint16
    assert int(gray.max()) == 0


def test_x_single_pi_bump_count_and_positions(mod):
    gray = mod.x_probe_gray("single_pi")
    scale = mod._two_pi_gray_scale()
    expected_gray = int(gray.max())
    assert expected_gray == int(mod.phase_to_gray(np.array(np.pi), scale))
    hits = np.argwhere(gray > 0)
    assert len(hits) == len(mod.X_GRID_ROWS) * len(mod.X_GRID_COLS)
    got = {(int(r), int(c)) for r, c in hits}
    want = {(r, c) for r in mod.X_GRID_ROWS for c in mod.X_GRID_COLS}
    assert got == want


def test_x_block3_pi_bump_count(mod):
    gray = mod.x_probe_gray("block3_pi")
    hits = np.argwhere(gray > 0)
    assert len(hits) == 9 * len(mod.X_GRID_ROWS) * len(mod.X_GRID_COLS)
    for row in mod.X_GRID_ROWS:
        for col in mod.X_GRID_COLS:
            assert gray[row, col] > 0
            assert gray[row - 1, col - 1] > 0
            assert gray[row + 1, col + 1] > 0


def test_x_single_and_block_share_grid_centers(mod):
    single = mod.x_probe_gray("single_pi")
    block = mod.x_probe_gray("block3_pi")
    for row in mod.X_GRID_ROWS:
        for col in mod.X_GRID_COLS:
            assert single[row, col] == block[row, col]


def test_x_unknown_probe_raises(mod):
    with pytest.raises(ValueError):
        mod.x_probe_gray("nope")


# --------------------------------------------------------------------------- #
# 门控与 P 序列
# --------------------------------------------------------------------------- #


def _gate(saturated=False, has_signal=True):
    return {"saturated": saturated, "has_signal": has_signal}


def test_status_priority_saturated_over_no_signal(mod):
    gates = [_gate(has_signal=False), _gate(saturated=True)]
    assert mod._status_from_gates(gates) == "saturated"


def test_status_no_signal_only_when_required(mod):
    gates = [_gate(has_signal=False)]
    assert mod._status_from_gates(gates, require_signal=True) == "no_signal"
    assert mod._status_from_gates(gates, require_signal=False) == "ok"


def test_status_ok(mod):
    assert mod._status_from_gates([_gate(), _gate()]) == "ok"


def test_p_sequence_is_repeat_then_memory_then_restore(mod):
    assert mod.P_SEQUENCE[:3] == ("display_data_slot0",) * 3
    assert mod.P_SEQUENCE[3] == "write_slot1_display_memory"
    assert mod.P_SEQUENCE[-1] == "display_data_slot0_restore"


def test_p_display_rejects_unknown_label(mod):
    with pytest.raises(ValueError):
        mod._p_display(object(), "bogus", np.zeros((2, 2), dtype=np.uint16))


def test_p_display_memory_path_missing_is_recorded_not_raised(mod):
    class _Slm:
        pass

    action = mod._p_display(
        _Slm(), "write_slot1_display_memory", np.zeros((2, 2), dtype=np.uint16)
    )
    assert action["error"] == "driver memory path not available"
    assert action["slot"] == mod.P_MEMORY_SLOT


def test_sdk_symbol_presence_handles_missing_lib(mod):
    class _Slm:
        _slm = None

    presence = mod._sdk_symbol_presence(_Slm())
    assert set(presence) == set(mod.SDK_SYMBOL_CANDIDATES)
    assert not any(presence.values())
