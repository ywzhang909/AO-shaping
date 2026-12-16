"""#267 y 轴加密重跑包装脚本的离线单测（不接设备、不获取 bench.lock）。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/slm/hwverify_halfplane_y_dense_20261216.py"


def _load():
    spec = importlib.util.spec_from_file_location("halfplane_y_dense", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dense():
    return _load()


def test_dense_grid_is_only_change(dense):
    assert dense.DENSE_SWEEP_Y == (420.0, 1190.0, 3.0)
    assert dense.ORIGINAL_SWEEP_Y == (420.0, 1190.0, 15.0)
    # 区间不变，仅步进加密
    assert dense.DENSE_SWEEP_Y[:2] == dense.ORIGINAL_SWEEP_Y[:2]


def test_dense_edges_and_region_counts(dense):
    edges = dense.dense_edges()
    assert edges.size == 257
    assert edges[0] == pytest.approx(420.0)
    assert edges[-1] == pytest.approx(1188.0)
    assert np.allclose(np.diff(edges), 3.0)
    counts = dense.region_counts(edges)
    assert counts["edge_points_per_pass"] == 257
    assert counts["plateau_points"] == 94
    assert counts["transition_points"] == 76
    # 相对原网格确实加密（原 52 点/遍）
    original = np.arange(420.0, 1190.0 + 1e-9, 15.0)
    assert original.size == 52
    assert edges.size >= 4 * original.size


def test_frozen_thresholds_match_frozen_script(dense):
    module = dense.load_frozen_module()
    observed = dense.check_frozen_thresholds(module)
    assert observed["TWO_PASS_R_TOL"] == 4.0
    assert observed["TWO_PASS_DSTAR_TOL"] == 4.0
    assert observed["FIT_STABILITY_R_TOL"] == 0.10
    assert observed["EXPOSURE_CAP_MS"] == 0.1
    assert tuple(observed["PUPIL_CENTRE_PANEL"]) == (1320.0, 824.5)
    # 加载不改写冻结脚本自身的网格
    assert tuple(module.SWEEP_Y) == dense.ORIGINAL_SWEEP_Y


@pytest.mark.parametrize(
    "name,value",
    [
        ("TWO_PASS_R_TOL", 8.0),
        ("TWO_PASS_DSTAR_TOL", 6.0),
        ("FIT_STABILITY_R_TOL", 0.20),
        ("EXPOSURE_CAP_MS", 0.2),
    ],
)
def test_threshold_drift_is_rejected(dense, monkeypatch, name, value):
    module = dense.load_frozen_module()
    monkeypatch.setattr(module, name, value)
    with pytest.raises(RuntimeError, match="冻结门限漂移"):
        dense.check_frozen_thresholds(module)


def test_original_grid_drift_is_rejected(dense, monkeypatch):
    module = dense.load_frozen_module()
    monkeypatch.setattr(module, "SWEEP_Y", (420.0, 1190.0, 3.0))
    with pytest.raises(RuntimeError, match="SWEEP_Y"):
        dense.check_frozen_thresholds(module)


def test_out_dir_guard_refuses_nonempty(dense, tmp_path):
    target = tmp_path / "occupied"
    target.mkdir()
    (target / "keep.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="拒绝覆盖"):
        dense.guard_out_dir(target)
    # 不存在或空目录放行
    dense.guard_out_dir(tmp_path / "fresh")
    empty = tmp_path / "empty"
    empty.mkdir()
    dense.guard_out_dir(empty)


def test_simulate_end_to_end_with_dense_grid(dense, monkeypatch, tmp_path):
    out = tmp_path / "sim"
    argv = [
        str(SCRIPT),
        "--simulate",
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    rc = dense.main()
    assert rc == 0

    sim = json.loads((out / "halfplane_sim.json").read_text(encoding="utf-8"))
    assert sim["fit_recovers_planted"] is True
    assert sim["summary"]["fails"] == []
    assert sim["y"]["all_pass"] is True
    assert sim["y"]["fit"]["R"] == pytest.approx(262.0, abs=20.0)

    record = json.loads((out / "dense_rerun_provenance.json").read_text(encoding="utf-8"))
    assert record["github_issue"] == 267
    assert record["dense_sweep_y"] == [420.0, 1190.0, 3.0]
    assert record["original_sweep_y"] == [420.0, 1190.0, 15.0]
    assert record["exit_code"] == 0
    assert record["precapture_region_counts"]["edge_points_per_pass"] == 257
    assert record["frozen_thresholds"]["TWO_PASS_R_TOL"] == 4.0
    assert record["summary"]["mode"] == "simulate"
    assert "--axis" in record["frozen_argv"]
    assert record["frozen_argv"][record["frozen_argv"].index("--axis") + 1] == "y"
    # 仿真不触碰设备锁
    assert not (ROOT / "data/capture/bench.lock").exists()
