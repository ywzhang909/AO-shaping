# -*- coding: utf-8 -*-
"""v4 迁移整形冻结三项判定链复核单测（纯离线，不碰设备）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.slm.verify_transfer_v4_frozen_metrics import (
    EE_ROI_MIN,
    CORE_CV_MAX,
    PEARSON_MIN,
    verify_chain,
)

ROOT = Path(__file__).resolve().parents[5]
CAPTURE = ROOT / "data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture"
PLATES = ROOT / "data/debug/target_phase_offzero_20261211/phases"

pytestmark = pytest.mark.skipif(
    not (CAPTURE / "analysis_v4.json").is_file(),
    reason="v4 冻结存档缺失，跳过链上复核",
)


@pytest.fixture(scope="module")
def result() -> dict:
    return verify_chain(CAPTURE, plates_dir=PLATES)


def test_frame_sha_all_match(result):
    # 30 个形状帧 + 3 个平场帧 = 33 帧全部逐位一致。
    assert result["frame_sha"]["count"] == 33
    assert result["frame_sha"]["ok"] is True


def test_gray_plate_sha_match_and_phase_source_gap_recorded(result):
    assert result["plate_sha"]["gray_ok"] is True
    # phase_rad 来源文件已迁出原目录；缺口必须被显式记录，不得静默忽略。
    assert set(result["plate_sha"]["missing_phase"]) == {"cross_transfer", "star_transfer"}
    assert result["plate_sha"]["phase_mismatch"] == []


def test_camera_xy_and_denominators_match(result):
    assert result["freeze"]["camera_xy_ok"] is True
    assert result["freeze"]["denominators_ok"] is True
    for row in result["freeze"]["denominators"]:
        assert row["ok"] is True


def test_per_frame_recompute_zero_drift(result):
    assert result["recompute"]["records_ok"] is True
    assert result["recompute"]["max_abs_drift"] == {
        "ee_roi": 0.0, "cv": 0.0, "target_pearson": 0.0,
    }


def test_group_medians_zero_drift(result):
    assert result["group_medians"]["ok"] is True
    for row in result["group_medians"]["rows"]:
        assert row["ok"] is True
        assert all(v == 0.0 for v in row["abs_drift"].values())


def test_transfer_frozen_gate_is_nogo(result):
    gate = result["frozen_gate"]
    assert gate["thresholds"] == {
        "ee_roi_min": EE_ROI_MIN,
        "core_cv_max": CORE_CV_MAX,
        "target_pearson_min": PEARSON_MIN,
    }
    assert gate["per_metric"] == {
        "ee_roi_pass": False,
        "core_cv_pass": True,
        "target_pearson_pass": False,
    }
    assert gate["joint_pass"] is False
    assert result["verdict"]["chain_ok"] is True
    assert result["verdict"]["status"] == "NO-GO"


def test_analysis_v4_transfer_medians_are_authoritative():
    analysis = json.loads((CAPTURE / "analysis_v4.json").read_text(encoding="utf-8"))
    transfer = analysis["group_medians"]["transfer"]
    assert transfer["ee_roi"] == pytest.approx(7.4030814033344835e-05, rel=1e-12)
    assert transfer["cv"] == pytest.approx(0.0027682014609600714, rel=1e-12)
    assert transfer["target_pearson"] == pytest.approx(-0.03838197238200545, rel=1e-12)
