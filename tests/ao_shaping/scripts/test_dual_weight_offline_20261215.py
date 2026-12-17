# -*- coding: utf-8 -*-
"""#266 双权重闭环离线批量回灌的定向单测（纯 CPU，不占设备）。

覆盖 A 权批量相位与 CV 判据、Recorder 回灌格式、B 权留出保真度与
``judge_criteria`` 的通过/失败/阈值冻结复核三态，以及 live 模式拒绝。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.slm import dual_weight_loop_20261214 as base
from scripts.slm import dual_weight_offline_20261215 as loop

_HAS_DATA = (loop.DEFAULT_DATASET / "manifest.json").is_file() and \
    (loop.DEFAULT_CHECKPOINT / "frozen_parameters.json").is_file()


def test_phases_per_round_enforces_design_range() -> None:
    assert loop.validate_phases_per_round(8) == 8
    assert loop.validate_phases_per_round(16) == 16
    for bad in (7, 17, 0):
        with pytest.raises(ValueError):
            loop.validate_phases_per_round(bad)


def test_phase_seed_variants_are_distinct_and_finite() -> None:
    seed = np.zeros((16, 16), dtype=np.float64)
    variants = loop.phase_seed_variants(seed, 8, rng_seed=7)
    assert len(variants) == 8
    assert all(v.shape == seed.shape and np.isfinite(v).all() for v in variants)
    assert np.allclose(variants[0], seed)
    hashes = {loop._sha256_array(v) for v in variants}
    assert len(hashes) == 8
    assert max(float(np.std(v)) for v in variants[1:]) < 0.05


def test_cv_monotonic_flags_rebound() -> None:
    assert loop.cv_monotonic([0.30, 0.28, 0.27])
    assert not loop.cv_monotonic([0.30, 0.31, 0.27])
    assert not loop.cv_monotonic([0.30])


def test_judge_criteria_three_states() -> None:
    phase_ok = {"cv_monotonic": True, "cv_initial": 0.30, "cv_final": 0.22}
    rounds = [
        {"per_phase": [phase_ok.copy(), phase_ok.copy()], "cv_final_mean": 0.22},
        {"per_phase": [phase_ok.copy(), phase_ok.copy()], "cv_final_mean": 0.23},
    ]
    verdict = loop.judge_criteria(
        rounds=rounds,
        holdout_before={"relative_l1_median": 0.60},
        holdout_after={"relative_l1_median": 0.55})
    assert verdict["A_uniformity_convergence"]["status"] == "pass"
    assert verdict["A_uniformity_convergence"]["n_phases"] == 4
    assert verdict["A_uniformity_convergence"]["all_final_at_or_below_target"] is True
    assert (verdict["A_uniformity_convergence"]["frozen_target_cv"]
            == loop.FROZEN_A_CV_TARGET)
    assert verdict["closed_loop_monotonicity"]["status"] == "undetermined"
    assert verdict["closed_loop_monotonicity"]["rebound_detected"] is True
    assert verdict["B_forward_fidelity"]["status"] == "pass"
    assert (verdict["B_forward_fidelity"]["frozen_relative_l1_target"]
            == loop.FROZEN_B_RELATIVE_L1_TARGET)
    assert verdict["replay_data_validity"]["status"] == "pass"
    assert verdict["replay_not_live"]["device_touched"] is False
    assert verdict["frozen_thresholds"]["A_target_cv"] == loop.FROZEN_A_CV_TARGET
    assert (verdict["frozen_thresholds"]["B_forward_relative_l1"]
            == loop.FROZEN_B_RELATIVE_L1_TARGET)

    # 冻结目标为干净基线中位数（无余量）：高于目标的相位如实判 fail
    above = {"cv_monotonic": True, "cv_initial": 0.30, "cv_final": 0.25}
    over = loop.judge_criteria(
        rounds=[{"per_phase": [phase_ok.copy(), above.copy()],
                 "cv_final_mean": 0.235}],
        holdout_before={"relative_l1_median": 0.60},
        holdout_after={"relative_l1_median": 0.55})
    assert over["A_uniformity_convergence"]["status"] == "fail"
    assert over["A_uniformity_convergence"]["n_phases_above_target"] == 1
    assert over["A_uniformity_convergence"]["all_final_at_or_below_target"] is False

    # 显式覆盖目标阈值（仅测试判据分支；生产阈值已冻结，不提供 CLI 覆盖）
    override = loop.judge_criteria(
        rounds=[{"per_phase": [above.copy()], "cv_final_mean": 0.25}],
        holdout_before={"relative_l1_median": 0.60},
        holdout_after={"relative_l1_median": 0.55},
        a_cv_target=0.26)
    assert override["A_uniformity_convergence"]["status"] == "pass"

    degraded = loop.judge_criteria(
        rounds=[{"per_phase": [phase_ok.copy()], "cv_final_mean": 0.22}],
        holdout_before={"relative_l1_median": 0.55},
        holdout_after={"relative_l1_median": 0.70})
    assert degraded["replay_data_validity"]["status"] == "fail"
    assert degraded["B_forward_fidelity"]["status"] == "fail"

    no_thresholds = loop.judge_criteria(
        rounds=rounds, holdout_before={}, holdout_after={})
    assert no_thresholds["replay_data_validity"]["status"] == "undetermined"
    assert no_thresholds["B_forward_fidelity"]["status"] == "undetermined"


def test_frozen_thresholds_match_clean_baseline_archive() -> None:
    assert loop.FROZEN_A_CV_TARGET == 0.23089722740005592
    assert loop.FROZEN_B_RELATIVE_L1_TARGET == 0.6000237917599613
    archive = loop.REPO_ROOT / loop.FROZEN_THRESHOLD_SOURCE
    if not archive.is_file():
        pytest.skip("干净基线存档不存在（data/debug 未保留）")
    payload = json.loads(archive.read_text(encoding="utf-8"))
    cv = [p["cv_final"] for p in payload["rounds_detail"][0]["per_phase"]]
    assert float(np.median(cv)) == loop.FROZEN_A_CV_TARGET
    assert (float(payload["holdout_initial_relative_l1"])
            == loop.FROZEN_B_RELATIVE_L1_TARGET)

    # 冻结阈值原样应用于干净基线自身：A 4/8 相位高于中位数目标如实 fail，B pass
    verdict = loop.judge_criteria(
        rounds=payload["rounds_detail"],
        holdout_before={"relative_l1_median":
                        payload["holdout_initial_relative_l1"]},
        holdout_after={"relative_l1_median":
                       payload["holdout_final_relative_l1"]})
    assert verdict["A_uniformity_convergence"]["status"] == "fail"
    assert verdict["A_uniformity_convergence"]["n_phases_above_target"] == 4
    assert verdict["B_forward_fidelity"]["status"] == "pass"


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 capture 与物理 checkpoint")
def test_a_batch_optimizes_eight_distinct_phases() -> None:
    result = loop.optimize_phase_batch(
        checkpoint=loop.DEFAULT_CHECKPOINT, camera_centre=base.DEFAULT_CENTRE,
        side=base.DEFAULT_SIDE, shape=base.DEFAULT_SHAPE,
        half_span_px=base.DEFAULT_HALF_SPAN, step_px=base.DEFAULT_STEP,
        phases_per_round=8, a_steps=3, a_lr=0.02, a_cap=0.1,
        exposure_ms=0.2, rng_seed=20261215)
    assert len(result["phases"]) == 8
    assert all(np.isfinite(p).all() for p in result["phases"])
    assert len({p["phase_sha256"] for p in result["per_phase"]}) == 8
    assert all(p["cv_monotonic"] and p["cv_final"] <= p["cv_initial"]
               for p in result["per_phase"])
    assert result["mask_core"].any()
    assert result["forward_ckpt_sha256"]


def test_write_phase_batch_reuses_recorder_format(tmp_path: Path) -> None:
    phases = [np.full((8, 8), i * 0.01, dtype=np.float64) for i in range(8)]
    per_phase = [{"phase_sha256": loop._sha256_array(p),
                  "cv_initial": 0.3, "cv_final": 0.25} for p in phases]
    manifest = loop.write_phase_batch(
        root=tmp_path / "a_phases_dir", phases=phases,
        per_phase=per_phase, round_index=0)
    rows = json.loads(manifest.read_text(encoding="utf-8"))["frames"]
    assert len(rows) == 8
    assert {r["role"] for r in rows} == {"a_phase_rad"}
    assert all((tmp_path / "a_phases_dir" / r["path"]).is_file() for r in rows)
    assert all(r["phase_rad_sha256"] == per_phase[i]["phase_sha256"]
               for i, r in enumerate(rows))


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 capture 与物理 checkpoint")
def test_b_holdout_fidelity_on_replayed_capture(tmp_path: Path) -> None:
    replay = tmp_path / "replay_capture"
    base.stage_2_replay_capture(
        dataset=loop.DEFAULT_DATASET, checkpoint=loop.DEFAULT_CHECKPOINT,
        replay_dir=replay, a_phase=np.zeros((128, 128), dtype=np.float64),
        a_meta={"camera_xy": np.zeros((8, 8, 2)),
                "seed_phase": np.zeros((128, 128)),
                "mask_box": np.ones((8, 8), dtype=bool),
                "mask_core": np.ones((8, 8), dtype=bool),
                "exposure_ms": 0.2, "a_lr": 0.02, "a_cap": 0.1},
        serial=None, split="validation", a_backfill_steps=0)
    metrics = loop.holdout_fidelity(
        checkpoint=loop.DEFAULT_CHECKPOINT, replay_capture=replay, span=160)
    assert metrics["n_held_out"] == 12
    assert len(metrics["rows"]) == 12
    assert np.isfinite(metrics["pearson_median"])
    assert 0.0 <= metrics["relative_l1_median"] <= 2.0


def test_live_mode_is_refused_without_device_access(tmp_path: Path) -> None:
    result = loop.run_batch(loop.BatchOptions(
        dataset=loop.DEFAULT_DATASET, checkpoint=loop.DEFAULT_CHECKPOINT,
        out=tmp_path / "refused", mode="live"))
    assert result["status"] == "refused-live-gate"
    assert result["device_touched"] is False
    report = json.loads((tmp_path / "refused" / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "refused-live-gate"
    assert report["device_touched"] is False


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 capture 与物理 checkpoint")
def test_holdout_fidelity_split_sets_are_disjoint(tmp_path: Path) -> None:
    """回放源(train)与评估留出(validation)按 split 行号互斥，不再是 `~train` 补集。"""
    replay = tmp_path / "replay_capture"
    base.stage_2_replay_capture(
        dataset=loop.DEFAULT_DATASET, checkpoint=loop.DEFAULT_CHECKPOINT,
        replay_dir=replay, a_phase=np.zeros((128, 128), dtype=np.float64),
        a_meta={"camera_xy": np.zeros((8, 8, 2)),
                "seed_phase": np.zeros((128, 128)),
                "mask_box": np.ones((8, 8), dtype=bool),
                "mask_core": np.ones((8, 8), dtype=bool),
                "exposure_ms": 0.2, "a_lr": 0.02, "a_cap": 0.1},
        serial=None, split="train", a_backfill_steps=0)
    tr = loop.holdout_fidelity(
        checkpoint=loop.DEFAULT_CHECKPOINT, replay_capture=replay, span=160,
        holdout_split="train")
    va = loop.holdout_fidelity(
        checkpoint=loop.DEFAULT_CHECKPOINT, replay_capture=replay, span=160,
        holdout_split="validation")
    tr_files = {r["file"] for r in tr["rows"]}
    va_files = {r["file"] for r in va["rows"]}
    assert tr["n_held_out"] == 12
    assert va["n_held_out"] == 12
    assert tr_files.isdisjoint(va_files)


def test_run_batch_refuses_nondisjoint_splits(tmp_path: Path) -> None:
    """回放源与评估留出同为 validation 时必须拒绝，防止自评估/数据泄漏。"""
    result = loop.run_batch(loop.BatchOptions(
        dataset=loop.DEFAULT_DATASET, checkpoint=loop.DEFAULT_CHECKPOINT,
        out=tmp_path / "nondisjoint", mode="offline",
        replay_source_split="validation", eval_holdout_split="validation"))
    assert result["status"] == "refused-nondisjoint-split"
    assert result["device_touched"] is False


def test_judge_criteria_reports_disjoint_gate_and_adoption() -> None:
    """judge_criteria 应反映互斥门禁与 B 重拟合采纳/拒绝（不劣化守卫）。"""
    phase = {"cv_monotonic": True, "cv_initial": 0.30, "cv_final": 0.25}
    r = {
        "per_phase": [phase.copy()], "cv_final_mean": 0.25,
        "replay_source_split": "train", "eval_holdout_split": "validation",
        "replay_holdout_disjoint": True, "b_refit_adopted": True,
    }
    ok = loop.judge_criteria(
        rounds=[r],
        holdout_before={"relative_l1_median": 0.60},
        holdout_after={"relative_l1_median": 0.55})
    assert ok["replay_data_validity"]["replay_holdout_disjoint"] is True
    assert ok["replay_data_validity"]["status"] == "pass"
    # B 采纳为真：round 上 b_refit_adopted 反映「留出 L1 不劣化」守卫
    assert ok["replay_data_validity"]["not_worse"] is True

    r_deg = dict(r, b_refit_adopted=False)
    deg = loop.judge_criteria(
        rounds=[r_deg],
        holdout_before={"relative_l1_median": 0.55},
        holdout_after={"relative_l1_median": 0.70})
    assert deg["replay_data_validity"]["status"] == "fail"
    assert deg["replay_data_validity"]["not_worse"] is False
