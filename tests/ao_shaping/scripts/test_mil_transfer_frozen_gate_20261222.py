# -*- coding: utf-8 -*-
"""离线门禁：单模型在环入口的冻结三指标接线、前置门禁与自动停止条件。

全部测试只读冻结产物 / 原始相位盘，不打开设备、不加采集锁、不写仓库内文件。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.slm import mil_transfer_frozen_gate_20261222 as GATE
from scripts.slm.target_phase_inversion_bench_capture_20261211 import _group_metrics


@pytest.fixture(scope="module")
def config() -> GATE.FrozenGateConfig:
    return GATE.build_config("star")


def test_build_config_aligns_frozen_geometry(config: GATE.FrozenGateConfig) -> None:
    assert config.shape == "star"
    assert config.centre_xy == pytest.approx((1654.8, 1107.1), abs=1e-6)
    assert config.side_px == pytest.approx(600.0)
    assert config.span == 400
    assert config.exposure_ms == pytest.approx(1.2)
    assert config.auto_expose is False
    assert config.baseline.camera_xy.shape == (401, 401, 2)
    assert config.baseline.frozen["total_energy"] == pytest.approx(4168554054.5454545)
    assert config.baseline.reference_medians["ee_roi"] == pytest.approx(7.403081403334484e-05)


def test_frozen_target_mask_matches_offzero_plate(config: GATE.FrozenGateConfig) -> None:
    from ao_shaping.algorithm.signal_processing.multishape_objective import target_at

    generated = target_at(config.baseline.camera_xy, "star", config.centre_xy, config.side_px)
    stored = np.load(GATE.PLATES_DIR / "target_star.npy")
    assert np.array_equal(generated, stored)


def test_mil_cli_args_carry_frozen_geometry(config: GATE.FrozenGateConfig) -> None:
    args = config.mil_cli_args(Path("OUT"))
    assert "--centre-x" in args and args[args.index("--centre-x") + 1] == "1654.800000"
    assert "--side" in args and args[args.index("--side") + 1] == "600.000000"
    assert "--span" in args and args[args.index("--span") + 1] == "400"
    assert "--exposure-ms" in args and args[args.index("--exposure-ms") + 1] == "1.200000"
    assert "--no-auto-expose" in args
    assert "--max-consecutive-duplicate-candidates" in args


def test_recorder_uses_frozen_denominators(config: GATE.FrozenGateConfig) -> None:
    frame = np.zeros((1944, 2592), dtype=np.float64)
    frame[100, 100] = 1000.0

    from types import SimpleNamespace

    class _Bench:
        def open(self) -> None:
            return None

        def describe(self) -> dict[str, Any]:
            return {}

        def apply_phase(self, phase: np.ndarray, *, purpose: str = "candidate") -> str:
            return "p"

        def capture(self, *, purpose: str = "candidate") -> Any:
            return SimpleNamespace(frame=frame, frame_id=7, exposure_ms=1.2)

        def close(self) -> None:
            return None

    recorder = GATE.FrozenMetricRecorder(_Bench(), config)
    recorder.apply_phase(np.zeros((4, 4)), purpose="candidate")
    captured = recorder.capture(purpose="candidate")
    assert captured.frame_id == 7
    assert len(recorder.records) == 1
    record = recorder.records[0]
    expected = _group_metrics(
        frame, config.baseline.camera_xy, config.baseline.objective,
        config.baseline.frozen, config.shape,
    )
    assert record.metrics["ee_roi"] == pytest.approx(expected["ee_roi"], rel=1e-12)
    assert record.metrics["cv"] == pytest.approx(expected["cv"], rel=1e-12)
    assert record.metrics["target_pearson"] == pytest.approx(expected["target_pearson"], rel=1e-12)
    # 目标掩膜远离 (100,100) 的单像素，冻结采样窗内能量为 0 → EE_ROI 必须为 0
    assert record.metrics["ee_roi"] == pytest.approx(0.0)
    assert "扣台基/扣零级未参与判定" in record.note


def test_joint_win_requires_all_three_directions() -> None:
    ref = {"ee_roi": 0.001, "cv": 0.5, "target_pearson": 0.1}
    ok, flags = GATE.joint_win({"ee_roi": 0.002, "cv": 0.4, "target_pearson": 0.2}, ref)
    assert ok and all(flags.values())
    ok, flags = GATE.joint_win({"ee_roi": 0.002, "cv": 0.4, "target_pearson": 0.05}, ref)
    assert not ok and flags["target_pearson"] is False
    ok, _ = GATE.joint_win({"ee_roi": 0.002, "cv": float("nan"), "target_pearson": 0.2}, ref)
    assert not ok
    ok, _ = GATE.joint_win({"ee_roi": 0.002, "cv": 0.4}, ref)
    assert not ok


def test_evaluate_stop_conditions(config: GATE.FrozenGateConfig) -> None:
    assert not GATE.evaluate_stop([], config).stop
    dup = [{"note": "重复候选，不下发", "gate_ok": True, "measured_score": 2.0}] * 3
    assert GATE.evaluate_stop(dup, config).reason == "连续重复候选"
    gate = [{"gate_ok": False, "decision": "gate_fail"}] * 3
    assert GATE.evaluate_stop(gate, config).reason == "连续门禁失败"
    stale = [{"gate_ok": True, "measured_score": 1.0}] * 7
    assert GATE.evaluate_stop(stale, config).reason == "连续无改进轮数达标"
    full = [{"gate_ok": True, "measured_score": float(i)} for i in range(10)]
    assert GATE.evaluate_stop(full, config).reason == "达到最大轮数"


def test_preflight_refuses_nonempty_session(config: GATE.FrozenGateConfig, tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    assert GATE.preflight(config, tmp_path, execute=False) == "会话输出目录非空，拒绝覆盖既有证据"
    assert GATE.preflight(config, tmp_path / "fresh", execute=False) is None


def test_dry_run_writes_evidence_without_device(
    config: GATE.FrozenGateConfig, tmp_path: Path
) -> None:
    out = tmp_path / "dry"
    verdict = GATE.run_dry_run(config, out)
    assert verdict["verdict"] in ("GO", "NO-GO")
    assert verdict["total_frames"] == config.max_rounds + 1
    assert set(verdict["reference"]["medians"]) == set(GATE.FROZEN_METRIC_KEYS)
    assert verdict["diagnostic_only"]["thresholds"]["ee_roi_min"] == 0.5
    assert (out / "config.json").is_file()
    assert (out / "verdict.json").is_file()
    assert (out / "checklist.json").is_file()
    assert verdict["device_touched"] is False
    checklist = json.loads((out / "checklist.json").read_text(encoding="utf-8"))
    assert checklist["device_touched"] is False
    rows = (out / "frozen_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == config.max_rounds + 1
    assert json.loads(rows[0])["purpose"] == "baseline"


def test_build_checklist_matches_frozen_baseline(config: GATE.FrozenGateConfig) -> None:
    checklist = GATE.build_checklist(config)
    assert checklist["schema"] == GATE.SCHEMA_CHECKLIST
    assert checklist["device_touched"] is False
    target = checklist["target"]
    assert target["shape"] == config.shape
    assert target["centre_xy"] == list(config.centre_xy)
    assert target["side_px"] == config.side_px
    assert target["software_window_covers_target"] is True
    assert target["zero_disc_target_box_overlap"] is False
    assert target["target_mask_matches_generated"] is True
    exposure = checklist["exposure"]
    assert exposure["matches_frozen_capture"] is True
    assert exposure["auto_expose"] is False
    assert exposure["flat_extrapolation_factor"] == pytest.approx(54.54545454545455)
    grid = checklist["roi_sampling_grid"]
    assert grid["camera_xy_shape_hw"] == list(config.baseline.camera_xy.shape[:2])
    assert grid["span_half_px"] == config.span
    assert grid["zero_order_centre_xy"] == list(
        config.baseline.geometry["zero_order_centre_xy"]
    )
    metrics = checklist["metrics"]
    assert metrics["frozen_metric_keys"] == list(GATE.FROZEN_METRIC_KEYS)
    assert metrics["thresholds_diagnostic_only"] == GATE.FROZEN_THRESHOLDS
    assert metrics["reference_medians_transfer"] == config.baseline.reference_medians


def test_execute_is_refused_offline(tmp_path: Path) -> None:
    assert GATE.main(["--out", str(tmp_path / "x"), "--execute"]) == 2
