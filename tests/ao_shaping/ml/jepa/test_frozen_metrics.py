"""冻结三指标适配层的离线单测：口径唯一、坐标语义、诊断不翻案。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "src") not in sys.path:  # pragma: no cover - pytest 从根目录运行时
    sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective, image_metrics
from ml.jepa.bench.frozen_metrics import (
    CORE_CV_MAX,
    EE_ROI_MIN,
    PEARSON_MIN,
    compute_frozen_three,
    diagnostic_pedestal,
    diagnostic_subtracted_three,
    frozen_verdict,
    native_beam_terms,
    sample_window_ccd,
)

LIVE = ROOT / "data/debug/target_phase_offzero_20261211/live"
PHASES = ROOT / "data/debug/target_phase_offzero_20261211/phases"


def _real_inputs() -> tuple[np.ndarray, np.ndarray, ShapeObjective, dict]:
    manifest = json.loads((LIVE / "capture_manifest.json").read_text(encoding="utf-8"))
    frame = np.asarray(np.load(LIVE / "plan/cross_transfer_frame.npy"), dtype=np.float64)
    camera_xy = np.asarray(np.load(PHASES / "camera_xy.npy"), dtype=np.float64)
    target = np.asarray(np.load(PHASES / "target_cross.npy"), dtype=np.float32)
    return frame, camera_xy, ShapeObjective(target), manifest["frozen_denominators"]


def test_ccd_bilinear_sampling_reproduces_archived_frozen_numbers() -> None:
    """CCD 浮点 xy 双线性采样必须复现存档复核的三项数值。"""
    frame, camera_xy, objective, frozen = _real_inputs()
    sampled = sample_window_ccd(frame, camera_xy)
    assert sampled.shape == camera_xy.shape[:2]
    metrics = compute_frozen_three(sampled, objective, frozen, "cross")
    archived = json.loads((LIVE / "audit.json").read_text(encoding="utf-8"))["recomputed"]["cross"]["transfer"]
    assert metrics["ee_roi"] == pytest.approx(archived["ee_roi"], abs=1e-9)
    assert metrics["core_cv"] == pytest.approx(archived["cv"], abs=1e-9)
    assert metrics["target_pearson"] == pytest.approx(archived["target_pearson"], abs=1e-9)
    assert metrics["frozen_ee_denominator"] == float(frozen["total_energy"])
    assert metrics["frozen_cv_denominator"] == float(frozen["flat_core_mean_by_shape"]["cross"])
    assert metrics["window_ee_denominator"] != metrics["frozen_ee_denominator"]


def test_frozen_gate_is_joint_and_thresholds_are_not_relaxed() -> None:
    assert (EE_ROI_MIN, CORE_CV_MAX, PEARSON_MIN) == (0.5, 1.5, 0.5)
    base = {"ee_roi": 0.8, "core_cv": 0.4, "target_pearson": 0.9}
    assert frozen_verdict(base)["joint_pass"] is True
    for key in ("ee_roi", "core_cv", "target_pearson"):
        broken = dict(base)
        broken[key] = 0.0 if key != "core_cv" else 9.0
        verdict = frozen_verdict(broken)
        assert verdict["joint_pass"] is False
        assert sum([verdict["ee_roi_pass"], verdict["core_cv_pass"], verdict["target_pearson_pass"]]) == 2
    assert frozen_verdict(base)["thresholds"] == {
        "ee_roi_min": 0.5,
        "core_cv_max": 1.5,
        "pearson_min": 0.5,
    }


def test_pedestal_and_zero_order_diagnostics_never_change_verdict() -> None:
    frame, camera_xy, objective, frozen = _real_inputs()
    sampled = sample_window_ccd(frame, camera_xy)
    frozen_row = compute_frozen_three(sampled, objective, frozen, "cross")
    pedestal = diagnostic_pedestal(frame, border_px=128)
    diagnostic = diagnostic_subtracted_three(sampled, objective, frozen, "cross", pedestal)
    assert diagnostic["scope"] == "diagnostic_only; never used for frozen verdict"
    assert diagnostic["ee_roi_pedestal_subtracted"] != frozen_row["ee_roi"]
    verdict = frozen_verdict(frozen_row)
    assert verdict["scope"] == "frozen_only; diagnostics excluded"
    assert verdict["joint_pass"] is False  # 真实 transfer 参考帧 EE_ROI 未过冻结阈值


def test_native_terms_are_window_relative_not_frozen_denominators() -> None:
    frame, camera_xy, objective, frozen = _real_inputs()
    sampled = sample_window_ccd(frame, camera_xy)
    native = native_beam_terms(sampled, objective)
    frozen_row = compute_frozen_three(sampled, objective, frozen, "cross")
    # 同一窗口内 Pearson 相关系数一致，但 EE 的分母不同：native 用窗口总能量，
    # frozen 用采集前冻结的全帧总能量；两者不可互换。
    assert native["native_correlation"] == pytest.approx(frozen_row["target_pearson"], abs=1e-9)
    window_ee = image_metrics(sampled, objective)["ee_roi"]
    assert native["native_efficiency"] == pytest.approx(window_ee, abs=1e-9)
    assert native["native_efficiency"] != pytest.approx(frozen_row["ee_roi"], abs=1e-3)
    assert "not a substitute" in native["scope"]


def test_rejects_fractional_xy_outside_frame() -> None:
    frame = np.ones((4, 4), dtype=np.float64)
    xy = np.zeros((2, 2, 2), dtype=np.float64)
    xy[..., 0] = 2.9
    xy[..., 1] = 2.9
    assert sample_window_ccd(frame, xy).shape == (2, 2)
    xy[0, 0, 0] = 2.5
    xy[0, 0, 1] = -0.1
    with pytest.raises(ValueError, match="越出帧范围"):
        sample_window_ccd(frame, xy)
