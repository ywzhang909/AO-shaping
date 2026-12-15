"""离线单样本/少样本适配车道（2026-12-15）门禁单测。

覆盖：形状族防泄漏、冻结联合判据、曝光外推、相位盘读取、CLI 产物与事实分离。
本测试不触碰硬件。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

from target_phase_single_sample_20261215 import (  # noqa: E402
    CAPTURE_EXPOSURE_MS,
    FOLDS,
    capture_nuisance,
    check_split,
    nuisance_from_v4,
    plate_phase,
    run,
    win,
)
V4 = ROOT / "data/debug/target_phase_net_machine_20261214/comparison_v4"


def test_split_check_rejects_same_shape_adapt_and_eval() -> None:
    report = check_split(FOLDS)
    assert report["within_fold_adapt_eval_overlap"] == []
    assert report["train_holdout_overlap"] == []
    assert report["pixel_random_split"] is False
    assert report["test_shape_tuning"] is False
    with pytest.raises(ValueError, match="形状族泄漏"):
        check_split((("cross", ("cross", "triangle")),))


def test_win_rule_is_strict() -> None:
    base = {"ee_roi": 0.1, "core_cv": 0.2, "target_pearson": 0.3}
    assert win(dict(base), dict(base)) is False
    better = {"ee_roi": 0.11, "core_cv": 0.1, "target_pearson": 0.31}
    assert win(better, base) is True
    worse_cv = {"ee_roi": 0.11, "core_cv": 0.3, "target_pearson": 0.31}
    assert win(worse_cv, base) is False


def test_capture_nuisance_scales_count_terms_only() -> None:
    nu = nuisance_from_v4(V4 / "network_plates_v4")
    nu12 = capture_nuisance(nu)
    factor = CAPTURE_EXPOSURE_MS / nu.exposure_ms
    assert nu12.exposure_ms == pytest.approx(CAPTURE_EXPOSURE_MS)
    assert nu12.pedestal == pytest.approx(nu.pedestal * factor)
    assert nu12.zero_amp == pytest.approx(nu.zero_amp * factor)
    assert nu12.defocus_rad == pytest.approx(nu.defocus_rad)


def test_plate_phase_reads_v4_or_returns_none() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    phase = plate_phase("cross", "net", device)
    assert phase is not None and tuple(phase.shape) == (240, 240)
    assert plate_phase("triangle", "transfer", device) is None


def test_cli_writes_model_space_and_hardware_facts(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    code = run(__import__("argparse").Namespace(
        device=device, out=str(tmp_path), fine_tune_steps=1, fine_tune_lr=2e-5,
        fine_tune_samples=1, tto_steps=1, tto_lr=0.08, refit_steps=0,
        export_plates=False))
    assert code == 0
    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((tmp_path / "model_space_metrics.json").read_text(encoding="utf-8"))
    hw = json.loads((tmp_path / "hardware_facts_v4.json").read_text(encoding="utf-8"))
    assert cfg["split"]["within_fold_adapt_eval_overlap"] == []
    assert cfg["split"]["pixel_random_split"] is False
    assert cfg["code_sha256"] and cfg["checkpoint_sha256"]
    assert [c["shape"] for c in metrics["cases"]] == ["star", "triangle", "cross", "triangle"]
    for case in metrics["cases"]:
        assert {"r3_zero", "r3_finetune", "r3_zero_tto", "r3_finetune_tto"} <= set(
            case["metrics"])
        for row in case["metrics"].values():
            assert {"ee_roi", "core_cv", "target_pearson"} <= set(row)
    assert hw["group_joint_win"] == {"net": False, "net_tto": False}
    assert hw["instance_joint_wins"]["net"]["joint_wins"] == 0
    assert hw["instance_joint_wins"]["net_tto"]["joint_wins"] == 0
    assert (tmp_path / "device_validation_protocol.md").exists()
    assert ((tmp_path / "no_phase_plates.json").exists()
            or (tmp_path / "phase_plates" / "manifest.json").exists())
