# -*- coding: utf-8 -*-
"""离线同光路前向模型验证脚本的接线与纯函数测试。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.slm import forward_model_validation_20261228 as VAL
from scripts.slm.target_phase_inversion_bench_capture_20261211 import _group_metrics


@pytest.fixture(scope="module")
def baseline():
    return VAL.load_frozen_baseline("cross")


def test_fit_affine_nuisance_recovers_scale_offset() -> None:
    rng = np.random.default_rng(0)
    pred = rng.normal(size=(4, 4))
    scale, offset = 3.0, -1.5
    meas = [scale * pred + offset]
    out = VAL.fit_affine_nuisance(pred, meas)
    assert out["scale"] == pytest.approx(scale, abs=1e-9)
    assert out["offset"] == pytest.approx(offset, abs=1e-9)


def test_sampled_metrics_matches_frozen_group_metrics(baseline) -> None:
    from scripts.slm.mil_transfer_frozen_gate_20261222 import FROZEN_CAPTURE, PLATES_DIR

    import numpy as np

    frame = np.load(FROZEN_CAPTURE / "cross_transfer_000.npy")
    xy = baseline.camera_xy
    sampled = VAL._sample_window(frame, xy)
    frozen = json.loads(
        VAL.FROZEN_ANALYSIS_JSON.read_text(encoding="utf-8")
    )["frozen_denominators"]
    gm = _group_metrics(frame, xy, baseline.objective, frozen, "cross")
    sm = VAL.sampled_metrics(sampled, baseline.objective, frozen, "cross")
    assert sm["ee_roi"] == pytest.approx(float(gm["ee_roi"]), abs=1e-12)
    assert sm["cv"] == pytest.approx(float(gm["cv"]), abs=1e-12)
    assert sm["target_pearson"] == pytest.approx(float(gm["target_pearson"]), abs=1e-12)


def test_plate_provenance_checks_hashes() -> None:
    _, prov = VAL.plate_provenance("cross")
    assert prov["gray_sha256_matches"] is True
    assert prov["phase_rad_wraps_to_frozen_gray"] is True
    assert prov["phase_path_exists"] is False


def test_run_validation_writes_evidence(tmp_path: Path) -> None:
    result = VAL.run_validation(tmp_path / "out", device="cpu", anchor_frames=2)
    assert (tmp_path / "out" / "validation.json").exists()
    assert (tmp_path / "out" / "README.md").exists()
    assert result["device_touched"] is False
    assert result["frames_sha_verified"] is True
    assert set(result["variants"]) == {"bench_gate_psf", "plate_generation"}
    saved = json.loads((tmp_path / "out" / "validation.json").read_text(encoding="utf-8"))
    assert saved["device_touched"] is False
    assert saved["checkpoint"]["matches_plate_generation"] is False
