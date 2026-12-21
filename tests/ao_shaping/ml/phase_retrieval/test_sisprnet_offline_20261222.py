# -*- coding: utf-8 -*-
"""SiSPRNet 冻结失效离线复核与下轮机上入口的离线测试。

覆盖：严格权重加载与缺层拒绝、256 输入契约、替代式设计元数据、真实迁移
相位盘与 32 级 blaze 几何对照的区分、冻结门禁复算与模式塌缩量化、入口脚本
在门禁未过时拒绝实机且不触碰设备。

全部离线：不打开 SLM / CCD / 激光，不取设备锁，不写采集证据。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]

from ml.phase_retrieval.adapters import SISPRNET_INPUT_GRID, SiSPRNetAdapter
from ml.phase_retrieval.registry import (
    EFFECTIVE_FRCM_MAX,
    EFFECTIVE_MAE_MAX,
    EFFECTIVE_SSIM_MIN,
    sim_verdict,
)

REPRO = ROOT / "data/debug/yan2026_phase_retrieval/repro/phasegan/sisprnet"
HAS_FROZEN = (REPRO / "weights.pth").is_file()


def _load_script(name: str, relative: str):
    path = ROOT / relative
    if not path.is_file():
        pytest.skip(f"脚本不存在：{path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _state_with_missing_key(state: dict) -> dict:
    missing = dict(state)
    missing.pop(next(iter(missing)))
    return missing


def test_sisprnet_checkpoint_loads_strictly_and_rejects_incomplete():
    if not HAS_FROZEN:
        pytest.skip("冻结 SiSPRNet 权重不存在")
    from ml.phase_retrieval.ports.sisprnet_upstream import SiSPRNet

    state = torch.load(REPRO / "weights.pth", map_location="cpu", weights_only=True)
    model = SiSPRNet()
    expected = model.state_dict()
    assert set(expected) == set(state)
    model.load_state_dict(state, strict=True)

    adapter = SiSPRNetAdapter(weights=state, device="cpu")
    loaded = adapter._build().state_dict()
    assert all(torch.equal(loaded[key], model.state_dict()[key]) for key in expected)

    with pytest.raises(ValueError, match="checkpoint"):
        SiSPRNetAdapter(weights=_state_with_missing_key(state), device="cpu")._build()


def test_sisprnet_adapter_rejects_non_256_grids():
    adapter = SiSPRNetAdapter(device="cpu")
    assert adapter._as_nchw(
        np.zeros((SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID), dtype=np.float32),
        torch.device("cpu"),
    ).shape == (1, 1, SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID)

    for shape in [(1944, 2592), (1200, 1920), (221, 221)]:
        arr = np.zeros(shape, dtype=np.float32)
        with pytest.raises(ValueError, match="256x256"):
            adapter._as_nchw(arr, torch.device("cpu"))

    nonfinite = np.full((SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        adapter._as_nchw(nonfinite, torch.device("cpu"))


def test_sisprnet_design_phase_is_marked_surrogate():
    adapter = SiSPRNetAdapter(device="cpu")
    target = np.random.default_rng(0).random((SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID))
    result = adapter.design_phase(target)
    assert result.meta["design_is_surrogate"] is True
    assert result.meta["shaping_quality_claim"] is False
    assert result.meta["input_grid"] == SISPRNET_INPUT_GRID
    assert result.phase.shape == (SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID)


def test_sisprnet_frozen_gate_still_invalid_with_expected_metrics():
    verdict = sim_verdict("sisprnet").to_dict()
    assert verdict["passed"] is False
    assert abs(verdict["mae"] - 0.121235) < 1e-4
    assert abs(verdict["ssim"] - 0.684480) < 1e-4
    assert abs(verdict["frcm"] - 0.864429) < 1e-4
    assert verdict["mae"] > EFFECTIVE_MAE_MAX
    assert verdict["ssim"] < EFFECTIVE_SSIM_MIN
    assert verdict["frcm"] > EFFECTIVE_FRCM_MAX


def test_offline_control_audit_identifies_blaze_geometry_control():
    script = _load_script("sisprnet_offline_20261222", "scripts/phase_retrieval/sisprnet_offline_20261222.py")
    audit = script.control_phase_audit()
    assert audit["all_transfer_frames_share_one_phase"] is True
    assert len(audit["rows"]) == 5
    for row in audit["rows"]:
        assert row["transfer_is_blaze_geometry_control"] is True
        assert row["manifest_self_phase_matches_final"] is True


def test_offline_gate_recompute_matches_frozen_summary():
    script = _load_script("sisprnet_offline_20261222", "scripts/phase_retrieval/sisprnet_offline_20261222.py")
    result = script.gate_recompute()
    assert result["recompute_matches_summary"] is True
    assert result["per_sample_matches_arrays"] is True
    assert result["verdict"]["passed"] is False


def test_offline_collapse_diagnostics_quantifies_squashed_phase():
    script = _load_script("sisprnet_offline_20261222", "scripts/phase_retrieval/sisprnet_offline_20261222.py")
    collapse = script.collapse_diagnostics()
    assert collapse["prediction_span_rad"] < 0.75
    assert collapse["span_ratio"] < 0.5


def test_bench_entry_device_mode_refuses_without_gate():
    script = _load_script("sisprnet_bench_next_20261222", "scripts/phase_retrieval/sisprnet_bench_next_20261222.py")
    exit_code = script.main(["device", "--device", "--device-released"])
    assert exit_code == 2


def test_bench_entry_gray_encoding_and_stop_conditions():
    script = _load_script("sisprnet_bench_next_20261222", "scripts/phase_retrieval/sisprnet_bench_next_20261222.py")
    panel = np.array([-2.0 * np.pi, 0.0, 1.0 * np.pi, 3.0 * np.pi], dtype=np.float64)
    gray = script._gray993(panel)
    assert gray.dtype == np.uint16
    assert list(gray) == [1, 0, 496, 496]
    resized = script._adaptive_resize(np.zeros((221, 221), dtype=np.float32), 256)
    assert resized.shape == (256, 256)
    config = script.default_config()
    assert config["frozen_gate"]["passed"] is False
    assert any("冻结门禁" in item for item in config["device_preconditions"])
    assert config["design_semantics"]["shaping_quality_claim"] is False
    assert script.main(["dry-run"]) == 0
