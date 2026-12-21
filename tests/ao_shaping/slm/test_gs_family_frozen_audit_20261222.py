"""传统 GS 相位恢复族冻结三指标离线审计的单元测试。

全部纯离线：只读已落盘数据或合成数组，不触碰设备、不申请采集锁。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.slm.gs_family_frozen_audit_20261222 import (  # noqa: E402
    AUTHORITATIVE_METRIC_SOURCE,
    FROZEN_KEYS,
    VERDICT_KEYS,
    calibrate,
    dry_run,
    gs_audit,
    simulate,
)


def test_calibrate_reproduces_transfer_final_golden(tmp_path: Path) -> None:
    """真实 transfer final 相位盘与配对帧的复算须逐位复现审计黄金值。"""
    result = calibrate(tmp_path)
    assert result["pass"] is True
    assert result["max_abs_error"] <= 1e-9
    assert AUTHORITATIVE_METRIC_SOURCE in result["authoritative_metric_source"]

    for shape in ("cross", "star"):
        plate = result["phase_plates"][shape]
        # 对照基准必须是 transfer shaping final，不得用 blaze 或几何对照冒充。
        assert plate["transfer_equals_final"] is True
        assert plate["manifest_sha256_match"] is True
        assert plate["shape"] == [1200, 1920]
        assert set(result["shapes"][shape]["recomputed"]) == set(VERDICT_KEYS)
        assert result["shapes"][shape]["pass"] is True
    assert (tmp_path / "calibration.json").exists()


def test_gs_audit_reports_insufficient_not_fake_verdict(tmp_path: Path) -> None:
    """GS 实测批次缺冻结分母时只报证据缺口，不给伪判定。"""
    result = gs_audit(tmp_path)
    assert result["verdict"] == "insufficient"
    assert result["captures"]
    for entry in result["captures"]:
        assert entry["frozen_verdict"] is None
        assert "frozen_denominators" in entry["missing_for_frozen_verdict"]
        assert "flat_frame" in entry["missing_for_frozen_verdict"]
        assert entry["phase_sha256"]
    assert (tmp_path / "gs_audit.json").exists()


def test_dry_run_default_never_executes(tmp_path: Path) -> None:
    """默认 dry-run 不执行、不申请锁，且列出上机前置门禁与自动停止条件。"""
    result = dry_run(tmp_path)
    assert result["status"] == "DRY_RUN"
    assert result["execute"] is False
    assert result["commands"]
    assert result["preflight_gates"]
    assert result["auto_stop_conditions"]
    assert len(result["blockers"]) >= 1


def test_dry_run_execute_requires_explicit_confirmation(tmp_path: Path) -> None:
    """显式 --execute 时，缺 --confirm RUN 或 --device-release 必须 BLOCKED。"""
    result = dry_run(tmp_path, execute=True, device_release=False, confirm="")
    assert result["status"] == "BLOCKED"
    assert any("--confirm RUN" in b for b in result["blockers"])
    assert any("--device-release" in b for b in result["blockers"])


def test_calibrate_rejects_frozen_denominator_missing_keys(tmp_path: Path) -> None:
    """冻结分母缺键必须报错，不得猜测或用其他批次分母替代。"""
    from scripts.slm.gs_family_frozen_audit_20261222 import _load_frozen

    with pytest.raises(KeyError, match="冻结分母缺键"):
        _load_frozen({"frozen_denominators": {"total_energy": 1.0}})
    assert len(FROZEN_KEYS) == 5


def test_simulate_runs_full_metric_chain_without_hardware(tmp_path: Path) -> None:
    """模拟设备测试须走完整冻结三指标链路，且诊断列独立并列。"""
    result = simulate(tmp_path)
    assert result["pass"] is True
    assert result["mode"] == "simulated_device_no_hardware_access"
    for shape in ("cross", "star"):
        entry = result["shapes"][shape]
        assert entry["saturated_px"] == 0
        assert entry["zero_order_drift_ok"] is True
        assert set(entry["verdict"]) == set(VERDICT_KEYS)
        assert "ee_roi_dark_estimated" in entry["diagnosis_parallel"]
        assert "ee_roi_dark_estimated" not in entry["verdict"]
    assert (tmp_path / "simulation.json").exists()


def test_calibration_output_is_json_serializable(tmp_path: Path) -> None:
    """审计产物须为可解析的 UTF-8 JSON，且不带诊断列混入冻结三指标。"""
    calibrate(tmp_path)
    data = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert data["frozen_criteria"].startswith("EE_ROI↑")
    for shape in ("cross", "star"):
        assert set(data["shapes"][shape]["recomputed"]) == set(VERDICT_KEYS)
        assert "diagnosis" not in data["shapes"][shape]["recomputed"]
        assert np.isfinite(data["shapes"][shape]["recomputed"]["ee_roi"])
