"""牛顿–拉夫逊相位拟合离线复核与免设备入口的定向测试。"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase_retrieval import newton_raphson_offline_20261222 as entry  # noqa: E402


def test_calibrate_reproduces_transfer_final_golden(tmp_path: Path) -> None:
    """真实迁移整形终稿的冻结三项复算必须与审计黄金值逐位一致。"""
    result = entry.calibrate(tmp_path)
    assert result["pass"] is True
    assert result["max_abs_error"] <= entry.TOL
    for shape in entry.SHAPES:
        plate = result["phase_plates"][shape]
        assert plate["transfer_equals_final"] is True
        assert plate["manifest_sha256_match"] is True
        assert plate["shape"] == [1200, 1920]
        assert result["shapes"][shape]["pass"] is True
    assert result["shapes"]["cross"]["recomputed"]["ee_roi"] == pytest.approx(
        0.0024209021260991693, abs=entry.TOL
    )
    assert result["shapes"]["star"]["recomputed"]["target_pearson"] == pytest.approx(
        0.6362266336903577, abs=entry.TOL
    )


def test_frozen_gate_recomputed_from_sealed_prediction() -> None:
    """从封存预测与封存真值独立复算冻结仿真门，与登记表一致并判 NO-GO。"""
    gate = entry._recompute_gate()
    assert gate["n_samples"] == 100
    assert gate["evidence_consistent"] is True
    assert max(gate["max_abs_drift"].values()) <= entry.TOL
    assert gate["per_metric_pass"] == {"mae": False, "ssim": False, "frcm": True}
    assert gate["registry_agrees"] is True
    assert gate["frozen_gate_pass"] is False
    assert gate["decision"] == "NO-GO"


def test_implementation_audit_flags_offline_extension() -> None:
    """上游仅 InShaPe 全 Hessian，本实现为离线近似扩展，设计盘幅度极低。"""
    impl = entry._implementation_audit()
    assert impl["upstream"]["inshape_only"] is True
    assert impl["upstream"]["full_hessian"] is True
    assert impl["adapter"]["mse_loss"] is True
    assert impl["adapter"]["directional_curvature"] is True
    assert impl["adapter"]["extension_label"] is True
    assert impl["runtime"]["deterministic"] is True
    assert impl["runtime"]["weights_loaded"] is False
    assert impl["runtime"]["shaping_quality_claim"] == "none"
    assert impl["design_amplitude"]["ratio"] < 0.01


def test_capture_hash_gate_blocks_13_of_20() -> None:
    """20 帧计划仅留存 13 帧，哈希门按不足额阻断而非部分通过。"""
    capture = entry._capture_hash_gate()
    assert capture["status"] == "blocked"
    assert capture["decision"] == "NO-GO"
    assert capture["planned_frame_count"] == 20
    assert capture["retained_frame_count"] == 13
    assert capture["hash_verified"] == 13
    assert capture["hash_failed"] == 0


def test_candidate_plate_gate_requires_frozen_geometry() -> None:
    """牛顿侧无冻结几何相位盘与配对实测帧时只报证据缺口。"""
    candidate = entry._candidate_plate_gate()
    assert candidate["status"] == "insufficient"
    assert candidate["decision"] == "NO-GO"
    assert candidate["candidate_phase_plates"] == []
    assert candidate["candidate_frames"] == []


def test_dry_run_auto_stops_before_device(tmp_path: Path) -> None:
    """预门禁失败即阻断，显式执行开关也不能绕过设备前自动停止。"""
    result = entry.dry_run(tmp_path)
    assert result["status"] == "BLOCKED"
    assert result["mode"] == "dry_run_only_no_device_access"
    assert result["decision"] == "NO-GO"
    assert result["gates"]["frozen_simulation_gate"] == "NO-GO"
    assert result["gates"]["real_transfer_calibration"] == "GO"
    assert result["gates"]["capture_hash_gate"] == "NO-GO"
    assert result["gates"]["candidate_plate"] == "NO-GO"
    assert set(result["blockers"]) == {
        "frozen_simulation_gate",
        "capture_hash_gate",
        "candidate_plate",
    }

    forced = entry.dry_run(
        tmp_path, execute=True, device_release=True, confirm="RUN"
    )
    assert forced["status"] == "BLOCKED"
    assert forced["decision"] == "NO-GO"


def test_simulate_recomputes_frozen_triplet_without_hardware(tmp_path: Path) -> None:
    """模拟设备只读已落盘实测帧，验证复算链路与分母缺失拒绝。"""
    result = entry.simulate(tmp_path)
    assert result["pass"] is True
    assert result["mode"] == "simulated_device_no_hardware_access"
    assert result["missing_frozen_denominator_rejected"] is True
    for shape in entry.SHAPES:
        assert result["shapes"][shape]["golden_match"] is True
        assert result["shapes"][shape]["plate_is_transfer_final"] is True


def test_entry_source_has_no_device_import() -> None:
    """静态检查入口源码不导入设备 SDK、不申请采集锁。"""
    tree = ast.parse(entry.__file__ and Path(entry.__file__).read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    forbidden = ("daheng", "pyvisa", "serial", "DeviceLock", "slm_driver", "camera")
    assert not any(
        any(token.lower() in mod.lower() for token in forbidden) for mod in modules
    )
    source = Path(entry.__file__).read_text(encoding="utf-8")
    assert "DeviceLock" not in source
