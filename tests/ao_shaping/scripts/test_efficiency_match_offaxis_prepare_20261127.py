"""``scripts/slm/efficiency_match_offaxis_prepare_20261127.py`` 的离线测试。

只测纯逻辑与自检入口，不写项目、不打开硬件：
- 派生相位在圆盘内严格等于 base+ramp、圆盘外严格等于 base；
- 派生相位数组 SHA256 冻结值与 sidecar 口径一致；
- FFT 互相关位移与几何预测误差 <= 1 px；
- 泄漏门对合成值与真实 flat 实测都给出正确判定；
- 幂等 writer 字节一致不改、内容不同硬失败；
- ``--self-test`` 在干净子进程里退出 0。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = (
    REPO_ROOT
    / "scripts/slm/efficiency_match_offaxis_prepare_20261127.py"
)
DERIVED_SHA256 = (
    "54c87cb0f445d4a186008cd1b707bb03074141b29d7cdd16700733c0f915a2e5"
)
DERIVED_SHA256_P32 = (
    "1211531602f8fb5d44ec2bac60f791c75ae7fa2866c37dfb5083101c36038421"
)


def _load():
    """按路径加载准备脚本模块。"""
    spec = importlib.util.spec_from_file_location(
        "efficiency_match_offaxis_prepare_20261127_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prep = _load()

# 这些用例读 11-23 冻结采集产物 (基相位 / 11-27 flat 泄漏集)，其 SHA 判据
# 不可合成；`scripts/build/stage_test_data.sh` 刻意排除 `debug/`，CI 挂载里没有
# 这份数据。按 docs/ci-environment-contract.md「外部数据必须条件 skip」(gxipy 先例)
# 门控；本脚本自身的 --self-test 仍由 test_cli_self_test_in_clean_process 覆盖,
# 但那条也需要基相位, 故一并门控。纯逻辑用例 (idempotent writers / 阈值契约) 不受影响。
_HAS_BASE = prep.BASE_PHASE_PATH.is_file()
needs_frozen_capture = pytest.mark.skipif(
    not _HAS_BASE,
    reason=f"需冻结采集基相位 {prep.BASE_PHASE_PATH} (data/debug/ 不入库、CI 不 staging)",
)


@needs_frozen_capture
def test_base_domain_crosscheck_matches_frozen_geometry() -> None:
    """基相位非零域是半宽 478 的方形，圆盘外像素只诊断、不改相位。"""
    base = prep.load_base_phase()
    crosscheck = prep.base_domain_crosscheck(base)
    assert crosscheck["nonzero_pixels"] == 915849
    assert crosscheck["inside_disk_pixels"] == 723501
    assert crosscheck["outside_disk_pixels"] == 192348
    assert crosscheck["half_extent_panel_px"] == [478.0, 478.0]
    assert crosscheck["bbox_within_half_span_480"] is True


@needs_frozen_capture
def test_derived_phase_support_and_sha() -> None:
    """圆盘内差等于 ramp，圆盘外差为 0，派生 SHA256 与 sidecar 冻结值一致。"""
    base = prep.load_base_phase()
    mask = prep.support_mask(base.shape)
    ramp = prep.carrier_ramp(base.shape)
    derived = prep.build_derived_phase(base, mask=mask, ramp=ramp)

    assert derived.shape == (1200, 1920)
    assert derived.dtype == np.float32
    assert np.all(np.isfinite(derived))
    inside = np.abs(derived[mask] - base[mask] - ramp[mask])
    outside = np.abs(derived[~mask] - base[~mask])
    assert float(inside.max()) <= 2e-5
    assert float(outside.max()) == 0.0
    assert prep._sha256_array(derived) == DERIVED_SHA256
    assert prep._sha256_array(base) == prep.BASE_SHA256


@needs_frozen_capture
def test_fft_shift_matches_geometry_within_one_px() -> None:
    """FFT 互相关量出的载频位移与 -k_mean/P 误差 <= 1 CCD px。"""
    base = prep.load_base_phase()
    derived = prep.build_derived_phase(base)
    error, measured, expected = prep._fft_shift_error_px(base, derived)
    assert error <= 1.0
    assert abs(expected[1] + prep.K_MEAN / prep.CARRIER_PERIOD_PANEL_PX) < 1e-9
    assert abs(expected[0]) < 1e-12
    assert abs(measured[0]) <= 1.0


def test_leakage_gate_contract_thresholds() -> None:
    """合成值 0.004 通过 / 0.006 拒绝 (纯阈值契约, 不需采集数据)。"""
    prep.require_leakage_gate(0.004)
    try:
        prep.require_leakage_gate(0.006)
    except prep.LeakageGateError:
        pass
    else:
        raise AssertionError("0.006 未被泄漏门拒绝")


@needs_frozen_capture
def test_leakage_gate_contract_and_real_measurement() -> None:
    """真实 flat 实测按同一门拒绝。"""
    leakage = prep.compute_flat_window_leakage()
    assert len(leakage["per_frame"]) == 6
    assert leakage["window_pixels"] == 3782
    assert leakage["threshold"] == 0.005
    assert not leakage["passed"]
    assert leakage["mean_ratio"] > leakage["threshold"]
    assert leakage["max_ratio"] > leakage["threshold"]
    assert leakage["aggregate_ratio"] > leakage["threshold"]
    try:
        prep.require_leakage_gate(
            leakage["mean_ratio"],
            leakage["max_ratio"],
            leakage["aggregate_ratio"],
        )
    except prep.LeakageGateError:
        pass
    else:
        raise AssertionError("真实泄漏值未触发硬门")


def test_idempotent_writers(tmp_path: Path) -> None:
    """字节一致不重写，不同内容硬失败；JSON 复用 created_utc。"""
    target = tmp_path / "artifact.bin"
    assert prep.write_idempotent_bytes(target, b"abc", "bin") == "written"
    assert prep.write_idempotent_bytes(target, b"abc", "bin") == "unchanged"
    try:
        prep.write_idempotent_bytes(target, b"abd", "bin")
    except RuntimeError:
        pass
    else:
        raise AssertionError("不同字节未硬失败")

    payload = {"schema": "x", "value": 1}
    json_path = tmp_path / "meta.json"
    status_a, created_a = prep.write_idempotent_json(
        json_path, payload, "meta"
    )
    status_b, created_b = prep.write_idempotent_json(
        json_path, payload, "meta"
    )
    assert status_a == "written"
    assert status_b == "unchanged"
    assert created_a == created_b
    stored = json.loads(json_path.read_text(encoding="utf-8"))
    assert stored["created_utc"] == created_a
    assert hashlib.sha256(prep._canonical_json(stored)).hexdigest() == (
        hashlib.sha256(json_path.read_bytes()).hexdigest()
    )


@needs_frozen_capture
def test_cli_self_test_in_clean_process() -> None:
    """干净子进程跑 --self-test，验证退出 0 且报告泄漏门拒绝。"""
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--self-test"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["device_modules_loaded"] == []
    assert report["fft_shift_error_px"] <= 1.0
    assert report["flat_window_leakage_passed"] is False
    assert report["leakage_gate"] == 0.005
    assert report["base_sha256"] == prep.BASE_SHA256
    assert report["derived_sha256"] == DERIVED_SHA256


@needs_frozen_capture
def test_period_32_matches_formal_plan() -> None:
    """P=32 周期参数化：独立路径、公式位移、冻结 SHA 与 FFT 复核。"""
    derived_path, sidecar_path, prereg_path = prep.default_paths_for_period(
        32.0
    )
    assert derived_path.name == "shaping_target_offaxis_carrier_P32_20261127.npy"
    assert sidecar_path.name == "shaping_target_offaxis_carrier_P32_20261127.json"
    assert prereg_path.parent.name == "offaxis_20261127_prep_P32"
    assert prereg_path.name == "preregistration.json"
    # P=84 默认仍指向历史冻结路径。
    assert prep.default_paths_for_period(
        prep.CARRIER_PERIOD_PANEL_PX
    ) == (prep.DERIVED_PHASE_PATH, prep.DERIVED_SIDECAR_PATH, prep.PREREG_PATH)

    delta_row, delta_col = prep.delta_rc_for_period(32.0)
    assert delta_row == -prep.K_MEAN / 32.0
    assert delta_col == 0.0

    base = prep.load_base_phase()
    derived = prep.build_derived_phase(base, period=32.0)
    assert prep._sha256_array(derived) == DERIVED_SHA256_P32
    error, measured, expected = prep._fft_shift_error_px(
        base, derived, period=32.0
    )
    assert error <= 1.0
    assert abs(expected[1] - delta_row) < 1e-12
    assert abs(measured[1] - delta_row) <= 1.0


@needs_frozen_capture
def test_period_32_leakage_gate_approves() -> None:
    """P=32 的预测离轴窗泄漏应低于 0.005，且三项口径一致通过。"""
    leakage = prep.compute_flat_window_leakage(period=32.0)
    assert leakage["passed"] is True
    assert leakage["mean_ratio"] <= prep.LEAKAGE_GATE
    assert leakage["max_ratio"] <= prep.LEAKAGE_GATE
    assert leakage["aggregate_ratio"] <= prep.LEAKAGE_GATE
    prep.require_leakage_gate(
        leakage["mean_ratio"],
        leakage["max_ratio"],
        leakage["aggregate_ratio"],
    )


@needs_frozen_capture
def test_prepare_period_32_writes_approved_prereg_idempotently(
    tmp_path: Path,
) -> None:
    """``prepare(period=32)`` 写出 approved 预注册，重跑字节不变、退出 0。"""
    derived = tmp_path / "derived.npy"
    sidecar = tmp_path / "sidecar.json"
    prereg_path = tmp_path / "preregistration.json"

    first = prep.prepare(
        period=32.0,
        derived_path=derived,
        sidecar_path=sidecar,
        prereg_path=prereg_path,
    )
    first_bytes = (
        derived.read_bytes(),
        sidecar.read_bytes(),
        prereg_path.read_bytes(),
    )
    second = prep.prepare(
        period=32.0,
        derived_path=derived,
        sidecar_path=sidecar,
        prereg_path=prereg_path,
    )

    assert first == 0
    assert second == 0
    assert first_bytes == (
        derived.read_bytes(),
        sidecar.read_bytes(),
        prereg_path.read_bytes(),
    )

    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    assert prereg["schema"] == "efficiency-match-offaxis-prereg/v1"
    assert prereg["status"] == "ready_for_capture"
    assert prereg["derived_phase"]["sha256"] == DERIVED_SHA256_P32
    assert prereg["carrier"]["period_panel_px"] == 32.0
    assert prereg["prediction"]["delta_rc"] == [
        -prep.K_MEAN / 32.0,
        0.0,
    ]
    assert prereg["prediction"]["flat_window_leakage"]["passed"] is True
    assert prereg["capture"]["exposure_ms"] == 0.04
    assert prereg["capture"]["matrix"] == "frozen16"
    assert prereg["capture"]["settle_s"] == 0.2
    assert prereg["capture"]["settle_s_basis"] == (
        "Santec SLM 系列稳定时间 ≤200 ms"
    )
    assert prereg["gates"]["s0_background_max"] == 0.005
    assert np.load(derived).shape == (1200, 1920)