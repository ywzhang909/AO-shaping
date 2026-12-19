"""v5 草案离线校验脚本的轻量单元测试（纯离线，不占设备、不做拟合）。

覆盖：v5 判定封装避开 ``evaluate_v4['passed']`` 缺陷、X 前 40 点稳定性比、
单会话剖面与合并剖面切片的一致性。耗时的原始帧重建与合成重放由独立脚本执行。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts/slm/pupil_knife_v5_offline_test_20261220.py"
GAP_DIR = ROOT / "data/debug/pupil_knife_v4_resume_gap_20261219"


def _load_script():
    spec = importlib.util.spec_from_file_location("pupil_knife_v5_offline_test_20261220", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


v5test = _load_script()


def _stub_evaluator(design_pass: bool, fails: list[str]):
    def evaluator(_wx, _wy, **_kwargs):
        return {
            "design_pass": design_pass,
            "criteria_judged": True,
            "passed": False,  # 冻结 evaluate_v4 的已知缺陷
            "verdict": "OFFLINE_CONSISTENT_V2" if not fails else "UNCONVERGED_V2",
            "v2": {"fails": fails, "passes": {"V1": not bool(fails)}},
        }

    return evaluator


def test_evaluate_v5_uses_v2_fails_not_v4_passed():
    passed = v5test.evaluate_v5([], [], evaluator=_stub_evaluator(True, []))
    assert passed["v4_passed_raw"] is False
    assert passed["v5_v2_fails"] == []
    assert passed["v5_criteria_pass"] is True

    failed_v5 = v5test.evaluate_v5([], [], evaluator=_stub_evaluator(True, ["V5"]))
    assert failed_v5["v5_criteria_pass"] is False
    assert failed_v5["v5_v2_fails"] == ["V5"]

    no_design = v5test.evaluate_v5([], [], evaluator=_stub_evaluator(False, []))
    assert no_design["v5_criteria_pass"] is False


def test_evaluate_v5_requires_judged_criteria():
    def evaluator(_wx, _wy, **_kwargs):
        return {"design_pass": True, "criteria_judged": False, "passed": False, "v2": {"fails": []}}

    assert v5test.evaluate_v5([], [], evaluator=evaluator)["v5_criteria_pass"] is False


def test_stability_ratio_median_definition():
    profile = np.array([10.0, 12.0, 100.0, 5.0, 6.0, 8.0, 9.0])
    assert v5test.stability_ratio(profile, (0, 1), (3, 6)) == pytest.approx(11.0 / 7.0)


def test_saved_profiles_stability_ratios():
    new = json.loads((GAP_DIR / "device_20261219T074425Z/pupil_knife_v4_profiles.json").read_text(encoding="utf-8"))
    merged = json.loads((GAP_DIR / "merged_full_sequence_profiles.json").read_text(encoding="utf-8"))
    h = str(v5test.STABILITY_H)
    old_x = np.asarray(merged["x_profiles"][h][:192], dtype=np.float64)
    new_y = np.asarray(new["y_profiles"][h], dtype=np.float64)
    new_x_tail = np.asarray(new["x_profiles"][h], dtype=np.float64)
    assert v5test.stability_ratio(old_x, (0, 39), (40, 87)) == pytest.approx(2.612, abs=0.02)
    assert v5test.stability_ratio(new_y, (0, 39), (40, 87)) == pytest.approx(1.054, abs=0.02)
    assert v5test.stability_ratio(new_x_tail, (0, 39), (40, 50)) == pytest.approx(0.997, abs=0.02)
    assert v5test.stability_ratio(old_x, (0, 39), (40, 87)) > v5test.STABILITY_THRESHOLD
    assert v5test.stability_ratio(new_y, (0, 39), (40, 87)) <= v5test.STABILITY_THRESHOLD


def test_single_session_profiles_match_merged_slices():
    new = json.loads((GAP_DIR / "device_20261219T074425Z/pupil_knife_v4_profiles.json").read_text(encoding="utf-8"))
    merged = json.loads((GAP_DIR / "merged_full_sequence_profiles.json").read_text(encoding="utf-8"))
    for h in ("32", "96", "160"):
        assert np.allclose(
            new["x_profiles"][h], merged["x_profiles"][h][192:], rtol=1e-9, atol=1e-6
        )
        assert np.allclose(
            new["y_profiles"][h], merged["y_profiles"][h], rtol=1e-9, atol=1e-6
        )
