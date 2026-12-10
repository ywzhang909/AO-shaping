"""``scripts/slm/target_phase_bench_verify_20261210.py`` 的离线测试（不碰硬件）。

覆盖三条本车道判据保证：
1. 三指标联合裁定：只有 EE_ROI↑、核心 CV↓、目标 Pearson↑ 同时成立才判反演胜；
2. 混合方向与不可行度量不得被读成「联合胜」；
3. 冻结全帧 E(0) 分母缺失/非法时直接停手，禁止回退到逐帧分母。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/slm/target_phase_bench_verify_20261210.py"


def _load():
    spec = importlib.util.spec_from_file_location("tpcv", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tpcv = _load()


def _row(ee: float, cv: float, pearson: float) -> dict:
    return {"verdict": {"ee_roi_frozen_e0": ee, "core_cv": cv,
                        "target_pearson": pearson}}


def test_joint_verdict_inverted_wins_only_when_all_three_agree():
    a = _row(0.001, 0.9, 0.5)   # transfer
    b = _row(0.002, 0.7, 0.6)   # inverted: EE↑ CV↓ Pearson↑
    out = tpcv._shape_verdict(a, b)
    assert out["verdict"] == "inverted_wins_joint"


def test_joint_verdict_transfer_wins_when_all_three_oppose():
    a = _row(0.002, 0.7, 0.6)
    b = _row(0.001, 0.9, 0.5)
    assert tpcv._shape_verdict(a, b)["verdict"] == "transfer_wins_joint"


def test_joint_verdict_mixed_is_not_a_winner():
    a = _row(0.001, 0.9, 0.5)
    b = _row(0.002, 1.1, 0.6)   # EE↑ 但 CV 变差 ⇒ 混合
    assert tpcv._shape_verdict(a, b)["verdict"] == "mixed_no_joint_winner"


def test_joint_verdict_infeasible_metric_is_not_a_winner():
    a = _row(0.001, 0.9, 0.5)
    b = _row(0.002, 0.7, None)
    assert tpcv._shape_verdict(a, b)["verdict"] == "metric_infeasible"


@pytest.mark.parametrize("bad", [None, 0.0, float("nan")])
def test_frozen_e0_has_no_fallback(tmp_path, bad):
    # 直接调用受保护的分析入口：构造一个最小 manifest，验证冻结分母缺失即停手。
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    import json

    (run_dir / "capture_manifest.json").write_text(
        json.dumps({"capture_complete": True,
                    "frozen_denominators": {"ee_roi_denominator": bad}}),
        encoding="utf-8")
    args = type("A", (), {"run_dir": run_dir,
                          "targets_dir": ROOT / "data/debug/target_phase_bench_capture_20261209/phases"})()
    with pytest.raises(tpcv.VerifyStop, match="冻结分母"):
        tpcv._analyse(args)


def test_zero_phase_reference_is_not_alone_a_verdict():
    # 结构保证：裁定必须给三指标 delta 与规则文字，不存在单指标快捷路径。
    out = tpcv._shape_verdict(_row(0.003, 1.2, 0.4), _row(0.002, 0.8, 0.6))
    assert set(out["delta_inverted_minus_transfer"]) == {
        "ee_roi_frozen_e0", "core_cv", "target_pearson"}
    assert "绝不单看 EE_ROI" in out["rule"]
