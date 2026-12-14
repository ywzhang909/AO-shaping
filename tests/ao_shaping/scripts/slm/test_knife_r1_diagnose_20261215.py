"""离线单测：r1 刀口复测失败成因诊断（2026-12-15）。

覆盖三块：
1. **前向模型对齐**：``seg_fraction`` / ``blurred_chord`` 与冻结实现
   （``hwverify_pupil_knife_v2_20261214.py`` 的 ``blurred_seg``，取自 ``KE.seg_fraction``）
   数值一致——证明本脚本诊断的就是 V1–V8 所用的同一个前向模型。
2. **§3 电平/宽度口径**：``levels_and_widths``（L / straddle / x_p / W_25_75 / W_valid）与
   冻结实现逐字段一致；``window_energy(bg="frame")`` 与冻结 ``S2B1._window_energy`` 一致，
   ``bg="window"`` 为对照口径（两者应有差异，用于量化背景口径效应）。
3. **诊断输出结构**：``plateau_sensitivity`` / ``profile_likelihood`` / ``joint_isotropic_test``
   返回约定字段；并在真实 r1 数据上锚定 V8 的 W 数值（回归钉，数据缺失则跳过）。

纯分析、无硬件、无设备 API、无真实采集（真实数据仅只读）。判定只看 pytest 汇总行，
本机偶发 ``Windows fatal exception: code 0xc0000139`` 属进程退出阶段的 faulthandler 告警。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / "scripts" / "slm"
R1_RUN = (
    ROOT
    / "data"
    / "capture"
    / "pupil_geom_rotation_20261214"
    / "knife_recheck_r1"
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


diag = _load(SCRIPTS / "knife_r1_diagnose_20261215.py", "knife_r1_diagnose_20261215")
v2 = _load(SCRIPTS / "hwverify_pupil_knife_v2_20261214.py", "hwverify_pupil_knife_v2_20261214")
ke = _load(SCRIPTS / "hwverify_pupil_knife_edge_20261212.py", "ke_edge")


# --------------------------------------------------------------------------- #
# 合成单调落边剖面（无噪声，用于口径对齐测试）
# --------------------------------------------------------------------------- #
def _edge_E(xs: np.ndarray, cx: float, *, R: float = 262.0, s: float = 30.0) -> np.ndarray:
    """由冻结前向模型生成的单调落边剖面。"""
    return v2.blurred_seg(xs, cx, R, s)


# --------------------------------------------------------------------------- #
# 1. 前向模型对齐
# --------------------------------------------------------------------------- #
def test_seg_fraction_matches_ke():
    u = np.linspace(-1.5, 1.5, 61)
    np.testing.assert_allclose(diag.seg_fraction(u), ke.seg_fraction(u), atol=1e-12)


@pytest.mark.parametrize("cx", [990.0, 1000.0, 1010.0])
@pytest.mark.parametrize("R", [200.0, 300.0])
@pytest.mark.parametrize("s", [0.0, 10.0, 30.0, 60.0])
def test_blurred_chord_matches_frozen(cx, R, s):
    xs = np.arange(900.0, 1100.0, 2.0)
    got = diag.blurred_chord(xs, cx, R, s)
    ref = v2.blurred_seg(xs, cx, R, s)
    np.testing.assert_allclose(got, ref, atol=1e-10)


def test_blurred_chord_fast_consistent():
    """快速版（似然用）在粗网格上也应逼近冻结模糊弦。"""
    xs = np.arange(900.0, 1100.0, 2.0)
    ref = v2.blurred_seg(xs, 1000.0, 262.0, 30.0)
    got = diag.blurred_chord_fast(xs, 1000.0, 262.0, 30.0)
    np.testing.assert_allclose(got, ref, atol=1e-3)


# --------------------------------------------------------------------------- #
# 2. §3 电平/宽度口径
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("s", [0.0, 10.0, 30.0])
def test_levels_and_widths_matches_frozen(s):
    xs = np.arange(900.0, 1100.0, 2.0)
    E = _edge_E(xs, 1000.0, R=262.0, s=s)
    a = diag.levels_and_widths(xs, E)
    b = v2.levels_and_widths(xs, E)
    assert a["valid"] and b["valid"]
    assert a["W_valid"] and b["W_valid"]
    for k in ("hi", "lo", "span"):
        assert a[k] == pytest.approx(b[k], abs=1e-9)
    assert a["W_25_75"] == pytest.approx(b["W_25_75"], abs=1e-9)
    assert a["main_edge_x"] == pytest.approx(b["main_edge_x"], abs=1e-9)
    assert a["straddle_ok"] == b["straddle_ok"]
    # 冻结实现 x_p 以字符串键返回，本脚本以 float 键返回——数值须逐点一致
    for p in (0.25, 0.50, 0.75):
        bv = b["x_p"][str(p)]
        assert a["x_p"][p] == pytest.approx(bv, abs=1e-9)


def test_levels_and_widths_zero_span_branch():
    xs = np.arange(0.0, 10.0, 1.0)
    E = np.full_like(xs, 5.0)
    a = diag.levels_and_widths(xs, E)
    assert not a["valid"]
    assert a["reason"] == "zero_span"


def test_levels_and_widths_too_few_points():
    a = diag.levels_and_widths(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    assert not a["valid"]
    assert a["reason"] == "too_few_points"


def test_window_energy_frame_matches_frozen():
    rng = np.random.default_rng(7)
    frame = rng.normal(100.0, 15.0, size=(200, 220))
    frame[80:120, 100:140] += 500.0  # 注入一级窗亮斑
    cx, cy, half = 120.0, 100.0, 48
    e_frame, bg_frame = diag.window_energy(frame, (cx, cy), half, bg="frame")
    ref = ke.S2B1._window_energy(frame, cx, cy, half)
    assert e_frame == pytest.approx(ref["E"], abs=1e-9)
    assert bg_frame == pytest.approx(ref["base"], abs=1e-9)


def test_window_energy_bg_conventions_differ():
    """背景口径（全帧中值 vs 窗口中值+截断）应给出不同的 E（量化 V8 背景效应）。"""
    rng = np.random.default_rng(11)
    frame = rng.normal(100.0, 15.0, size=(200, 220))
    frame[80:120, 100:140] += 500.0
    cx, cy, half = 120.0, 100.0, 48
    e_frame, _ = diag.window_energy(frame, (cx, cy), half, bg="frame")
    e_window, _ = diag.window_energy(frame, (cx, cy), half, bg="window")
    assert abs(e_frame - e_window) > 1e-6  # 两种口径确实不同，可量化效应


# --------------------------------------------------------------------------- #
# 3. 诊断输出结构
# --------------------------------------------------------------------------- #
def test_plateau_sensitivity_structure():
    xs = np.arange(900.0, 1100.0, 2.0)
    E = _edge_E(xs, 1000.0, R=262.0, s=30.0)
    out = diag.plateau_sensitivity(xs, E)
    assert out["n"] == E.size
    assert out["plateau_frac"] == diag.PLATEAU_FRAC
    assert "levels" in out and "top10_median" in out["levels"]
    top = out["levels"]["top10_median"]
    assert top["valid"]
    assert "hi" in top and "lo" in top and "W_25_75" in top
    # top10_median 估计量应与冻结 levels_and_widths 一致
    b = v2.levels_and_widths(xs, E)
    assert top["W_25_75"] == pytest.approx(b["W_25_75"], abs=1e-9)
    assert top["hi"] == pytest.approx(b["hi"], abs=1e-9)
    assert top["lo"] == pytest.approx(b["lo"], abs=1e-9)
    assert out["W_range"][0] <= out["W_range"][1]


def test_profile_likelihood_structure():
    xs = np.arange(900.0, 1100.0, 2.0)
    E = _edge_E(xs, 1000.0, R=262.0, s=30.0)
    R_grid = np.array([200.0, 262.0, 320.0])
    s_grid = np.array([0.0, 15.0, 30.0, 45.0])
    out = diag.profile_likelihood(
        xs, E, R_grid, s_grid, cx_centre=1000.0, cx_span=20.0, cx_step=4.0
    )
    for key in ("cost", "dchi2", "argmin", "R_band_by_s", "s_band_by_R",
                "frac_cells_within_dchi2_1", "best_cx_grid",
                "ridge_s_vs_R", "ridge_R_vs_s"):
        assert key in out
    assert 0.0 <= out["frac_cells_within_dchi2_1"] <= 1.0
    assert len(out["R_band_by_s"]) == s_grid.size
    assert len(out["s_band_by_R"]) == R_grid.size
    # 代价/Δχ² 网格形状与取值范围
    assert np.asarray(out["cost"]).shape == (R_grid.size, s_grid.size)
    c = np.asarray(out["cost"])
    assert np.all(np.isfinite(c)) and np.all(c >= 0.0)
    d = np.asarray(out["dchi2"])
    assert np.all(np.isfinite(d)) and np.all(d >= -1e-9)
    assert min(d.ravel()) == pytest.approx(0.0, abs=1e-9)


def test_profile_likelihood_resolves_true_geometry():
    """合成剖面（R=262/s=30）应能被似然网格定位——说明该输出本身可用。"""
    xs = np.arange(900.0, 1100.0, 2.0)
    E = _edge_E(xs, 1000.0, R=262.0, s=30.0)
    R_grid = np.array([150.0, 200.0, 262.0, 320.0, 400.0])
    s_grid = np.array([0.0, 10.0, 20.0, 30.0, 45.0, 70.0])
    out = diag.profile_likelihood(
        xs, E, R_grid, s_grid, cx_centre=1000.0, cx_span=25.0, cx_step=5.0
    )
    R_hat, s_hat, _ = out["argmin"]
    assert R_hat == pytest.approx(262.0, abs=1.0)
    assert abs(s_hat - 30.0) <= 10.0  # 网格步长下的分辨率下限（R–s 简并的体现）


def test_joint_isotropic_test_structure():
    xs = np.arange(900.0, 1100.0, 2.0)
    prof = {
        "xs": xs,
        "E": _edge_E(xs, 1000.0, R=262.0, s=0.0),
    }
    R_grid = np.array([200.0, 262.0, 320.0])
    out = diag.joint_isotropic_test(prof, prof, cx_x=1000.0, cx_y=1000.0, R_grid=R_grid)
    for key in ("R_shared_iso", "sse_iso", "sse_per_axis", "R_per_axis",
                "R_ratio_y_over_x", "delta_chi2_iso_vs_ellip", "delta_chi2_per_axis",
                "dof", "n"):
        assert key in out
    # 相同两轴（各向同性真实形状）时椭圆约束不应显著优于共享 R
    assert out["delta_chi2_iso_vs_ellip"] < 5.0
    assert out["R_ratio_y_over_x"] == pytest.approx(1.0, abs=1e-6)


def test_sensitivity_corr_returns_correlations():
    xs = np.arange(900.0, 1100.0, 2.0)
    E = _edge_E(xs, 1000.0, R=262.0, s=30.0)
    out = diag.sensitivity_corr(xs, E, cx=1000.0, R=262.0, s=30.0)
    for key in ("corr_cx_R", "corr_cx_s", "corr_R_s", "se_cx", "se_R", "se_s"):
        assert key in out
    assert -1.0 <= out["corr_R_s"] <= 1.0


# --------------------------------------------------------------------------- #
# 4. 真实 r1 数据回归钉（只读；缺失则跳过）
# --------------------------------------------------------------------------- #
@pytest.fixture()
def r1_manifest():
    p = R1_RUN / "pupil_knife_manifest.json"
    if not p.exists():
        pytest.skip("r1 原始数据不存在")
    return json.loads(p.read_text(encoding="utf-8"))


def test_real_r1_w_values_pin(r1_manifest):
    """真实 r1 X/Y 剖面上 W_25_75 应锚定 V8 判定值（192.3 / 240.9）。"""
    prof = {}
    for axis in ("x", "y"):
        p = diag.load_profile(R1_RUN, r1_manifest, axis)
        assert p["E"].size > 0, f"axis {axis} 空剖面"
        prof[axis] = p
    w = {
        a: diag.levels_and_widths(prof[a]["xs"], prof[a]["E"])["W_25_75"]
        for a in ("x", "y")
    }
    assert w["x"] == pytest.approx(192.31040326818857, abs=0.5)
    assert w["y"] == pytest.approx(240.9286335338452, abs=0.5)
    assert (w["y"] - w["x"]) / max(w["x"], w["y"]) > diag.W_LIMIT_V8


def test_real_r1_reference_fit_pin(r1_manifest):
    """重判 JSON 中 R–s 相关与 W 应复现（V5/V8 失败的定量锚）。"""
    ref = json.loads((R1_RUN / diag.REFERENCE_REJUDGE).read_text(encoding="utf-8"))
    fit = ref["fit"]
    assert fit["corr_Rs"] < -0.95
    assert fit["se"][0] > 1000.0  # se_R 为参数序首位
    assert fit["R_shared"] == pytest.approx(50.0, abs=1.0)
    assert ref["V8_W_rel"] > diag.W_LIMIT_V8
