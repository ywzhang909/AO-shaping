"""离线单元测试：旋转后光瞳中心刀口复测 v2（2026-12-14）。

覆盖冻结预注册 §3（``levels_and_widths`` 半降点/W_25_75 的合法与非合法分支）
与 §4 判据 V1-V8 的映射（注入 fit/levels 以隔离单项失败）。纯分析、无硬件、
无设备 API、无真实采集。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v2_20261214.py"


def _load_script():
    """按路径加载 v2 脚本（位于 ``scripts/slm``）。"""
    spec = importlib.util.spec_from_file_location(
        "hwverify_pupil_knife_v2_20261214", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


v2 = _load_script()


# --------------------------------------------------------------------------- #
# 测试数据辅助
# --------------------------------------------------------------------------- #
def _edge_E(
    xs: np.ndarray,
    cx: float,
    *,
    R: float = 262.0,
    s: float = 30.0,
    A: float = 3000.0,
    slope: float = -0.3,
    base: float = 15.0,
) -> np.ndarray:
    """无噪声单调落边剖面（模糊圆盘弦积分 + 线性背景）。"""
    xbar = float(xs.mean())
    return A * v2.blurred_seg(xs, cx, R, s) + base + slope * (xs - xbar)


def _xs(axis: str) -> np.ndarray:
    sweep = v2.SWEEP_X if axis == "x" else v2.SWEEP_Y
    return np.arange(sweep[0], sweep[1] + 1e-9, sweep[2])


def _stats_ok(n: int) -> list[dict[str, int]]:
    return [{"saturated_px": 0} for _ in range(n)]


def _fo_ok() -> dict[str, float]:
    return {"shift_from_zero_cam": v2.EXPECTED_SHIFT_CAM}


def _ref_ok() -> dict[str, float]:
    return {"zero_peak_counts": 2800.0}


def _good_lw(cx: float, *, W: float = 60.0) -> dict[str, object]:
    return {
        "valid": True,
        "hi": 3000.0,
        "lo": 100.0,
        "span": 2900.0,
        "L": {"0.25": 825.0, "0.50": 1550.0, "0.75": 2275.0},
        "main_edge_idx": 42,
        "main_edge_x": cx,
        "x_p": {"0.25": cx - W / 2, "0.50": cx, "0.75": cx + W / 2},
        "x_50": float(cx),
        "x_25": float(cx - W / 2),
        "x_75": float(cx + W / 2),
        "W_25_75": float(W),
        "W_valid": True,
        "straddle_ok": True,
        "reason": "ok",
    }


def _good_fit(
    *,
    cx: float = 1000.0,
    cy: float = 705.0,
    R: float = 262.0,
    s: float = 60.0,
    corr_Rs: float = -0.4,
    rms_frac: float = 0.02,
) -> dict[str, object]:
    return {
        "converged": True,
        "R_shared": R,
        "cx_x": cx,
        "cx_y": cy,
        "s": s,
        "corr_Rs": corr_Rs,
        "rms_frac": rms_frac,
        "Ra": R,
        "Rb": R,
    }


def _pair(
    *,
    cx: float = 1000.0,
    cy: float = 705.0,
    W: float = 60.0,
    R: float = 262.0,
    s: float = 30.0,
    corr_Rs: float = -0.4,
    rms_frac: float = 0.02,
) -> dict[str, object]:
    """构建一对合法输入与注入的 fit/levels（默认全部判据通过）。"""
    xa, xb = _xs("x"), _xs("y")
    Ea = _edge_E(xa, cx, R=R, s=s)
    Eb = _edge_E(xb, cy, R=R, s=s)
    return {
        "xa": xa,
        "Ea": Ea,
        "stats_a": _stats_ok(xa.size),
        "fo_a": _fo_ok(),
        "ref_a": _ref_ok(),
        "xb": xb,
        "Eb": Eb,
        "stats_b": _stats_ok(xb.size),
        "fo_b": _fo_ok(),
        "ref_b": _ref_ok(),
        "fit": _good_fit(cx=cx, cy=cy, R=R, s=s, corr_Rs=corr_Rs, rms_frac=rms_frac),
        "fit_aniso": _good_fit(cx=cx, cy=cy, R=R, s=s, corr_Rs=corr_Rs, rms_frac=rms_frac),
        "lw_a": _good_lw(cx, W=W),
        "lw_b": _good_lw(cy, W=W),
    }


def _eval(p: dict[str, object]) -> dict[str, object]:
    return v2.evaluate_v2(
        p["xa"], p["Ea"], p["stats_a"], p["fo_a"], p["ref_a"],
        p["xb"], p["Eb"], p["stats_b"], p["fo_b"], p["ref_b"],
        fit=p["fit"], fit_aniso=p["fit_aniso"], lw_a=p["lw_a"], lw_b=p["lw_b"],
    )


# --------------------------------------------------------------------------- #
# §3 levels_and_widths
# --------------------------------------------------------------------------- #


class TestLevelsAndWidths:
    def test_valid_edge(self) -> None:
        """单调落边 -> valid True，x_50 靠近中心，W_valid True，跨边成立。"""
        xs = _xs("x")
        E = _edge_E(xs, 1000.0)
        res = v2.levels_and_widths(xs, E)
        assert res["valid"] is True
        assert res["reason"] == "ok"
        assert res["x_50"] == pytest.approx(1000.0, abs=15.0)
        assert res["W_valid"] is True
        assert res["straddle_ok"] is True
        assert res["W_25_75"] is not None and res["W_25_75"] > 0.0

    def test_zero_span(self) -> None:
        """平坦剖面（hi - lo <= 0）-> valid False, reason zero_span。"""
        xs = _xs("x")
        E = np.full(xs.size, 1234.0)
        res = v2.levels_and_widths(xs, E)
        assert res["valid"] is False
        assert res["reason"] == "zero_span"
        assert res["W_valid"] is False

    def test_ascending_no_descending_crossing(self) -> None:
        """单调上升剖面无下降穿越 -> valid True 但 W_valid False。"""
        xs = _xs("x")
        E = _edge_E(xs, 1000.0)
        E = E.max() + E.min() - E  # 反转方向：单调上升
        res = v2.levels_and_widths(xs, E)
        assert res["valid"] is True
        assert res["W_valid"] is False
        assert res["x_50"] is None

    def test_too_few_points(self) -> None:
        res = v2.levels_and_widths(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
        assert res["valid"] is False
        assert res["reason"] == "too_few_points"


# --------------------------------------------------------------------------- #
# blurred_seg（§2 模型）
# --------------------------------------------------------------------------- #


class TestBlurredSeg:
    def test_monotone_decreasing(self) -> None:
        xs = np.linspace(-500.0, 500.0, 201)
        b = v2.blurred_seg(xs, 0.0, 262.0, 30.0)
        assert np.all(np.diff(b) <= 1e-12)

    def test_limits(self) -> None:
        """远左近似 1，远右近似 0；s=0 退化为 seg_fraction。"""
        xs = np.array([-1e6, 0.0, 1e6])
        b = v2.blurred_seg(xs, 0.0, 262.0, 30.0)
        assert float(b[0]) == pytest.approx(1.0, abs=1e-6)
        assert float(b[1]) == pytest.approx(0.5, abs=1e-6)
        assert float(b[2]) == pytest.approx(0.0, abs=1e-6)

    def test_zero_blur_matches_seg_fraction(self) -> None:
        xs = np.linspace(-300.0, 300.0, 61)
        b0 = v2.blurred_seg(xs, 0.0, 262.0, 0.0)
        assert np.allclose(b0, v2.seg_fraction(xs / 262.0), atol=1e-9)


# --------------------------------------------------------------------------- #
# §4 判据 V1-V8 映射
# --------------------------------------------------------------------------- #


class TestEvaluateV2:
    def test_all_pass(self) -> None:
        p = _pair()
        res = _eval(p)
        assert res["verdict"] == v2.OFFLINE_CONSISTENT_V2
        assert res["fails"] == []
        assert all(res["passes"][k] for k in ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"))

    def test_v1_fail_on_saturation(self) -> None:
        p = _pair()
        p["stats_a"][0] = {"saturated_px": 3}
        res = _eval(p)
        assert res["passes"]["V1"] is False
        assert "V1" in res["fails"]
        assert res["verdict"] == v2.UNCONVERGED_V2

    def test_v1_fail_on_low_separation(self) -> None:
        p = _pair()
        p["fo_a"] = {"shift_from_zero_cam": 100.0}
        res = _eval(p)
        assert res["passes"]["V1"] is False

    def test_v2_fail_on_residual(self) -> None:
        p = _pair()
        p["fit"] = _good_fit(rms_frac=0.20)
        p["fit_aniso"] = _good_fit(rms_frac=0.20)
        res = _eval(p)
        assert res["passes"]["V2"] is False

    def test_v3_fail_on_reversal(self) -> None:
        p = _pair()
        # 在剖面平缓尾段加一个超过 10% 量级的反转鼓包（避开陡沿与末端）
        xa = p["xa"]
        rng = float(p["Ea"].max() - p["Ea"].min())
        bump = np.zeros(xa.size)
        start = xa.size - 13
        bump[start:start + 5] = 0.45 * rng
        p["Ea"] = p["Ea"] + bump
        res = _eval(p)
        assert res["passes"]["V3"] is False

    def test_v4_fail_on_boundary_radius(self) -> None:
        p = _pair()
        p["fit"] = _good_fit(R=50.0)
        p["fit_aniso"] = _good_fit(R=50.0)
        res = _eval(p)
        assert res["passes"]["V4"] is False

    def test_v5_fail_on_high_corr(self) -> None:
        p = _pair()
        p["fit"] = _good_fit(corr_Rs=0.98)
        p["fit_aniso"] = _good_fit(corr_Rs=0.98)
        res = _eval(p)
        assert res["passes"]["V5"] is False

    def test_v6_fail_on_centre_mismatch(self) -> None:
        p = _pair()
        # cx 距 x_50 达 100 px，但仍落在先验容差内（避免 V7 连带失败）
        p["fit"] = _good_fit(cx=1100.0)
        p["fit_aniso"] = _good_fit(cx=1100.0)
        res = _eval(p)
        assert res["passes"]["V6"] is False
        assert res["passes"]["V7"] is True

    def test_v7_fail_on_prior_distance(self) -> None:
        p = _pair()
        # cx 远离先验中心，但让 x_50 随动以隔离 V7
        far_cx = 1500.0
        p["fit"] = _good_fit(cx=far_cx)
        p["fit_aniso"] = _good_fit(cx=far_cx)
        p["lw_a"] = _good_lw(far_cx)
        res = _eval(p)
        assert res["passes"]["V7"] is False
        assert res["passes"]["V6"] is True

    def test_v8_fail_on_width_mismatch(self) -> None:
        p = _pair()
        p["lw_b"] = _good_lw(705.0, W=140.0)
        res = _eval(p)
        assert res["passes"]["V8"] is False

    def test_v8_fail_on_missing_width(self) -> None:
        p = _pair()
        lw = _good_lw(705.0)
        lw["W_valid"] = False
        lw["W_25_75"] = None
        p["lw_b"] = lw
        res = _eval(p)
        assert res["passes"]["V8"] is False


# --------------------------------------------------------------------------- #
# _axis_monotone（V3 依赖）
# --------------------------------------------------------------------------- #


class TestAxisMonotone:
    def test_monotone_edge_passes(self) -> None:
        xs = _xs("x")
        E = _edge_E(xs, 1000.0)
        res = v2._axis_monotone(E)
        assert res["ok"] is True

    def test_reversal_fails(self) -> None:
        xs = _xs("x")
        E = _edge_E(xs, 1000.0)
        rng = float(E.max() - E.min())
        E = E.copy()
        start = xs.size - 13
        E[start:start + 5] += 0.45 * rng
        res = v2._axis_monotone(E)
        assert res["ok"] is False
