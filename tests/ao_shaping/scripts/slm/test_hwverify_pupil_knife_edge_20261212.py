"""Offline tests for the no-blaze pupil knife-edge script (2026-12-12).

The script measures the illuminated pupil edge by sweeping a half-plane linear
tilt (``ramp_panel`` with period 32) and tracking the first-order window energy
as the boundary crosses the pupil.  These tests exercise the pure-analysis
functions (``seg_fraction``, ``build_halfplane_ramp``, ``fit_pupil_profile``,
``evaluate_criteria``, ``_criteria_summary``) on synthetic data with a known
(cx, cy, R).  No hardware, no device API, no real run.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "slm" / "hwverify_pupil_knife_edge_20261212.py"


def _load_script():
    """Load the knife-edge script by path (it lives under ``scripts/slm``)."""
    spec = importlib.util.spec_from_file_location(
        "hwverify_pupil_knife_edge_20261212", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


knife = _load_script()

#: Known synthetic pupil parameters (camera/panel px), matching the 12-02 prior.
CX0, CY0, R0 = 1050.0, 712.5, 262.0


def _axis_signal(
    axis: str,
    xs: np.ndarray,
    cx: float = CX0,
    cy: float = CY0,
    R: float = R0,
    amp: float = 3000.0,
    baseline: float = 15.0,
    noise: float = 0.0,
    seed: int = 1234,
) -> np.ndarray:
    """Synthetic E(x0) = amp * seg_fraction((x0-c)/R) + baseline (+ noise)."""
    rng = np.random.default_rng(seed)
    u = (xs - (cx if axis == "x" else cy)) / R
    base = amp * knife.seg_fraction(u) + baseline
    if noise > 0.0:
        base = base + rng.normal(0.0, noise, size=xs.size)
    return base


def _first_order_ok() -> dict[str, float]:
    """A first-order info dict that satisfies C2 (shift 231, zero below sat)."""
    return {
        "shift_from_zero_cam": float(knife.EXPECTED_SHIFT_CAM),
        "zero_peak_counts": 300.0,
    }


def _ref_ok() -> dict[str, float]:
    return {"zero_peak_counts": 300.0}


def _stats_ok(n: int) -> list[dict[str, int]]:
    return [{"saturated_px": 0} for _ in range(n)]


# --------------------------------------------------------------------------- #
# seg_fraction
# --------------------------------------------------------------------------- #


class TestSegFraction:
    def test_exact_limits(self) -> None:
        assert float(knife.seg_fraction(-1e6)) == pytest.approx(1.0, abs=1e-6)
        assert float(knife.seg_fraction(0.0)) == pytest.approx(0.5, abs=1e-6)
        assert float(knife.seg_fraction(1e6)) == pytest.approx(0.0, abs=1e-6)

    def test_symmetry(self) -> None:
        u = np.linspace(-0.99, 0.99, 101)
        f = knife.seg_fraction(u)
        assert np.allclose(f + knife.seg_fraction(-u), 1.0, atol=1e-9)

    def test_monotone_decreasing(self) -> None:
        u = np.linspace(-1.5, 1.5, 301)
        f = knife.seg_fraction(u)
        assert np.all(np.diff(f) <= 1e-12)

    def test_scalar_input(self) -> None:
        assert knife.seg_fraction(0.0).shape == ()


# --------------------------------------------------------------------------- #
# build_halfplane_ramp
# --------------------------------------------------------------------------- #


class TestBuildHalfplaneRamp:
    def test_shape_and_dtype(self) -> None:
        ramp = knife.build_halfplane_ramp(edge=800.0, axis=1)
        assert ramp.shape == (knife.PANEL_H, knife.PANEL_W)
        assert ramp.dtype == np.float64

    def test_zero_before_edge_and_ramp_after(self) -> None:
        ramp = knife.build_halfplane_ramp(edge=900.0, axis=1)
        # 边界左侧恒 0（相位于边界连续，t=0）
        assert np.allclose(ramp[:, 0], 0.0)
        # 边界右侧为 [0, 2pi) 内的线性 ramp
        col = ramp[:, 901:1100]
        assert np.all(col >= 0.0) and np.all(col < 2.0 * np.pi)
        # 在边界处值为 0（连续），不在边界右侧出现相位跳变 > 2pi
        assert np.allclose(ramp[:, 900], 0.0, atol=1e-9)

    def test_axis_zero_ramps_along_y(self) -> None:
        ramp = knife.build_halfplane_ramp(edge=400.0, axis=0)
        assert np.allclose(ramp[0, :], 0.0)
        assert np.all(ramp[401:500, :] >= 0.0)
        assert np.all(ramp[401:500, :] < 2.0 * np.pi)

    def test_broadcast_not_shared(self) -> None:
        # 构建返回 .copy()：就地改写一个元素不应影响后续构建
        built = knife.build_halfplane_ramp(edge=900.0, axis=1)
        expected = float(built[0, 1000])  # 真实值：u=(1000-900)/32 → 0.785…
        built[0, 1000] = 1.0
        assert float(knife.build_halfplane_ramp(edge=900.0, axis=1)[0, 1000]) == (
            expected
        )


# --------------------------------------------------------------------------- #
# fit_pupil_profile
# --------------------------------------------------------------------------- #


class TestFitPupilProfile:
    def test_recovers_planted_parameters(self) -> None:
        xs = np.arange(knife.SWEEP_X[0], knife.SWEEP_X[1] + 1.0, knife.SWEEP_X[2])
        E = _axis_signal("x", xs, noise=0.0)
        fit = knife.fit_pupil_profile(xs, E)
        assert fit["converged"] is True
        assert abs(fit["cx"] - CX0) <= 5.0
        assert abs(fit["R"] - R0) <= 5.0
        assert fit["rms_frac"] <= knife.FIT_MAX_RESID

    def test_converged_false_on_flat(self) -> None:
        xs = np.arange(knife.SWEEP_X[0], knife.SWEEP_X[1] + 1.0, knife.SWEEP_X[2])
        E = np.full(xs.size, 3000.0)  # 平坦：无落边可拟合
        fit = knife.fit_pupil_profile(xs, E)
        assert fit["converged"] is False


# --------------------------------------------------------------------------- #
# evaluate_criteria (单轴 C1-C5)
# --------------------------------------------------------------------------- #


class TestEvaluateCriteria:
    def _axis(self, noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        xs = np.arange(knife.SWEEP_X[0], knife.SWEEP_X[1] + 1.0, knife.SWEEP_X[2])
        return xs, _axis_signal("x", xs, noise=noise)

    def test_all_pass_on_clean_signal(self) -> None:
        xs, E = self._axis(noise=0.0)
        fit = knife.fit_pupil_profile(xs, E)
        res = knife.evaluate_criteria(
            "x", xs, E, fit, _first_order_ok(), _ref_ok(), _stats_ok(xs.size)
        )
        assert res["all_pass"] is True, res["passes"]
        assert res["signal"]["range"] >= knife.SIGNAL_MIN_RANGE
        assert res["signal"]["snr"] >= knife.SIGNAL_MIN_SNR

    def test_c4_fails_on_large_reversal(self) -> None:
        xs, E = self._axis(noise=0.0)
        # 注入 >10% 的反转：在信号中部制造一个向上的台阶
        mid = xs.size // 2
        E = E.copy()
        E[mid : mid + 3] = E[mid - 1] + 0.2 * (E.max() - E.min())
        fit = knife.fit_pupil_profile(xs, E)
        res = knife.evaluate_criteria(
            "x", xs, E, fit, _first_order_ok(), _ref_ok(), _stats_ok(xs.size)
        )
        assert res["passes"]["C4_monotone_fall"] is False

    def test_c3_fails_on_low_signal(self) -> None:
        xs, E = self._axis(noise=0.0)
        E = E * 0.05  # range < 500
        fit = knife.fit_pupil_profile(xs, E)
        res = knife.evaluate_criteria(
            "x", xs, E, fit, _first_order_ok(), _ref_ok(), _stats_ok(xs.size)
        )
        assert res["passes"]["C3_signal_range"] is False

    def test_c1_fails_on_saturation(self) -> None:
        xs, E = self._axis(noise=0.0)
        fit = knife.fit_pupil_profile(xs, E)
        stats = [{"saturated_px": 42}] + _stats_ok(xs.size - 1)
        res = knife.evaluate_criteria(
            "x", xs, E, fit, _first_order_ok(), _ref_ok(), stats
        )
        assert res["passes"]["C1_saturation"] is False

    def test_c2_fails_on_low_separation(self) -> None:
        xs, E = self._axis(noise=0.0)
        fit = knife.fit_pupil_profile(xs, E)
        bad = _first_order_ok()
        bad["shift_from_zero_cam"] = 100.0  # < 150
        res = knife.evaluate_criteria(
            "x", xs, E, fit, bad, _ref_ok(), _stats_ok(xs.size)
        )
        assert res["passes"]["C2_separation"] is False


# --------------------------------------------------------------------------- #
# _criteria_summary (跨轴 C6 + 总判定)
# --------------------------------------------------------------------------- #


class TestCriteriaSummary:
    def _good_axis(self, axis: str, cx: float, cy: float) -> dict[str, object]:
        xs = np.arange(
            (knife.SWEEP_X if axis == "x" else knife.SWEEP_Y)[0],
            (knife.SWEEP_X if axis == "x" else knife.SWEEP_Y)[1] + 1.0,
            (knife.SWEEP_X if axis == "x" else knife.SWEEP_Y)[2],
        )
        E = _axis_signal(axis, xs, cx=cx, cy=cy, noise=0.0)
        fit = knife.fit_pupil_profile(xs, E)
        res = knife.evaluate_criteria(
            axis, xs, E, fit, _first_order_ok(), _ref_ok(), _stats_ok(xs.size)
        )
        assert res["all_pass"] is True, res["passes"]
        return {"fit": fit, "passes": res["passes"]}

    def test_verdict_converged_when_both_axes_agree(self) -> None:
        x = self._good_axis("x", CX0, CY0)
        y = self._good_axis("y", CX0, CY0)
        summary = knife._criteria_summary({"x": x, "y": y})
        assert summary["verdict"] == "PUPIL_EDGE_CONVERGED"
        assert summary["failing"] == []
        assert summary["C6_R_cross_axis"] is True
        assert summary["C6_centre_prior"] is True

    def test_verdict_unconverged_when_radii_disagree(self) -> None:
        x = self._good_axis("x", CX0, CY0)
        y = self._good_axis("y", CX0, CY0)
        y["fit"] = dict(y["fit"])
        y["fit"]["R"] = R0 * 1.5  # 相对差 33% > 10%
        summary = knife._criteria_summary({"x": x, "y": y})
        assert summary["verdict"] == "PUPIL_EDGE_UNCONVERGED"
        assert "C6_R_cross_axis" in summary["failing"]

    def test_verdict_unconverged_when_centre_off_prior(self) -> None:
        x = self._good_axis("x", CX0, CY0)
        y = self._good_axis("y", CX0, CY0)
        y["fit"] = dict(y["fit"])
        y["fit"]["cx"] = CY0 + 200.0  # 超出 80 px 先验容差
        summary = knife._criteria_summary({"x": x, "y": y})
        assert summary["verdict"] == "PUPIL_EDGE_UNCONVERGED"
        assert "C6_centre_prior" in summary["failing"]
