"""No-blaze falling-edge (pupil boundary) measurement, half-plane tilt knife edge.

Why this replaces the blaze-based s2b3 approach (2026-12-10 verdict
FALLING_EDGE_UNCONVERGED)
--------------------------------
The s2b3 scan used ``build_disk_blaze`` and read its first order, whose window
sat inside the zero-order tail; E_peak was flat noise, E_diff/E_ring was
dominated by the zero-order tail and the centre estimates disagreed by up to
237 px. The redesign keeps the light *out of* the zero order: a half-plane of
linear phase (a tilt) displaces the tilted region's light into a single first
order at a known, large offset from the zero order, and the signal is read in a
dedicated window there. The zero order is never used as the signal. This is not
the banned blaze: no disk blaze, no on-axis first order, first order moved out
of the zero order (``expected_shift_cam = TILT_SHIFT_SCALE / PERIOD`` ~ 231 px,
14x the measured flat-field FWHM).

Method
------
Phase (no blaze, kink not step -- the phase itself is continuous at the edge):
    axis = 1 (boundary is a vertical line x = x0):
        phi(x, y) = 0                                    for x < x0
        phi(x, y) = 2*pi*((x - x0) mod PERIOD)/PERIOD    for x >= x0
    axis = 0 is the same in y (boundary y = y0, ramp along y).

A full-panel tilt reference frame locates the first order empirically; the
sweep then measures the background-subtracted energy in a window at that first
order. As the boundary sweeps across the illuminated pupil, that energy follows
the *circular-segment* area of the pupil on the tilted side:

    E(x0) = A * f((x0 - cx)/R) + c0 + c1*(x0 - xbar) + c2*(x0 - xbar)^2
    f(u)  = 0.5 - (u*sqrt(1-u^2) + asin(u))/pi     for |u| <= 1
          = 1 for u < -1, 0 for u > 1               (monotone decreasing in u)

The quadratic polynomial absorbs the smooth diffraction halo of the phase kink
and the per-frame background. The falling edge is where f drops to zero, i.e.
x0 = cx +/- R. The 10%-90% crossings are reported as a cross-check.

Pre-registered criteria (frozen before any device run; the verdict is decided
only by these, exactly as written here):
    C1 exposure/saturation: every grabbed frame has saturated_px == 0.
    C2 signal separation: measured first-order peak is >= 150 camera px from the
       zero-order peak, and the zero-order peak stays < SAT_LEVEL.
    C3 signal range: E_max - E_min >= 500 counts (window, background-subtracted)
       and E_max >= 20 * noise_floor, where noise_floor = std of E over the last
       ``NOISE_TAIL`` sweep points (boundary far past the pupil, E ~ background).
    C4 monotone fall: the normalised profile falls to <= 5% of its range by the
       end of the sweep, and over the 5%-95% span it is non-increasing except
       for at most one reversal of <= 10% of the range (kink tolerance).
    C5 fit quality: RMS residual <= 5% of (E_max - E_min); fitted cx/cy within
       [sweep_lo + 5, sweep_hi - 5]; fitted R in [50, 700] panel px.
    C6 cross-axis consistency: |R_x - R_y| / max(R_x, R_y) <= 0.10; the fitted
       centre (cx, cy) lies within 80 px of the 2026-12-02 prior
       (1050.0, 712.5) -- a sanity band, not a hard lock.

Verdict: PUPIL_EDGE_CONVERGED iff C1-C6 hold for BOTH axes; otherwise
PUPIL_EDGE_UNCONVERGED listing every failing criterion id.

``--simulate`` runs the whole analysis on synthetic profiles from a planted
(cx, cy, R) with the quadratic kink term and noise, so the pipeline is validated
without the device.

Device discipline (from docs/dev/hardware_discipline.md):
    - DeviceLock + wait_until_idle before opening; -10002 is the physical-layer
      stop; no repeated open/close pairs < 200 s apart; release the lock in
      finally.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

# 复用 S2B1（照明图）与 S1b（判别器）的通用助手，保持锁/设备/写盘口径一致
_spec_s1b = importlib.util.spec_from_file_location(
    "s1b",
    REPO_ROOT / "scripts" / "slm" / "hwverify_s1b_discriminators_20261209.py",
)
S1B = importlib.util.module_from_spec(_spec_s1b)
_spec_s1b.loader.exec_module(S1B)

_spec_s2b1 = importlib.util.spec_from_file_location(
    "s2b1",
    REPO_ROOT / "scripts" / "slm" / "hwverify_s2b_illumination_map_20261210.py",
)
S2B1 = importlib.util.module_from_spec(_spec_s2b1)
_spec_s2b1.loader.exec_module(S2B1)

from ao_shaping.tools.kernels.bench_kernels import tilt_shift_px

# --------------------------------------------------------------------------- #
# 固定配置（不在运行中改变，保证跨批次可比）
# --------------------------------------------------------------------------- #
PANEL_H, PANEL_W = 1200, 1920
FULL_SCALE = S2B1.FULL_SCALE
SAT_LEVEL = S2B1.SAT_LEVEL
DWELL_S = S2B1.DWELL_S
ZERO_ORDER_MASK_R = S2B1.ZERO_ORDER_MASK_R
FLAT_OK_LO, FLAT_OK_HI = S2B1.FLAT_OK_LO, S2B1.FLAT_OK_HI
FLAT_TARGET_PEAK = S2B1.FLAT_TARGET_PEAK

# 落边测量参数（无 blaze 半平面倾斜）
PERIOD = 32  # 周期（面板 px）；shift = TILT_SHIFT_SCALE / PERIOD
EXPECTED_SHIFT_CAM = float(tilt_shift_px(PERIOD))  # ~231.25 camera px
FIRST_ORDER_HALF = 64  # 一级窗半宽（128x128 相机 px），远小于 231 px 分离
MIN_SHIFT_CAM = 150.0  # C2：一级峰须离零级 >= 150 相机 px
NOISE_TAIL = 8  # 扫尾点数（边界远在瞳孔外，E~背景），用于噪声底
SIGNAL_MIN_RANGE = 500.0  # C3：窗口能量范围下限（counts）
SIGNAL_MIN_SNR = 20.0  # C3：E_max / 噪声底
MONO_MAX_REVERSAL = 0.10  # C4：非单调反转上限（占信号范围的比值）
FIT_MAX_RESID = 0.05  # C5：拟合残差 RMS <= 5% 信号范围
R_MIN, R_MAX = 50.0, 700.0  # C5：半径合理域
FIT_STABILITY_R_TOL = 0.10  # C5b：|R_quad - R_lin| / max(R) <= 10%
FIT_STABILITY_CX_TOL = 40.0  # C5b：|cx_quad - cx_lin| <= 40 px
CROSS_AXIS_R_TOL = 0.10  # C6：两轴半径相对差 <= 10%
CENTRE_PRIOR = (1050.0, 712.5)  # 2026-12-02 先验中心（面板 px）
CENTRE_PRIOR_TOL = 80.0  # C6：先验中心容差

# 扫掠默认（由 2026-12-02 先验 cx=1050, cy=712.5, R=262 加余量；
# 2026-12-14 按用户决定向两端各扩约 150 px，让曲线两头都有平台段）
SWEEP_X = (350.0, 1750.0, 15.0)
SWEEP_Y = (150.0, 1150.0, 15.0)


def _iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_halfplane_ramp(
    edge: float,
    period: float = PERIOD,
    axis: int = 1,
    panel_shape: tuple[int, int] = (PANEL_H, PANEL_W),
) -> np.ndarray:
    """Half-plane tilt: 0 on one side of ``edge``, a 2*pi ramp on the other.

    The phase itself is continuous at the edge (both sides are 0 there), so the
    pattern carries a kink in its *gradient*, not a phase step.  ``axis`` = 1
    ramps along x (boundary x = edge), ``axis`` = 0 ramps along y (boundary
    y = edge).
    """
    height, width = int(panel_shape[0]), int(panel_shape[1])
    n = width if axis == 1 else height
    coords = np.arange(n, dtype=np.float64)
    t = np.where(coords < edge, 0.0, (coords - edge) % float(period) / float(period))
    phase = 2.0 * np.pi * t
    shape = (1, width) if axis == 1 else (height, 1)
    return np.broadcast_to(phase.reshape(shape), (height, width)).copy()


def seg_fraction(u: np.ndarray | float) -> np.ndarray:
    """Fraction of a unit circle with x >= u.  Monotone decreasing in u.

    f(u) = 0.5 - (u*sqrt(1-u^2) + asin(u)) / pi for |u| <= 1; 1 for u < -1; 0
    for u > 1.  This is the normalised circular-segment area on the tilted side.
    """
    u = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u)
    left = u < -1.0
    right = u > 1.0
    mid = ~(left | right)
    out[left] = 1.0
    um = np.clip(u[mid], -1.0, 1.0)
    out[mid] = 0.5 - (um * np.sqrt(1.0 - um * um) + np.arcsin(um)) / np.pi
    return out


def _crossings(
    xs: np.ndarray, E: np.ndarray, lo: float, hi: float
) -> tuple[float, float]:
    """x positions where E crosses ``lo`` and ``hi`` (of the signal range), falling."""
    out: list[float] = []
    for level in (lo, hi):
        idx = np.where(E <= level)[0]
        if idx.size == 0:
            out.append(float("nan"))
            continue
        i = int(idx[0])
        if i == 0:
            out.append(float(xs[0]))
        else:
            out.append(
                float(
                    xs[i - 1]
                    + (level - E[i - 1]) / (E[i] - E[i - 1]) * (xs[i] - xs[i - 1])
                )
            )
    return out[0], out[1]


def fit_pupil_profile(
    xs: np.ndarray, E: np.ndarray, *, use_quad: bool = True
) -> dict[str, Any]:
    """Fit E(x0) = A*f((x0-cx)/R) + c0 + c1*(x-xbar) [+ c2*(x-xbar)^2].

    Coarse grid over (cx, R) with the linear part solved in closed form, then
    scipy least_squares refinement.  ``use_quad`` toggles the quadratic
    background term (used by C5b to test fit robustness against the choice of
    background model).  Returns the fit result dict or a dict with
    ``converged=False`` when the profile is degenerate.
    """
    from scipy.optimize import least_squares

    xs = np.asarray(xs, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    xbar = float(xs.mean())
    lo, hi = float(xs.min()), float(xs.max())
    e_lo, e_hi = float(E.min()), float(E.max())
    rng = e_hi - e_lo
    if rng <= 1e-9 or xs.size < 12:
        return {"converged": False, "reason": "degenerate_profile"}

    # 初始 (cx, R)：10%-90% 跨越点。f(u)=0.9 -> u~-0.70；span=1.4R。
    x90, x10 = _crossings(xs, E, e_lo + 0.9 * rng, e_lo + 0.1 * rng)
    if not (np.isfinite(x90) and np.isfinite(x10)):
        return {"converged": False, "reason": "no_crossings"}
    cx0 = 0.5 * (x10 + x90)
    R0 = float(np.clip((x10 - x90) / 1.4, R_MIN, R_MAX))

    def design(cx: float, R: float) -> np.ndarray:
        t = (xs - cx) / R
        cols: list[np.ndarray] = [seg_fraction(t), np.ones_like(xs), xs - xbar]
        if use_quad:
            cols.append((xs - xbar) ** 2)
        return np.column_stack(cols)

    def solve_linear(cx: float, R: float) -> tuple[np.ndarray, float]:
        D = design(cx, R)
        p, *_ = np.linalg.lstsq(D, E, rcond=None)
        res = D @ p - E
        return p, float(res @ res)

    best: tuple[float, float, np.ndarray, float] | None = None
    grid_cx = np.arange(max(lo + 5, cx0 - 200), min(hi - 5, cx0 + 200) + 1, 5.0)
    grid_R = np.arange(max(R_MIN, R0 - 150), min(R_MAX, R0 + 150) + 1, 5.0)
    for cx in grid_cx:
        for R in grid_R:
            p, sse = solve_linear(float(cx), float(R))
            if best is None or sse < best[3]:
                best = (float(cx), float(R), p, sse)
    if best is None:
        return {"converged": False, "reason": "empty_grid"}

    def resid(p: np.ndarray) -> np.ndarray:
        A, cx, R, c0, c1, *rest = p
        t = (xs - cx) / R
        out = A * seg_fraction(t) + c0 + c1 * (xs - xbar)
        if rest:
            out = out + rest[0] * (xs - xbar) ** 2
        return out - E

    # 闭式初值与界（背景项列数随 use_quad 增减）
    p0 = np.array([best[2][0], best[0], best[1], *best[2][1:]])
    lb = [0.2 * rng, lo + 5.0, R_MIN, e_lo - 1.0 * rng, -5.0 * rng]
    ub = [2.0 * rng, hi - 5.0, R_MAX, e_hi + 1.0 * rng, 5.0 * rng]
    if use_quad:
        lb.append(-5.0 * rng)
        ub.append(5.0 * rng)
    # 闭式初值可能与预登记界冲突（软边下 A 偏大）；夹进界内再精修，不改预登记模型
    p0 = np.clip(p0, lb, ub)
    sol = least_squares(resid, p0, bounds=(lb, ub), xtol=1e-10, ftol=1e-10, gtol=1e-10)
    A, cx, R, c0, c1, *rest = sol.x
    c2 = float(rest[0]) if rest else 0.0
    rms = float(np.sqrt(np.mean(resid(sol.x) ** 2)))
    return {
        "converged": bool(sol.success),
        "A": float(A),
        "cx": float(cx),
        "R": float(R),
        "c0": float(c0),
        "c1": float(c1),
        "c2": float(c2),
        "rms": rms,
        "rms_frac": rms / rng,
        "range": rng,
        "edge_lo": float(cx - R),
        "edge_hi": float(cx + R),
        "cost": float(sol.cost),
        "n_eval": int(sol.nfev),
    }


def evaluate_criteria(
    axis: str,
    xs: np.ndarray,
    E: np.ndarray,
    fit: dict[str, Any],
    first_order_info: dict[str, Any],
    ref_info: dict[str, Any],
    frame_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply the pre-registered criteria C1-C5 for one axis.  Returns pass/fail."""
    E = np.asarray(E, dtype=np.float64)
    rng = float(E.max() - E.min())
    noise = float(np.std(E[-NOISE_TAIL:])) if E.size >= NOISE_TAIL else float("inf")
    passes: dict[str, bool] = {}

    passes["C1_saturation"] = all(st.get("saturated_px", 1) == 0 for st in frame_stats)
    passes["C2_separation"] = bool(
        first_order_info.get("shift_from_zero_cam", 0.0) >= MIN_SHIFT_CAM
        and ref_info.get("zero_peak_counts", 0.0) < SAT_LEVEL
    )
    passes["C3_signal_range"] = bool(
        rng >= SIGNAL_MIN_RANGE and (noise <= 0 or E.max() >= SIGNAL_MIN_SNR * noise)
    )
    # C4：单调下降（5%->95% 跨度内最多一次 <=10% 反转）
    norm = (E - E.min()) / rng
    span_idx = np.where((norm >= 0.05) & (norm <= 0.95))[0]
    monotone = True
    max_reversal = 0.0
    if span_idx.size >= 3:
        idx = span_idx
        for i in range(1, idx.size):
            if norm[idx[i]] > norm[idx[i - 1]]:
                max_reversal = max(max_reversal, norm[idx[i]] - norm[idx[i - 1]])
        monotone = max_reversal <= MONO_MAX_REVERSAL
    end_level = float(norm[-1]) if norm.size else 1.0
    passes["C4_monotone_fall"] = bool(monotone and end_level <= 0.05)

    in_range = bool(
        fit.get("converged", False)
        and float(xs.min()) + 5.0 <= fit.get("cx", np.inf) <= float(xs.max()) - 5.0
        and R_MIN <= fit.get("R", -1.0) <= R_MAX
    )
    passes["C5_fit_quality"] = bool(
        fit.get("converged", False)
        and fit.get("rms_frac", 1.0) <= FIT_MAX_RESID
        and in_range
    )
    # C5b：拟合稳健性 —— 结果须对背景模型选择（二次项有/无）不敏感。
    # 2026-12-14 run2 发现 y 轴 R/cx 随拟合方式大幅变化，C5 残差却通过，
    # 故加此判据显式判定几何参数是否被数据定住。
    lin = fit_pupil_profile(xs, E, use_quad=False)
    if fit.get("converged", False) and lin.get("converged", False):
        R_ok = abs(fit["R"] - lin["R"]) / max(fit["R"], lin["R"]) <= FIT_STABILITY_R_TOL
        cx_ok = abs(fit["cx"] - lin["cx"]) <= FIT_STABILITY_CX_TOL
    else:
        R_ok = cx_ok = False
    passes["C5b_fit_stability"] = bool(R_ok and cx_ok)
    return {
        "axis": axis,
        "passes": passes,
        "all_pass": all(passes.values()),
        "signal": {
            "E_max": float(E.max()),
            "E_min": float(E.min()),
            "range": rng,
            "noise_floor": noise,
            "snr": float(E.max() / noise) if noise > 0 else float("inf"),
            "end_level_frac": end_level,
            "max_reversal_frac": max_reversal,
        },
        "fit": fit,
        "fit_linear": lin,
    }


def _criteria_summary(ax_results: dict[str, Any]) -> dict[str, Any]:
    """C6 cross-axis + overall verdict; supports a single-axis supplementary sweep."""
    fails: list[str] = []
    for ax in ax_results:
        for cid in ax_results[ax]["passes"]:
            if not ax_results[ax]["passes"][cid]:
                fails.append(f"{ax}.{cid}")
    R_agree = True
    centre_agree = True
    Rx = Ry = None
    single = len(ax_results) < 2
    if single:
        # 单轴补充扫掠：另一轴不重复采集，C6 跨轴比值需与既有轴拟合离线合并，
        # 本轴上先按预登记中心先验做中心一致性判定；跨轴 R 判据记为待合并。
        ax = next(iter(ax_results))
        centre_agree = bool(
            ax_results[ax]["fit"].get("converged")
            and abs(ax_results[ax]["fit"]["cx"] - CENTRE_PRIOR[0 if ax == "x" else 1])
            <= CENTRE_PRIOR_TOL
        )
        if not centre_agree:
            fails.append("C6_centre_prior")
    else:
        x = ax_results["x"]
        y = ax_results["y"]
        if x["fit"].get("converged") and y["fit"].get("converged"):
            Rx, Ry = x["fit"]["R"], y["fit"]["R"]
            R_agree = abs(Rx - Ry) / max(Rx, Ry) <= CROSS_AXIS_R_TOL
            cx = x["fit"]["cx"]
            ccy = y["fit"]["cx"]
            centre_agree = (
                abs(cx - CENTRE_PRIOR[0]) <= CENTRE_PRIOR_TOL
                and abs(ccy - CENTRE_PRIOR[1]) <= CENTRE_PRIOR_TOL
            )
        if not R_agree:
            fails.append("C6_R_cross_axis")
        if not centre_agree:
            fails.append("C6_centre_prior")
    converged = len(fails) == 0
    verdict = "PUPIL_EDGE_CONVERGED" if converged else "PUPIL_EDGE_UNCONVERGED"
    if single:
        verdict = (
            "PUPIL_EDGE_SUPPLEMENTARY"
            if converged
            else "PUPIL_EDGE_SUPPLEMENTARY_UNCONVERGED"
        )
    return {
        "verdict": verdict,
        "failing": fails,
        "C6_R_cross_axis": bool(R_agree) if not single else None,
        "C6_centre_prior": bool(centre_agree),
        "Rx_px": Rx,
        "Ry_px": Ry,
    }


def analyze_axis(
    axis: str,
    xs: np.ndarray,
    E: np.ndarray,
    first_order: dict[str, Any],
    ref: dict[str, Any],
    stats: list[dict[str, Any]],
) -> dict[str, Any]:
    fit = fit_pupil_profile(xs, E)
    res = evaluate_criteria(axis, xs, E, fit, first_order, ref, stats)
    return res


# --------------------------------------------------------------------------- #
# 仿真
# --------------------------------------------------------------------------- #
def run_simulate(args: argparse.Namespace) -> int:
    """离线仿真：植入已知 (cx, cy, R)，验证拟合与判据。"""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    cx0, cy0, R0 = 1050.0, 712.5, 262.0
    A = 3000.0
    kink_c1, kink_c2 = -2.0, 0.001
    noise_sd = 15.0
    rng = np.random.default_rng(args.seed)

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    def synth(
        axis: int, lo: float, hi: float, step: float, cc: float, R: float
    ) -> tuple[np.ndarray, np.ndarray]:
        xs = np.arange(lo, hi + 1e-9, step)
        E = A * seg_fraction((xs - cc) / R)
        xbar = float(xs.mean())
        E = E + kink_c1 * (xs - xbar) + kink_c2 * (xs - xbar) ** 2
        E = E + rng.normal(0.0, noise_sd, size=xs.size)
        return xs, E

    xs_x, E_x = synth(1, *SWEEP_X, cx0, R0)
    xs_y, E_y = synth(0, *SWEEP_Y, cy0, R0)

    fo = {"shift_from_zero_cam": EXPECTED_SHIFT_CAM}
    ref = {"zero_peak_counts": 2800.0}
    stats = [{"saturated_px": 0} for _ in range(xs_x.size + xs_y.size)]

    rx = analyze_axis("x", xs_x, E_x, fo, ref, stats)
    ry = analyze_axis("y", xs_y, E_y, fo, ref, stats)
    summary = _criteria_summary({"x": rx, "y": ry})

    fit_ok = (
        rx["fit"].get("converged")
        and ry["fit"].get("converged")
        and abs(rx["fit"]["cx"] - cx0) <= 20.0
        and abs(ry["fit"]["cx"] - cy0) <= 20.0
        and abs(rx["fit"]["R"] - R0) <= 20.0
        and abs(ry["fit"]["R"] - R0) <= 20.0
    )
    payload = {
        "mode": "simulate",
        "planted": {"cx": cx0, "cy": cy0, "R": R0},
        "recovered": {
            "cx": rx["fit"].get("cx"),
            "cy": ry["fit"].get("cx"),
            "Rx": rx["fit"].get("R"),
            "Ry": ry["fit"].get("R"),
        },
        "fit_recovers_planted": bool(fit_ok),
        "summary": summary,
        "x": rx,
        "y": ry,
    }
    S1B._write_json(out_root / "pupil_knife_sim.json", payload)
    logger.info(
        "仿真: 植入 cx={:.1f} cy={:.1f} R={:.1f} | 恢复 cx={:.2f} cy={:.2f} Rx={:.2f} Ry={:.2f} | fit_ok={} verdict={}",
        cx0,
        cy0,
        R0,
        rx["fit"].get("cx", float("nan")),
        ry["fit"].get("cx", float("nan")),
        rx["fit"].get("R", float("nan")),
        ry["fit"].get("R", float("nan")),
        fit_ok,
        summary["verdict"],
    )
    return 0 if fit_ok and summary["verdict"] == "PUPIL_EDGE_CONVERGED" else 1


# --------------------------------------------------------------------------- #
# 设备采集
# --------------------------------------------------------------------------- #
def run_device(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    started = time.perf_counter()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "pupil_knife_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-pupil-knife/1",
        "started": _iso(),
        "git_head": S1B._git_head(),
        "argv": sys.argv[1:],
        "method": {
            "pattern": "half_plane_tilt_knife",
            "blaze_used": False,
            "period": PERIOD,
            "expected_shift_cam": EXPECTED_SHIFT_CAM,
            "first_order_window_half_cam": FIRST_ORDER_HALF,
            "sweep_x": list(SWEEP_X),
            "sweep_y": list(SWEEP_Y),
            "dwell_s": DWELL_S,
        },
    }

    lock: Any = None
    cam: Any = None
    slm: Any = None
    lock_record: dict[str, Any] = {"acquired_utc": None, "released": None}
    try:
        verdict = wait_until_idle(
            float(args.wait_timeout_s),
            lock=DeviceLock.default(),
            own_paths=[Path(__file__).resolve()],
            slm_number=int(args.slm_number),
            cam_id=int(args.cam_id),
            cam_type=str(args.cam_type),
            exposure_ms=float(args.exposure_ms),
        )
        if not verdict.ok or verdict.lock is None:
            raise RuntimeError(f"设备未空闲: {verdict.headline()}")
        lock = verdict.lock
        lock_record = {
            "acquired_utc": S2B1._utc_now(),
            "path": str(getattr(lock, "path", "")),
            "wait_until_idle_s": float(args.wait_timeout_s),
            "released": None,
            "released_utc": None,
        }
        payload["bench_lock"] = lock_record
        S1B._write_json(out_root / "pupil_knife_manifest.json", payload)

        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=float(args.exposure_ms),
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        slm = Santec(
            slm_number=int(args.slm_number),
            wavelength=int(args.slm_wavelength),
            video_mode=0,
        )
        slm.open()
        # 采集前确保驱动板已就绪（duck-typed，仿真为 no-op）
        require_drive_board_entry(slm)
        enc_scale = 993
        payload["devices"] = {
            "camera": {"serial_number": str(cam.serial_number)},
            "slm": {
                "slm_number": args.slm_number,
                "serial_number": str(getattr(slm, "serial_number", "")),
            },
        }
        S1B._write_json(out_root / "pupil_knife_manifest.json", payload)

        # 平场（零级）→ 调曝光
        S2B1._display(slm, np.zeros((PANEL_H, PANEL_W), dtype=np.float64), enc_scale)
        time.sleep(DWELL_S)
        exp_ms, flat_frame, tune = S2B1._tune_exposure(cam, float(args.exposure_ms))
        payload["exposure"] = {
            "start_ms": float(args.exposure_ms),
            "final_ms": exp_ms,
            "tune": tune,
        }
        S1B._save_npy(
            out_root / "references" / "flat_start.npy", flat_frame.astype(np.uint16)
        )
        zero_peak = S1B._peak_xy(flat_frame)
        payload["references"] = {
            "flat_start": {
                "frame": "references/flat_start.npy",
                "peak_xy_cam": [zero_peak[0], zero_peak[1]],
                "peak": zero_peak[2],
                **S1B._frame_stats(flat_frame, FULL_SCALE),
            }
        }
        logger.info(
            "零级中心 cam=({:.1f},{:.1f}) peak={:.0f} exp={:.2f}ms",
            zero_peak[0],
            zero_peak[1],
            zero_peak[2],
            exp_ms,
        )

        # 全板倾斜参考帧（x、y 各一）→ 定位对应一级峰（掩零级），验证分离
        def _tilt_reference(axis: int) -> np.ndarray:
            n = PANEL_W if axis == 1 else PANEL_H
            tilt = 2.0 * np.pi * (np.arange(n, dtype=np.float64) % PERIOD) / PERIOD
            shape = (1, PANEL_W) if axis == 1 else (PANEL_H, 1)
            phase = np.broadcast_to(tilt.reshape(shape), (PANEL_H, PANEL_W)).copy()
            slm.display_data(
                slm.create_phase_from_array(phase, max_grayscale=enc_scale),
                wait_time_s=0.0,
                memory_number=None,
            )
            time.sleep(DWELL_S)
            return np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))

        tilt_ref_x = _tilt_reference(1)
        S1B._save_npy(
            out_root / "references" / "tilt_reference_x.npy",
            tilt_ref_x.astype(np.uint16),
        )
        fo_x = S2B1._first_order_peak(
            tilt_ref_x, (float(zero_peak[0]), float(zero_peak[1]))
        )
        tilt_ref_y = _tilt_reference(0)
        S1B._save_npy(
            out_root / "references" / "tilt_reference_y.npy",
            tilt_ref_y.astype(np.uint16),
        )
        fo_y = S2B1._first_order_peak(
            tilt_ref_y, (float(zero_peak[0]), float(zero_peak[1]))
        )
        payload["references"]["tilt_reference_x"] = {
            "frame": "references/tilt_reference_x.npy",
            "first_order_peak_cam": fo_x["peak_cam"],
            "shift_from_zero_cam": fo_x["shift_from_zero_cam"],
            "expected_shift_cam": EXPECTED_SHIFT_CAM,
        }
        payload["references"]["tilt_reference_y"] = {
            "frame": "references/tilt_reference_y.npy",
            "first_order_peak_cam": fo_y["peak_cam"],
            "shift_from_zero_cam": fo_y["shift_from_zero_cam"],
            "expected_shift_cam": EXPECTED_SHIFT_CAM,
        }
        logger.info(
            "一级峰 x 轴 cam=({:.1f},{:.1f}) shift={:.1f} px（期望 {:.1f}）",
            fo_x["peak_cam"][0],
            fo_x["peak_cam"][1],
            fo_x["shift_from_zero_cam"],
            EXPECTED_SHIFT_CAM,
        )
        logger.info(
            "一级峰 y 轴 cam=({:.1f},{:.1f}) shift={:.1f} px（期望 {:.1f}）",
            fo_y["peak_cam"][0],
            fo_y["peak_cam"][1],
            fo_y["shift_from_zero_cam"],
            EXPECTED_SHIFT_CAM,
        )
        fo_x_pos = tuple(float(v) for v in fo_x["peak_cam"])
        fo_y_pos = tuple(float(v) for v in fo_y["peak_cam"])
        ref_info = {"zero_peak_counts": float(zero_peak[2])}

        # 两轴落边扫描（--axis 可单独跑某轴，用于 y 轴补充扫掠，C1–C6 口径不变）
        results: dict[str, Any] = {}
        single_axis = args.axis != "both"
        axes = ("x", "y") if not single_axis else (args.axis,)
        axes_cfg = {
            "x": (SWEEP_X, 1, fo_x_pos, fo_x),
            "y": (SWEEP_Y, 0, fo_y_pos, fo_y),
        }
        for axis in axes:
            (lo, hi, step), ramp_axis, fo_pos, fo_axis = axes_cfg[axis]
            edges = np.arange(lo, hi + 1e-9, step)
            Es: list[float] = []
            stats_list: list[dict[str, Any]] = []
            for i, edge in enumerate(edges):
                phase = build_halfplane_ramp(float(edge), PERIOD, ramp_axis)
                frame, exp_ms, retakes = S2B1._grab_with_retake(
                    cam, slm, phase, enc_scale, exp_ms
                )
                st = S1B._frame_stats(frame, FULL_SCALE)
                stats_list.append(
                    {
                        "saturated_px": st["saturated_px"],
                        "peak": st["peak"],
                        "retakes": len(retakes),
                    }
                )
                w = S2B1._window_energy(frame, fo_pos[0], fo_pos[1], FIRST_ORDER_HALF)
                Es.append(float(w["E"]))
                S1B._save_npy(
                    out_root / "frames" / f"sweep_{axis}_{i:04d}.npy",
                    frame.astype(np.uint16),
                )
                if i % 10 == 0:
                    logger.info(
                        "{} 边 {:.0f} E={:.0f} sat={}",
                        axis,
                        edge,
                        Es[-1],
                        st["saturated_px"],
                    )
            xs = edges
            E = np.asarray(Es, dtype=np.float64)
            res = analyze_axis(axis, xs, E, fo_axis, ref_info, stats_list)
            results[axis] = {
                "xs": [float(v) for v in xs],
                "E": [float(v) for v in E],
                "frame_stats": stats_list,
                **res,
            }
            logger.info(
                "{} 轴: cx={:.1f} R={:.1f} rms_frac={:.3f} all_pass={}",
                axis,
                res["fit"].get("cx", float("nan")),
                res["fit"].get("R", float("nan")),
                res["fit"].get("rms_frac", float("nan")),
                res["all_pass"],
            )

        summary = _criteria_summary(results)
        payload["summary"] = summary
        payload["results"] = {
            ax: {
                "fit": results[ax]["fit"],
                "passes": results[ax]["passes"],
                "signal": results[ax]["signal"],
            }
            for ax in results
        }
        payload["finished"] = _iso()
        payload["elapsed_s"] = round(time.perf_counter() - started, 2)
        S1B._write_json(out_root / "pupil_knife_manifest.json", payload)

        # 裁定 markdown
        lines = [
            "# 无 blaze 落边测量裁定",
            "",
            "- 模式：设备采集（无 blaze 半平面倾斜落边）",
            f"- 一级位移：{EXPECTED_SHIFT_CAM:.1f} 相机 px（周期 {PERIOD}，零级不做信号）",
            f"- 平场零级中心：({zero_peak[0]:.1f}, {zero_peak[1]:.1f})，曝光 {exp_ms:.2f} ms",
            f"- 一级实测位移：x 轴 {fo_x['shift_from_zero_cam']:.1f} 相机 px，"
            f"y 轴 {fo_y['shift_from_zero_cam']:.1f} 相机 px",
            "",
            "## 判据（预登记）",
            "",
        ]
        for ax in ("x", "y"):
            r = results[ax]
            lines.append(f"### {ax} 轴")
            for cid in (
                "C1_saturation",
                "C2_separation",
                "C3_signal_range",
                "C4_monotone_fall",
                "C5_fit_quality",
            ):
                lines.append(f"- {cid}: {'通过' if r['passes'][cid] else '未通过'}")
            f = r["fit"]
            lines.append(
                f"- 拟合 cx={f.get('cx', float('nan')):.1f} R={f.get('R', float('nan')):.1f} "
                f"rms_frac={f.get('rms_frac', float('nan')):.3f}"
            )
            lines.append("")
        lines.append(f"## 裁定：{summary['verdict']}")
        if summary["failing"]:
            lines.append("")
            lines.append("未通过项：" + "、".join(summary["failing"]))
        lines.append("")
        (out_root / "PUPIL_KNIFE_VERDICT.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )
        logger.info("裁定：{} 未通过项 {}", summary["verdict"], summary["failing"])
        return 0 if summary["verdict"] == "PUPIL_EDGE_CONVERGED" else 2
    except Exception:
        logger.exception("落边采集失败")
        payload["error"] = _iso()
        payload["summary"] = {"verdict": "PUPIL_EDGE_ERROR", "failing": ["exception"]}
        try:
            S1B._write_json(out_root / "pupil_knife_manifest.json", payload)
        except Exception:
            pass
        return 3
    finally:
        slm_closed = False
        cam_closed = False
        if slm is not None:
            try:
                slm.close()
                slm_closed = True
            except Exception as exc:
                logger.error("SLM 关闭失败: {}", exc)
            rel = getattr(slm, "release", None)
            if callable(rel):
                try:
                    rel()
                except Exception as exc:
                    logger.warning("SLM release 失败: {}", exc)
        if cam is not None:
            try:
                cam.close()
                cam_closed = True
            except Exception as exc:
                logger.error("CCD 关闭失败: {}", exc)
        payload["cleanup"] = {
            "slm_closed": slm_closed,
            "camera_closed": cam_closed,
            "lock_released": False,
        }
        try:
            S1B._write_json(out_root / "pupil_knife_manifest.json", payload)
        except Exception:
            pass
        if lock is not None:
            try:
                lock.release()
                locked = lock.is_locked
                locked = locked() if callable(locked) else locked
                payload["cleanup"]["lock_released"] = not bool(locked)
            except Exception as exc:
                logger.error("锁释放失败: {}", exc)
            try:
                S1B._write_json(out_root / "pupil_knife_manifest.json", payload)
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", required=True, type=str, help="输出目录")
    p.add_argument("--simulate", action="store_true", help="离线仿真，不接设备")
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--slm-wavelength", type=int, default=1064)
    p.add_argument("--cam-type", type=str, default="daheng")
    p.add_argument("--cam-id", type=str, default="0")
    p.add_argument("--exposure-ms", type=float, default=0.1)
    p.add_argument("--wait-timeout-s", type=float, default=600.0)
    p.add_argument(
        "--axis",
        choices=("both", "x", "y"),
        default="both",
        help="both=两轴落边（预登记默认）；x/y=单轴补充扫掠（C6 跨轴判据需离线合并）",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.simulate:
        return run_simulate(args)
    return run_device(args)


if __name__ == "__main__":
    main()
