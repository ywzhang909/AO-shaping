"""Post-rotation SLM pupil radius r* — half-plane boundary-scan occlusion.

Why this measurement (2026-12-14)
--------------------------------
The 2026-12-11 90-degree physical SLM rotation invalidated the pre-rotation
occlusion radius (r=480, relative to disc diameter, no absolute anchor).  The
2026-12-14 illumination-pupil scan put the post-rotation pupil centre at panel
(1320.0, 824.5) with a soft fall (x edge 1680 -> r~360; y edge 1012 -> r~187),
so this run re-measures the pupil radius *r*** with a sharper, zero-order-free
method: the half-plane tilt knife edge (same method validated offline on
12-11 and used by ``hwverify_pupil_knife_edge_20261212.py``), but anchored to
the post-rotation geometry and run as **two independent passes per axis**.

Method
------
Phase (no blaze; the phase is continuous at the boundary, the kink is in the
gradient — this is not the banned disk blaze):
    axis = 1 (boundary is a vertical line x = x0):
        phi(x, y) = 0                                     for x < x0
        phi(x, y) = 2*pi*((x - x0) mod PERIOD)/PERIOD     for x >= x0
    axis = 0 is the same in y (boundary y = y0, ramp along y).

A full-panel tilt reference frame locates the first order empirically
(direction-agnostic: it is the brightest spot outside the zero-order core).  The
sweep then measures the background-subtracted energy in a fixed window at that
first order.  As the boundary sweeps across the illuminated pupil, that energy
follows the circular-segment area of the pupil on the tilted side:

    E(x0) = A * f((x0 - cx)/R) + c0 + c1*(x0 - xbar) [+ c2*(x0 - xbar)^2]
    f(u)  = 1                     for u < -1     (whole pupil tilted -> E=max)
    f(u)  = 0.5 - (u*sqrt(1-u^2) + asin(u))/pi   for |u| <= 1
    f(u)  = 0                     for u > 1      (nothing tilted -> E=0)

The fitted ``R`` is the pupil radius in **panel pixels**, anchored absolutely by
the fitted ``cx`` (the pupil centre on that axis).  ``cx`` is compared against
the 2026-12-14 panel_locate centre (1320.0, 824.5) to close the absolute
calibration.

Pre-flight
----------
1. ``require_drive_board_entry(slm)`` — returning an ID is a transient false
   alarm (2026-12-01 run6 precedent); raising ``SLMDriveBoardError`` is a real
   fault (2026-10-22 / 2026-11-05 precedents; panel not modulating, data
   invalid) and stops the run with needs-decision.
2. 0/pi half-disc modulation check at the post-rotation centre — centre
   intensity ratio must drop (gate < 0.95), referenced against the S1b
   measured value (0.80832, total energy 1.00764).  Used as a modulation
   on/off discriminator; if the ratio is not near 0.808 that is recorded but
   does not by itself stop the run (geometry shift), only ratio >= 0.95 does.
3. exposure <= 0.1 ms, peak far from 4095, saturation = 0; camera SN, bit
   depth and window recorded.

Verdict
-------
Per axis: two independent passes' fitted ``R`` must differ by <= 4 px
(``TWO_PASS_R_TOL``).  No relaxation, no new criteria.
- Both passes pass C1-C5b AND |R1 - R2| <= 4 px  -> r*_axis = 0.5*(R1+R2),
  verdict OK.
- C1 (saturation) fails, modulation pre-check fails, device will not open, or
  |R1 - R2| > 4 px  -> HARD failure, needs-decision.
- No clear knee (C4 monotone fall) or unstable fit (C5/C5b) -> INSUFFICIENT,
  report what is missing, do not fit a number for that direction.

Release (finally, every path): SLM close/release -> camera close -> lock
release; ``bench.lock`` removed; ``device_release.json`` written.

Device discipline (docs/dev/hardware_discipline.md):
    - ``DeviceLock`` + ``wait_until_idle`` before opening; -10002 is the
      physical-layer stop (no retry); no repeated open/close pairs < 200 s
      apart (use ``--post-acquire-delay-s`` when queued); release the lock in
      ``finally``.  Child processes run lock-free under the parent-held lock
      (prior 220 s idle wait crashed with 0xc000070a).
"""

from __future__ import annotations

import argparse
import hashlib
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
FULL_SCALE = S2B1.FULL_SCALE          # 4095
SAT_LEVEL = S2B1.SAT_LEVEL            # 3890.25 (0.95 * full_scale)
DWELL_S = S2B1.DWELL_S
ZERO_ORDER_MASK_R = S2B1.ZERO_ORDER_MASK_R

# 落边测量参数（无 blaze 半平面倾斜；与 12-11 knife-edge 相同口径）
PERIOD = 32  # 周期（面板 px）；shift = TILT_SHIFT_SCALE / PERIOD
EXPECTED_SHIFT_CAM = float(tilt_shift_px(PERIOD))
FIRST_ORDER_HALF = 64          # 一级窗半宽（cam px）
MIN_SHIFT_CAM = 150.0          # C2：一级峰离零级核心的最小位移
NOISE_TAIL = 8                 # 噪声估计取曲线尾端点数
SIGNAL_MIN_RANGE = 500.0       # C3：E 跨度下限（counts）
SIGNAL_MIN_SNR = 20.0          # C3：E_max / 噪声底下限
MONO_MAX_REVERSAL = 0.10       # C4：5%->95% 跨度内最大允许反转
FIT_MAX_RESID = 0.05           # C5：拟合 RMS 残差上限（相对 E 范围）
R_MIN, R_MAX = 50.0, 700.0     # R 拟合界（面板 px）
FIT_STABILITY_R_TOL = 0.10     # C5b：R_quad vs R_lin 相对差上限
FIT_STABILITY_CX_TOL = 40.0    # C5b：cx_quad vs cx_lin 绝对差上限（px）

# 后旋转几何（2026-12-14 illumination-pupil / panel_locate）
PUPIL_CENTRE_PANEL = (1320.0, 824.5)   # 面板 px
CENTRE_PRIOR_TOL = 80.0                # cx 相对先验的容差（C6 centre prior）

# 扫掠界（后旋转；由 2026-12-14 落区 960->1680 (x) / 637->1012 (y) 加平台）
# x: 中心 1320 +-540；y: 中心 824.5 +-380（面板高 1200，底缘 1190 留边）
SWEEP_X = (780.0, 1860.0, 15.0)
SWEEP_Y = (420.0, 1190.0, 15.0)

# 0/pi 半盘调制预检（后旋转中心；半径覆盖光瞳且不越面板）
PRECHECK_RADIUS = 360.0
MOD_RATIO_S1B = 0.80832        # S1b 实测中心强度比（参考）
MOD_RATIO_TOL = 0.10           # 与 S1b 的接近带
MOD_RATIO_GATE_HI = 0.95       # >= 此值 => 中心未明显下降 => 调制未确认
MOD_RATIO_GATE_LO = 0.05       # <= 此值 => 测量退化（不应出现）

# 两遍 r* 一致性（固定，不放松）
TWO_PASS_R_TOL = 4.0
# 两遍 d* 位移门（#267 冻结 §2.2：|d*1 - d*2| <= 4.0 px）
TWO_PASS_DSTAR_TOL = 4.0
# d* 定义（§1.3）：E 从信号范围顶落到 5%（95% 下降）处的边界位置
DSTAR_LEVEL_FRAC = 0.05

MAX_EXPOSURE_MS = 5.0
EXPOSURE_CAP_MS = 0.1          # 本轮硬上限（任务要求 <= 0.1 ms）
ENERGY_RATIO_S1B = 1.00764     # S1b 实测总能量比（参考）
ENCODING_SCALE = 993

# --------------------------------------------------------------------------- #
# 相位构造（半平面倾斜；与 12-11 knife-edge 相同）
# --------------------------------------------------------------------------- #
def build_halfplane_ramp(
    edge: float,
    period: float = PERIOD,
    axis: int = 1,
    panel_shape: tuple[int, int] = (PANEL_H, PANEL_W),
) -> np.ndarray:
    """Half-plane tilt: 0 on one side of ``edge``, a 2*pi ramp on the other.

    The phase is continuous at the edge (both sides are 0 there), so the
    pattern carries a kink in its *gradient*, not a phase step.  ``axis`` = 1
    ramps along x (boundary x = edge), ``axis`` = 0 ramps along y (boundary
    y = edge).
    """
    height, width = int(panel_shape[0]), int(panel_shape[1])
    n = width if axis == 1 else height
    coords = np.arange(n, dtype=np.float64)
    t = np.where(coords < edge, 0.0, (coords - edge) % float(period) / float(period))
    phase = 2.0 * np.pi * t
    if axis == 1:
        return np.broadcast_to(phase.reshape(1, width), (height, width)).copy()
    return np.broadcast_to(phase.reshape(height, 1), (height, width)).copy()


def build_precheck_phases(
    cx: float, cy: float, radius: float
) -> dict[str, np.ndarray]:
    """0/pi half-disc at an arbitrary panel centre (post-rotation).

    ``S1B.build_d1_phases`` is hard-coded to the pre-rotation centre
    (1050, 712) / radius 262; this builds the same discriminator at the
    post-rotation pupil centre (1320, 824.5).
    """
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2
    half = disk & (xx >= cx)
    stepped = np.where(half, np.pi, 0.0)
    return {
        "flat": np.zeros((PANEL_H, PANEL_W), dtype=np.float64),
        "stepped": stepped.astype(np.float64),
        "mask": disk.astype(np.uint8),
        "half": half.astype(np.uint8),
    }


# --------------------------------------------------------------------------- #
# 分析核心（与 12-11 knife-edge 相同判据，几何常数已按后旋转更新）
# --------------------------------------------------------------------------- #
def seg_fraction(u: np.ndarray) -> np.ndarray:
    """Fraction of a circular pupil on the tilted side, in u = (x0-cx)/R."""
    u = np.asarray(u, dtype=np.float64)
    mid = (u > -1.0) & (u < 1.0)
    uc = np.clip(u, -1.0, 1.0)  # 避免 where 两分支都求值时 arcsin 越界告警
    f = np.where(
        mid,
        0.5
        - (
            uc * np.sqrt(np.clip(1.0 - uc**2, 0.0, None)) + np.arcsin(uc)
        )
        / np.pi,
        np.where(u <= -1.0, 1.0, 0.0),
    )
    return f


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


def d_star_position(xs: np.ndarray, E: np.ndarray, frac: float = DSTAR_LEVEL_FRAC) -> float:
    """#267 §1.3: boundary position where E falls 95% of its range (5% remaining)."""
    xs = np.asarray(xs, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    e_lo, e_hi = float(E.min()), float(E.max())
    rng = e_hi - e_lo
    if rng <= 1e-9:
        return float("nan")
    level = e_lo + float(frac) * rng
    d_star, _ = _crossings(xs, E, level, level)
    return float(d_star)


def _assert_edges_in_panel(axis: str, edges: np.ndarray) -> None:
    """#267 §1.2: boundary line stays inside the panel with sampling margin."""
    dim = PANEL_W if axis == "x" else PANEL_H
    e_min, e_max = float(edges.min()), float(edges.max())
    if edges.size == 0 or e_min < 10.0 or dim - e_max < 10.0:
        raise ValueError(
            f"axis={axis} sweep [{e_min}, {e_max}] violates panel {dim} margin (>=10 px)"
        )


def _jsonable(value: Any) -> Any:
    """Convert numpy containers/scalars for analysis.json."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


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

    p0 = np.array([best[2][0], best[0], best[1], *best[2][1:]])
    lb = [0.2 * rng, lo + 5.0, R_MIN, e_lo - 1.0 * rng, -5.0 * rng]
    ub = [2.0 * rng, hi - 5.0, R_MAX, e_hi + 1.0 * rng, 5.0 * rng]
    if use_quad:
        lb.append(-5.0 * rng)
        ub.append(5.0 * rng)

    # 初值界保护：R 必须落在 [R_MIN, R_MAX]，cx 必须在 [lo+5, hi-5]
    p0[2] = float(np.clip(p0[2], R_MIN, R_MAX))
    p0[1] = float(np.clip(p0[1], lo + 5.0, hi - 5.0))

    try:
        sol = least_squares(resid, p0, bounds=(lb, ub), method="trf", max_nfev=4000)
    except Exception as exc:  # policy: 拟合失败按不收敛处理
        return {"converged": False, "reason": f"least_squares: {exc}"}

    A, cx, R, c0, c1, *rest = sol.x
    rms = float(np.sqrt(float((resid(sol.x) ** 2).mean())))
    rms_frac = rms / max(rng, 1e-9)
    return {
        "converged": bool(sol.success) or rms_frac <= FIT_MAX_RESID,
        "reason": None if sol.success else "least_squares_not_success",
        "A": float(A),
        "cx": float(cx),
        "R": float(R),
        "c0": float(c0),
        "c1": float(c1),
        "c2": float(rest[0]) if rest else None,
        "rms": rms,
        "rms_frac": rms_frac,
        "n_evals": int(sol.nfev),
        "use_quad": bool(use_quad),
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
    """Apply the pre-registered criteria C1-C5b for one axis.  Returns pass/fail."""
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
        "d_star_px": d_star_position(xs, E),
        "fit": fit,
        "fit_linear": lin,
    }


def _criteria_summary(ax_results: dict[str, Any]) -> dict[str, Any]:
    """C6 cross-axis R agreement + centre prior; overall per-axis verdicts.

    Unlike the 12-11 knife-edge (single pass, C6 required), this run measures
    *two passes per axis*; the primary verdict gate is the two-pass R
    agreement (TWO_PASS_R_TOL).  C6 cross-axis agreement is reported but is
    informational here (a rotated circular pupil keeps Rx == Ry; a failure
    points to an elliptical pupil or a panel-edge-clipped y scan).
    """
    fails: list[str] = []
    for ax in ax_results:
        for cid in ax_results[ax]["passes"]:
            if not ax_results[ax]["passes"][cid]:
                fails.append(f"{ax}.{cid}")

    # 中心先验一致性（面板_locate 锚点）
    centre_agree = True
    centre_dev: dict[str, float] = {}
    for ax in sorted(ax_results):
        prior = PUPIL_CENTRE_PANEL[1 if ax == "y" else 0]
        fit = ax_results[ax]["fit"]
        if fit.get("converged"):
            centre_dev[ax] = abs(fit["cx"] - prior)
            if centre_dev[ax] > CENTRE_PRIOR_TOL:
                centre_agree = False
                fails.append(f"{ax}.C6_centre_prior")
        else:
            centre_agree = False
            fails.append(f"{ax}.C6_centre_prior")

    # 跨轴 R 一致性（信息性）
    R_agree = True
    cross_dev: float | None = None
    if all(k in ax_results for k in ("x", "y")):
        fx = ax_results["x"]["fit"]
        fy = ax_results["y"]["fit"]
        if fx.get("converged") and fy.get("converged"):
            cross_dev = abs(fx["R"] - fy["R"]) / max(fx["R"], fy["R"])
            R_agree = bool(cross_dev <= 0.10)
            if not R_agree:
                fails.append("C6_R_cross_axis")

    return {
        "fails": fails,
        "centre_prior_agree": centre_agree,
        "centre_deviation_px": centre_dev,
        "cross_axis_R_agree": R_agree,
        "cross_axis_R_dev": cross_dev,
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
    return evaluate_criteria(axis, xs, E, fit, first_order, ref, stats)


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_full() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _grab(cam: Any) -> np.ndarray:
    return np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))


def _tilt_reference(cam: Any, slm: Any, axis: int, enc_scale: int) -> np.ndarray:
    """Full-panel 2*pi ramp in one axis -> locates the first order empirically."""
    n = PANEL_W if axis == 1 else PANEL_H
    tilt = 2.0 * np.pi * (np.arange(n, dtype=np.float64) % PERIOD) / PERIOD
    shape = (1, PANEL_W) if axis == 1 else (PANEL_H, 1)
    phase = np.broadcast_to(tilt.reshape(shape), (PANEL_H, PANEL_W)).copy()
    S2B1._display(slm, phase, enc_scale)
    time.sleep(DWELL_S)
    return _grab(cam)


# --------------------------------------------------------------------------- #
# 仿真
# --------------------------------------------------------------------------- #
def run_simulate(args: argparse.Namespace) -> int:
    """离线仿真：植入已知 (cx, cy, R)，验证拟合与判据（后旋转几何）。"""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    cx0, cy0 = PUPIL_CENTRE_PANEL
    R0 = 262.0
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
    S1B._write_json(out_root / "halfplane_sim.json", payload)
    logger.info(
        "仿真: 植入 cx={:.1f} cy={:.1f} R={:.1f} | 恢复 cx={:.2f} cy={:.2f} "
        "Rx={:.2f} Ry={:.2f} | fit_ok={}",
        cx0, cy0, R0,
        rx["fit"].get("cx"), ry["fit"].get("cx"),
        rx["fit"].get("R"), ry["fit"].get("R"), fit_ok,
    )
    return 0 if fit_ok else 1


# --------------------------------------------------------------------------- #
# 设备运行
# --------------------------------------------------------------------------- #
def run_device(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import SLMDriveBoardError, Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    started = time.perf_counter()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "halfplane_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-halfplane/1",
        "started": _iso(),
        "git_head": S1B._git_head(),
        "argv": sys.argv[1:],
        "method": {
            "pattern": "half_plane_tilt_boundary",
            "blaze_used": False,
            "period": PERIOD,
            "expected_shift_cam": EXPECTED_SHIFT_CAM,
            "first_order_window_half_cam": FIRST_ORDER_HALF,
            "sweep_x": list(SWEEP_X),
            "sweep_y": list(SWEEP_Y),
            "executed_axes": list(("x", "y") if args.axis == "both" else (args.axis,)),
            "dwell_s": DWELL_S,
            "pupil_centre_panel": list(PUPIL_CENTRE_PANEL),
            "precheck_radius": PRECHECK_RADIUS,
            "two_pass_r_tol": TWO_PASS_R_TOL,
            "two_pass_dstar_tol": TWO_PASS_DSTAR_TOL,
            "dstar_level_frac": DSTAR_LEVEL_FRAC,
        },
    }

    # 前置门：新几何调制预检（裁定 C：不沿用旧 S1b 门；须为新预注册 PASS 记录）
    precheck_path = Path(args.precheck_manifest)
    precheck_doc = json.loads(precheck_path.read_text(encoding="utf-8"))
    pre_checks = dict((precheck_doc.get("judge") or {}).get("checks") or {})
    pre_exposure = float((precheck_doc.get("exposure") or {}).get("final_ms", float("nan")))
    pre_rpost = float(precheck_doc.get("R_post", float("nan")))
    pre_ok = bool(
        precheck_doc.get("verdict") == "PASS"
        and all(pre_checks.get(k) is True for k in ("P1", "P2", "P3", "P4", "P5", "R0_pair"))
        and MOD_RATIO_GATE_LO < pre_rpost < MOD_RATIO_GATE_HI
        and pre_exposure <= EXPOSURE_CAP_MS
    )
    precheck_ref = {
        "prereg": "report/beam-shaping/logs/plans/modulation_precheck_postrotation_prereg_20261214.md",
        "manifest": str(precheck_path).replace("\\", "/"),
        "manifest_sha256": hashlib.sha256(precheck_path.read_bytes()).hexdigest(),
        "verdict": precheck_doc.get("verdict"),
        "R_post": pre_rpost,
        "exposure_final_ms": pre_exposure,
        "checks": pre_checks,
        "gate_center": [MOD_RATIO_GATE_LO, MOD_RATIO_GATE_HI],
        "accepted": pre_ok,
    }
    payload["precheck"] = precheck_ref
    if not pre_ok:
        payload["hard_fail"] = {"kind": "modulation_precheck_not_pass", "detail": precheck_ref}
        payload["error"] = "new-geometry modulation precheck is not PASS; stop before y scan"
        S1B._write_json(out_root / "halfplane_manifest.json", payload)
        logger.error("新几何调制预检未 PASS，按纪律停手（不启扫描）")
        return 2

    # 采前冻结 config.json（#267 §0/§1：全部冻结项、扫描网格、判据；此后不改）
    axes_planned = ("x", "y") if args.axis == "both" else (args.axis,)
    grid_defs = {"x": SWEEP_X, "y": SWEEP_Y}
    sweep_grids = {
        ax: {
            "lo": float(grid_defs[ax][0]),
            "hi": float(grid_defs[ax][1]),
            "step": float(grid_defs[ax][2]),
            "n_points": int(
                np.arange(grid_defs[ax][0], grid_defs[ax][1] + 1e-9, grid_defs[ax][2]).size
            ),
            "executed": ax in axes_planned,
        }
        for ax in ("x", "y")
    }
    enc_scale_planned = int(args.enc_scale) if args.enc_scale else ENCODING_SCALE
    config_doc: dict[str, Any] = {
        "schema": "issue267-halfplane-config/1",
        "frozen_at_utc": _iso_full(),
        "plan": "report/beam-shaping/logs/plans/issue267_halfplane_pupil_edge_20261214.md",
        "issue": 267,
        "git_head": payload["git_head"],
        "panel_hw": [PANEL_H, PANEL_W],
        "full_scale": FULL_SCALE,
        "sat_level": SAT_LEVEL,
        "period_px": PERIOD,
        "encoding_scale": enc_scale_planned,
        "first_order_half_cam_px": FIRST_ORDER_HALF,
        "pupil_centre_prior_panel": list(PUPIL_CENTRE_PANEL),
        "centre_prior_tol_px": CENTRE_PRIOR_TOL,
        "sweep_grids_px": sweep_grids,
        "executed_axes": list(axes_planned),
        "passes_per_axis": 2,
        "two_pass_r_tol_px": TWO_PASS_R_TOL,
        "two_pass_dstar_tol_px": TWO_PASS_DSTAR_TOL,
        "dstar_level_frac": DSTAR_LEVEL_FRAC,
        "exposure_cap_ms": EXPOSURE_CAP_MS,
        "initial_exposure_ms": float(args.exposure_ms),
        "reference_frame": "full-panel tilt phase, no occlusion; independent per pass",
        "noise_tail_points": NOISE_TAIL,
        "dwell_s": DWELL_S,
        "boundary_definition": {
            "y": "phi(x,y)=0 for y<y0; 2*pi*((y-y0) mod PERIOD)/PERIOD for y>=y0",
            "x": "phi(x,y)=0 for x<x0; 2*pi*((x-x0) mod PERIOD)/PERIOD for x>=x0",
        },
        "criteria": {
            "C1_saturation_max_px": 0,
            "C2_min_shift_cam_px": MIN_SHIFT_CAM,
            "C3_signal_min_range_counts": SIGNAL_MIN_RANGE,
            "C3_signal_min_snr": SIGNAL_MIN_SNR,
            "C4_mono_max_reversal_frac": MONO_MAX_REVERSAL,
            "C5_fit_max_resid_frac": FIT_MAX_RESID,
            "C5_r_range_px": [R_MIN, R_MAX],
            "C5b_r_rel_tol": FIT_STABILITY_R_TOL,
            "C5b_cx_tol_px": FIT_STABILITY_CX_TOL,
            "C6_centre_prior_tol_px": CENTRE_PRIOR_TOL,
        },
        "devices_planned": {
            "slm_number": int(args.slm_number),
            "slm_wavelength_nm": int(args.slm_wavelength),
            "cam_type": str(args.cam_type),
            "cam_id": int(args.cam_id),
            "laser_nm": 1064,
        },
        "precheck": precheck_ref,
        "argv": sys.argv[1:],
    }
    S1B._write_json(out_root / "config.json", config_doc)
    payload["config"] = "config.json"
    payload["config_sha256"] = hashlib.sha256(
        (out_root / "config.json").read_bytes()
    ).hexdigest()

    lock: Any = None
    cam: Any = None
    slm: Any = None
    lock_record: dict[str, Any] = {"acquired_utc": None, "released": None}
    hard_fail: dict[str, Any] | None = None
    try:
        verdict = wait_until_idle(
            float(args.wait_until_idle),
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
            "acquired_utc": _iso_full(),
            "path": str(getattr(lock, "path", "")),
            "wait_until_idle_s": float(args.wait_until_idle),
            "released": None,
            "released_utc": None,
            "verdict_reason": getattr(verdict, "reason", None),
            "holder": getattr(verdict, "holder", None),
        }
        payload["bench_lock"] = lock_record
        S1B._write_json(out_root / "halfplane_manifest.json", payload)

        if float(args.post_acquire_delay_s) > 0:
            logger.info(
                "持锁空等 {:.0f}s（避免 SLM open 间隔 <200s）",
                float(args.post_acquire_delay_s),
            )
            time.sleep(float(args.post_acquire_delay_s))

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

        # 采集前确保驱动板已就绪；分支：返回 ID = 瞬时误报，抛错 = 真实故障
        drive_board: dict[str, Any]
        try:
            db_id = require_drive_board_entry(slm)
            drive_board = {
                "status": "ok",
                "drive_board_id": str(db_id),
                "real_fault": False,
            }
            logger.info("驱动板就绪: {}（瞬时误报先例，继续）", db_id)
        except SLMDriveBoardError as exc:
            drive_board = {
                "status": "real_fault",
                "drive_board_id": None,
                "real_fault": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
            logger.error(
                "驱动板真实故障（面板不调制，数据无效），按纪律停手: {}", exc
            )
            hard_fail = {
                "kind": "drive_board_real_fault",
                "detail": drive_board,
            }
            raise RuntimeError("drive board real fault; stop per discipline") from exc
        except Exception as exc:  # 真机模式不允许跳过驱动板断言
            drive_board = {
                "status": "check_unavailable",
                "drive_board_id": None,
                "real_fault": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
            logger.error("驱动板断言无法执行（不可跳过），停手: {}", exc)
            hard_fail = {
                "kind": "drive_board_check_unavailable",
                "detail": drive_board,
            }
            raise RuntimeError("drive board check unavailable; may not skip") from exc

        enc_scale = int(args.enc_scale) if args.enc_scale else ENCODING_SCALE
        payload["devices"] = {
            "camera": {
                "serial_number": str(cam.serial_number),
                "model": str(getattr(cam, "model", "")),
                "bit_depth": 12,
                "full_scale": int(FULL_SCALE),
            },
            "slm": {
                "slm_number": int(args.slm_number),
                "serial_number": str(getattr(slm, "serial_number", "")),
                "drive_board": drive_board,
                "two_pi_grayscale": int(enc_scale),
                "panel_res": [PANEL_W, PANEL_H],
            },
        }
        S1B._write_json(out_root / "halfplane_manifest.json", payload)

        # ---- 平场（零级）→ 调曝光 ----
        S2B1._display(slm, np.zeros((PANEL_H, PANEL_W), dtype=np.float64), enc_scale)
        time.sleep(DWELL_S)
        exp_ms, flat_frame, tune = S2B1._tune_exposure(cam, float(args.exposure_ms))
        payload["exposure"] = {
            "start_ms": float(args.exposure_ms),
            "final_ms": exp_ms,
            "tune": tune,
        }
        (out_root / "references").mkdir(parents=True, exist_ok=True)
        S1B._save_npy(out_root / "references" / "flat_start.npy", flat_frame.astype(np.uint16))
        zero_peak = S1B._peak_xy(flat_frame)
        payload["references"] = {
            "flat_start": {
                "frame": "references/flat_start.npy",
                "peak_xy_cam": [zero_peak[0], zero_peak[1]],
                "peak": zero_peak[2],
                "exposure_ms": exp_ms,
            }
        }
        S1B._write_json(out_root / "halfplane_manifest.json", payload)
        if exp_ms > EXPOSURE_CAP_MS:
            hard_fail = {"kind": "exposure_over_cap", "exposure_ms": exp_ms,
                         "cap_ms": EXPOSURE_CAP_MS}
            raise RuntimeError(f"曝光 {exp_ms:.4f} ms 超过上限 {EXPOSURE_CAP_MS} ms")
        logger.info(
            "平场峰值 cam=({:.1f},{:.1f}) peak={:.0f} exp={:.4f} ms",
            zero_peak[0], zero_peak[1], zero_peak[2], exp_ms,
        )

        # ---- 0/pi 半盘调制预检（后旋转中心）----
        phases = build_precheck_phases(*PUPIL_CENTRE_PANEL, PRECHECK_RADIUS)
        f0, exp_ms, ret0 = S2B1._grab_with_retake(
            cam, slm, phases["flat"], enc_scale, exp_ms
        )
        f1, exp_ms, ret1 = S2B1._grab_with_retake(
            cam, slm, phases["flat"], enc_scale, exp_ms
        )
        f2, exp_ms, ret2 = S2B1._grab_with_retake(
            cam, slm, phases["stepped"], enc_scale, exp_ms
        )
        f3, exp_ms, ret3 = S2B1._grab_with_retake(
            cam, slm, phases["flat"], enc_scale, exp_ms
        )
        for nm, fr in (("precheck_f0", f0), ("precheck_f2", f2)):
            S1B._save_npy(out_root / "references" / f"{nm}.npy", fr.astype(np.uint16))
        d1 = S1B.analyze_d1(
            f0, f1, f2, f3,
            float(zero_peak[0]), float(zero_peak[1]), float(FULL_SCALE),
        )
        center_ratio = float(d1["center_intensity_ratio_f2_over_f0"])
        center_ratio_back = float(d1["center_intensity_ratio_f3_over_f0"])
        total_ratio = float(f2.sum()) / max(float(f0.sum()), 1e-9)
        precheck = {
            "centre_panel": list(PUPIL_CENTRE_PANEL),
            "radius_panel": PRECHECK_RADIUS,
            "zero_peak_cam": [float(zero_peak[0]), float(zero_peak[1])],
            "center_intensity_ratio": center_ratio,
            "center_ratio_flat_back": center_ratio_back,
            "total_energy_ratio_f2_over_f0": total_ratio,
            "s1b_reference_ratio": MOD_RATIO_S1B,
            "near_s1b": bool(abs(center_ratio - MOD_RATIO_S1B) <= MOD_RATIO_TOL),
            "retakes": len(ret0) + len(ret1) + len(ret2) + len(ret3),
            "frames": {
                "f0": "references/precheck_f0.npy",
                "f2": "references/precheck_f2.npy",
            },
        }
        payload["precheck"] = precheck
        S1B._write_json(out_root / "halfplane_manifest.json", payload)
        logger.info(
            "预检 0/pi 半盘: 中心比={:.4f}（S1b 参考 {:.4f}, 接近={}）"
            " 总能量比={:.4f}（S1b 参考 1.00764）",
            center_ratio, MOD_RATIO_S1B, precheck["near_s1b"], total_ratio,
        )
        energy_ok = abs(total_ratio - ENERGY_RATIO_S1B) <= MOD_RATIO_TOL
        precheck["energy_near_s1b"] = bool(energy_ok)
        precheck["exposure_ms"] = float(exp_ms)
        # #267 §0: 与 S1b 参考 0.808 的偏离只记录、不单独停止；硬门是
        # 中心强度比必须 <0.95（且 >0.05 退化界）与曝光 <= 上限。
        precheck["near_s1b_recorded_only"] = True
        precheck["gate_center_hi"] = MOD_RATIO_GATE_HI
        precheck["gate_exposure_ms"] = EXPOSURE_CAP_MS
        if (
            not (MOD_RATIO_GATE_LO < center_ratio < MOD_RATIO_GATE_HI)
            or exp_ms > EXPOSURE_CAP_MS
        ):
            hard_fail = {
                "kind": "modulation_precheck_failed",
                "center_intensity_ratio": center_ratio,
                "total_energy_ratio": total_ratio,
                "exposure_ms": exp_ms,
                "gate_center": [MOD_RATIO_S1B - MOD_RATIO_TOL, MOD_RATIO_S1B + MOD_RATIO_TOL],
                "gate_energy": [ENERGY_RATIO_S1B - MOD_RATIO_TOL, ENERGY_RATIO_S1B + MOD_RATIO_TOL],
            }
            S1B._write_json(out_root / "halfplane_manifest.json", payload)
            raise RuntimeError(
                f"调制预检失败: 中心比 {center_ratio:.4f} / 总能量比 "
                f"{total_ratio:.4f} / 曝光 {exp_ms:.4f} ms 未满足门限"
            )

        # ---- 逐轴两遍落边扫掠 ----
        axes = ("x", "y") if args.axis == "both" else (args.axis,)
        axes_cfg = {"x": (SWEEP_X, 1), "y": (SWEEP_Y, 0)}
        ref_info = {"zero_peak_counts": float(zero_peak[2])}
        results: dict[str, Any] = {}
        sat_px_total = 0
        sat_frames_total = 0

        for axis in axes:
            (lo, hi, step), ramp_axis = axes_cfg[axis]
            edges = np.arange(lo, hi + 1e-9, step)
            pass_results: dict[str, Any] = {}
            for p in (1, 2):
                tilt_ref = _tilt_reference(cam, slm, ramp_axis, enc_scale)
                S1B._save_npy(
                    out_root / "references" / f"tilt_ref_{axis}_pass{p}.npy",
                    tilt_ref.astype(np.uint16),
                )
                fo = S2B1._first_order_peak(
                    tilt_ref, (float(zero_peak[0]), float(zero_peak[1]))
                )
                Es: list[float] = []
                stats_list: list[dict[str, Any]] = []
                exp_pass = float(exp_ms)
                for i, edge in enumerate(edges):
                    phase = build_halfplane_ramp(float(edge), PERIOD, ramp_axis)
                    frame, exp_pass, retakes = S2B1._grab_with_retake(
                        cam, slm, phase, enc_scale, exp_pass
                    )
                    if exp_pass > EXPOSURE_CAP_MS:
                        hard_fail = {"kind": "exposure_over_cap", "axis": axis,
                                     "pass": p, "exposure_ms": exp_pass,
                                     "cap_ms": EXPOSURE_CAP_MS}
                        raise RuntimeError(
                            f"{axis} pass{p} 重拍后曝光 {exp_pass:.4f} ms 超上限"
                        )
                    st = S1B._frame_stats(frame, FULL_SCALE)
                    sat_px_total += int(st["saturated_px"])
                    sat_frames_total += int(st["saturated_px"] > 0)
                    stats_list.append(
                        {
                            "saturated_px": st["saturated_px"],
                            "peak": st["peak"],
                            "retakes": len(retakes),
                        }
                    )
                    w = S2B1._window_energy(
                        frame, fo["peak_cam"][0], fo["peak_cam"][1], FIRST_ORDER_HALF
                    )
                    Es.append(float(w["E"]))
                    (out_root / "frames").mkdir(parents=True, exist_ok=True)
                    S1B._save_npy(
                        out_root / "frames" / f"{axis}_pass{p}_{i:04d}.npy",
                        frame.astype(np.uint16),
                    )
                    if i % 10 == 0:
                        logger.info(
                            "{} pass{} 边 {:.0f} E={:.0f} sat={}",
                            axis, p, edge, Es[-1], st["saturated_px"],
                        )
                xs = edges
                E = np.asarray(Es, dtype=np.float64)
                res = analyze_axis(axis, xs, E, fo, ref_info, stats_list)
                res["first_order"] = fo
                res["xs"] = [float(v) for v in xs]
                res["E"] = [float(v) for v in E]
                pass_results[p] = res
                logger.info(
                    "{} pass{} 拟合 R={:.2f} cx={:.2f} all_pass={} "
                    "（C1-C5b 判据）",
                    axis, p, res["fit"].get("R", float("nan")),
                    res["fit"].get("cx", float("nan")), res["all_pass"],
                )

            # 两遍一致性
            f1fit = pass_results[1]["fit"]
            f2fit = pass_results[2]["fit"]
            r1 = f1fit.get("R") if f1fit.get("converged") else None
            r2 = f2fit.get("R") if f2fit.get("converged") else None
            r_ok = (
                r1 is not None and r2 is not None and abs(r1 - r2) <= TWO_PASS_R_TOL
            )
            two_pass_diff = abs(r1 - r2) if (r1 is not None and r2 is not None) else None
            # #267 §2.2 两遍位移门：|d*1 - d*2| <= 4.0 px（95% 下降位移膝）
            d1_star = pass_results[1].get("d_star_px")
            d2_star = pass_results[2].get("d_star_px")
            dstar_values_valid = (
                d1_star is not None
                and d2_star is not None
                and bool(np.isfinite(d1_star))
                and bool(np.isfinite(d2_star))
            )
            dstar_ok = bool(
                dstar_values_valid and abs(float(d1_star) - float(d2_star)) <= TWO_PASS_DSTAR_TOL
            )
            dstar_diff = (
                abs(float(d1_star) - float(d2_star)) if dstar_values_valid else None
            )
            two_pass_ok = bool(r_ok and dstar_ok)

            # 逐方向判定：硬失败 / 不足 / 通过
            axis_status: dict[str, Any] = {
                "axis": axis,
                "passes": {str(p): pass_results[p]["all_pass"] for p in (1, 2)},
                "pass_fails": {
                    f"pass{p}.{cid}": False
                    for p in (1, 2)
                    for cid in pass_results[p]["passes"]
                    if not pass_results[p]["passes"][cid]
                },
                "R_pass1": r1,
                "R_pass2": r2,
                "two_pass_r_ok": r_ok,
                "two_pass_diff_px": two_pass_diff,
                "d_star_pass1_px": float(d1_star) if dstar_values_valid else None,
                "d_star_pass2_px": float(d2_star) if dstar_values_valid else None,
                "two_pass_dstar_ok": dstar_ok,
                "two_pass_dstar_diff_px": dstar_diff,
                "two_pass_dstar_tol_px": TWO_PASS_DSTAR_TOL,
                "two_pass_ok": two_pass_ok,
                "r_star_px": 0.5 * (r1 + r2) if two_pass_ok else None,
                "d_star_px": (
                    0.5 * (float(d1_star) + float(d2_star)) if two_pass_ok else None
                ),
                "cx_pass1": f1fit.get("cx"),
                "cx_pass2": f2fit.get("cx"),
            }
            if not pass_results[1]["passes"]["C1_saturation"] or not pass_results[2][
                "passes"]["C1_saturation"
            ]:
                axis_status["status"] = "hard_fail"
                axis_status["reason"] = "saturation>0"
            elif not r_ok:
                axis_status["status"] = "hard_fail"
                axis_status["reason"] = f"two_pass_diff={two_pass_diff}px > {TWO_PASS_R_TOL}px"
            elif not dstar_ok:
                axis_status["status"] = "hard_fail"
                axis_status["reason"] = (
                    f"two_pass_dstar_diff={dstar_diff}px > {TWO_PASS_DSTAR_TOL}px"
                )
            elif not (
                pass_results[1]["all_pass"] and pass_results[2]["all_pass"]
            ):
                axis_status["status"] = "insufficient"
                axis_status["reason"] = "no_clear_knee_or_unstable_fit"
            else:
                axis_status["status"] = "ok"

            results[axis] = {"passes": pass_results, "status": axis_status}

        # 汇总
        cross = _criteria_summary(
            {ax: results[ax]["passes"][1] for ax in results}
        )
        summary = {
            "schema": "hwverify-halfplane-summary/1",
            "completed": _iso(),
            "method": payload["method"],
            "precheck": precheck,
            "axis_status": {ax: results[ax]["status"] for ax in results},
            "r_star_px": {
                ax: results[ax]["status"]["r_star_px"]
                for ax in results
                if results[ax]["status"]["status"] == "ok"
            },
            "d_star_px": {
                ax: results[ax]["status"]["d_star_px"]
                for ax in results
                if results[ax]["status"]["status"] == "ok"
            },
            "two_pass": {
                ax: results[ax]["status"]["two_pass_diff_px"]
                for ax in results
            },
            "two_pass_dstar": {
                ax: results[ax]["status"]["two_pass_dstar_diff_px"]
                for ax in results
            },
            "centre_prior_agree": cross["centre_prior_agree"],
            "centre_deviation_px": cross["centre_deviation_px"],
            "cross_axis_R_agree": cross["cross_axis_R_agree"],
            "cross_axis_R_dev": cross["cross_axis_R_dev"],
            "criterion_fails": cross["fails"],
            "saturated_px_total": int(sat_px_total),
            "saturated_frames": int(sat_frames_total),
            "verdict": (
                "PUPIL_RADIUS_HARD_FAIL"
                if sat_px_total > 0
                else "PUPIL_RADIUS_CONVERGED"
                if all(results[ax]["status"]["status"] == "ok" for ax in results)
                else (
                    "PUPIL_RADIUS_HARD_FAIL"
                    if any(
                        results[ax]["status"]["status"] == "hard_fail"
                        for ax in results
                    )
                    else "PUPIL_RADIUS_INSUFFICIENT"
                )
            ),
        }
        payload["summary"] = summary
        payload["completed"] = _iso()
        S1B._write_json(out_root / "halfplane_manifest.json", payload)
        S1B._write_json(out_root / "summary.json", summary)

        # ---- optical_path_record（SKILL §4 同款描述性结构）----
        try:
            from ao_shaping.utils.io.optical_path_record import (
                build_optical_path_record,
            )

            reasons: dict[str, str] = {}
            win = None
            try:
                (win_w, win_h), (win_cx, win_cy) = cam.get_window()
                win = [[int(win_w), int(win_h)], [int(win_cx), int(win_cy)]]
            except Exception as exc:
                reasons["devices.camera.window"] = f"get_window failed: {exc}"
            record = build_optical_path_record(
                run_id=f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_halfplane",
                date=f"{datetime.now(timezone.utc):%Y-%m-%d}",
                operator_note=(
                    "post-rotation pupil radius r* half-plane boundary scan, "
                    "two passes per axis"
                ),
                devices={
                    "slm": {
                        "model": "Santec SLM-200",
                        "slm_number": int(args.slm_number),
                        "wavelength_nm": int(args.slm_wavelength),
                        "two_pi_grayscale": int(enc_scale),
                        "panel_res": [int(PANEL_W), int(PANEL_H)],
                        "open_mode": "memory",
                        "drive_board_id": drive_board.get("drive_board_id"),
                    },
                    "camera": {
                        "model": str(getattr(cam, "model", "Daheng MER2-507-23GM")),
                        "serial": str(cam.serial_number),
                        "bit_depth": 12,
                        "full_scale": int(FULL_SCALE),
                        "exposure_used_ms": float(exp_ms),
                        "averaging_frames": 1,
                        "discard_frames_after_exposure_change": 3,
                        "window": win,
                    },
                },
                optical_path={
                    "probe_status": (
                        "halfplane boundary scan (post-rotation r*; offline "
                        "analysis in summary.json)"
                    ),
                    "geometry_calib_file": (
                        "data/capture/pupil_geom_rotation_20261214/panel_locate/"
                    ),
                },
                exposure_check={
                    "peak_counts_at_used_exposure": float(zero_peak[2]),
                    "saturation_threshold_counts": float(SAT_LEVEL),
                    "saturated": bool(sat_px_total > 0),
                    "saturated_px_total": int(sat_px_total),
                    "saturated_frames": int(sat_frames_total),
                    "settle_timeout": False,
                },
                occupancy={
                    "acquired_at": lock_record["acquired_utc"],
                    "closed_normally": True,
                },
                git_commit=payload.get("git_head"),
                reasons=reasons,
            )
            S1B._write_json(out_root / "optical_path_record.json", record)
        except Exception as exc:  # policy: 记录失败只告警，不改变退出码
            logger.warning("optical_path_record 写入失败: {}", exc)
            payload["optical_path_record_error"] = f"{type(exc).__name__}: {exc}"

        return 0 if summary["verdict"] == "PUPIL_RADIUS_CONVERGED" else (
            2 if summary["verdict"] == "PUPIL_RADIUS_HARD_FAIL" else 1
        )

    except RuntimeError as exc:
        if hard_fail is not None:
            logger.error("硬失败（needs-decision）: {} -> {}", hard_fail["kind"], exc)
            payload["hard_fail"] = hard_fail
        else:
            logger.error("运行失败: {}", exc)
            payload["error"] = f"{type(exc).__name__}: {exc}"
        S1B._write_json(out_root / "halfplane_manifest.json", payload)
        return 2
    except Exception as exc:
        logger.error("未预期异常: {}", exc)
        payload["error"] = f"{type(exc).__name__}: {exc}"
        try:
            S1B._write_json(out_root / "halfplane_manifest.json", payload)
        except Exception:
            pass
        return 2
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
            S1B._write_json(out_root / "halfplane_manifest.json", payload)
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
                S1B._write_json(out_root / "halfplane_manifest.json", payload)
            except Exception:
                pass
            try:
                release_json = {
                    "schema": "device-release/1",
                    "released_utc": _iso_full(),
                    "slm_closed": slm_closed,
                    "camera_closed": cam_closed,
                    "lock_released": payload["cleanup"]["lock_released"],
                    "lock_path": str(getattr(lock, "path", "")),
                    "run": str(out_root),
                }
                S1B._write_json(out_root / "device_release.json", release_json)
            except Exception as exc:
                logger.error("device_release.json 写入失败: {}", exc)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", required=True, type=str, help="输出目录")
    p.add_argument("--simulate", action="store_true", help="离线仿真，不接设备")
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--slm-wavelength", type=int, default=1064)
    p.add_argument("--cam-type", type=str, default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--exposure-ms", type=float, default=0.10)
    p.add_argument("--enc-scale", type=int, default=0, help="0 => 993")
    p.add_argument("--axis", type=str, choices=["both", "x", "y"], default="both")
    p.add_argument("--wait-until-idle", type=float, default=0.0, help="等设备空闲秒数")
    p.add_argument("--post-acquire-delay-s", type=float, default=0.0)
    p.add_argument(
        "--precheck-manifest",
        type=str,
        default=str(
            Path(__file__).resolve().parents[2]
            / "data/capture/modulation_precheck_postrotation_20261215/manifest.json"
        ),
        help="#267 §0 前置门：新几何调制预检 PASS manifest",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.simulate:
        return run_simulate(args)
    return run_device(args)


if __name__ == "__main__":
    sys.exit(main())
