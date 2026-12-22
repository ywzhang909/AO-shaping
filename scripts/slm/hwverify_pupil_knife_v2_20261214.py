"""旋转后光瞳中心刀口复测 v2（2026-12-14）。

对 r1 数据（``data/capture/pupil_geom_rotation_20261214/knife_recheck_r1``）做
离线重判：模型从「硬边 + 二次背景」改为「模糊圆盘弦积分 + 线性背景」，两轴联合
拟合共享 ``R`` 与模糊 ``s``。判据 V1-V8 唯一依据是冻结预注册
``report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md``
（commit ``1cda3ebd``，不得修改）。

CLI 三模式：
  --simulate        离线仿真，植入 (cx, cy, R)=(1000, 705, 262)，s∈{30,60,100}
  --offline-run DIR 读取已有采集目录（r1），离线重判，写 offline_v2_rejudge_*.json
  --device          设备采集（按冻结预注册 §7 纪律；本脚本不做实跑时勿用）

算法口径（冻结预注册 §3）：
  * 信号：+1 级窗口能量（``FIRST_ORDER_HALF=64``），不用零级。
  * 归一化：按每帧总光能归一化（``E_norm = E / tot * mean(tot)``），使剖面仍在
    counts 量级；该缩放被 ``A`` 吸收，不影响 x_50/W_25_75 与拟合的 cx/R/s。
  * 水平线 L(p) = lo + p*(hi-lo)，hi/lo 为最高/最低 10% 采样点的中位数。
  * 主落边 = 原始剖面中心差分梯度绝对值最大点；对每个 L(p) 取全部下降穿越中离
    主落边最近者，线性插值得 x_p；x_50 = x_{p=0.50}；W_25_75 = |x_0.75 - x_0.25|。

判定输出：全部 V1-V8 通过 -> ``OFFLINE_CONSISTENT_V2``；任一失败 -> ``UNCONVERGED_V2``。
H0（1320, 824.5）否定条件仅作诊断记录，不参与判定。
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

# 复用 2026-12-12 落边脚本的常数与纯函数（seg_fraction / build_halfplane_ramp /
# SWEEP_X / SWEEP_Y / FIRST_ORDER_HALF / EXPECTED_SHIFT_CAM / S2B1 / S1B）
_spec_edge = importlib.util.spec_from_file_location(
    "ke_edge",
    REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_edge_20261212.py",
)
KE = importlib.util.module_from_spec(_spec_edge)
assert _spec_edge.loader is not None
_spec_edge.loader.exec_module(KE)

S2B1 = KE.S2B1
S1B = KE.S1B
seg_fraction = KE.seg_fraction
build_halfplane_ramp = KE.build_halfplane_ramp
SWEEP_X = KE.SWEEP_X
SWEEP_Y = KE.SWEEP_Y
FIRST_ORDER_HALF = KE.FIRST_ORDER_HALF
EXPECTED_SHIFT_CAM = KE.EXPECTED_SHIFT_CAM
PANEL_H, PANEL_W = KE.PANEL_H, KE.PANEL_W
FULL_SCALE = KE.FULL_SCALE
SAT_LEVEL = KE.SAT_LEVEL
DWELL_S = KE.DWELL_S
PERIOD = KE.PERIOD
CENTRE_PRIOR = KE.CENTRE_PRIOR

# --------------------------------------------------------------------------- #
# 固定配置（与冻结预注册一致；不在运行中改变）
# --------------------------------------------------------------------------- #
MIN_SHIFT_CAM = 150.0  # V1/C2：一级峰离零级 >= 150 相机 px
NOISE_TAIL = 8  # V1/C3：扫尾点数（边界远在光瞳外，E~背景），用于噪声底
SIGNAL_MIN_RANGE = 500.0  # V1/C3：信号范围下限（counts）
SIGNAL_MIN_SNR = 20.0  # V1/C3：E_max / 噪声底
FIT_MAX_RESID = 0.05  # V2：联合拟合 RMS 残差 <= 5% 信号范围
MONO_MAX_REVERSAL = 0.10  # V3：5%-95% 区间内最大反转 <= 0.10（沿用 C4 阈值）
MONO_END_MAX = 0.05  # V3：末端水平 <= 0.05
SMOOTH_K = 3  # V3：单调性判定用 k=3 滑动平均（拟合用原始剖面）
R_MIN, R_MAX = 50.0, 700.0  # V4：半径搜索界
S_MIN, S_MAX = 0.0, 250.0  # 模糊搜索界
CORR_RS_IDENT = 0.95  # V5：|corr(R, s)| > 0.95 -> R 不可辨识
V6_CENTRE_TOL = 15.0  # V6：|fit cx - x_50| <= 15 px（各轴）
CENTRE_PRIOR_TOL = 80.0  # V7：到先验中心距离 <= 80 px（沿用原 C6）
V8_W_TOL = 0.10  # V8：|W_x - W_y| / max(W) <= 10%
PLATEAU_FRAC = 0.10  # §3：hi/lo 取最高/最低 10% 采样点
LEVELS_P = (0.25, 0.50, 0.75)  # §3：水平线参数 p
H0_CX, H0_CY = 1320.0, 824.5  # §5：H0 否定条件中心
H0_DX, H0_DY = 100.0, 60.0  # §5：H0 容差

# 判定常量
OFFLINE_CONSISTENT_V2 = "OFFLINE_CONSISTENT_V2"
UNCONVERGED_V2 = "UNCONVERGED_V2"


def _iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


# --------------------------------------------------------------------------- #
# §2 模型：模糊圆盘弦积分（两轴联合拟合共享 R/s）
# --------------------------------------------------------------------------- #
def blurred_seg(xs: np.ndarray, cx: float, R: float, s: float) -> np.ndarray:
    """E(x) 模型的形状：圆盘弦积分 ⊗ 高斯模糊（离线参考实现移植）。

    在 [xs.min()-pad, xs.max()+pad] 的 1 px 网格上算圆盘弦积分，再与高斯核卷积，
    最后插值回 ``xs``。``s=0`` 时退化为无模糊。
    """
    xs = np.asarray(xs, dtype=np.float64)
    pad = 4 * max(s, 1.0) + 2
    xx = np.arange(xs.min() - pad, xs.max() + pad + 1, 1.0)
    f = seg_fraction((xx - cx) / R)
    if s > 0.5:
        k = np.arange(-int(4 * s), int(4 * s) + 1, 1.0)
        g = np.exp(-0.5 * (k / s) ** 2)
        g = g / g.sum()
        fp = np.pad(f, len(k) // 2, mode="edge")
        f = np.convolve(fp, g, mode="valid")
    return np.interp(xs, xx, f)


def joint_fit(
    xa: np.ndarray,
    Ea: np.ndarray,
    xb: np.ndarray,
    Eb: np.ndarray,
    *,
    aniso: bool = False,
) -> dict[str, Any]:
    """两轴联合最小二乘拟合（离线参考实现 ke_joint_fit_20261214.py 移植）。

    ``aniso=False``：共享 ``R`` 与模糊 ``s``；``aniso=True``：各轴独立 ``R``。
    残差按各轴 ptp 归一化（V2 的 rms_frac 即相对信号范围）。返回含参数、标准误、
    corr(R,s) 与收敛标志。多起点网格 (s0, R0) 取 cost 最小者。
    """
    from scipy.optimize import least_squares

    xa = np.asarray(xa, dtype=np.float64)
    Ea = np.asarray(Ea, dtype=np.float64)
    xb = np.asarray(xb, dtype=np.float64)
    Eb = np.asarray(Eb, dtype=np.float64)
    ma, mb = float(xa.mean()), float(xb.mean())
    ra, rb = float(np.ptp(Ea)), float(np.ptp(Eb))
    la = KE.fit_pupil_profile(xa, Ea, use_quad=False)
    lb_ = KE.fit_pupil_profile(xb, Eb, use_quad=False)

    def model(p: np.ndarray) -> np.ndarray:
        if aniso:
            Ra, Rb, s, cxa, cxb, Aa, Ab, a0, a1, b0, b1 = p
        else:
            R, s, cxa, cxb, Aa, Ab, a0, a1, b0, b1 = p
            Ra = Rb = R
        return np.concatenate(
            [
                (Aa * blurred_seg(xa, cxa, Ra, s) + a0 + a1 * (xa - ma) - Ea) / ra,
                (Ab * blurred_seg(xb, cxb, Rb, s) + b0 + b1 * (xb - mb) - Eb) / rb,
            ]
        )

    best: Any = None
    for s0 in (0.0, 30.0, 60.0, 100.0):
        for R0 in (200.0, 260.0, 320.0, 380.0):
            rp = [R0, R0] if aniso else [R0]
            p0 = rp + [s0, la.get("cx", ma), lb_.get("cx", mb), ra, rb, Ea.min(), 0.0, Eb.min(), 0.0]
            lo = [50.0] * len(rp) + [0.0, xa.min(), xb.min(), 0.2 * ra, 0.2 * rb, Ea.min() - ra, -5 * ra, Eb.min() - rb, -5 * rb]
            hi = [700.0] * len(rp) + [250.0, xa.max(), xb.max(), 3 * ra, 3 * rb, Ea.max() + ra, 5 * ra, Eb.max() + rb, 5 * rb]
            sol = least_squares(model, np.clip(p0, lo, hi), bounds=(lo, hi), diff_step=1e-3)
            if best is None or sol.cost < best.cost:
                best = sol

    J = best.jac
    dof = max(int(J.shape[0] - J.shape[1]), 1)
    try:
        cov = np.linalg.inv(J.T @ J) * (2 * best.cost / dof)
        se = np.sqrt(np.diag(cov))
    except Exception:
        se = np.full(J.shape[1], np.nan)
        cov = None
    k = 2 if aniso else 1
    corr_rs = (
        cov[0, k] / (se[0] * se[k]) if (cov is not None and np.isfinite(se[0] * se[k])) else np.nan
    )

    p = best.x
    if aniso:
        Ra, Rb, s, cxa, cxb, Aa, Ab, a0, a1, b0, b1 = p
    else:
        R, s, cxa, cxb, Aa, Ab, a0, a1, b0, b1 = p
        Ra = Rb = R
    return {
        "converged": bool(best.success),
        "aniso": bool(aniso),
        "R_shared": None if aniso else float(R),
        "Ra": float(Ra),
        "Rb": float(Rb),
        "s": float(s),
        "cx_x": float(cxa),
        "cx_y": float(cxb),
        "Ax": float(Aa),
        "Ay": float(Ab),
        "c0x": float(a0),
        "c1x": float(a1),
        "c0y": float(b0),
        "c1y": float(b1),
        "se": [float(v) if np.isfinite(v) else float("nan") for v in se],
        "corr_Rs": float(corr_rs) if np.isfinite(corr_rs) else float("nan"),
        "rms_frac": float(np.sqrt(np.mean(best.fun**2))),
        "cost": float(best.cost),
        "n_eval": int(best.nfev),
    }


# --------------------------------------------------------------------------- #
# §3 levels_and_widths：半降点与 W_25_75
# --------------------------------------------------------------------------- #
def levels_and_widths(xs: np.ndarray, E: np.ndarray) -> dict[str, Any]:
    """冻结预注册 §3 的半降点与过渡宽度算法。

    返回 ``valid``：False 当 hi - lo <= 0（V1 失败）；``W_valid``：False 当任一
    L(p) 无下降穿越（V8 失败）。``x_p`` 每个 p 的主落边最近下降穿越（None 若缺）。
    """
    xs = np.asarray(xs, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    n = int(E.size)
    if n < 3:
        return {"valid": False, "reason": "too_few_points", "W_valid": False}

    n_plateau = max(int(np.ceil(PLATEAU_FRAC * n)), 1)
    srt = np.sort(E)
    hi = float(np.median(srt[-n_plateau:]))
    lo = float(np.median(srt[:n_plateau]))
    if hi - lo <= 0.0:
        return {"valid": False, "reason": "zero_span", "hi": hi, "lo": lo, "W_valid": False}

    grad = np.gradient(E)
    edge_idx = int(np.argmax(np.abs(grad)))
    edge_x = float(xs[edge_idx])

    L: dict[float, float] = {p: lo + p * (hi - lo) for p in LEVELS_P}
    x_p: dict[float, float | None] = {}
    for p, level in L.items():
        crosses: list[float] = []
        for i in range(n - 1):
            if E[i] > level and E[i + 1] < level:
                frac = (level - E[i]) / (E[i + 1] - E[i])
                crosses.append(float(xs[i] + frac * (xs[i + 1] - xs[i])))
        if not crosses:
            x_p[p] = None
        else:
            x_p[p] = min(crosses, key=lambda x: abs(x - edge_x))

    x50 = x_p.get(0.50)
    x25, x75 = x_p.get(0.25), x_p.get(0.75)
    any_missing = any(v is None for v in x_p.values())
    W_valid = not any_missing and x25 is not None and x50 is not None and x75 is not None
    straddle_ok = (
        bool(W_valid and ((x25 - x50) * (x75 - x50) < 0.0)) if x50 is not None else False
    )
    W = float(abs(x75 - x25)) if W_valid and x25 is not None and x75 is not None else None

    return {
        "valid": True,
        "hi": hi,
        "lo": lo,
        "span": float(hi - lo),
        "L": {str(p): v for p, v in L.items()},
        "main_edge_idx": edge_idx,
        "main_edge_x": edge_x,
        "x_p": {str(p): (None if v is None else v) for p, v in x_p.items()},
        "x_50": None if x50 is None else float(x50),
        "x_25": None if x25 is None else float(x25),
        "x_75": None if x75 is None else float(x75),
        "W_25_75": W,
        "W_valid": bool(W_valid),
        "straddle_ok": bool(straddle_ok),
        "reason": "ok",
    }


def _smooth_k3(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, dtype=np.float64)
    if E.size < SMOOTH_K:
        return E
    pad = SMOOTH_K // 2
    Ep = np.pad(E, pad, mode="edge")
    return np.convolve(Ep, np.ones(SMOOTH_K) / SMOOTH_K, mode="valid")


# --------------------------------------------------------------------------- #
# §4 判据 V1-V8
# --------------------------------------------------------------------------- #
def _axis_signal(E: np.ndarray, frame_stats: list[dict[str, Any]]) -> dict[str, Any]:
    E = np.asarray(E, dtype=np.float64)
    rng = float(E.max() - E.min())
    noise = float(np.std(E[-NOISE_TAIL:])) if E.size >= NOISE_TAIL else float("inf")
    sat_ok = all(st.get("saturated_px", 1) == 0 for st in frame_stats)
    snr = float(E.max() / noise) if noise > 0 else float("inf")
    return {
        "E_max": float(E.max()),
        "E_min": float(E.min()),
        "range": rng,
        "noise_floor": float(noise) if np.isfinite(noise) else None,
        "snr": float(snr) if np.isfinite(snr) else None,
        "saturated_ok": bool(sat_ok),
    }


def _axis_monotone(E: np.ndarray) -> dict[str, Any]:
    """V3：k=3 平滑后 5%-95% 区间最大反转 <= 0.10，末端 <= 0.05。"""
    Es = _smooth_k3(E)
    rng = float(Es.max() - Es.min())
    if rng <= 0.0:
        return {"ok": False, "max_reversal_frac": float("nan"), "end_level_frac": 1.0}
    norm = (Es - Es.min()) / rng
    span_idx = np.where((norm >= 0.05) & (norm <= 0.95))[0]
    max_reversal = 0.0
    if span_idx.size >= 3:
        idx = span_idx
        for i in range(1, int(idx.size)):
            if norm[idx[i]] > norm[idx[i - 1]]:
                max_reversal = max(max_reversal, float(norm[idx[i]] - norm[idx[i - 1]]))
    end_level = float(norm[-1]) if norm.size else 1.0
    return {
        "ok": bool(max_reversal <= MONO_MAX_REVERSAL and end_level <= MONO_END_MAX),
        "max_reversal_frac": float(max_reversal),
        "end_level_frac": end_level,
    }


def evaluate_v2(
    xa: np.ndarray,
    Ea: np.ndarray,
    stats_a: list[dict[str, Any]],
    fo_a: dict[str, Any],
    ref_a: dict[str, Any],
    xb: np.ndarray,
    Eb: np.ndarray,
    stats_b: list[dict[str, Any]],
    fo_b: dict[str, Any],
    ref_b: dict[str, Any],
    *,
    fit: dict[str, Any] | None = None,
    fit_aniso: dict[str, Any] | None = None,
    lw_a: dict[str, Any] | None = None,
    lw_b: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按冻结预注册 §4 评估 V1-V8，返回逐项 pass/fail 与判定结果。

    ``fit`` 为共享 R/s 联合拟合结果；``fit_aniso`` 仅用于 V5 诊断；二者可注入以
    复用拟合（单元测试用），缺省时内部调用 ``joint_fit``。
    """
    Ea = np.asarray(Ea, dtype=np.float64)
    Eb = np.asarray(Eb, dtype=np.float64)
    if fit is None or fit_aniso is None:
        fit = joint_fit(xa, Ea, xb, Eb)
        fit_aniso = joint_fit(xa, Ea, xb, Eb, aniso=True)
    if lw_a is None:
        lw_a = levels_and_widths(xa, Ea)
    if lw_b is None:
        lw_b = levels_and_widths(xb, Eb)

    sig_a = _axis_signal(Ea, stats_a)
    sig_b = _axis_signal(Eb, stats_b)
    mono_a = _axis_monotone(Ea)
    mono_b = _axis_monotone(Eb)

    # V1（沿用 C1-C3）：饱和=0；一级/零级分离>=150；信号范围>=500 且 E_max>=20*噪声
    sep_a_ok = bool(
        fo_a.get("shift_from_zero_cam", 0.0) >= MIN_SHIFT_CAM
        and ref_a.get("zero_peak_counts", 0.0) < SAT_LEVEL
    )
    sep_b_ok = bool(
        fo_b.get("shift_from_zero_cam", 0.0) >= MIN_SHIFT_CAM
        and ref_b.get("zero_peak_counts", 0.0) < SAT_LEVEL
    )
    v1 = bool(
        sig_a["saturated_ok"]
        and sig_b["saturated_ok"]
        and sep_a_ok
        and sep_b_ok
        and sig_a["range"] >= SIGNAL_MIN_RANGE
        and sig_b["range"] >= SIGNAL_MIN_RANGE
        and (sig_a["snr"] is None or sig_a["snr"] >= SIGNAL_MIN_SNR)
        and (sig_b["snr"] is None or sig_b["snr"] >= SIGNAL_MIN_SNR)
        and lw_a["valid"]
        and lw_b["valid"]
    )

    # V2（沿用 C5）：联合拟合 RMS 残差 <= 5% 信号范围
    v2 = bool(fit["converged"] and fit["rms_frac"] <= FIT_MAX_RESID)

    # V3：k=3 平滑后单调性（5%-95% 反转 <= 0.10，末端 <= 0.05）
    v3 = bool(mono_a["ok"] and mono_b["ok"])

    # V4：收敛且 R 不在搜索边界上
    r_on_boundary = bool(
        not np.isfinite(fit["R_shared"])
        or fit["R_shared"] <= R_MIN + 1e-9
        or fit["R_shared"] >= R_MAX - 1e-9
    )
    cx_in_range_a = bool(xa.min() + 5.0 <= fit["cx_x"] <= xa.max() - 5.0)
    cx_in_range_b = bool(xb.min() + 5.0 <= fit["cx_y"] <= xb.max() - 5.0)
    v4 = bool(fit["converged"] and not r_on_boundary and cx_in_range_a and cx_in_range_b)

    # V5：|corr(R,s)| > 0.95 -> R 不可辨识
    v5 = bool(np.isfinite(fit["corr_Rs"]) and abs(fit["corr_Rs"]) <= CORR_RS_IDENT)

    # V6：|fit cx - x_50| <= 15 px（各轴）
    cx_dx = abs(fit["cx_x"] - (lw_a.get("x_50") if lw_a.get("x_50") is not None else np.nan))
    cy_dy = abs(fit["cx_y"] - (lw_b.get("x_50") if lw_b.get("x_50") is not None else np.nan))
    v6 = bool(np.isfinite(cx_dx) and cx_dx <= V6_CENTRE_TOL and np.isfinite(cy_dy) and cy_dy <= V6_CENTRE_TOL)

    # V7：到先验中心距离 <= 80 px
    dist_prior = float(np.hypot(fit["cx_x"] - CENTRE_PRIOR[0], fit["cx_y"] - CENTRE_PRIOR[1]))
    v7 = bool(dist_prior <= CENTRE_PRIOR_TOL)

    # V8：|W_x - W_y| / max(W) <= 10%，任一轴 W 无效则失败
    Wx, Wy = lw_a.get("W_25_75"), lw_b.get("W_25_75")
    W_valid_any = bool(lw_a["W_valid"] and lw_b["W_valid"])
    W_rel = (
        float(abs(Wx - Wy) / max(Wx, Wy))
        if (W_valid_any and Wx is not None and Wy is not None and max(Wx, Wy) > 0.0)
        else float("inf")
    )
    v8 = bool(W_valid_any and W_rel <= V8_W_TOL)

    passes = {"V1": v1, "V2": v2, "V3": v3, "V4": v4, "V5": v5, "V6": v6, "V7": v7, "V8": v8}
    fails = [k for k in ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8") if not passes[k]]
    verdict = OFFLINE_CONSISTENT_V2 if not fails else UNCONVERGED_V2

    # H0 否定条件（诊断，不参与判定）
    h0_met = bool(abs(fit["cx_x"] - H0_CX) > H0_DX and abs(fit["cx_y"] - H0_CY) > H0_DY)

    return {
        "passes": passes,
        "fails": fails,
        "verdict": verdict,
        "fit": fit,
        "fit_aniso": fit_aniso,
        "levels_x": lw_a,
        "levels_y": lw_b,
        "signal_x": sig_a,
        "signal_y": sig_b,
        "monotone_x": mono_a,
        "monotone_y": mono_b,
        "V6_cx_dx": float(cx_dx) if np.isfinite(cx_dx) else None,
        "V6_cy_dy": float(cy_dy) if np.isfinite(cy_dy) else None,
        "V7_dist_prior": float(dist_prior),
        "V8_W_x": Wx,
        "V8_W_y": Wy,
        "V8_W_rel": float(W_rel) if np.isfinite(W_rel) else None,
        "H0_condition_met": bool(h0_met),
        "separation_x_ok": bool(sep_a_ok),
        "separation_y_ok": bool(sep_b_ok),
    }


# --------------------------------------------------------------------------- #
# 剖面重建（离线重判：从帧文件重建 E 与每帧总光能）
# --------------------------------------------------------------------------- #
def profile_from_frames(
    frames: list[np.ndarray],
    fo_pos: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """从帧序列重建 +1 级窗口能量 E_raw、每帧总光能 tot 与帧统计。

    ``E_norm = E_raw / tot * mean(tot)``：按每帧总光能归一化（冻结预注册 §3），
    保持 counts 量级。若 tot 为 0 或非有限则置 1，避免除零。
    """
    E_raw_list: list[float] = []
    tot_list: list[float] = []
    stats: list[dict[str, Any]] = []
    for f in frames:
        w = S2B1._window_energy(f, float(fo_pos[0]), float(fo_pos[1]), FIRST_ORDER_HALF)
        E_raw_list.append(float(w["E"]))
        st = S1B._frame_stats(f, FULL_SCALE)
        stats.append({"saturated_px": int(st["saturated_px"]), "peak": float(st["peak"])})
        bg = float(np.median(f))
        tot_list.append(float(np.clip(f - bg, 0.0, None).sum()))
    E_raw = np.asarray(E_raw_list, dtype=np.float64)
    tot = np.asarray(tot_list, dtype=np.float64)
    tot = np.where(np.isfinite(tot) & (tot > 0.0), tot, 1.0)
    E_norm = E_raw / tot * float(np.mean(tot))
    return E_raw, E_norm, stats


# --------------------------------------------------------------------------- #
# 仿真
# --------------------------------------------------------------------------- #
def _synth_axis(
    xs: np.ndarray, cx: float, R: float, s: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """仿真剖面：A*blurred_seg + 线性背景 + 高斯噪声（与离线参考一致）。"""
    A = 3000.0
    xbar = float(xs.mean())
    E = A * blurred_seg(xs, cx, R, s) + 15.0 - 0.3 * (xs - xbar) + rng.normal(0.0, 15.0, xs.size)
    # 仿真无逐帧总光能变化 -> tot 恒为 mean，E_norm = E_raw
    tot = np.full(xs.size, 1.0)
    return E, tot


def _fo_info_ok() -> dict[str, Any]:
    return {"shift_from_zero_cam": EXPECTED_SHIFT_CAM}


def _ref_info_ok() -> dict[str, Any]:
    return {"zero_peak_counts": 2800.0}


def run_simulate(args: argparse.Namespace) -> int:
    """--simulate：植入 cx=1000 cy=705 R=262，s∈{30,60,100}，验证 V1-V8。"""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    xs_a = np.arange(SWEEP_X[0], SWEEP_X[1] + 1e-9, SWEEP_X[2])
    xs_b = np.arange(SWEEP_Y[0], SWEEP_Y[1] + 1e-9, SWEEP_Y[2])
    cx0, cy0, R0 = 1000.0, 705.0, 262.0

    results: dict[str, Any] = {}
    all_pass = True
    for s in (30.0, 60.0, 100.0):
        Ea, _ = _synth_axis(xs_a, cx0, R0, s, rng)
        Eb, _ = _synth_axis(xs_b, cy0, R0, s, rng)
        stats = [{"saturated_px": 0} for _ in range(xs_a.size + xs_b.size)]
        res = evaluate_v2(
            xs_a, Ea, stats[: xs_a.size], _fo_info_ok(), _ref_info_ok(),
            xs_b, Eb, stats[xs_a.size:], _fo_info_ok(), _ref_info_ok(),
        )
        results[f"s={int(s)}"] = {
            "planted": {"cx": cx0, "cy": cy0, "R": R0, "s": float(s)},
            "passes": res["passes"],
            "fails": res["fails"],
            "verdict": res["verdict"],
            "fit": res["fit"],
            "fit_aniso": res["fit_aniso"],
            "levels_x": res["levels_x"],
            "levels_y": res["levels_y"],
            "signal_x": res["signal_x"],
            "signal_y": res["signal_y"],
            "monotone_x": res["monotone_x"],
            "monotone_y": res["monotone_y"],
            "V6_cx_dx": res["V6_cx_dx"],
            "V6_cy_dy": res["V6_cy_dy"],
            "V7_dist_prior": res["V7_dist_prior"],
            "V8_W_x": res["V8_W_x"],
            "V8_W_y": res["V8_W_y"],
            "V8_W_rel": res["V8_W_rel"],
            "H0_condition_met": res["H0_condition_met"],
        }
        if res["verdict"] != OFFLINE_CONSISTENT_V2:
            all_pass = False
        logger.info(
            "simulate s={}: verdict={} fails={} cx={:.1f} cy={:.1f} R={:.1f} s_fit={:.1f}",
            int(s), res["verdict"], res["fails"],
            res["fit"]["cx_x"], res["fit"]["cx_y"], res["fit"]["R_shared"], res["fit"]["s"],
        )

    payload = {
        "mode": "simulate",
        "schema": "hwverify-pupil-knife-v2/sim",
        "generated": _iso(),
        "seed": int(args.seed),
        "planted_centre": {"cx": cx0, "cy": cy0, "R": R0},
        "s_vals": [30, 60, 100],
        "all_v1v8_pass": bool(all_pass),
        "results": results,
    }
    _write_json(out_root / "pupil_knife_v2_sim.json", payload)
    logger.info("仿真结果写入 {}", out_root / "pupil_knife_v2_sim.json")
    return 0 if all_pass else 1


# --------------------------------------------------------------------------- #
# 离线重判
# --------------------------------------------------------------------------- #
def _load_profiles(
    run_dir: Path, manifest: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """从 run_dir/frames 重建两轴剖面（E_raw, E_norm, stats）。"""
    method = manifest["method"]
    out: dict[str, Any] = {}
    for ax, sweep, refkey in (
        ("x", method["sweep_x"], "tilt_reference_x"),
        ("y", method["sweep_y"], "tilt_reference_y"),
    ):
        xs = np.arange(sweep[0], sweep[1] + 1e-9, sweep[2])
        pos = manifest["references"][refkey]["first_order_peak_cam"]
        frames = [
            np.load(run_dir / "frames" / f"sweep_{ax}_{i:04d}.npy")
            for i in range(int(xs.size))
        ]
        E_raw, E_norm, stats = profile_from_frames(frames, (float(pos[0]), float(pos[1])))
        out[ax] = {"xs": xs, "E_raw": E_raw, "E": E_norm, "stats": stats}
    return (
        out["x"]["xs"], out["x"]["E"], out["x"]["stats"],
        out["y"]["xs"], out["y"]["E"], out["y"]["stats"],
    )


def run_offline(args: argparse.Namespace) -> int:
    """--offline-run DIR：读取已有采集，重建剖面，离线重判，写 re-judge json。"""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    run_dir = Path(args.offline_run).resolve()
    manifest_path = run_dir / "pupil_knife_manifest.json"
    if not manifest_path.exists():
        logger.error("{} 不存在，不是有效采集目录", manifest_path)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    xa, Ea, stats_a, xb, Eb, stats_b = _load_profiles(run_dir, manifest)

    # 一级/零级分离与参考信息（来自清单）
    fo_a = {
        "shift_from_zero_cam": manifest["references"]["tilt_reference_x"].get(
            "shift_from_zero_cam", 0.0
        )
    }
    fo_b = {
        "shift_from_zero_cam": manifest["references"]["tilt_reference_y"].get(
            "shift_from_zero_cam", 0.0
        )
    }
    ref_a = {
        "zero_peak_counts": manifest["references"]["flat_start"].get("peak", 0.0)
    }
    ref_b = dict(ref_a)

    res = evaluate_v2(
        xa, Ea, stats_a, fo_a, ref_a,
        xb, Eb, stats_b, fo_b, ref_b,
    )

    payload = {
        "schema": "hwverify-pupil-knife-v2/offline-rejudge",
        "mode": "offline_run",
        "source_dir": str(run_dir),
        "source_git_head": manifest.get("git_head"),
        "source_manifest": "pupil_knife_manifest.json",
        "generated": _iso(),
        "method": manifest["method"],
        "profiles": {
            "x": {
                "xs": [float(v) for v in xa],
                "E_norm": [float(v) for v in Ea],
                "frame_stats": stats_a,
            },
            "y": {
                "xs": [float(v) for v in xb],
                "E_norm": [float(v) for v in Eb],
                "frame_stats": stats_b,
            },
        },
        "criteria": res["passes"],
        "fails": res["fails"],
        "verdict": res["verdict"],
        "fit": res["fit"],
        "fit_aniso": res["fit_aniso"],
        "levels_x": res["levels_x"],
        "levels_y": res["levels_y"],
        "signal_x": res["signal_x"],
        "signal_y": res["signal_y"],
        "monotone_x": res["monotone_x"],
        "monotone_y": res["monotone_y"],
        "V6_cx_dx": res["V6_cx_dx"],
        "V6_cy_dy": res["V6_cy_dy"],
        "V7_dist_prior": res["V7_dist_prior"],
        "V8_W_x": res["V8_W_x"],
        "V8_W_y": res["V8_W_y"],
        "V8_W_rel": res["V8_W_rel"],
        "H0_condition_met": res["H0_condition_met"],
        "prereg": "report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md",
    }
    out_path = run_dir / f"offline_v2_rejudge_{_iso_compact()}.json"
    _write_json(out_path, payload)
    logger.info(
        "离线重判: verdict={} fails={} | 输出 {}",
        res["verdict"], res["fails"], out_path,
    )
    logger.info(
        "拟合: cx={:.1f} cy={:.1f} R={:.1f} s={:.1f} corr(R,s)={:+.2f} rms_frac={:.4f}",
        res["fit"]["cx_x"], res["fit"]["cx_y"], res["fit"]["R_shared"],
        res["fit"]["s"], res["fit"]["corr_Rs"], res["fit"]["rms_frac"],
    )
    return 0 if res["verdict"] == OFFLINE_CONSISTENT_V2 else 1


# --------------------------------------------------------------------------- #
# 设备采集（冻结预注册 §7 纪律；本脚本不做实跑）
# --------------------------------------------------------------------------- #
def run_device(args: argparse.Namespace) -> int:
    """--device：设备采集两轴落边并用 v2 判据。采集纪律见预注册 §7。"""
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    started = time.perf_counter()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "pupil_knife_v2_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-pupil-knife-v2/1",
        "started": _iso(),
        "git_head": S1B._git_head(),
        "argv": sys.argv[1:],
        "method": {
            "pattern": "half_plane_tilt_knife_v2",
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
            "acquired_utc": _iso(),
            "path": str(getattr(lock, "path", "")),
            "wait_until_idle_s": float(args.wait_timeout_s),
            "released": None,
            "released_utc": None,
        }
        payload["bench_lock"] = lock_record
        _write_json(out_root / "pupil_knife_v2_manifest.json", payload)

        cam = create_camera(
            str(args.cam_type), int(args.cam_id),
            exposure_time_ms=float(args.exposure_ms), bit_depth=12, skip_sampling=False,
        )
        cam.open()
        slm = Santec(
            slm_number=int(args.slm_number),
            wavelength=int(args.slm_wavelength),
            video_mode=0,
        )
        slm.open()
        require_drive_board_entry(slm)
        enc_scale = 993
        payload["devices"] = {
            "camera": {"serial_number": str(cam.serial_number)},
            "slm": {"slm_number": args.slm_number, "serial_number": str(getattr(slm, "serial_number", ""))},
        }
        _write_json(out_root / "pupil_knife_v2_manifest.json", payload)

        # 平场（零级）→ 调曝光
        S2B1._display(slm, np.zeros((PANEL_H, PANEL_W), dtype=np.float64), enc_scale)
        time.sleep(DWELL_S)
        exp_ms, flat_frame, tune = S2B1._tune_exposure(cam, float(args.exposure_ms))
        payload["exposure"] = {"start_ms": float(args.exposure_ms), "final_ms": exp_ms, "tune": tune}
        S1B._save_npy(out_root / "references" / "flat_start.npy", flat_frame.astype(np.uint16))
        zero_peak = S1B._peak_xy(flat_frame)
        payload["references"] = {
            "flat_start": {
                "frame": "references/flat_start.npy",
                "peak_xy_cam": [float(zero_peak[0]), float(zero_peak[1])],
                "peak": float(zero_peak[2]),
                **S1B._frame_stats(flat_frame, FULL_SCALE),
            }
        }
        _write_json(out_root / "pupil_knife_v2_manifest.json", payload)

        # 全板倾斜参考帧（x、y）→ 定位一级峰（掩零级），验证分离
        def _tilt_reference(axis: int) -> np.ndarray:
            n = PANEL_W if axis == 1 else PANEL_H
            tilt = 2.0 * np.pi * (np.arange(n, dtype=np.float64) % PERIOD) / PERIOD
            shape = (1, PANEL_W) if axis == 1 else (PANEL_H, 1)
            phase = np.broadcast_to(tilt.reshape(shape), (PANEL_H, PANEL_W)).copy()
            slm.display_data(
                slm.create_phase_from_array(phase, max_grayscale=enc_scale),
                wait_time_s=0.0, memory_number=None,
            )
            time.sleep(DWELL_S)
            return np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))

        fo_positions: dict[str, tuple[float, float]] = {}
        for axis, refkey in ((1, "tilt_reference_x"), (0, "tilt_reference_y")):
            ref_frame = _tilt_reference(axis)
            S1B._save_npy(out_root / "references" / f"{refkey}.npy", ref_frame.astype(np.uint16))
            fo = S2B1._first_order_peak(
                ref_frame, (float(zero_peak[0]), float(zero_peak[1]))
            )
            fo_positions["x" if axis == 1 else "y"] = (
                float(fo["peak_x"]), float(fo["peak_y"]),
            )
            payload["references"][refkey] = {
                "frame": f"references/{refkey}.npy",
                "first_order_peak_cam": [fo_positions["x" if axis == 1 else "y"][0], fo_positions["x" if axis == 1 else "y"][1]],
                "shift_from_zero_cam": float(fo["shift_from_zero_cam"]),
                "expected_shift_cam": EXPECTED_SHIFT_CAM,
            }
            logger.info(
                "{} 参考: 一级峰 ({:.1f},{:.1f}) 分离 {:.1f} cam px",
                "x" if axis == 1 else "y",
                fo_positions["x" if axis == 1 else "y"][0],
                fo_positions["x" if axis == 1 else "y"][1],
                float(fo["shift_from_zero_cam"]),
            )
        _write_json(out_root / "pupil_knife_v2_manifest.json", payload)

        # 扫掠采集
        xa_list: list[float] = []
        Ea_list: list[float] = []
        stats_a: list[dict[str, Any]] = []
        xb_list: list[float] = []
        Eb_list: list[float] = []
        stats_b: list[dict[str, Any]] = []
        for axis, sweep, ramp_axis in (("x", SWEEP_X, 1), ("y", SWEEP_Y, 0)):
            fo = fo_positions[axis]
            edges = np.arange(sweep[0], sweep[1] + 1e-9, sweep[2])
            for i, edge in enumerate(edges):
                phase = build_halfplane_ramp(float(edge), PERIOD, ramp_axis)
                frame, exp_ms, _retakes = S2B1._grab_with_retake(cam, slm, phase, enc_scale, exp_ms)
                st = S1B._frame_stats(frame, FULL_SCALE)
                w = S2B1._window_energy(frame, fo[0], fo[1], FIRST_ORDER_HALF)
                st_entry = {"saturated_px": int(st["saturated_px"]), "peak": float(st["peak"])}
                S1B._save_npy(out_root / "frames" / f"sweep_{axis}_{i:04d}.npy", frame.astype(np.uint16))
                if axis == "x":
                    xa_list.append(float(edge))
                    Ea_list.append(float(w["E"]))
                    stats_a.append(st_entry)
                else:
                    xb_list.append(float(edge))
                    Eb_list.append(float(w["E"]))
                    stats_b.append(st_entry)
                if i % 10 == 0:
                    logger.info("{} 边 {:.0f} E={:.0f} sat={}", axis, edge, float(w["E"]), st["saturated_px"])

        # 逐帧总光能（写回清单用于重判）
        def _tot(frame_path: Path) -> float:
            f = np.load(frame_path)
            return float(np.clip(f - float(np.median(f)), 0.0, None).sum())

        tot_a = [_tot(out_root / "frames" / f"sweep_x_{i:04d}.npy") for i in range(len(xa_list))]
        tot_b = [_tot(out_root / "frames" / f"sweep_y_{i:04d}.npy") for i in range(len(xb_list))]
        payload["profiles"] = {
            "x": {"xs": xa_list, "E_raw": Ea_list, "tot": tot_a},
            "y": {"xs": xb_list, "E_raw": Eb_list, "tot": tot_b},
        }

        # v2 判据（按总光归一化）
        xa = np.asarray(xa_list, dtype=np.float64)
        xb = np.asarray(xb_list, dtype=np.float64)
        ta = np.where(np.asarray(tot_a, dtype=np.float64) > 0.0, np.asarray(tot_a, dtype=np.float64), 1.0)
        tb = np.where(np.asarray(tot_b, dtype=np.float64) > 0.0, np.asarray(tot_b, dtype=np.float64), 1.0)
        Ea = np.asarray(Ea_list, dtype=np.float64) / ta * float(np.mean(ta))
        Eb = np.asarray(Eb_list, dtype=np.float64) / tb * float(np.mean(tb))
        fo_a = {"shift_from_zero_cam": payload["references"]["tilt_reference_x"]["shift_from_zero_cam"]}
        fo_b = {"shift_from_zero_cam": payload["references"]["tilt_reference_y"]["shift_from_zero_cam"]}
        ref_a = {"zero_peak_counts": payload["references"]["flat_start"]["peak"]}
        ref_b = dict(ref_a)
        res = evaluate_v2(
            xa, Ea, stats_a, fo_a, ref_a,
            xb, Eb, stats_b, fo_b, ref_b,
        )
        payload["criteria"] = res["passes"]
        payload["fails"] = res["fails"]
        payload["verdict"] = res["verdict"]
        payload["fit"] = res["fit"]
        payload["fit_aniso"] = res["fit_aniso"]
        payload["levels_x"] = res["levels_x"]
        payload["levels_y"] = res["levels_y"]
        payload["signal_x"] = res["signal_x"]
        payload["signal_y"] = res["signal_y"]
        payload["monotone_x"] = res["monotone_x"]
        payload["monotone_y"] = res["monotone_y"]
        payload["H0_condition_met"] = res["H0_condition_met"]
        payload["finished"] = _iso()
        payload["elapsed_s"] = round(time.perf_counter() - started, 2)
        _write_json(out_root / "pupil_knife_v2_manifest.json", payload)

        lines = [
            "# 旋转后光瞳中心刀口复测 v2 裁定",
            "",
            "- 模式：设备采集（v2 模糊圆盘联合拟合）",
            f"- 一级位移：{EXPECTED_SHIFT_CAM:.1f} 相机 px（周期 {PERIOD}，零级不做信号）",
            f"- 平场零级中心：({zero_peak[0]:.1f}, {zero_peak[1]:.1f})，曝光 {exp_ms:.2f} ms",
            "",
            f"- 判定：{res['verdict']}",
            f"- 失败项：{res['fails']}",
            "",
            f"- 联合拟合：cx={res['fit']['cx_x']:.1f} cy={res['fit']['cx_y']:.1f} "
            f"R={res['fit']['R_shared']:.1f} s={res['fit']['s']:.1f} "
            f"corr(R,s)={res['fit']['corr_Rs']:+.2f} rms_frac={res['fit']['rms_frac']:.4f}",
            "",
            f"- H0（1320,824.5）否定条件满足：{res['H0_condition_met']}",
            "",
            "冻结预注册：report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md",
        ]
        (out_root / "PUPIL_KNIFE_V2_VERDICT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("裁定写入 {}", out_root / "PUPIL_KNIFE_V2_VERDICT.md")
        return 0 if res["verdict"] == OFFLINE_CONSISTENT_V2 else 1
    finally:
        if slm is not None:
            slm.close()
        if cam is not None:
            cam.close()
        if lock is not None:
            lock.release()
            lock_record["released"] = True
            lock_record["released_utc"] = _iso()
            logger.info("device_release: 锁已释放")
        payload["bench_lock"] = lock_record
        try:
            _write_json(out_root / "pupil_knife_v2_manifest.json", payload)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=str, default=None, help="输出目录（--simulate / --device）")
    p.add_argument("--simulate", action="store_true", help="离线仿真，不接设备")
    p.add_argument("--offline-run", type=str, default=None, metavar="DIR", help="读取已有采集目录离线重判")
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--slm-wavelength", type=int, default=1064)
    p.add_argument("--cam-type", type=str, default="daheng")
    p.add_argument("--cam-id", type=str, default="0")
    p.add_argument("--exposure-ms", type=float, default=0.1)
    p.add_argument("--wait-timeout-s", type=float, default=600.0)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.simulate:
        if not args.out:
            print("--simulate 需要 --out", file=sys.stderr)
            return 2
        return run_simulate(args)
    if args.offline_run:
        return run_offline(args)
    if args.out:
        return run_device(args)
    print("需指定 --simulate / --offline-run DIR / --device(用 --out)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
