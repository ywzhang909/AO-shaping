"""r1 刀口复测失败成因离线诊断（2026-12-15）。

只读 ``data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`` 的原始帧，
不写回原目录。回答三个问题：

1. **两轴 W_25_75 差异（V8 失败）**：差异来自哪一侧——平台电平约定、扫描几何/采样、
   +1 级窗截断，还是光瞳本身沿两轴不等（椭圆/软边）。
2. **R–s 简并（V5 失败）**：用剖面似然（profile likelihood）量化 R 与 s 的可辨识性，
   给出固定 s 时 R 的置信带、以及固定 R 时 s 的置信带，判断当前数据在原理上能否分开二者。
3. **重采建议**：哪些量必须改，什么条件下不重采也可接受。

全部只依赖 ``numpy`` / ``scipy``，不占设备；输出 JSON 到新目录。

用法::

    .venv/Scripts/python.exe scripts/slm/knife_r1_diagnose_20261215.py --out-dir <新目录>

实现要点（与冻结实现的关系）：
- ``seg_fraction`` / ``blurred_chord`` 与 ``scripts/slm/hwverify_pupil_knife_v2_20261214.py``
  的 ``seg_fraction`` / ``blurred_seg`` 数值一致（单测断言），因此本脚本诊断的就是
  V1–V8 所用的同一个前向模型。
- 电平/宽度算法按冻结预注册 §3：hi/lo = 原始剖面最高/最低 10% 采样点中位数，
  x_p = 主落边最近的下降穿越（线性插值），W_25_75 = |x_0.75 - x_0.25|。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = (
    REPO_ROOT / "data" / "capture" / "pupil_geom_rotation_20261214" / "knife_recheck_r1"
)
REFERENCE_REJUDGE = "offline_v2_rejudge_20261214T151132Z.json"

PLATEAU_FRAC = 0.10
W_LIMIT_V8 = 0.10
R_SEARCH_BOX = (50.0, 700.0)
S_SEARCH_BOX = (0.0, 250.0)
EXTRA_WINDOW_HALVES = (32, 48, 96, 128)
PLATEAU_FRACTION_OF_TRACE = 0.20


# --------------------------------------------------------------------------- #
# 前向模型（与冻结实现数值一致）
# --------------------------------------------------------------------------- #
def seg_fraction(u: np.ndarray | float) -> np.ndarray:
    """Fraction of a unit circle with x >= u（圆盘被弦切掉后剩余面积占比）。"""
    u = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u)
    left = u < -1.0
    right = u > 1.0
    mid = ~(left | right)
    out[left] = 1.0
    um = np.clip(u[mid], -1.0, 1.0)
    out[mid] = 0.5 - (um * np.sqrt(1.0 - um * um) + np.arcsin(um)) / np.pi
    return out


def blurred_chord(xs: np.ndarray, cx: float, R: float, s: float) -> np.ndarray:
    """圆盘弦积分 ⊗ 高斯模糊（``s=0`` 为无模糊），与 ``blurred_seg`` 同构。"""
    xs = np.asarray(xs, dtype=np.float64)
    pad = 4.0 * max(s, 1.0) + 2.0
    xx = np.arange(xs.min() - pad, xs.max() + pad + 1.0, 1.0)
    f = seg_fraction((xx - cx) / R)
    if s > 0.5:
        k = np.arange(-int(4 * s), int(4 * s) + 1.0, 1.0)
        g = np.exp(-0.5 * (k / s) ** 2)
        g = g / g.sum()
        f = np.convolve(np.pad(f, len(k) // 2, mode="edge"), g, mode="valid")
    return np.interp(xs, xx, f)


def blurred_chord_fast(xs: np.ndarray, cx: float, R: float, s: float) -> np.ndarray:
    """同 ``blurred_chord``，但在随 ``s`` 加粗的辅助网格上卷积（剖面似然用）。"""
    xs = np.asarray(xs, dtype=np.float64)
    if s <= 0.5:
        return seg_fraction((xs - cx) / R)
    pad = 4.0 * s + 16.0
    step = max(2.0, s / 10.0)
    xx = np.arange(xs.min() - pad, xs.max() + pad + step, step)
    f = seg_fraction((xx - cx) / R)
    half = int(4.0 * s / step)
    k = np.arange(-half, half + 1) * step
    g = np.exp(-0.5 * (k / s) ** 2)
    g /= g.sum()
    f = np.convolve(np.pad(f, half, mode="edge"), g, mode="valid")
    return np.interp(xs, xx, f)


# --------------------------------------------------------------------------- #
# §3 电平与宽度（冻结预注册口径）
# --------------------------------------------------------------------------- #
def _crossing(
    xs: np.ndarray,
    E: np.ndarray,
    level: float,
    main_edge_x: float,
    *,
    rule: str = "v2",
) -> float | None:
    """穿越点。

    ``rule="v2"``：冻结实现口径——取所有严格下降穿越（``E[i] > level > E[i+1]``），
    再选离主落边最近者；``rule="desc"``：只允许单调下降段（``E[i] >= level >= E[i+1]``）。
    两种口径在同一条剖面上给出不同 W，用于量化穿越判据对 V8 的影响。
    """
    if rule == "v2":
        crosses = [
            float(xs[i] + ((level - E[i]) / (E[i + 1] - E[i])) * (xs[i + 1] - xs[i]))
            for i in range(E.size - 1)
            if E[i] > level and E[i + 1] < level
        ]
        if not crosses:
            return None
        return min(crosses, key=lambda x: abs(x - main_edge_x))
    if rule == "desc":
        idx = [i for i in range(E.size - 1) if E[i] >= level >= E[i + 1]]
        if not idx:
            return None
        i = min(idx, key=lambda j: abs(float(xs[j]) - main_edge_x))
        frac = (E[i] - level) / (E[i] - E[i + 1])
        return float(xs[i] + frac * (xs[i + 1] - xs[i]))
    raise ValueError(f"unknown rule: {rule}")


def levels_and_widths(xs: np.ndarray, E: np.ndarray) -> dict[str, Any]:
    """返回 hi/lo/span、主落边、x_p 与 W_25_75（冻结预注册 §3，v2 穿越口径）。"""
    xs = np.asarray(xs, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    n = int(E.size)
    if n < 3:
        return {"valid": False, "reason": "too_few_points", "W_valid": False}
    k = max(int(np.ceil(PLATEAU_FRAC * n)), 1)
    srt = np.sort(E)
    hi = float(np.median(srt[-k:]))
    lo = float(np.median(srt[:k]))
    span = hi - lo
    if span <= 0.0:
        return {"valid": False, "reason": "zero_span", "hi": hi, "lo": lo, "W_valid": False}

    grad = np.gradient(E)
    edge_idx = int(np.argmax(np.abs(grad)))
    edge_x = float(xs[edge_idx])
    out: dict[str, Any] = {
        "valid": True,
        "hi": hi,
        "lo": lo,
        "span": span,
        "main_edge_idx": edge_idx,
        "main_edge_x": edge_x,
        "x_p": {},
        "L": {},
    }
    for p in (0.25, 0.5, 0.75):
        level = lo + span * p
        out["L"][p] = level
        out["x_p"][p] = _crossing(xs, E, level, edge_x, rule="v2")
    x25, x75 = out["x_p"][0.25], out["x_p"][0.75]
    x50 = out["x_p"][0.5]
    out["x_50"] = x50
    out["W_valid"] = x25 is not None and x50 is not None and x75 is not None
    out["straddle_ok"] = bool(
        x25 is not None and x75 is not None and x50 is not None and (x25 - x50) * (x75 - x50) < 0.0
    )
    out["W_25_75"] = float(abs(x75 - x25)) if out["W_valid"] else None
    return out


def width_with_levels(
    xs: np.ndarray, E: np.ndarray, hi: float, lo: float, *, rule: str = "v2"
) -> dict[str, Any] | None:
    span = hi - lo
    if not np.isfinite(span) or span <= 0.0:
        return None
    edge_x = float(xs[int(np.argmax(np.abs(np.gradient(E))))])
    xp = {p: _crossing(xs, E, lo + span * p, edge_x, rule=rule) for p in (0.25, 0.5, 0.75)}
    if xp[0.25] is None or xp[0.75] is None:
        return None
    return {
        "hi": float(hi),
        "lo": float(lo),
        "x_p": xp,
        "W_25_75": float(abs(xp[0.75] - xp[0.25])),
    }


def crossing_rule_effect(xs: np.ndarray, E: np.ndarray) -> dict[str, Any] | None:
    """冻结电平下，「v2 全穿越 vs 仅单调下降穿越」两种判据给出的 W 之差。"""
    lv = levels_and_widths(xs, E)
    if not lv["valid"]:
        return None
    a = _width_from_lv(xs, E, lv, rule="v2")
    b = _width_from_lv(xs, E, lv, rule="desc")
    if a is None or b is None:
        return None
    return {"W_v2": a, "W_desc": b, "W_abs_diff": abs(a - b)}


def _width_from_lv(
    xs: np.ndarray, E: np.ndarray, lv: dict[str, Any], *, rule: str
) -> float | None:
    edge_x = lv["main_edge_x"]
    xp = {
        p: _crossing(xs, E, lv["lo"] + lv["span"] * p, edge_x, rule=rule)
        for p in (0.25, 0.75)
    }
    if xp[0.25] is None or xp[0.75] is None:
        return None
    return float(abs(xp[0.75] - xp[0.25]))


# --------------------------------------------------------------------------- #
# 数据装载
# --------------------------------------------------------------------------- #
def load_manifest(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "pupil_knife_manifest.json").read_text(encoding="utf-8"))


def sweep_grid(manifest: dict[str, Any], axis: str) -> np.ndarray:
    lo, hi, step = manifest["method"][f"sweep_{axis}"]
    return np.arange(float(lo), float(hi) + 1e-9, float(step))


def frame_count(run_dir: Path, axis: str) -> int:
    return len(list((run_dir / "frames").glob(f"sweep_{axis}_*.npy")))


def window_energy(
    frame: np.ndarray,
    centre: tuple[float, float],
    half: int,
    *,
    circular: bool = False,
    bg: str = "frame",
) -> tuple[float, float]:
    """一级窗口能量。

    ``bg="frame"``（默认）与冻结 ``S2B1._window_energy`` 逐位一致：背景取**全帧**中值，
    不做负值截断，窗口由 ``int(cx)`` 截断定位；这是 V8 的口径，诊断必须复现它。
    ``bg="window"`` 为对照口径（窗口中值 + 负值截断），用于量化「背景口径」本身对
    W 的影响——它不改变剖面形状，只改变 hi/lo 两个平台电平的估计。
    """
    f = np.asarray(frame, dtype=np.float64)
    h, w = f.shape
    x0, x1 = max(0, int(centre[0]) - half), min(w, int(centre[0]) + half)
    y0, y1 = max(0, int(centre[1]) - half), min(h, int(centre[1]) + half)
    sub = f[y0:y1, x0:x1]
    if circular:
        yy, xx = np.mgrid[0 : y1 - y0, 0 : x1 - x0]
        cy, cx = centre[1] - y0, centre[0] - x0
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= half * half
    else:
        mask = np.ones(sub.shape, dtype=bool)
    if bg == "frame":
        b = float(np.median(f))
        return float((sub[mask] - b).sum()), b
    if bg == "window":
        b = float(np.median(sub[mask]))
        return float(np.clip(sub[mask] - b, 0.0, None).sum()), b
    raise ValueError(f"unknown bg: {bg}")


def tracked_centre(
    frame: np.ndarray, centre: tuple[float, float], half: int = 80
) -> tuple[float, float]:
    """窗口内能量加权质心（检验 +1 光斑随刀口移动多少）。"""
    x0 = int(round(float(centre[0]))) - half
    y0 = int(round(float(centre[1]))) - half
    sub = frame[y0 : y0 + 2 * half + 1, x0 : x0 + 2 * half + 1].astype(np.float64)
    sub = np.clip(sub - np.median(sub), 0.0, None)
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    tot = float(sub.sum())
    if tot <= 0.0:
        return float(centre[0]), float(centre[1])
    return (
        x0 + half + float((sub * xx).sum() / tot),
        y0 + half + float((sub * yy).sum() / tot),
    )


def load_profile(
    run_dir: Path,
    manifest: dict[str, Any],
    axis: str,
    *,
    half: int | None = None,
    circular: bool = False,
    track: bool = False,
    bg: str = "frame",
) -> dict[str, Any]:
    """重建单轴剖面：E_norm（每帧总光能归一化）+ 帧统计 + 0 级能量。

    ``bg`` 指定窗口背景口径；默认 ``"frame"`` 与冻结实现一致。
    """
    method = manifest["method"]
    half = int(method["first_order_window_half_cam"]) if half is None else int(half)
    xs = sweep_grid(manifest, axis)
    n = frame_count(run_dir, axis)
    if n != xs.size:
        raise ValueError(f"帧数 {n} 与扫描点数 {xs.size} 不一致（axis={axis}）")
    ref = manifest["references"][f"tilt_reference_{axis}"]
    pos = (float(ref["first_order_peak_cam"][0]), float(ref["first_order_peak_cam"][1]))
    zero = (
        float(manifest["references"]["flat_start"]["peak_xy_cam"][0]),
        float(manifest["references"]["flat_start"]["peak_xy_cam"][1]),
    )
    E_raw = np.empty(n)
    E_zero = np.empty(n)
    tot = np.empty(n)
    drift = np.empty((n, 2))
    sat = np.empty(n, dtype=int)
    for i in range(n):
        f = np.load(run_dir / "frames" / f"sweep_{axis}_{i:04d}.npy").astype(np.float64)
        c = tracked_centre(f, pos) if track else pos
        drift[i] = (c[0] - pos[0], c[1] - pos[1])
        E_raw[i] = window_energy(f, c, half, circular=circular, bg=bg)[0]
        E_zero[i] = window_energy(f, zero, 64)[0]
        tot[i] = float(np.clip(f - np.median(f), 0.0, None).sum())
        sat[i] = int((f >= 65535).sum())
    tot_safe = np.where(np.isfinite(tot) & (tot > 0.0), tot, 1.0)
    return {
        "xs": xs,
        "E_raw": E_raw,
        "E": E_raw / tot_safe * float(np.mean(tot_safe)),
        "E_zero": E_zero,
        "tot": tot,
        "centroid_drift": drift,
        "saturated_px": sat,
    }


# --------------------------------------------------------------------------- #
# 诊断 1：平台电平约定与基线
# --------------------------------------------------------------------------- #
def detector_scales(manifest: dict[str, Any]) -> dict[str, float]:
    """衍射刻度与刀口位移增益。

    - ``recip_a``：1 cycle/panel px 在像面对应的 cam px。刀口每推进 1 panel px，
      相位斜坡平移 1/period cycle，因此 +1 级光斑移动 ``shift_from_zero_cam`` cam px，
      故 ``recip_a = shift_from_zero_cam * period``。
    - ``gain_a``：刀口推进 1 panel px 时 +1 级光斑在像面上的位移（cam px），
      即 ``shift_from_zero_cam / period``，用来把相机 PSF 换算到刀口坐标。
    """
    period = float(manifest["method"]["period"])
    shift = {
        a: float(manifest["references"][f"tilt_reference_{a}"]["shift_from_zero_cam"])
        for a in ("x", "y")
    }
    return {
        "period": period,
        "expected_shift_cam": float(manifest["method"]["expected_shift_cam"]),
        "measured_shift_cam": shift,
        "gain_x": shift["x"] / period,
        "gain_y": shift["y"] / period,
        "recip_x": shift["x"] * period,
        "recip_y": shift["y"] * period,
    }


def plateau_sensitivity(xs: np.ndarray, E: np.ndarray) -> dict[str, Any]:
    """同一剖面换电平估计量，W_25_75 变化多少 → 电平约定带来的系统不确定度。"""
    xs = np.asarray(xs, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    n = E.size
    k = max(int(np.ceil(PLATEAU_FRAC * n)), 1)
    srt = np.sort(E)
    m = max(int(round(PLATEAU_FRACTION_OF_TRACE * n)), 3)
    lead, tail = E[:m], E[-m:]
    mid = E[int(0.15 * n) : int(0.45 * n)]
    # 慢漂移基线：只用两端（平台 + 尾）拟合直线，再从整条剖面剥掉
    x_mid = float(np.mean(xs))
    ends = np.r_[np.arange(m), np.arange(n - m, n)]
    base = np.polyval(np.polyfit(xs[ends] - x_mid, E[ends], 1), xs - x_mid)
    det = E - base
    srt_d = np.sort(det)
    estimators: dict[str, tuple[np.ndarray, float, float]] = {
        "top10_median": (E, float(np.median(srt[-k:])), float(np.median(srt[:k]))),
        "top10_trimmed_mean": (
            E,
            float(np.mean(srt[-k:][1:-1])) if k > 2 else float(np.mean(srt[-k:])),
            float(np.mean(srt[:k][1:-1])) if k > 2 else float(np.mean(srt[:k])),
        ),
        "leading_plateau": (E, float(np.median(lead)), float(np.median(tail))),
        "mid_plateau": (E, float(np.median(mid)), float(np.median(tail))),
        "minmax": (E, float(E.max()), float(E.min())),
        "detrended_top10": (det, float(np.median(srt_d[-k:])), float(np.median(srt_d[:k]))),
    }
    out: dict[str, Any] = {
        "n": int(n),
        "plateau_frac": PLATEAU_FRAC,
        "plateau_samples_per_side": m,
        "levels": {},
    }
    for name, (E_use, hi, lo) in estimators.items():
        w = width_with_levels(xs, E_use, hi, lo)
        if w is None:
            out["levels"][name] = {"valid": False}
            continue
        out["levels"][name] = {
            "valid": True,
            "hi": hi,
            "lo": lo,
            "hi_over_leading_median": hi / float(np.median(lead)),
            "W_25_75": w["W_25_75"],
            "x_50": w["x_p"][0.5],
        }
    ws = [v["W_25_75"] for v in out["levels"].values() if v["valid"]]
    out["W_range"] = [float(min(ws)), float(max(ws))]
    out["W_spread"] = float(max(ws) - min(ws))
    lead_slope = float(np.polyfit(xs[:m], lead, 1)[0])
    out["plateau_tilt_rel"] = float(lead_slope * (xs[m - 1] - xs[0]) / float(np.median(lead)))
    out["baseline_slope_rel_per_sweep"] = float(
        np.polyfit(xs[ends] - x_mid, E[ends], 1)[0] * np.ptp(xs) / float(np.ptp(E))
    )
    return out


def baseline_diagnostics(prof: dict[str, Any]) -> dict[str, Any]:
    """总光能漂移、0 级能量、+1 质心漂移：检验归一化与窗口的稳定性。"""
    tot = np.asarray(prof["tot"], dtype=np.float64)
    e0 = np.asarray(prof["E_zero"], dtype=np.float64)
    drift = np.asarray(prof["centroid_drift"], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / tot
    rho = float(np.corrcoef(prof["E"], inv)[0, 1])
    return {
        "tot_rel_drift": float((tot.max() - tot.min()) / tot.mean()),
        "zero_order_rel_drift": float((e0.max() - e0.min()) / e0.mean()),
        "zero_order_over_first_order": float(e0.mean() / prof["E_raw"].mean()),
        "corr_Enorm_inverse_tot": rho,
        "centroid_drift_x": [float(drift[:, 0].min()), float(drift[:, 0].max())],
        "centroid_drift_y": [float(drift[:, 1].min()), float(drift[:, 1].max())],
        "saturated_px_max": int(np.max(prof["saturated_px"])),
    }


# --------------------------------------------------------------------------- #
# 诊断 2：扫描几何 / 采样 / 截断
# --------------------------------------------------------------------------- #
def sweep_geometry(
    xs: np.ndarray, E: np.ndarray, fit_cx: float, R: float, s: float
) -> dict[str, Any]:
    """采样密度、过渡带覆盖、两端截断、25/75 穿越点余量。"""
    xs = np.asarray(xs, dtype=np.float64)
    step = float(np.median(np.diff(xs)))
    lv = levels_and_widths(xs, E)
    half_span = R + 2.0 * s
    out: dict[str, Any] = {
        "n_samples": int(xs.size),
        "step": step,
        "range": [float(xs.min()), float(xs.max())],
        "fit_cx": float(fit_cx),
        "left_reach_in_R": float((fit_cx - xs.min()) / R),
        "right_reach_in_R": float((xs.max() - fit_cx) / R),
        "samples_in_transition": int(np.sum(np.abs(xs - fit_cx) <= half_span)),
        "W_valid": lv["W_valid"],
    }
    if not lv["W_valid"]:
        return out
    out["samples_per_W"] = float(lv["W_25_75"] / step)
    out["end_level_frac"] = [
        float((E[0] - lv["lo"]) / lv["span"]),
        float((E[-1] - lv["lo"]) / lv["span"]),
    ]
    out["start_is_plateau"] = bool(abs(E[0] - lv["hi"]) / lv["span"] < 0.05)
    out["end_is_floor"] = bool(abs(E[-1] - lv["lo"]) / lv["span"] < 0.05)
    for p in (0.25, 0.75):
        x = lv["x_p"][p]
        if x is None:
            out[f"margin_{p}"] = None
            continue
        margin = [float(x - xs.min()), float(xs.max() - x)]
        out[f"margin_{p}"] = margin
        out[f"margin_{p}_in_W"] = float(min(margin) / lv["W_25_75"])
        out[f"truncated_{p}"] = bool(min(margin) < 2.0 * step)
    return out


# --------------------------------------------------------------------------- #
# 诊断 3：R–s 可辨识性（剖面似然）
# --------------------------------------------------------------------------- #
def _design(xs: np.ndarray, cx: float, R: float, s: float) -> np.ndarray:
    model = blurred_chord_fast(xs, cx, R, s)
    return np.column_stack([model, np.ones_like(xs), xs - xs.mean()])


def fit_linear(
    xs: np.ndarray, E: np.ndarray, cx: float, R: float, s: float
) -> tuple[np.ndarray, float, np.ndarray]:
    """固定 (cx,R,s) 时线性最小二乘求 A/c0/c1，返回系数、按 ptp 归一化的 SSE 与残差。"""
    M = _design(xs, cx, R, s)
    coef, *_ = np.linalg.lstsq(M, E, rcond=None)
    res = E - M @ coef
    scale = float(np.ptp(E)) or 1.0
    return coef, float(np.sum((res / scale) ** 2)), res / scale


def profile_likelihood(
    xs: np.ndarray,
    E: np.ndarray,
    R_grid: np.ndarray,
    s_grid: np.ndarray,
    cx_centre: float,
    cx_span: float = 60.0,
    cx_step: float = 5.0,
) -> dict[str, Any]:
    """在 (R,s) 网格上（cx 逐格粗扫 + 细修）重解线性核 → Δχ² 曲面。"""
    cx_grid = np.arange(cx_centre - cx_span, cx_centre + cx_span + 1e-9, cx_step)
    fine = np.arange(-cx_step, cx_step + 1e-9, 1.0)
    cost = np.empty((R_grid.size, s_grid.size))
    best_cx = np.empty_like(cost)
    for i, R in enumerate(R_grid):
        for j, s in enumerate(s_grid):
            vals = [fit_linear(xs, E, float(cx), float(R), float(s))[1] for cx in cx_grid]
            k = int(np.argmin(vals))
            c_best, v_best = float(cx_grid[k]), float(vals[k])
            for d in fine:
                v = fit_linear(xs, E, c_best + float(d), float(R), float(s))[1]
                if v < v_best:
                    v_best, c_best = v, c_best + float(d)
            cost[i, j] = v_best
            best_cx[i, j] = c_best
    cmin = float(cost.min())
    dof = max(int(E.size) - 4, 1)
    dchi2 = (cost - cmin) * dof / max(cmin, 1e-12)
    i_best, j_best = np.unravel_index(int(np.argmin(cost)), cost.shape)
    rows: dict[str, Any] = {}
    for j, s in enumerate(s_grid):
        col = dchi2[:, j]
        entry: dict[str, Any] = {}
        for th, tag in ((1.0, "68"), (4.0, "95")):
            ok = np.where(col <= th)[0]
            entry[f"R_{tag}"] = [float(R_grid[ok.min()]), float(R_grid[ok.max()])] if ok.size else None
        rows[f"s={s:g}"] = entry
    cols: dict[str, Any] = {}
    for i, R in enumerate(R_grid):
        row = dchi2[i, :]
        entry = {}
        for th, tag in ((1.0, "68"), (4.0, "95")):
            ok = np.where(row <= th)[0]
            entry[f"s_{tag}"] = [float(s_grid[ok.min()]), float(s_grid[ok.max()])] if ok.size else None
        cols[f"R={R:g}"] = entry
    return {
        "R_grid": [float(v) for v in R_grid],
        "s_grid": [float(v) for v in s_grid],
        "cx_centre": float(cx_centre),
        "cx_span_used": [float(cx_grid.min()), float(cx_grid.max())],
        "cost": [[round(float(v), 10) for v in row] for row in cost],
        "dchi2": [[round(float(v), 3) for v in row] for row in dchi2],
        "argmin": [float(R_grid[i_best]), float(s_grid[j_best]), float(best_cx[i_best, j_best])],
        "dchi2_box_Rmin": float(dchi2[0, j_best]),
        "dchi2_box_Rmax": float(dchi2[-1, j_best]),
        "ridge_s_vs_R": [float(s_grid[int(np.argmin(cost[i, :]))]) for i in range(R_grid.size)],
        "ridge_R_vs_s": [float(R_grid[int(np.argmin(cost[:, j]))]) for j in range(s_grid.size)],
        "R_band_by_s": rows,
        "s_band_by_R": cols,
        "frac_cells_within_dchi2_1": float(np.mean(dchi2 <= 1.0)),
        "best_cx_grid": [[round(float(v), 2) for v in row] for row in best_cx],
    }


def sensitivity_corr(
    xs: np.ndarray, E: np.ndarray, cx: float, R: float, s: float
) -> dict[str, Any]:
    """在参考最小点对 (cx,R,s) 有限差分，给出标准化相关与标准误。"""
    M0 = _design(xs, cx, R, s)
    coef0, cost0, _ = fit_linear(xs, E, cx, R, s)
    f0 = M0 @ coef0
    steps = {"cx": 1.0, "R": max(1.0, 0.01 * R), "s": max(1.0, 0.01 * s)}
    cols = []
    for key, order in (("cx", 0), ("R", 1), ("s", 2)):
        p = [cx, R, s]
        p[order] += steps[key]
        c1, _, _ = fit_linear(xs, E, p[0], p[1], p[2])
        f1 = _design(xs, p[0], p[1], p[2]) @ c1
        cols.append((f1 - f0) / steps[key])
    J = np.column_stack(cols)
    scale = float(np.ptp(E)) or 1.0
    sigma2 = cost0 * scale**2 / max(int(E.size) - 4, 1)
    JtJ = J.T @ J / sigma2
    try:
        cov = np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(JtJ)
    sd = np.sqrt(np.abs(np.diag(cov)))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(sd, sd)
    return {
        "corr_cx_R": float(corr[0, 1]),
        "corr_cx_s": float(corr[0, 2]),
        "corr_R_s": float(corr[1, 2]),
        "se_cx": float(sd[0]),
        "se_R": float(sd[1]),
        "se_s": float(sd[2]),
        "cost0": float(cost0),
    }


def chord_only_fit(
    xs: np.ndarray, E: np.ndarray, cx_centre: float, R_grid: np.ndarray, cx_span: float = 60.0
) -> dict[str, Any]:
    """``s=0`` 硬约束的弦模型拟合（R 与线性项）——检验「无模糊是否已够用」。"""
    best: tuple[float, float, float, np.ndarray] | None = None
    cx_grid = np.arange(cx_centre - cx_span, cx_centre + cx_span + 1e-9, 1.0)
    for R in R_grid:
        for cx in cx_grid:
            coef, cost, res = fit_linear(xs, E, float(cx), float(R), 0.0)
            if best is None or cost < best[0]:
                best = (cost, float(R), float(cx), res, coef)
    cost, R, cx, res, coef = best
    ac1 = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if res.size > 3 else float("nan")
    return {
        "R": R,
        "cx": cx,
        "A": float(coef[0]),
        "c1_rel": float(coef[2] * float(np.ptp(xs)) / (float(np.ptp(E)) or 1.0)),
        "cost": float(cost),
        "rms_frac": float(np.sqrt(np.mean(res**2))),
        "resid_ac1": ac1,
    }


def joint_isotropic_test(
    prof_x: dict[str, Any],
    prof_y: dict[str, Any],
    cx_x: float,
    cx_y: float,
    R_grid: np.ndarray,
    cx_span: float = 60.0,
) -> dict[str, Any]:
    """``s=0`` 弦模型下「共享 R（各向同性光瞳）」与「各轴独立 R（椭圆）」的 χ² 比较。

    ``axis_curve`` 对每个 R 在 ``cx`` 的 ±``cx_span`` 内取最优，返回 (R, SSE, cx)；
    用它的曲线同时构造共享 R 的联合代价与各轴独立代价，避免重复拟合。
    Δχ² 用各轴独立拟合的总 SSE 估计 σ²（与冻结 ``joint_fit`` 的误差归一化口径一致），
    故 Δχ² 只反映形状约束，不受两轴信号绝对量级差异影响。
    """

    def axis_curve(prof: dict[str, Any], cx0: float) -> list[tuple[float, float, float]]:
        xs, E = prof["xs"], prof["E"]
        cx_grid = np.arange(cx0 - cx_span, cx0 + cx_span + 1e-9, 2.0)
        vals: list[tuple[float, float, float]] = []
        for R in R_grid:
            best = min(
                (float(np.sum(res**2)), float(cx))
                for cx in cx_grid
                for res in (fit_linear(xs, E, float(cx), float(R), 0.0)[2],)
            )
            vals.append((float(R), best[0], best[1]))
        return vals

    curves = {"x": axis_curve(prof_x, cx_x), "y": axis_curve(prof_y, cx_y)}
    shared = [
        (c["x"][i][1] + c["y"][i][1], c["x"][i][0]) for i in range(len(R_grid))
        for c in (curves,)
    ]
    shared.sort()
    sse_iso, R_shared = shared[0]
    per_axis_R = {a: min(curves[a], key=lambda v: v[1])[0] for a in ("x", "y")}
    sse_per_axis = sum(min(curves[a], key=lambda v: v[1])[1] for a in ("x", "y"))

    n = int(prof_x["E"].size + prof_y["E"].size)
    dof = max(n - 9, 1)
    sigma2 = sse_per_axis / dof
    at_shared = {
        a: min(c for c in curves[a] if abs(c[0] - R_shared) < 1e-9)[1] for a in ("x", "y")
    }
    own = {a: min(curves[a], key=lambda v: v[1])[1] for a in ("x", "y")}
    return {
        "R_shared_iso": R_shared,
        "sse_iso": float(sse_iso),
        "sse_per_axis": float(sse_per_axis),
        "R_per_axis": per_axis_R,
        "R_ratio_y_over_x": per_axis_R["y"] / per_axis_R["x"],
        "delta_chi2_iso_vs_ellip": float((sse_iso - sse_per_axis) / max(sigma2, 1e-12)),
        "delta_chi2_per_axis": {
            a: float((at_shared[a] - own[a]) / max(sigma2, 1e-12)) for a in ("x", "y")
        },
        "dof": dof,
        "n": n,
    }


# --------------------------------------------------------------------------- #
# 诊断 4：前向模型（FFT）——固定窗口测到的到底是不是弦面积
# --------------------------------------------------------------------------- #
def forward_window_profile(
    axis: str,
    edges: np.ndarray,
    *,
    R: float,
    centre: tuple[float, float],
    recip_scale: float,
    half_cam: float,
    elliptical: tuple[float, float] = (1.0, 1.0),
    panel_shape: tuple[int, int] = (1200, 1920),
    soft: float = 0.0,
) -> np.ndarray:
    """+1 级场 = FT(照明 ∩ 半平面)，取固定方窗（以 +1 级为中心）内的能量。"""
    h, w = panel_shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ex, ey = elliptical
    if axis == "x":
        u = (xx - centre[0]) / (R * ex)
        v = (yy - centre[1]) / (R * ey)
    else:
        u = (yy - centre[1]) / (R * ey)
        v = (xx - centre[0]) / (R * ex)
    r = np.sqrt(u * u + v * v)
    illum = np.exp(-0.5 * (r / soft) ** 2) if soft > 0 else (r <= 1.0).astype(np.float32)
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    win = (np.abs(fx * recip_scale) <= half_cam) & (np.abs(fy * recip_scale) <= half_cam)
    out = np.empty(edges.size)
    for i, e in enumerate(edges):
        mask = ((xx >= e) if axis == "x" else (yy >= e)).astype(np.float32)
        F = np.fft.fftshift(np.fft.fft2(illum * mask))
        out[i] = float((np.abs(F[win]) ** 2).sum())
    return out


def shape_rms(xs: np.ndarray, E: np.ndarray, model: np.ndarray) -> dict[str, Any]:
    """用 (A, c0, c1) 线性缩放后比较形状，返回 rms/ptp 与残差一阶自相关。"""
    M = np.column_stack([model, np.ones_like(xs), xs - xs.mean()])
    coef, *_ = np.linalg.lstsq(M, E, rcond=None)
    res = E - M @ coef
    scale = float(np.ptp(E)) or 1.0
    return {
        "rms_frac": float(np.sqrt(np.mean((res / scale) ** 2))),
        "A": float(coef[0]),
        "resid_ac1": float(np.corrcoef(res[:-1], res[1:])[0, 1]) if res.size > 3 else float("nan"),
    }


def camera_psf(run_dir: Path, manifest: dict[str, Any], scales: dict[str, float]) -> dict[str, Any]:
    """flat 参考帧 0 级光斑二阶矩 → 相机 PSF（cam px），再按位移增益换算到刀口坐标。

    ``sigma_scan`` 是 PSF 折算到「刀口位置」坐标后的等效模糊宽度：刀口每推进 1 panel px，
    +1 级光斑在像面移动 ``gain`` cam px，因此像面 PSF σ_cam 对应刀口坐标
    ``σ_cam / gain`` panel px，与 W_25_75（~200 panel px）比较即可判探测器是否限宽。
    """
    flat = np.load(run_dir / "references" / "flat_start.npy").astype(np.float64)
    pk = manifest["references"]["flat_start"]["peak_xy_cam"]
    r = 40
    sub = flat[int(pk[1]) - r : int(pk[1]) + r + 1, int(pk[0]) - r : int(pk[0]) + r + 1]
    sub = np.clip(sub - np.median(sub), 0.0, None)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    tot = float(sub.sum())
    mx = float((sub * xx).sum() / tot)
    my = float((sub * yy).sum() / tot)
    sx = float(np.sqrt((sub * (xx - mx) ** 2).sum() / tot))
    sy = float(np.sqrt((sub * (yy - my) ** 2).sum() / tot))
    return {
        "sigma_cam_x": sx,
        "sigma_cam_y": sy,
        "sigma_scan_x": sx / scales["gain_x"],
        "sigma_scan_y": sy / scales["gain_y"],
        "anisotropy_y_over_x": sy / sx,
    }


def illumination_pupil_crosscheck(run_dir: Path) -> dict[str, Any] | None:
    """读取同一台架当日更早的照明口径扫描，作为「两轴照明是否等宽」的旁证。

    只读 ``run_dir`` 同级 ``pupil_size`` 目录下最新的 ``illumination_pupil_*.json``；
    找不到时返回 ``None``（诊断不依赖它）。
    """
    candidates = sorted(
        run_dir.parent.glob("pupil_size/illumination_pupil_*.json"),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        return None
    data = json.loads(candidates[-1].read_text(encoding="utf-8"))
    axes = data.get("axes", {})
    out: dict[str, Any] = {
        "source": str(candidates[-1]),
        "created": data.get("created"),
        "verdict": data.get("verdict"),
    }
    if "x" in axes and "y" in axes:
        ax, ay = axes["x"], axes["y"]
        wx = float(ax["fall_hi_px"]) - float(ax["fall_lo_px"])
        wy = float(ay["fall_hi_px"]) - float(ay["fall_lo_px"])
        out["fall_width_x"] = wx
        out["fall_width_y"] = wy
        out["fall_width_ratio_x_over_y"] = wx / wy if wy > 0 else float("nan")
        out["centre_panel_px"] = [ax.get("centre_px"), ay.get("centre_px")]
        out["floor_rel_x"] = ax.get("floor_rel")
        out["floor_rel_y"] = ay.get("floor_rel")
        out["step_px_x"] = ax.get("step_px")
        out["step_px_y"] = ay.get("step_px")
    return out


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def diagnose(run_dir: Path, *, verbose: bool = False) -> dict[str, Any]:
    manifest = load_manifest(run_dir)
    scales = detector_scales(manifest)
    half_cam = float(manifest["method"]["first_order_window_half_cam"])
    ref = json.loads((run_dir / REFERENCE_REJUDGE).read_text(encoding="utf-8"))
    fit = ref["fit"]
    R_ref = float(fit["R_shared"])
    s_ref = float(fit["s"])
    cx_ref = {"x": float(fit["cx_x"]), "y": float(fit["cx_y"])}

    out: dict[str, Any] = {
        "schema": "knife-r1-diagnosis/1",
        "run_dir": str(run_dir),
        "reference_fit": {
            "source": REFERENCE_REJUDGE,
            "R_shared": R_ref,
            "s": s_ref,
            "cx_x": cx_ref["x"],
            "cx_y": cx_ref["y"],
            "corr_Rs": float(fit["corr_Rs"]),
            "se": fit["se"],
            "rms_frac": float(fit["rms_frac"]),
            "R_search_box": list(R_SEARCH_BOX),
            "R_at_lower_bound": bool(
                R_ref - R_SEARCH_BOX[0] <= 0.01 * (R_SEARCH_BOX[1] - R_SEARCH_BOX[0])
            ),
            "W_v2": {
                "x": float(ref["V8_W_x"]),
                "y": float(ref["V8_W_y"]),
                "rel": float(ref["V8_W_rel"]),
            },
        },
        "scales": scales,
        "camera_psf": camera_psf(run_dir, manifest, scales),
        "illumination_pupil_crosscheck": illumination_pupil_crosscheck(run_dir),
        "axes": {},
    }

    profs: dict[str, dict[str, Any]] = {}

    for axis in ("x", "y"):
        prof = load_profile(run_dir, manifest, axis)
        lv = levels_and_widths(prof["xs"], prof["E"])
        entry: dict[str, Any] = {
            "levels_v2": {k: v for k, v in lv.items() if k != "x_p"},
            "x_p_v2": {str(k): v for k, v in lv.get("x_p", {}).items()},
            "plateau": plateau_sensitivity(prof["xs"], prof["E"]),
            "baseline": baseline_diagnostics(prof),
            "geometry": sweep_geometry(prof["xs"], prof["E"], cx_ref[axis], R_ref, s_ref),
            "window_scan": {},
        }

        for half in EXTRA_WINDOW_HALVES:
            p = load_profile(run_dir, manifest, axis, half=half)
            w = levels_and_widths(p["xs"], p["E"])
            entry["window_scan"][f"square_{half}"] = {"W_25_75": w.get("W_25_75"), "x_50": w.get("x_50")}
        pc = load_profile(run_dir, manifest, axis, circular=True)
        wc = levels_and_widths(pc["xs"], pc["E"])
        entry["window_scan"]["circular_64"] = {"W_25_75": wc.get("W_25_75"), "x_50": wc.get("x_50")}
        pt = load_profile(run_dir, manifest, axis, half=96, track=True)
        wt = levels_and_widths(pt["xs"], pt["E"])
        entry["window_scan"]["tracked_96"] = {"W_25_75": wt.get("W_25_75"), "x_50": wt.get("x_50")}

        xs, E = prof["xs"], prof["E"]
        profs[axis] = prof
        R_grid = np.arange(R_SEARCH_BOX[0], R_SEARCH_BOX[1] + 1e-9, 50.0)
        s_grid = np.arange(0.0, S_SEARCH_BOX[1] + 1e-9, 25.0)
        entry["identifiability"] = profile_likelihood(xs, E, R_grid, s_grid, cx_ref[axis])
        entry["sensitivity"] = sensitivity_corr(xs, E, cx_ref[axis], R_ref, s_ref)
        entry["chord_only"] = chord_only_fit(xs, E, cx_ref[axis], R_grid)

        R_chord = float(entry["chord_only"]["R"])
        fwd = forward_window_profile(
            axis,
            xs,
            R=R_chord,
            centre=(cx_ref["x"], cx_ref["y"]),
            recip_scale=scales[f"recip_{axis}"],
            half_cam=half_cam,
        )
        chord = blurred_chord(xs, cx_ref[axis], R_chord, 0.0)
        fwd_ref = forward_window_profile(
            axis,
            xs,
            R=R_ref,
            centre=(cx_ref["x"], cx_ref["y"]),
            recip_scale=scales[f"recip_{axis}"],
            half_cam=half_cam,
        )
        entry["forward"] = {
            "R_chord": R_chord,
            "R_v2": R_ref,
            "W_measured": lv.get("W_25_75"),
            "W_forward_window": levels_and_widths(xs, fwd).get("W_25_75"),
            "W_chord_same_R": levels_and_widths(xs, chord).get("W_25_75"),
            "W_forward_window_at_R_v2": levels_and_widths(xs, fwd_ref).get("W_25_75"),
            "shape_forward_vs_measured": shape_rms(xs, E, fwd),
            "shape_chord_vs_measured": shape_rms(xs, E, chord),
            "shape_forward_at_R_v2": shape_rms(xs, E, fwd_ref),
        }
        entry["crossing_rule_effect"] = crossing_rule_effect(xs, E)
        prof_bg = load_profile(run_dir, manifest, axis, bg="window")
        lv_bg = levels_and_widths(prof_bg["xs"], prof_bg["E"])
        entry["bg_effect"] = {
            "W_frame": lv.get("W_25_75"),
            "W_window": lv_bg.get("W_25_75"),
            "W_abs_diff": abs((lv.get("W_25_75") or 0.0) - (lv_bg.get("W_25_75") or 0.0)),
            "hi_ratio_window_over_frame": (lv_bg.get("hi") or 0.0) / (lv.get("hi") or 1.0),
        }
        out["axes"][axis] = entry
        if verbose:
            pl = entry["plateau"]
            cc = entry["chord_only"]
            fw = entry["forward"]
            print(
                f"[{axis}] W_v2={lv.get('W_25_75'):.1f} plateau {pl['W_range'][0]:.1f}..{pl['W_range'][1]:.1f}"
                f" tilt={pl['plateau_tilt_rel']:+.3f} | chord R={cc['R']:.0f} rms={cc['rms_frac']:.4f}"
                f" | fwd W={fw['W_forward_window']:.1f} rms={fw['shape_forward_vs_measured']['rms_frac']:.4f}"
                f" | chord W={fw['W_chord_same_R']:.1f} rms={fw['shape_chord_vs_measured']['rms_frac']:.4f}"
            )

    R_grid_iso = np.arange(R_SEARCH_BOX[0], R_SEARCH_BOX[1] + 1e-9, 50.0)
    out["joint_isotropic_test"] = joint_isotropic_test(
        profs["x"], profs["y"], cx_ref["x"], cx_ref["y"], R_grid_iso
    )

    wx = out["axes"]["x"]["levels_v2"].get("W_25_75")
    wy = out["axes"]["y"]["levels_v2"].get("W_25_75")
    iso = out["joint_isotropic_test"]
    out["summary"] = {
        "W_x": wx,
        "W_y": wy,
        "W_rel_diff": float(abs(wx - wy) / max(wx, wy)) if wx and wy else None,
        "V8_limit": W_LIMIT_V8,
        "plateau_W_range": {
            a: out["axes"][a]["plateau"]["W_range"] for a in ("x", "y")
        },
        "chord_only_R": {a: out["axes"][a]["chord_only"]["R"] for a in ("x", "y")},
        "chord_only_rms": {a: out["axes"][a]["chord_only"]["rms_frac"] for a in ("x", "y")},
        "forward_W_same_R": {a: out["axes"][a]["forward"]["W_forward_window"] for a in ("x", "y")},
        "corr_Rs_v2": float(fit["corr_Rs"]),
        "se_R_v2": float(fit["se"][0]),
        "iso_test": {
            "delta_chi2_iso_vs_ellip": float(iso["delta_chi2_iso_vs_ellip"]),
            "R_shared_iso": float(iso["R_shared_iso"]),
            "R_per_axis": iso["R_per_axis"],
            "delta_chi2_per_axis": iso["delta_chi2_per_axis"],
        },
        "crossing_rule_effect": {
            a: out["axes"][a]["crossing_rule_effect"] for a in ("x", "y")
        },
        "bg_effect": {
            a: out["axes"][a]["bg_effect"] for a in ("x", "y")
        },
        "R_band68_at_s_of_fit": {
            a: out["axes"][a]["identifiability"]["R_band_by_s"].get(
                f"s={min(out['axes'][a]['identifiability']['s_grid'], key=lambda v: abs(v - s_ref)):g}"
            )
            for a in ("x", "y")
        },
        "R_search_box": list(R_SEARCH_BOX),
        "S_search_box": list(S_SEARCH_BOX),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="r1 刀口复测失败成因离线诊断")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    res = diagnose(args.run_dir, verbose=not args.quiet)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "knife_r1_diagnosis.json"
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.quiet:
        s = res["summary"]
        print(f"W_x={s['W_x']:.1f} W_y={s['W_y']:.1f} rel={s['W_rel_diff']:.3f}  (V8 limit {W_LIMIT_V8})")
        print(f"corr(R,s)_v2={s['corr_Rs_v2']:.4f}  R@lower_bound={res['reference_fit']['R_at_lower_bound']}"
              f"  se(R)={s['se_R_v2']:.0f}")
        print(f"chord-only R: {s['chord_only_R']} rms {s['chord_only_rms']}")
        print(f"forward W (same R={res['reference_fit']['R_shared']:.0f}): {s['forward_W_same_R']}")
        print(f"camera PSF (panel px): x={res['camera_psf']['sigma_scan_x']:.2f} y={res['camera_psf']['sigma_scan_y']:.2f}")
        print(f"JSON: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

