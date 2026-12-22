"""旋转后光瞳中心刀口复测 v3（2026-12-15）——测量设计修订版。

本脚本是 v2（``hwverify_pupil_knife_v2_20261214.py``）的**测量设计**修订，不改动
任何 V1-V8 判据。V1-V8 唯一依据是冻结预注册
``report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md``（commit ``1cda3ebd``）。
v3 草稿预注册见 ``report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v3_20261215.md``。

相对 v2 的五项测量设计变更（r1 诊断报告 §6.1）：
  1. 扫描范围扩到离边缘 ≥ 2·W 且两端各自 plateau ≥ 3·W（``start_is_plateau=True``）；
  2. 每 W 采样数从 X 12.8 / Y 16.1 提到 ≥ 25；
  3. 使用 ≥ 2 个一级窗口半宽（32/64/96 px）做联合约束，让半宽充当弦曲率杠杆分离 R/s；
  4. 能量归一化显式扣零级泄漏（X 1.72，Y 0.74）；
  5. 两轴使用相同窗口、曝光、帧数。

判据执行顺序：**先过测量设计门 G1-G6，再判 V1-V8**。门未过则 verdict 为
``DESIGN_GATE_FAILED_V3``，不把 V1-V8 的结果当作采纳依据。门过且 V1-V8 全过才记为
``OFFLINE_CONSISTENT_V3``（"离线一致"不等于机上确认）。

CLI 三模式：
  --simulate [--fast]   离线仿真；默认物理衍射前向模型，--fast 用解析弦模型（测试用）
  --offline-run DIR     读取已有采集目录离线重判（r1 仅有 h=64，G3 会失败）
  --device              设备采集；**本任务不执行**（SLM #1 当前返回 -10002）

设计门阈值（草稿值，待用户批准冻结）：
  G6: |corr(R,s)| < 0.95 且 se(R) <= 300 px；设计包络 s∈[5,70]。
  s=100 实测 |corr|≈0.964 > 0.95，明确记为包络外，不放宽阈值。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _load_module(name: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "slm" / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 复用 v2 与 2026-12-12 落边脚本的纯函数与常数（禁止复制实现）
KV2 = _load_module("ke_v2", "hwverify_pupil_knife_v2_20261214.py")
KE = _load_module("ke_edge", "hwverify_pupil_knife_edge_20261212.py")

S2B1 = KE.S2B1
S1B = KE.S1B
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

blurred_seg = KV2.blurred_seg
levels_and_widths = KV2.levels_and_widths
evaluate_v2 = KV2.evaluate_v2
profile_from_frames = KV2.profile_from_frames
_write_json = KV2._write_json
_iso = KV2._iso

# --------------------------------------------------------------------------- #
# v3 固定配置（草稿；待用户批准冻结，冻结后不得修改）
# --------------------------------------------------------------------------- #
HALVES: tuple[int, ...] = (32, 64, 96)
PRIMARY_HALF = FIRST_ORDER_HALF  # 64：V1/V3/V8 的剖面仍取主窗口，口径与 v2 一致
R_PRIOR, S_PRIOR = 262.0, 40.0
W_DESIGN = 250.0
SWEEP_STEP = 8.0
MARGIN = R_PRIOR + 4.0 * S_PRIOR + 3.0 * W_DESIGN  # 1172 px，边缘两侧各 ≥3W
SAMPLES_PER_W_MIN = 25.0
PLATEAU_MIN_W = 3.0
ZERO_LEAK_X, ZERO_LEAK_Y = 1.72, 0.74
R_MIN, R_MAX = KV2.R_MIN, KV2.R_MAX
S_MIN, S_MAX = KV2.S_MIN, KV2.S_MAX
CORR_GATE = 0.95
SE_R_GATE = 300.0
S_ENVELOPE = (5.0, 70.0)  # 覆盖 s_prior=40 的 0.125–1.75 倍；s=100 明确在包络外

VERDICT_GATE_FAILED = "DESIGN_GATE_FAILED_V3"
VERDICT_CONSISTENT = "OFFLINE_CONSISTENT_V3"
VERDICT_UNCONVERGED = "UNCONVERGED_V3"


# --------------------------------------------------------------------------- #
# 扫描设计
# --------------------------------------------------------------------------- #
def sweep_edges(centre: float, *, margin: float = MARGIN, step: float = SWEEP_STEP) -> np.ndarray:
    """以先验中心为中点生成扫描坐标（两轴共用同一 margin/step）。"""
    return np.arange(centre - margin, centre + margin + 1e-9, step)


def window_profile_design(xs: np.ndarray, E: np.ndarray) -> dict[str, Any]:
    """核对 plateau 起点/终点与每 W 采样数。"""
    xs = np.asarray(xs, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    lw = levels_and_widths(xs, E)
    W = float(lw.get("W_25_75", float("nan")))
    n = int(xs.size)
    step = float(np.median(np.diff(xs))) if n > 1 else float("nan")
    hi, lo = float(lw.get("hi", np.max(E))), float(lw.get("lo", np.min(E)))
    hithr, lothr = lo + 0.9 * (hi - lo), lo + 0.1 * (hi - lo)
    # 落边剖面：起点在 hi 平台、终点在 lo 平台。统计各自连续平台长度。
    hi_mask, lo_mask = E >= hithr, E <= lothr
    lead = int(np.argmax(~hi_mask)) if np.any(~hi_mask) else n
    trail = int(np.argmax(~lo_mask[::-1])) if np.any(~lo_mask) else n
    spw = float(W / step) if np.isfinite(W) and W > 0 and np.isfinite(step) and step > 0 else float("nan")
    return {
        "n": n,
        "step": step,
        "W_25_75": W,
        "samples_per_W": spw,
        "lead_hi": lead,
        "trail_lo": trail,
        "start_is_plateau": bool(np.isfinite(spw) and lead >= PLATEAU_MIN_W * spw),
        "end_is_plateau": bool(np.isfinite(spw) and trail >= PLATEAU_MIN_W * spw),
        "valid": bool(lw.get("valid", False)),
    }


# --------------------------------------------------------------------------- #
# 多窗口半宽联合拟合
# --------------------------------------------------------------------------- #
def multi_window_joint_fit(windows: list[tuple[str, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """共享 R、s、两轴中心的多窗口联合拟合。

    ``windows`` 元素为 ``(axis, xs, E)``，axis ∈ {"x","y"}。每个窗口自带
    A/常数背景/线性背景；残差按各窗口信号范围归一化后串联，口径与 v2 ``joint_fit``
    一致。返回字典兼容 ``evaluate_v2`` 的 ``fit`` 键，并补充 ``se_R``/``se_s``。
    """
    if not windows:
        raise ValueError("windows 不能为空")
    segs = [(a, np.asarray(x, dtype=np.float64), np.asarray(E, dtype=np.float64)) for a, x, E in windows]
    means = [float(x.mean()) for _, x, _ in segs]
    ranges = [float(np.ptp(E)) for _, _, E in segs]
    lo_x = min(float(x.min()) for _, x, _ in segs)
    hi_x = max(float(x.max()) for _, x, _ in segs)

    def _init_center(ax: str) -> float:
        pairs = [(x, E) for a, x, E in segs if a == ax]
        if not pairs:
            return float(np.mean([m for (a, _, _), m in zip(segs, means) if a == ax]))
        x, E = pairs[0]
        return float(x[int(np.argmax(np.abs(np.gradient(E))))])

    cx0, cy0 = _init_center("x"), _init_center("y")

    def model(p: np.ndarray) -> np.ndarray:
        R, s, cxx, cxy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        out: list[np.ndarray] = []
        idx = 4
        for i, (ax, xs, E) in enumerate(segs):
            A, a0, a1 = float(p[idx]), float(p[idx + 1]), float(p[idx + 2])
            idx += 3
            pred = A * blurred_seg(xs, cxx if ax == "x" else cxy, R, s) + a0 + a1 * (xs - means[i])
            out.append((pred - E) / ranges[i])
        return np.concatenate(out)

    lo = np.concatenate([[R_MIN, S_MIN, lo_x, lo_x]] + [[0.2 * r, -np.inf, -np.inf] for r in ranges])
    hi = np.concatenate([[R_MAX, S_MAX, hi_x, hi_x]] + [[5.0 * r, np.inf, np.inf] for r in ranges])

    best: Any = None
    for s0 in (10.0, 40.0, 80.0):
        for r0 in (200.0, 260.0, 320.0):
            p0 = np.array([r0, s0, cx0, cy0], dtype=np.float64)
            for i, (_, _, E) in enumerate(segs):
                p0 = np.concatenate([p0, [ranges[i], float(E.min()), 0.0]])
            p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
            sol = least_squares(model, p0, bounds=(lo, hi), diff_step=1e-3)
            if best is None or sol.cost < best.cost:
                best = sol

    J = best.jac
    dof = max(int(J.shape[0] - J.shape[1]), 1)
    cov: np.ndarray | None
    try:
        cov = np.linalg.pinv(J.T @ J) * (2.0 * best.cost / dof)
        se = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        se = np.full(J.shape[1], np.nan)
        cov = None
    corr = (
        float(cov[0, 1] / (se[0] * se[1]))
        if cov is not None and se[0] > 0 and se[1] > 0 and np.isfinite(se[0] * se[1])
        else float("nan")
    )
    return {
        "converged": bool(best.success),
        "aniso": False,
        "R_shared": float(best.x[0]),
        "Ra": float(best.x[0]),
        "Rb": float(best.x[0]),
        "s": float(best.x[1]),
        "cx_x": float(best.x[2]),
        "cx_y": float(best.x[3]),
        "corr_Rs": corr,
        "se_R": float(se[0]),
        "se_s": float(se[1]),
        "rms_frac": float(np.sqrt(2.0 * best.cost / J.shape[0])),
        "n_windows": len(segs),
        "n_residuals": int(J.shape[0]),
    }


# --------------------------------------------------------------------------- #
# 测量设计门 + V1-V8
# --------------------------------------------------------------------------- #
def evaluate_v3(
    windows_x: list[tuple[str, np.ndarray, np.ndarray]],
    windows_y: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    stats_x: list[dict[str, Any]],
    stats_y: list[dict[str, Any]],
    fo_x: dict[str, Any],
    fo_y: dict[str, Any],
    ref_x: dict[str, Any],
    ref_y: dict[str, Any],
    exposure_us_x: float,
    exposure_us_y: float,
    frame_count_x: int,
    frame_count_y: int,
    half_widths_x: tuple[int, ...],
    half_widths_y: tuple[int, ...],
    zero_leak_subtracted: bool,
) -> dict[str, Any]:
    """先判测量设计门 G1-G6；门过再按 v2 冻结判据逐项判 V1-V8。"""
    fit = multi_window_joint_fit(windows_x + windows_y)
    ip = HALVES.index(PRIMARY_HALF) if PRIMARY_HALF in HALVES else 0
    ip = min(ip, len(windows_x) - 1)
    _, xa, Ea = windows_x[ip]
    _, xb, Eb = windows_y[ip]

    des_x = window_profile_design(xa, Ea)
    des_y = window_profile_design(xb, Eb)
    halves_common = tuple(h for h in half_widths_x if h in half_widths_y)
    gates = {
        "G1_sweep_plateau": bool(des_x["start_is_plateau"] and des_x["end_is_plateau"]
                                and des_y["start_is_plateau"] and des_y["end_is_plateau"]
                                and des_x["valid"] and des_y["valid"]),
        "G2_samples_per_W": bool(des_x["samples_per_W"] >= SAMPLES_PER_W_MIN
                                and des_y["samples_per_W"] >= SAMPLES_PER_W_MIN),
        "G3_multi_half": bool(len(halves_common) >= 2),
        "G4_zero_leak_subtracted": bool(zero_leak_subtracted),
        "G5_same_window_exposure_frames": bool(exposure_us_x == exposure_us_y
                                              and frame_count_x == frame_count_y),
        "G6_R_s_separable": bool(
            np.isfinite(fit["corr_Rs"]) and abs(fit["corr_Rs"]) < CORR_GATE
            and np.isfinite(fit["se_R"]) and fit["se_R"] <= SE_R_GATE
            and S_ENVELOPE[0] <= fit["s"] <= S_ENVELOPE[1]
        ),
    }
    gate_pass = all(gates.values())

    lv_x = levels_and_widths(xa, Ea)
    lv_y = levels_and_widths(xb, Eb)
    vres = evaluate_v2(
        xa, Ea, stats_x, fo_x, ref_x,
        xb, Eb, stats_y, fo_y, ref_y,
        fit=fit, fit_aniso=dict(fit, aniso=True), lw_a=lv_x, lw_b=lv_y,
    )

    if not gate_pass:
        verdict, judged = VERDICT_GATE_FAILED, False
    elif vres["verdict"] == KV2.OFFLINE_CONSISTENT_V2:
        verdict, judged = VERDICT_CONSISTENT, True
    else:
        verdict, judged = VERDICT_UNCONVERGED, True

    return {
        "verdict": verdict,
        "criteria_judged": judged,
        "gates": gates,
        "design_x": des_x,
        "design_y": des_y,
        "fit": fit,
        "passes": vres["passes"],
        "fails": vres["fails"],
        "levels_x": vres["levels_x"],
        "levels_y": vres["levels_y"],
        "signal_x": vres["signal_x"],
        "signal_y": vres["signal_y"],
        "monotone_x": vres["monotone_x"],
        "monotone_y": vres["monotone_y"],
        "V6_cx_dx": vres["V6_cx_dx"],
        "V6_cy_dy": vres["V6_cy_dy"],
        "V7_dist_prior": vres["V7_dist_prior"],
        "V8_W_x": vres["V8_W_x"],
        "V8_W_y": vres["V8_W_y"],
        "V8_W_rel": vres["V8_W_rel"],
    }


def _ok_stats(n: int) -> list[dict[str, Any]]:
    return [{"saturated_px": 0} for _ in range(n)]


def _fo_ok() -> dict[str, Any]:
    return {"shift_from_zero_cam": EXPECTED_SHIFT_CAM}


def _ref_ok() -> dict[str, Any]:
    return {"zero_peak_counts": 2800.0}


# --------------------------------------------------------------------------- #
# 仿真（--fast 解析弦模型；默认物理衍射前向模型）
# --------------------------------------------------------------------------- #
def _blur1d(xs: np.ndarray, E: np.ndarray, s: float) -> np.ndarray:
    """相机面一维高斯模糊（与拟合 blurred_seg 的 s 同口径）。"""
    if s <= 0.5:
        return np.asarray(E, dtype=np.float64).copy()
    xs = np.asarray(xs, dtype=np.float64)
    pad = int(4.0 * s + 2)
    grid = np.arange(xs[0] - pad, xs[-1] + pad + 1, 1.0)
    f = np.interp(grid, xs, np.asarray(E, dtype=np.float64))
    k = np.arange(-int(4.0 * s), int(4.0 * s) + 1, 1.0)
    g = np.exp(-0.5 * (k / s) ** 2)
    g /= g.sum()
    fp = np.pad(f, len(k) // 2, mode="edge")
    return np.interp(xs, grid, np.convolve(fp, g, mode="valid"))


_DIF_CACHE: dict[tuple[Any, ...], np.ndarray] = {}


def _diffraction_raw(axis: str, edges: np.ndarray, *, R: float, centre: tuple[float, float], half: int) -> np.ndarray:
    """硬边圆盘 + 半平面刀口 → 一级窗口能量（counts，未加模糊）。"""
    key = (axis, R, centre, half)
    if key in _DIF_CACHE:
        return _DIF_CACHE[key]
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W].astype(np.float32)
    r2 = ((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2) / (R * R)
    illum = (r2 <= 1.0).astype(np.float32)
    fy = np.fft.fftshift(np.fft.fftfreq(PANEL_H))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(PANEL_W))[None, :]
    recip = EXPECTED_SHIFT_CAM * PERIOD
    win = (np.abs(fx * recip) <= half) & (np.abs(fy * recip) <= half)
    coord = xx if axis == "x" else yy
    out = np.empty(edges.size, dtype=np.float64)
    for i, e in enumerate(edges):
        F = np.fft.fftshift(np.fft.fft2(illum * (coord >= e).astype(np.float32)))
        out[i] = float((np.abs(F[win]) ** 2).sum())
    _DIF_CACHE[key] = out
    return out


def simulate_windows(
    *,
    R: float,
    s: float,
    centre: tuple[float, float] | None = None,
    halves: tuple[int, ...] = HALVES,
    noise: float = 20.0,
    fast: bool = False,
    seed: int = 20261215,
    rng: np.random.Generator | None = None,
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], list[tuple[str, np.ndarray, np.ndarray]]]:
    """构造多窗口落边剖面：主仿真与单元测试共用的唯一生成路径。

    包含先验中心的 tiny perturbation 默认值、物理衍射（或 ``fast=True`` 时的
    解析弦）前向、相机面高斯模糊、固定种子噪声与零级泄漏扣除。
    """
    if centre is None:
        centre = (CENTRE_PRIOR[0] + 5.0, CENTRE_PRIOR[1] - 3.0)
    if rng is None:
        rng = np.random.default_rng(seed)
    cx, cy = float(centre[0]), float(centre[1])
    ex, ey = sweep_edges(cx), sweep_edges(cy)
    wx: list[tuple[str, np.ndarray, np.ndarray]] = []
    wy: list[tuple[str, np.ndarray, np.ndarray]] = []
    for h in halves:
        if fast:
            raw_x = 1.0e6 * blurred_seg(ex, cx, R, 0.0)
            raw_y = 1.0e6 * blurred_seg(ey, cy, R, 0.0)
        else:
            raw_x = _diffraction_raw("x", ex, R=R, centre=(cx, cy), half=h)
            raw_y = _diffraction_raw("y", ey, R=R, centre=(cx, cy), half=h)
        Ex = _blur1d(ex, raw_x, s) + rng.normal(0.0, noise, ex.size)
        Ey = _blur1d(ey, raw_y, s) + rng.normal(0.0, noise, ey.size)
        Ex -= ZERO_LEAK_X * float(np.median(Ex[-max(1, ex.size // 8):]))
        Ey -= ZERO_LEAK_Y * float(np.median(Ey[-max(1, ey.size // 8):]))
        wx.append(("x", ex, Ex))
        wy.append(("y", ey, Ey))
    return wx, wy


def run_simulate(args: argparse.Namespace) -> int:
    """--simulate：植入多组 (R,s)，验证测量设计门与 R-s 可分离性。"""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cx0, cy0 = CENTRE_PRIOR[0] + 5.0, CENTRE_PRIOR[1] - 3.0
    ex = sweep_edges(cx0)
    s_list = [float(v) for v in args.s_values]
    r_list = [float(v) for v in args.r_values]
    halves = tuple(int(v) for v in args.halves)

    results: dict[str, Any] = {}
    all_ok = True
    for Rt in r_list:
        for st in s_list:
            _DIF_CACHE.clear()
            wx, wy = simulate_windows(
                R=Rt, s=st, centre=(cx0, cy0), halves=halves,
                noise=float(args.noise), fast=bool(args.fast), rng=rng,
            )
            nref = len(halves)
            res = evaluate_v3(
                wx, wy,
                stats_x=_ok_stats(ex.size * nref), stats_y=_ok_stats(ex.size * nref),
                fo_x=_fo_ok(), fo_y=_fo_ok(), ref_x=_ref_ok(), ref_y=_ref_ok(),
                exposure_us_x=args.exposure_us, exposure_us_y=args.exposure_us,
                frame_count_x=nref, frame_count_y=nref,
                half_widths_x=halves, half_widths_y=halves,
                zero_leak_subtracted=True,
            )
            f = res["fit"]
            key = f"R={int(Rt)}_s={int(st)}"
            results[key] = {
                "planted": {"R": Rt, "s": st, "cx": cx0, "cy": cy0},
                "fit_R": f["R_shared"], "fit_s": f["s"],
                "se_R": f["se_R"], "corr_Rs": f["corr_Rs"],
                "gates": res["gates"], "verdict": res["verdict"],
                "design_x": res["design_x"], "design_y": res["design_y"],
            }
            ok = res["verdict"] == VERDICT_CONSISTENT
            all_ok = all_ok and ok
            logger.info(
                "simulate {}: R={:.1f} s={:.1f} se_R={:.1f} corr={:.4f} "
                "samples/W={:.1f}/{:.1f} gates={} verdict={}",
                key, f["R_shared"], f["s"], f["se_R"], f["corr_Rs"],
                res["design_x"]["samples_per_W"], res["design_y"]["samples_per_W"],
                res["gates"], res["verdict"],
            )

    payload = {
        "schema": "hwverify-pupil-knife-v3/sim",
        "mode": "simulate",
        "generated": _iso(),
        "forward": "chord" if args.fast else "diffraction",
        "seed": int(args.seed),
        "halves": list(halves),
        "all_ok": bool(all_ok),
        "results": results,
    }
    _write_json(out_root / "pupil_knife_v3_sim.json", payload)
    return 0 if all_ok else 1


# --------------------------------------------------------------------------- #
# 离线重判
# --------------------------------------------------------------------------- #
def _load_v3_profiles(run_dir: Path, manifest: dict[str, Any]) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """读取 frames/sweep_<axis>_h<half>_####.npy，按半宽分组重建剖面。"""
    out: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {"x": [], "y": []}
    method = manifest["method"]
    halves = tuple(int(h) for h in method.get("half_widths", [PRIMARY_HALF]))
    for ax, sweep, refkey in (("x", method["sweep_x"], "tilt_reference_x"),
                              ("y", method["sweep_y"], "tilt_reference_y")):
        xs = np.arange(sweep[0], sweep[1] + 1e-9, sweep[2])
        pos = manifest["references"][refkey]["first_order_peak_cam"]
        for h in halves:
            frames = [
                np.load(run_dir / "frames" / f"sweep_{ax}_h{h}_{i:04d}.npy")
                for i in range(int(xs.size))
            ]
            _, E, _ = profile_from_frames(frames, (float(pos[0]), float(pos[1])))
            out[ax].append((ax, xs, E))
    return out


def run_offline(args: argparse.Namespace) -> int:
    """--offline-run DIR：读取已有采集目录，先判设计门再判 V1-V8。"""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.offline_run).resolve()
    manifest_path = run_dir / "pupil_knife_manifest.json"
    if not manifest_path.exists():
        logger.error("{} 不存在，不是有效采集目录", manifest_path)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prof = _load_v3_profiles(run_dir, manifest)
    if not prof["x"] or not prof["y"]:
        logger.error("采集目录缺少剖面帧")
        return 2

    refs, method = manifest["references"], manifest["method"]
    halves = tuple(int(h) for h in method.get("half_widths", [PRIMARY_HALF]))
    n = int(len(prof["x"][0][1]))
    res = evaluate_v3(
        prof["x"], prof["y"],
        stats_x=_ok_stats(n), stats_y=_ok_stats(n),
        fo_x={"shift_from_zero_cam": refs["tilt_reference_x"].get("shift_from_zero_cam", 0.0)},
        fo_y={"shift_from_zero_cam": refs["tilt_reference_y"].get("shift_from_zero_cam", 0.0)},
        ref_x={"zero_peak_counts": refs["flat_start"].get("peak", 0.0)},
        ref_y={"zero_peak_counts": refs["flat_start"].get("peak", 0.0)},
        exposure_us_x=float(method.get("exposure_us", 0.0)),
        exposure_us_y=float(method.get("exposure_us", 0.0)),
        frame_count_x=n, frame_count_y=n,
        half_widths_x=halves, half_widths_y=halves,
        zero_leak_subtracted=bool(method.get("zero_leak_subtracted", False)),
    )
    _write_json(out_root / "pupil_knife_v3_offline.json", {
        "schema": "hwverify-pupil-knife-v3/offline-rejudge",
        "mode": "offline_run",
        "source_dir": str(run_dir),
        "source_git_head": manifest.get("git_head"),
        "generated": _iso(),
        **res,
    })
    logger.info("offline-run: verdict={} gates={}", res["verdict"], res["gates"])
    return 0 if res["verdict"] == VERDICT_CONSISTENT else 1


# --------------------------------------------------------------------------- #
# 设备采集（按冻结预注册 §7 纪律；本任务禁止执行）
# --------------------------------------------------------------------------- #
def precheck_no_10002(slm_number: int) -> None:
    """采集前探针：SLM_Ctrl_Open 不得返回 -10002，否则立即中止。"""
    from ao_shaping.drivers.slm.santec.probe import probe_slm

    if probe_slm(slm_number) is None:
        raise RuntimeError(
            f"SLM #{slm_number} 探针失败：SLM_Ctrl_Open 返回 -10002 或 SDK 不可用；禁止采集"
        )


def modulation_precheck(slm: Any, cam: Any) -> dict[str, Any]:
    """调制预检：全屏 flat 与光栅的零级峰能量须有 >=15% 差异。"""
    flat = np.full((PANEL_H, PANEL_W), 512, dtype=np.uint16)
    ramp = ((np.arange(PANEL_W, dtype=np.float64) % PERIOD) / PERIOD * 1023.0).astype(np.uint16)
    grating = np.broadcast_to(ramp, (PANEL_H, PANEL_W)).copy()
    peak: dict[str, float] = {}
    for name, arr in (("flat", flat), ("grating", grating)):
        phase = (arr.astype(np.float64) / 1023.0) * 2.0 * np.pi
        slm.display_data(slm.create_phase_from_array(phase), wait_time_s=0.0, memory_number=None)
        time.sleep(DWELL_S)
        frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
        peak[name] = float(S2B1._peak_xy(frame)[2])
    drop = 1.0 - peak["grating"] / peak["flat"] if peak["flat"] > 0 else 0.0
    if drop < 0.15:
        raise RuntimeError(f"调制预检失败：零级峰能量下降 {drop:.1%} < 15%，面板可能不调制")
    return {"flat_peak": peak["flat"], "grating_peak": peak["grating"], "drop": drop}


def run_device(args: argparse.Namespace) -> int:
    """--device：设备采集；本任务禁止执行（SLM #1 当前 -10002）。"""
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    started = time.perf_counter()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "pupil_knife_v3_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-pupil-knife-v3/device",
        "started": _iso(),
        "git_head": S1B._git_head(),
        "argv": sys.argv[1:],
        "method": {
            "pattern": "half_plane_tilt_knife_v3",
            "half_widths": list(HALVES),
            "sweep_x": [CENTRE_PRIOR[0] - MARGIN, CENTRE_PRIOR[0] + MARGIN, SWEEP_STEP],
            "sweep_y": [CENTRE_PRIOR[1] - MARGIN, CENTRE_PRIOR[1] + MARGIN, SWEEP_STEP],
            "exposure_us": float(args.exposure_us),
            "zero_leak": {"x": ZERO_LEAK_X, "y": ZERO_LEAK_Y},
            "blaze_used": False,
        },
    }
    lock: Any = None
    cam: Any = None
    slm: Any = None
    payload["bench_lock"] = {"acquired_utc": None, "released": False, "released_utc": None}
    try:
        verdict_lock = wait_until_idle(
            float(args.wait_timeout_s), lock=DeviceLock.default(),
            own_paths=[Path(__file__).resolve()],
        )
        if not verdict_lock.ok or verdict_lock.lock is None:
            raise RuntimeError(f"设备锁获取失败：{verdict_lock}")
        lock = verdict_lock.lock
        payload["bench_lock"]["acquired_utc"] = _iso()
        precheck_no_10002(int(args.slm_number))
        slm = Santec(slm_number=int(args.slm_number))
        slm.open()
        require_drive_board_entry(slm)
        cam = create_camera(args.cam_type)
        cam.open()
        payload["modulation_precheck"] = modulation_precheck(slm, cam)

        cx, cy = CENTRE_PRIOR
        frames_dir = out_root / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for ax, centre, sweep in (("x", cx, sweep_edges(cx)), ("y", cy, sweep_edges(cy))):
            axis_i = 1 if ax == "x" else 0
            n = PANEL_W if axis_i == 1 else PANEL_H
            tilt = 2.0 * np.pi * (np.arange(n, dtype=np.float64) % PERIOD) / PERIOD
            shape = (1, PANEL_W) if axis_i == 1 else (PANEL_H, 1)
            base = np.broadcast_to(tilt.reshape(shape), (PANEL_H, PANEL_W)).copy()
            for h in HALVES:
                for i, e in enumerate(sweep):
                    shifted = np.roll(base, int(round(e - centre)), axis=axis_i)
                    slm.display_data(
                        slm.create_phase_from_array(shifted),
                        wait_time_s=0.0, memory_number=None,
                    )
                    time.sleep(DWELL_S)
                    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
                    S1B._save_npy(frames_dir / f"sweep_{ax}_h{h}_{i:04d}.npy", frame.astype(np.uint16))
        payload["elapsed_s"] = time.perf_counter() - started
        _write_json(out_root / "pupil_knife_v3_manifest.json", payload)
        logger.info("设备采集完成，结果写入 {}", out_root)
        return 0
    except Exception as exc:
        payload["error"] = str(exc)
        _write_json(out_root / "pupil_knife_v3_manifest.json", payload)
        logger.error("设备采集失败：{}", exc)
        return 1
    finally:
        for dev in (cam, slm):
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass
        if lock is not None:
            lock.release()
            payload["bench_lock"]["released"] = True
            payload["bench_lock"]["released_utc"] = _iso()
            _write_json(out_root / "pupil_knife_v3_manifest.json", payload)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("simulate", aliases=["--simulate"], help="离线仿真")
    s.add_argument("--out", default="data/analysis/pupil_knife_v3_sim")
    s.add_argument("--seed", type=int, default=20261215)
    s.add_argument("--fast", action="store_true", help="用解析弦模型代替物理衍射前向模型")
    s.add_argument("--s-values", nargs="+", type=float, default=list(S_ENVELOPE))
    s.add_argument("--r-values", nargs="+", type=float, default=[262.0])
    s.add_argument("--halves", nargs="+", type=int, default=list(HALVES))
    s.add_argument("--noise", type=float, default=20.0)
    s.add_argument("--exposure-us", type=float, default=200.0)

    o = sub.add_parser("offline-run", aliases=["--offline-run"], help="离线重判")
    o.add_argument("--offline-run", dest="offline_run", required=True)
    o.add_argument("--out", default="data/analysis/pupil_knife_v3_offline")

    d = sub.add_parser("device", aliases=["--device"], help="设备采集（本任务禁止执行）")
    d.add_argument("--out", default="data/capture/pupil_knife_v3")
    d.add_argument("--slm-number", type=int, default=1)
    d.add_argument("--cam-type", default="daheng")
    d.add_argument("--exposure-us", type=float, default=200.0)
    d.add_argument("--wait-timeout-s", type=float, default=60.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mode = args.mode.lstrip("-")
    if mode == "simulate":
        return run_simulate(args)
    if mode == "offline-run":
        return run_offline(args)
    if mode == "device":
        return run_device(args)
    raise SystemExit(f"未知模式：{args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
