"""#267 光瞳中心刀口复测 v6：纯离线数值可行性检查（2026-12-21）。

本脚本只回答「v6 候选测量设计在数值上是否可做」，不占设备、不重采、不改
v3/v4/v5 冻结文件与判据，也不产生任何实机结论。

v6 候选设计与 v4/v5 的根本差别
-----------------------------
v4/v5 使用 (R,s) 联合拟合。v6 候选方案不再联合拟合，改用**模型无关分位
横坐标**：对 +1 级刀口剖面归一化后取 0.75/0.50/0.25 三处下降穿越，得
中心 ``c=(x75+x25)/2``、宽度 ``W=x25−x75``、几何半径 ``R=W/k0``，其中
``k0`` 是理想圆盘累积面积在 0.25/0.75 间的宽度比（解析常数，本脚本数值解出）。
换算半径仍受模糊影响。本方案不重新判定v5相关性门。

检查项
------
1. ``analytic``：k0 数值解与理想无模糊圆盘上的估计器自洽；
2. ``archived_replay``：对已冻结/已落盘的 v4 剖面做同一估计器重放（纯诊断）；
3. ``geometry_convergence``：合成真值下扫描步长 2/4/8/16/32 px 的收敛性；
4. ``knife_position_sensitivity``：刀口整体平移、面板比例误差、奇对称照明倾斜
   对 c/R 的灵敏度；
5. ``scan_steps``：覆盖既有 1944 px 扫程所需点数与每 W 采样数；
6. ``noise_resolvability``：v4 实测噪声水平下成对 MC（R=262 与 234、中心偏移
   20 px），并投影到候选噪声上限 0.005（非实测）；
7. ``blur_bias_sensitivity``：锐边换算 ``R=W/k0`` 在有限模糊下的系统偏差；
   不估计模糊 ``s`` 意味着模型无关不等于无偏。
8. ``hash_self_check``/``findings``：脚本与输入哈希、结论要点与未决项同步写入
   JSON 及同名 ``*_findings.md``，数值均可追溯到 JSON 字段。

用法
----
    .venv\\Scripts\\python.exe scripts/slm/pupil_knife_v6_offline_feasibility_20261221.py \
        --out data/debug/pupil_knife_v6_feasibility_20261221/feasibility.json

退出码 0 只表示脚本运行完成；**不表示 v6 已通过或可上机**。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

HALVES: tuple[int, ...] = (32, 96, 160)
LEVELS: tuple[float, float, float] = (0.75, 0.50, 0.25)
SWEEP_SPAN_PX = 1944.0  # 合成扫描跨度，步长8px时共244点
CENTRE_PRIOR = (1050.0, 712.5)
R_PRIOR = 262.0
S_PRIOR = 40.0
# v4 B3 ``_measured_noise`` 对已保存的 64 帧均值剖面测得的 span 相对噪声。
# 它已经是均值剖面噪声，不再除以 sqrt(64)。仅作离线噪声情景，不是 v6 新实测。
NOISE_REL = {"x": 0.00914, "y": 0.02942}
PROFILE_MEAN_FRAMES = 64  # 上述噪声测量所在剖面的平均帧数（元数据，不用于降噪）
N_MC = 400
MC_SEED = 20261221
# 候选预注册阈值（**未冻结**，须用户批准后另立预注册文件才生效）。
# 操作定义见设计文档 §3；本脚本只做离线筛查，不产生冻结判据判定。
CANDIDATE = {
    "centre_cross_half_px": 15.0,  # |c-x50|，c=(x75+x25)/2
    "centre_repeat_px": 10.0,  # 重复两组的中心差 95 分位
    "radius_cross_half_rel": 0.10,  # 左右半宽不对称 / W
    "radius_cross_axis_rel": 0.10,  # x/y 半径差 / max(R)
    "radius_cross_date_rel": 0.10,  # 跨日期半径差 / max(R)
    "samples_per_W_min": 25,  # 沿用 v4 G2，未改
    "noise_over_span_max": 0.005,  # 沿用 v4 §3.1，未改
    "stability_ratio_max": 1.20,  # 沿用 v5 §7.2 扫描前守护，未改
}
REMAINING = [
    "v6 候选门限及本脚本采用的操作定义均未冻结、未获用户批准；本文件不构成设备启动授权。",
    "d2 的 x 轴半腰收缩 32% 与 b1/b2 窗口依赖的致因仍为 undetermined；需同孔径光栅开/关对照。",
    "2026-12-21 相机首次打开失败（#270）未排除，任何新采集前须先确认设备可用。",
    "跨日期半径是否收敛只能在同口径实采后判定；本脚本的合成与存档重放不算实机证据。",
    "锐边换算 R=W/k0 在有限模糊下有系统高估，MC 又假设谱噪声为独立白噪声；两者都需同口径实采复核。",
]
ARCHIVE_SPECS: dict[str, dict[str, Any]] = {
    "v4_merged_full_sequence": {
        "path": Path(
            "data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_profiles.json"
        ),
        "kind": "v4_profiles",
    },
    "v3_frozen_retry": {
        "path": Path(
            "data/capture/pupil_knife_v3_20261216_retry/pupil_knife_v3_profiles.json"
        ),
        "kind": "v3_halves",
    },
}


# --------------------------------------------------------------------------- #
# 解析与估计器
# --------------------------------------------------------------------------- #
def disk_cdf(t: float) -> float:
    """理想圆盘在线 x=tR 处的右侧面积占比（t∈[-1,1]）。"""
    t = float(np.clip(t, -1.0, 1.0))
    return 0.5 - (t * math.sqrt(max(0.0, 1.0 - t * t)) + math.asin(t)) / math.pi


def crossing_factor() -> float:
    """解析 k0 = (x25−x75)/R，用二分求解 F(t)=0.25。"""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if disk_cdf(mid) > 0.25:
            lo = mid
        else:
            hi = mid
    return 2.0 * 0.5 * (lo + hi)


def find_crossing(xs: np.ndarray, ys: np.ndarray, level: float) -> float:
    """下降穿越的线性插值；取所有穿越的中位位置，避免孤立噪声点误触发。"""
    hits: list[float] = []
    for i in range(len(ys) - 1):
        if ys[i] >= level > ys[i + 1]:
            den = ys[i + 1] - ys[i]
            hits.append(float(xs[i] + (level - ys[i]) * (xs[i + 1] - xs[i]) / den))
    if not hits:
        return float("nan")
    return float(np.median(hits))


def estimate(xs: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    """v6 候选估计器：归一化 → 0.75/0.50/0.25 穿越 → 中心/宽度/几何半径。"""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    lo = float(np.percentile(y, 10))
    hi = float(np.percentile(y, 90))
    if not np.isfinite(hi - lo) or hi - lo <= 0:
        return {"ok": False, "reason": "degenerate_levels", "lo": lo, "hi": hi}
    norm = (y - lo) / (hi - lo)
    c75, c50, c25 = (find_crossing(x, norm, p) for p in LEVELS)
    ok = all(np.isfinite(v) for v in (c75, c50, c25)) and c25 > c75
    k0 = crossing_factor()
    out: dict[str, Any] = {
        "ok": bool(ok),
        "lo": lo,
        "hi": hi,
        "x75": c75,
        "x50": c50,
        "x25": c25,
        "k0": k0,
    }
    if ok:
        out["centre_px"] = 0.5 * (c75 + c25)
        out["width_px"] = c25 - c75
        out["radius_px"] = (c25 - c75) / k0
        out["centre_minus_x50_px"] = out["centre_px"] - c50
        out["half_width_left_px"] = c50 - c75
        out["half_width_right_px"] = c25 - c50
        out["half_width_asym_rel"] = abs(c25 + c75 - 2.0 * c50) / out["width_px"]
    return out


# --------------------------------------------------------------------------- #
# 纯数值前向（圆盘弦积分 ⊗ 高斯模糊，含偶/奇平台项）
# --------------------------------------------------------------------------- #
def synthetic_profile(
    xs: np.ndarray,
    *,
    centre: float,
    radius: float,
    blur: float,
    dome_even: float = 0.0,
    dome_odd: float = 0.0,
    fine_step: float = 0.5,
) -> np.ndarray:
    """返回刀口位置 xs 处的归一化 +1 级能量（单调 1→0）。"""
    half_span = float(np.max(np.abs(xs - centre))) + 8.0 * blur + 16.0
    grid = np.arange(-half_span, half_span + fine_step, fine_step) + centre
    u = (grid - centre) / radius
    inside = np.abs(u) <= 1.0
    chord = 2.0 * radius * np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0)) * inside
    gain = 1.0 + dome_even * (3.0 * u * u - 1.0) / 2.0 + dome_odd * u
    gain = np.clip(gain, 0.05, None)
    density = chord * gain / float(np.sum(chord * gain) * fine_step)
    if blur > 0:
        sigma = blur / math.sqrt(8.0 * math.log(2.0))  # blur 解释为 FWHM
        n = int(math.ceil(4.0 * sigma / fine_step))
        kernel = np.exp(-0.5 * (np.arange(-n, n + 1) * fine_step / sigma) ** 2)
        kernel /= kernel.sum()
        density = np.convolve(density, kernel, mode="same")
    cdf = (np.cumsum(density) - 0.5 * density) * fine_step
    cdf /= cdf[-1]
    survive = np.clip(1.0 - cdf, 0.0, 1.0)
    return np.interp(xs, grid, survive)


def sweep_grid(centre: float, step: float, n: int | None = None) -> np.ndarray:
    n = n if n is not None else int(round(SWEEP_SPAN_PX / step)) + 1
    return centre - 0.5 * (n - 1) * step + np.arange(n) * step


# --------------------------------------------------------------------------- #
# 各项可行性检查
# --------------------------------------------------------------------------- #
def analytic_check() -> dict[str, Any]:
    k0 = crossing_factor()
    xs = sweep_grid(CENTRE_PRIOR[0], 1.0, 1201)
    y = np.clip(
        np.array([disk_cdf((v - CENTRE_PRIOR[0]) / R_PRIOR) for v in xs]), 0.0, 1.0
    )
    est = estimate(xs, y)
    return {
        "k0": k0,
        "disk_cdf_quarter": disk_cdf(0.5 * k0),
        "ideal_replay": est,
        "centre_error_px": est["centre_px"] - CENTRE_PRIOR[0],
        "radius_error_px": est["radius_px"] - R_PRIOR,
    }


def archived_replay() -> dict[str, Any]:
    """只用已落盘剖面的离线重放，全部标为诊断，不参与任何冻结判定。"""
    out: dict[str, Any] = {"role": "diagnostic_only", "runs": {}}
    specs = ARCHIVE_SPECS
    for name, spec in specs.items():
        rel: Path = spec["path"]
        path = REPO_ROOT / rel
        if not path.exists():
            out["runs"][name] = {"missing": str(rel)}
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        entry: dict[str, Any] = {"source": rel.as_posix()}
        if spec["kind"] == "v4_profiles":
            for axis in ("x", "y"):
                xs = np.asarray(doc[f"{axis}_xs"], dtype=np.float64)
                entry[axis] = {}
                for h in HALVES:
                    key = str(h)
                    if key not in doc[f"{axis}_profiles"]:
                        continue
                    E = np.asarray(doc[f"{axis}_profiles"][key], dtype=np.float64)
                    entry[axis][key] = estimate(xs, E)
        else:
            for axis in ("x", "y"):
                xs = np.asarray(doc[f"{axis}_xs"], dtype=np.float64)
                entry[axis] = {}
                for h_str, prof in doc["halves"].items():
                    key = f"{axis}_E_sub"  # 零级泄漏扣除后的诊断剖面
                    if key not in prof:
                        continue
                    entry[axis][h_str] = estimate(
                        xs, np.asarray(prof[key], dtype=np.float64)
                    )
        out["runs"][name] = entry
    return out


def geometry_convergence() -> dict[str, Any]:
    """扫描步长收敛；同时给出名义 s=40 与 假设的 s=100 两种模糊宽度。"""
    rows: list[dict[str, Any]] = []
    for blur in (S_PRIOR, 100.0):
        for step in (2.0, 4.0, 8.0, 16.0, 32.0):
            xs = sweep_grid(CENTRE_PRIOR[0], step)
            y = synthetic_profile(
                xs, centre=CENTRE_PRIOR[0], radius=R_PRIOR, blur=blur, dome_even=0.05
            )
            est = estimate(xs, y)
            rows.append(
                {
                    "blur_fwhm_px": blur,
                    "step_px": step,
                    "points": int(xs.size),
                    "centre_error_px": est["centre_px"] - CENTRE_PRIOR[0],
                    "radius_px": est["radius_px"],
                    "radius_error_px": est["radius_px"] - R_PRIOR,
                    "radius_error_rel": est["radius_px"] / R_PRIOR - 1.0,
                    "centre_minus_x50_px": est["centre_minus_x50_px"],
                    "half_width_asym_rel": est["half_width_asym_rel"],
                }
            )
    return {"truth": {"centre": CENTRE_PRIOR[0], "R": R_PRIOR}, "rows": rows}


def blur_bias_sensitivity() -> dict[str, Any]:
    """R=W/k0 的锐边换算在有限模糊下的系统偏差（模型无关不等于无偏）。"""
    xs = sweep_grid(CENTRE_PRIOR[0], 1.0, 1945)
    rows: list[dict[str, Any]] = []
    for radius in (234.0, 262.0, 300.0):
        for blur in (0.0, 20.0, 40.0, 60.0, 100.0):
            y = synthetic_profile(xs, centre=CENTRE_PRIOR[0], radius=radius, blur=blur)
            est = estimate(xs, y)
            rows.append(
                {
                    "true_radius_px": radius,
                    "blur_fwhm_px": blur,
                    "estimated_radius_px": est["radius_px"],
                    "radius_error_px": est["radius_px"] - radius,
                    "radius_error_rel": est["radius_px"] / radius - 1.0,
                    "width_px": est["width_px"],
                }
            )
    return {"role": "diagnostic_only", "rows": rows}


def knife_position_sensitivity() -> dict[str, Any]:
    """相对无扰动基准估计的变化；用变化量隔离模糊造成的固有 R 偏差。"""
    base_xs = sweep_grid(CENTRE_PRIOR[0], 8.0)
    base_y = synthetic_profile(
        base_xs, centre=CENTRE_PRIOR[0], radius=R_PRIOR, blur=S_PRIOR
    )
    base = estimate(base_xs, base_y)
    rows: list[dict[str, Any]] = []
    for offset in (0.0, 1.0, 2.0, 4.0, 8.0):
        xs = base_xs + offset
        est = estimate(xs, base_y)
        rows.append(
            {
                "kind": "global_offset",
                "value": offset,
                "centre_change_px": est["centre_px"] - base["centre_px"],
                "radius_change_rel": est["radius_px"] / base["radius_px"] - 1.0,
            }
        )
    for scale in (0.95, 0.98, 1.02, 1.05):
        xs = CENTRE_PRIOR[0] + (base_xs - CENTRE_PRIOR[0]) * scale
        est = estimate(xs, base_y)
        rows.append(
            {
                "kind": "panel_scale",
                "value": scale,
                "centre_change_px": est["centre_px"] - base["centre_px"],
                "radius_change_rel": est["radius_px"] / base["radius_px"] - 1.0,
            }
        )
    for odd in (-0.10, -0.05, 0.05, 0.10):
        y = synthetic_profile(
            base_xs, centre=CENTRE_PRIOR[0], radius=R_PRIOR, blur=S_PRIOR, dome_odd=odd
        )
        est = estimate(base_xs, y)
        rows.append(
            {
                "kind": "odd_dome",
                "value": odd,
                "centre_change_px": est["centre_px"] - base["centre_px"],
                "radius_change_rel": est["radius_px"] / base["radius_px"] - 1.0,
            }
        )
    return {
        "base_centre_px": base["centre_px"],
        "base_radius_px": base["radius_px"],
        "rows": rows,
    }


def scan_steps() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for step in (4.0, 8.0, 16.0, 32.0):
        n = int(round(SWEEP_SPAN_PX / step)) + 1
        xs = sweep_grid(CENTRE_PRIOR[0], step, n)
        y = synthetic_profile(xs, centre=CENTRE_PRIOR[0], radius=R_PRIOR, blur=S_PRIOR)
        est = estimate(xs, y)
        # v4 G2 冻结口径：每 W_raw 的采样点数 = W / step。
        samples_per_w = est["width_px"] / step
        rows.append(
            {
                "step_px": step,
                "points": n,
                "width_px": est["width_px"],
                "samples_per_W": samples_per_w,
                "centre_error_px": est["centre_px"] - CENTRE_PRIOR[0],
                "radius_error_rel": est["radius_px"] / R_PRIOR - 1.0,
                "meets_samples_per_W_min": bool(
                    samples_per_w >= CANDIDATE["samples_per_W_min"]
                ),
            }
        )
    return {"span_px": SWEEP_SPAN_PX, "rows": rows}


def _noise_metrics(
    xs: np.ndarray, rel: float, seed: int, blur: float
) -> dict[str, Any]:
    """单个 span 相对噪声水平下的成对 MC（噪声直接加到均值剖面）。"""
    rng = np.random.default_rng(seed)
    clean_262 = synthetic_profile(xs, centre=CENTRE_PRIOR[0], radius=262.0, blur=blur)
    clean_234 = synthetic_profile(xs, centre=CENTRE_PRIOR[0], radius=234.0, blur=blur)
    clean_shift = synthetic_profile(
        xs, centre=CENTRE_PRIOR[0] + 20.0, radius=262.0, blur=blur
    )
    # 分类阈值取同一模糊下两条无噪曲线的中点，只评噪声可分辨性；
    # 有限模糊造成的 R 系统偏差另由 blur_bias_sensitivity 报告。
    clean_base = estimate(xs, clean_262)
    clean_alt = estimate(xs, clean_234)
    radius_mid = 0.5 * (clean_base["radius_px"] + clean_alt["radius_px"])
    r_base: list[float] = []
    r_alt: list[float] = []
    c_base: list[float] = []
    c_shift: list[float] = []
    c_repeat: list[float] = []
    th_cross_half: list[float] = []
    th_radius_half_rel: list[float] = []
    for _ in range(N_MC):
        eps = rng.normal(0.0, rel, size=xs.size)
        eps_repeat = rng.normal(0.0, rel, size=xs.size)
        est_base = estimate(xs, clean_262 + eps)
        est_alt = estimate(xs, clean_234 + eps)
        est_shift = estimate(xs, clean_shift + eps)
        est_repeat = estimate(xs, clean_262 + eps_repeat)
        if not all(e.get("ok") for e in (est_base, est_alt, est_shift, est_repeat)):
            continue
        r_base.append(est_base["radius_px"])
        r_alt.append(est_alt["radius_px"])
        c_base.append(est_base["centre_px"])
        c_shift.append(est_shift["centre_px"])
        c_repeat.append(est_repeat["centre_px"])
        th_cross_half.append(abs(est_base["centre_minus_x50_px"]))
        th_radius_half_rel.append(est_base["half_width_asym_rel"])
    r2 = np.asarray(r_base)
    r_alt_arr = np.asarray(r_alt)
    c0 = np.asarray(c_base)
    c1 = np.asarray(c_shift)
    c_rep = np.asarray(c_repeat)
    centre_err = c0 - CENTRE_PRIOR[0]
    radius_err = r2 - 262.0
    return {
        "noise_over_span": rel,
        "valid_mc": int(r2.size),
        "sigma_radius_px": float(np.std(r2, ddof=1)),
        "sigma_radius_rel": float(np.std(r2, ddof=1) / 262.0),
        "mean_radius_error_px": float(np.mean(radius_err)),
        "p95_abs_radius_error_rel": float(
            np.percentile(np.abs(radius_err) / 262.0, 95)
        ),
        "sigma_centre_px": float(np.std(c0, ddof=1)),
        "mean_centre_error_px": float(np.mean(centre_err)),
        "p95_abs_centre_error_px": float(np.percentile(np.abs(centre_err), 95)),
        "p95_abs_repeat_centre_diff_px": float(np.percentile(np.abs(c0 - c_rep), 95)),
        "p_correct_R_262_vs_234": float(
            np.mean((r2 > radius_mid) & (r_alt_arr <= radius_mid))
        ),
        "p_detect_centre_20px": float(np.mean((c1 - c0) > 10.0)),
        "mean_centre_shift_px": float(np.mean(c1 - c0)),
        "p95_abs_centre_minus_x50_px": float(np.percentile(th_cross_half, 95)),
        "p95_half_width_asym_rel": float(np.percentile(th_radius_half_rel, 95)),
    }


def noise_resolvability() -> dict[str, Any]:
    """在 v4 实测的均值剖面噪声水平下做成对 MC。

    噪声直接加到已平均的窗口剖面（span 归一化 1），不再做无依据的 sqrt(64) 降噪。
    R=262 与 R=234 用同一噪声样本，以同一模糊下两条无噪曲线的半径中点为分类阈值；
    中心 20 px 平移同样配对，以差 >10 px 为检出，避免把两条独立抽样分布误当
    配对分辨。分别给出名义 s=40 与 假设的 s=100 两种模糊情景，以及噪声
    降到候选上限 0.005 的投影（非实机结果）。
    """
    target = float(CANDIDATE["noise_over_span_max"])
    out: dict[str, Any] = {
        "mc_seed": MC_SEED,
        "n_mc": N_MC,
        "noise_basis": (
            f"v4 measured mean-profile noise (profiles average {PROFILE_MEAN_FRAMES} frames); "
            "no sqrt(64) reduction"
        ),
        "target_noise_projection": {
            "role": "hypothetical_white_noise_scaling_only",
            "noise_over_span": target,
        },
        "axes": {},
    }
    xs = sweep_grid(CENTRE_PRIOR[0], 8.0)
    for axis, rel in NOISE_REL.items():
        seed = MC_SEED + (0 if axis == "x" else 1)
        axis_entry: dict[str, Any] = {
            "required_mean_frames_for_target_if_white": float(
                PROFILE_MEAN_FRAMES * (rel / target) ** 2
            ),
        }
        for blur in (S_PRIOR, 100.0):
            tag = f"blur_{int(blur)}"
            axis_entry[tag] = {
                "blur_fwhm_px": blur,
                "measured": _noise_metrics(xs, rel, seed, blur),
                "at_target_noise_projection": _noise_metrics(
                    xs, target, seed + 100, blur
                ),
            }
        out["axes"][axis] = axis_entry
    return out


def _archived_summary(archived: dict[str, Any]) -> dict[str, Any]:
    """汇总存档重放（纯诊断；不替代任何冻结判定或新采集）。"""
    out: dict[str, Any] = {}
    for name, run in archived.get("runs", {}).items():
        if "missing" in run:
            out[name] = run
            continue
        row: dict[str, Any] = {"source": run.get("source"), "axes": {}}
        for axis in ("x", "y"):
            profiles = run.get(axis, {})
            radii = {h: p["radius_px"] for h, p in profiles.items() if p.get("ok")}
            cross = [
                abs(p["centre_minus_x50_px"]) for p in profiles.values() if p.get("ok")
            ]
            asym = [p["half_width_asym_rel"] for p in profiles.values() if p.get("ok")]
            widths = {h: p["width_px"] for h, p in profiles.items() if p.get("ok")}
            row["axes"][axis] = {
                "radius_px": radii,
                "width_px": widths,
                "max_abs_centre_minus_x50_px": max(cross) if cross else None,
                "max_half_width_asym_rel": max(asym) if asym else None,
            }
        shared_x = run.get("x", {})
        shared_y = run.get("y", {})
        axis_rel = {}
        for h in sorted(set(shared_x) & set(shared_y)):
            px = shared_x[h]
            py = shared_y[h]
            if px.get("ok") and py.get("ok"):
                axis_rel[h] = abs(px["radius_px"] - py["radius_px"]) / max(
                    px["radius_px"], py["radius_px"]
                )
        row["axis_radius_rel_by_half"] = axis_rel
        out[name] = row
    return out


def assess_offline(payload: dict[str, Any]) -> dict[str, Any]:
    """把可行数字与**未冻结**候选阈值并排，明确 PASS/FAIL/不可离线判定。"""
    thr = CANDIDATE
    ideal = payload["analytic"]["ideal_replay"]
    geo = payload["geometry_convergence"]["rows"]
    scan = payload["scan_steps"]["rows"]
    noise_axes = payload["noise_resolvability"]["axes"]
    archive = _archived_summary(payload["archived_replay"])

    def geo_at(blur: float, step: float) -> dict[str, Any]:
        return next(
            r for r in geo if r["blur_fwhm_px"] == blur and r["step_px"] == step
        )

    g40_8 = geo_at(S_PRIOR, 8.0)
    g100_8 = geo_at(100.0, 8.0)
    s8 = next(r for r in scan if r["step_px"] == 8.0)
    s16 = next(r for r in scan if r["step_px"] == 16.0)

    blur_tags = ("blur_40", "blur_100")

    def measured_by_blur(a: str, key: str) -> dict[str, float]:
        return {tag: noise_axes[a][tag]["measured"][key] for tag in blur_tags}

    def projected_by_blur(a: str, key: str) -> dict[str, float]:
        return {
            tag: noise_axes[a][tag]["at_target_noise_projection"][key]
            for tag in blur_tags
        }

    centre_cross_evidence = {
        "ideal_abs_px": abs(ideal["centre_minus_x50_px"]),
        "geo_s40_step8_abs_px": abs(g40_8["centre_minus_x50_px"]),
        "geo_s100_step8_abs_px": abs(g100_8["centre_minus_x50_px"]),
        "mc_measured_p95_x_px": measured_by_blur("x", "p95_abs_centre_minus_x50_px"),
        "mc_measured_p95_y_px": measured_by_blur("y", "p95_abs_centre_minus_x50_px"),
        "mc_target_p95_x_px": projected_by_blur("x", "p95_abs_centre_minus_x50_px"),
        "mc_target_p95_y_px": projected_by_blur("y", "p95_abs_centre_minus_x50_px"),
    }
    centre_cross_pass = (
        max(
            centre_cross_evidence["ideal_abs_px"],
            centre_cross_evidence["geo_s40_step8_abs_px"],
            centre_cross_evidence["geo_s100_step8_abs_px"],
            max(centre_cross_evidence["mc_measured_p95_x_px"].values()),
            max(centre_cross_evidence["mc_measured_p95_y_px"].values()),
        )
        <= thr["centre_cross_half_px"]
    )

    repeat_evidence = {
        "mc_measured_p95_x_px": measured_by_blur("x", "p95_abs_repeat_centre_diff_px"),
        "mc_measured_p95_y_px": measured_by_blur("y", "p95_abs_repeat_centre_diff_px"),
        "mc_target_p95_x_px": projected_by_blur("x", "p95_abs_repeat_centre_diff_px"),
        "mc_target_p95_y_px": projected_by_blur("y", "p95_abs_repeat_centre_diff_px"),
    }
    repeat_pass = (
        max(
            max(repeat_evidence["mc_measured_p95_x_px"].values()),
            max(repeat_evidence["mc_measured_p95_y_px"].values()),
        )
        <= thr["centre_repeat_px"]
    )

    half_asym_evidence = {
        "ideal": ideal["half_width_asym_rel"],
        "geo_s40_step8": g40_8["half_width_asym_rel"],
        "geo_s100_step8": g100_8["half_width_asym_rel"],
        "mc_measured_p95_x": measured_by_blur("x", "p95_half_width_asym_rel"),
        "mc_measured_p95_y": measured_by_blur("y", "p95_half_width_asym_rel"),
        "mc_target_p95_x": projected_by_blur("x", "p95_half_width_asym_rel"),
        "mc_target_p95_y": projected_by_blur("y", "p95_half_width_asym_rel"),
    }
    half_asym_pass = (
        max(
            half_asym_evidence["ideal"],
            half_asym_evidence["geo_s40_step8"],
            half_asym_evidence["geo_s100_step8"],
            max(half_asym_evidence["mc_measured_p95_x"].values()),
            max(half_asym_evidence["mc_measured_p95_y"].values()),
        )
        <= thr["radius_cross_half_rel"]
    )

    noise_evidence = {
        "measured_x_over_span": NOISE_REL["x"],
        "measured_y_over_span": NOISE_REL["y"],
        "max_allowed": thr["noise_over_span_max"],
        "required_mean_frames_x_if_white": noise_axes["x"][
            "required_mean_frames_for_target_if_white"
        ],
        "required_mean_frames_y_if_white": noise_axes["y"][
            "required_mean_frames_for_target_if_white"
        ],
    }
    noise_pass = all(v <= thr["noise_over_span_max"] for v in NOISE_REL.values())

    blur_rows = payload["blur_bias_sensitivity"]["rows"]
    blur_at_s100 = {
        str(int(r["true_radius_px"])): r["radius_error_rel"]
        for r in blur_rows
        if r["blur_fwhm_px"] == 100.0
    }

    return {
        "note": "仅为未冻结候选阈值的离线筛查；不产生冻结判定，不放行设备。",
        "overall": (
            "OFFLINE_PARTIAL_GEOMETRY_OK_BUT_MEASURED_NOISE_FAILS"
            if not noise_pass
            else "OFFLINE_PARTIAL_MIXED"
        ),
        "candidate_screen": {
            "centre_cross_half_px": {
                "threshold": thr["centre_cross_half_px"],
                "status": "pass" if centre_cross_pass else "fail",
                "evidence": centre_cross_evidence,
            },
            "centre_repeat_px": {
                "threshold": thr["centre_repeat_px"],
                "status": "pass" if repeat_pass else "fail",
                "evidence": repeat_evidence,
            },
            "radius_cross_half_rel": {
                "threshold": thr["radius_cross_half_rel"],
                "status": "pass" if half_asym_pass else "fail",
                "evidence": half_asym_evidence,
            },
            "radius_cross_axis_rel": {
                "threshold": thr["radius_cross_axis_rel"],
                "status": "not_assessable_offline_archive_diagnostic_only",
                "evidence": {
                    k: v.get("axis_radius_rel_by_half", {}) for k, v in archive.items()
                },
            },
            "radius_cross_date_rel": {
                "threshold": thr["radius_cross_date_rel"],
                "status": "not_assessable_offline_archive_confounded",
                "evidence": "v3/v4 archived replays differ in sweep/context; no matching v6 capture",
            },
            "samples_per_W_min": {
                "threshold": thr["samples_per_W_min"],
                "status": "_".join(
                    (
                        "pass"
                        if row["samples_per_W"] >= thr["samples_per_W_min"]
                        else "fail"
                    )
                    + f"_at_step{int(row['step_px'])}"
                    for row in (s8, s16)
                ),
                "evidence": {
                    "step8_samples_per_W": s8["samples_per_W"],
                    "step16_samples_per_W": s16["samples_per_W"],
                },
            },
            "noise_over_span_max": {
                "threshold": thr["noise_over_span_max"],
                "status": "pass" if noise_pass else "fail",
                "evidence": noise_evidence,
            },
            "stability_ratio_max": {
                "threshold": thr["stability_ratio_max"],
                "status": "not_recomputed_offline_inherited_v5_guard",
                "evidence": "v5 §10.2 archived evidence only; v6 capture not performed",
            },
        },
        "archive_diagnostic_summary": archive,
        "blur_bias_at_s100_rel": blur_at_s100,
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_self_check() -> dict[str, Any]:
    """记录脚本与全部离线输入的 SHA-256，供复现自检；不证明实机有效性。"""
    script = Path(__file__).resolve()
    script_rel = (
        script.relative_to(REPO_ROOT).as_posix()
        if script.is_relative_to(REPO_ROOT)
        else str(script)
    )
    inputs: dict[str, Any] = {}
    for name, spec in ARCHIVE_SPECS.items():
        rel: Path = spec["path"]
        path = REPO_ROOT / rel
        inputs[name] = {
            "path": rel.as_posix(),
            "exists": path.is_file(),
            "sha256": file_sha256(path) if path.is_file() else None,
        }
    return {
        "script": {"path": script_rel, "sha256": file_sha256(script)},
        "inputs": inputs,
        "note": "哈希仅为离线复现自检；不构成冻结判定，也不代表实机数据有效。",
    }


def findings_from_payload(payload: dict[str, Any]) -> list[str]:
    """把数值结果格式成可追溯的 findings（每条都对应 JSON 中的字段）。"""
    a = payload["analytic"]
    thr = payload["candidate_thresholds_unfrozen"]
    scr = payload["assessment"]["candidate_screen"]
    geo = {
        (r["blur_fwhm_px"], r["step_px"]): r
        for r in payload["geometry_convergence"]["rows"]
    }
    g40, g100 = geo[(S_PRIOR, 8.0)], geo[(100.0, 8.0)]
    s8 = next(r for r in payload["scan_steps"]["rows"] if r["step_px"] == 8.0)
    s16 = next(r for r in payload["scan_steps"]["rows"] if r["step_px"] == 16.0)
    blur_rows = [
        r
        for r in payload["blur_bias_sensitivity"]["rows"]
        if r["true_radius_px"] == R_PRIOR
    ]
    b40 = next(r for r in blur_rows if r["blur_fwhm_px"] == S_PRIOR)
    b100 = next(r for r in blur_rows if r["blur_fwhm_px"] == 100.0)
    noise = payload["noise_resolvability"]

    def mc(tag: str, key: str, projected: bool) -> float:
        part = "at_target_noise_projection" if projected else "measured"
        return max(noise["axes"][axis][tag][part][key] for axis in ("x", "y"))

    archive_bits: list[str] = []
    for name, run in payload["archived_replay"]["runs"].items():
        if "missing" in run:
            archive_bits.append(f"{name}: 源文件缺失")
            continue
        for axis in ("x", "y"):
            profs = {
                h: p
                for h, p in run.get(axis, {}).items()
                if isinstance(p, dict) and p.get("ok")
            }
            if not profs:
                continue
            r_min = min(p["radius_px"] for p in profs.values())
            r_max = max(p["radius_px"] for p in profs.values())
            asym = max(p["half_width_asym_rel"] for p in profs.values())
            archive_bits.append(
                f"{name}/{axis}: W/k0 半径 {r_min:.1f}–{r_max:.1f} px、"
                f"左右半宽不对称 max={asym:.3f}"
            )

    return [
        f"解析自洽：k0={a['k0']:.6f}，F(0.5·k0)={a['disk_cdf_quarter']:.6f}≈0.25；"
        f"理想圆盘中心误差 {a['centre_error_px']:+.4f} px、"
        f"半径误差 {a['radius_error_px']:+.4f} px。",
        f"几何收敛（合成真值 R=262、dome_even=0.05、step=8）：s=40 时 |c−x50|={abs(g40['centre_minus_x50_px']):.4f} px、"
        f"R 相对误差={g40['radius_error_rel']:+.4%}；s=100 时 "
        f"{abs(g100['centre_minus_x50_px']):.4f} px、{g100['radius_error_rel']:+.4%}；"
        f"中心偏差均低于候选门 {thr['centre_cross_half_px']:.1f} px，"
        f"半径真值偏差仅供诊断。",
        f"刀口整体平移、面板比例误差与奇对称照明倾斜的灵敏度见 knife_position_sensitivity "
        f"（离线诊断，不是实机）；采样密度 step=8 为 {s8['samples_per_W']:.2f} ≥ "
        f"{thr['samples_per_W_min']}，step=16 为 {s16['samples_per_W']:.2f} < "
        f"{thr['samples_per_W_min']}（v4 G2 门限未改）。",
        f"锐边换算的系统偏差（无 dome_even，模型无关≠无偏）：R=262 在 s=40/100 下 W/k0 分别为 "
        f"{b40['radius_error_px']:+.2f} px（{b40['radius_error_rel']:+.2%}）/ "
        f"{b100['radius_error_px']:+.2f} px（{b100['radius_error_rel']:+.2%}）；"
        f"单列诊断，不并入噪声门。",
        f"噪声口径：直接向 v4 已平均 {PROFILE_MEAN_FRAMES} 帧的剖面加噪，相对 span 噪声 "
        f"x={NOISE_REL['x']:.5f}、y={NOISE_REL['y']:.5f}，无 sqrt(64) 二次降噪；"
        f"实测水平超过候选上限 {thr['noise_over_span_max']:.3f} "
        f"（{scr['noise_over_span_max']['status']}）。",
        f"实测噪声成对 MC（x/y 取最差，s=40/100）：p95|c−x50|="
        f"{mc('blur_40', 'p95_abs_centre_minus_x50_px', False):.2f}/"
        f"{mc('blur_100', 'p95_abs_centre_minus_x50_px', False):.2f} px "
        f"（门 {thr['centre_cross_half_px']:.1f}，{scr['centre_cross_half_px']['status']}）；"
        f"重复中心差 p95={mc('blur_40', 'p95_abs_repeat_centre_diff_px', False):.2f}/"
        f"{mc('blur_100', 'p95_abs_repeat_centre_diff_px', False):.2f} px "
        f"（门 {thr['centre_repeat_px']:.1f}，{scr['centre_repeat_px']['status']}）；"
        f"半宽不对称 p95={mc('blur_40', 'p95_half_width_asym_rel', False):.3f}/"
        f"{mc('blur_100', 'p95_half_width_asym_rel', False):.3f} "
        f"（门 {thr['radius_cross_half_rel']:.2f}，{scr['radius_cross_half_rel']['status']}）。",
        f"噪声投影（x/y 取最差，仅假设独立白噪声缩放到 {thr['noise_over_span_max']:.3f}）：s=100 下 "
        f"p95|c−x50|={mc('blur_100', 'p95_abs_centre_minus_x50_px', True):.2f} px、"
        f"重复中心差={mc('blur_100', 'p95_abs_repeat_centre_diff_px', True):.2f} px、"
        f"半宽不对称={mc('blur_100', 'p95_half_width_asym_rel', True):.3f}；"
        f"按现有 {PROFILE_MEAN_FRAMES} 帧外推所需均值帧数 "
        f"x≈{noise['axes']['x']['required_mean_frames_for_target_if_white']:.0f}、"
        f"y≈{noise['axes']['y']['required_mean_frames_for_target_if_white']:.0f}"
        f"（非实测、非放行）。",
        "存档重放（仅诊断，不改 v3/v4/v5 冻结判定）：" + "；".join(archive_bits) + "。",
        f"离线总评：{payload['assessment']['overall']}；跨轴/跨日期项因无匹配 v6 实采而标记"
        f"不可离线判定，stability_ratio 沿用 v5 归档证据未重算。"
        f"所有候选门限未冻结，不构成设备启动或放行。",
    ]


def format_findings_md(payload: dict[str, Any]) -> str:
    """把 findings / remaining / 哈希自检渲染为独立 Markdown，供留档。"""
    lines = [
        "# #267 光瞳中心刀口 v6：纯离线数值可行性 findings / remaining",
        "",
        f"- 生成时间：{payload['created_utc']}",
        f"- 离线总评：{payload['assessment']['overall']}",
        f"- 脚本 SHA-256：{payload['hash_self_check']['script']['sha256']}",
        "- 声明：仅为离线数值筛查；候选门限未冻结，不构成设备启动、放行或实机结论。",
        "",
        "## 结论要点（findings）",
        "",
    ]
    lines.extend(f"{i}. {f}" for i, f in enumerate(payload["findings"], 1))
    lines += ["", "## 未决项（remaining）", ""]
    lines.extend(f"- {r}" for r in payload["remaining"])
    lines += [
        "",
        "## 输入哈希自检",
        "",
        f"- 脚本：{payload['hash_self_check']['script']['path']} "
        f"`{payload['hash_self_check']['script']['sha256']}`",
    ]
    for name, entry in payload["hash_self_check"]["inputs"].items():
        lines.append(f"- {name}：{entry['path']} `{entry['sha256']}`")
    lines += [
        "",
        "## 复现命令",
        "",
        "```bash",
        ".venv\\Scripts\\python.exe scripts/slm/pupil_knife_v6_offline_feasibility_20261221.py "
        "--out data/debug/pupil_knife_v6_feasibility_20261221/feasibility.json",
        "```",
        "",
    ]
    return "\n".join(lines)


def run(out_path: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "pupil-knife-v6-offline-feasibility/1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "纯离线数值可行性；不是实机结论，不冻结判据，不构成设备放行",
        "candidate_thresholds_unfrozen": CANDIDATE,
        "analytic": analytic_check(),
        "archived_replay": archived_replay(),
        "geometry_convergence": geometry_convergence(),
        "blur_bias_sensitivity": blur_bias_sensitivity(),
        "knife_position_sensitivity": knife_position_sensitivity(),
        "scan_steps": scan_steps(),
        "noise_resolvability": noise_resolvability(),
        "remaining": REMAINING,
    }
    payload["assessment"] = assess_offline(payload)
    payload["hash_self_check"] = hash_self_check()
    payload["findings"] = findings_from_payload(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path = out_path.with_name(f"{out_path.stem}_findings.md")
    md_path.write_text(format_findings_md(payload), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT
        / "data/debug/pupil_knife_v6_feasibility_20261221/feasibility.json",
        help="结果 JSON 路径",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()
    payload = run(args.out)
    a = payload["analytic"]
    s = payload["assessment"]["candidate_screen"]
    print(
        f"k0={a['k0']:.6f} ideal centre err={a['centre_error_px']:+.3f}px R err={a['radius_error_px']:+.3f}px"
    )
    print(f"assessment={payload['assessment']['overall']}")
    print(
        "noise: "
        f"measured x={NOISE_REL['x']:.5f} y={NOISE_REL['y']:.5f} vs max {CANDIDATE['noise_over_span_max']:.3f} "
        f"-> {s['noise_over_span_max']['status']}"
    )
    for i, finding in enumerate(payload["findings"], 1):
        print(f"F{i}: {finding}")
    for item in payload["remaining"]:
        print(f"REMAINING: {item}")
    print(f"script sha256: {payload['hash_self_check']['script']['sha256']}")
    print(f"wrote {args.out}")
    print(f"wrote {args.out.with_name(args.out.stem + '_findings.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
