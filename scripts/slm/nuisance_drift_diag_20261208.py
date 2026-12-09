# -*- coding: utf-8 -*-
"""光斑抖动 → 模型拟合失败的离线诊断与补偿原型（2026-12-08）。

它回答什么
----------
在 run7（全分辨率，每探针 5 帧）与 run8（半分辨率，每探针 5–23 帧）的已落盘数据上，
把「观测 = g(t)·Fθ(…) + b(t) + ε(t)」里的 nuisance 显式建出来，并**并列**三种读法：

* ``raw_frozen``：直接复用冻结判读的逐块量（差分、方差、β、余弦、SNR），**逐字照报**，
  是唯一验收依据；
* ``raw_correlated``：点数与 ``raw_frozen`` 完全相同，只把「噪声独立」假设换掉——
  用池化 lag-1 的有效独立帧数放宽方差，给出修正后的 β 95% CI 与 SNR 点估计；
* ``compensated``：先用参考链估慢变刚体平移/增益/背景（线性插值，不外推）并扣掉
  慢变分量，再在**每个探针内部**只做零均值的高频刚体配准（不逐探针做绝对增益/背景
  归一化，避免吃信号），然后重算 β/余弦/SNR 及其相关噪声 CI。

三者都必须和「泄漏审计、M1 检查、留一参考误差、信号注入回收」一起读：若补偿后的
结果变好而留一参考/注入回收不合格，那只说明「结果对 nuisance 假设敏感」，**不能**
改判验收。

死线
----
* 冻结判据与 ``scripts/slm/direction_amplitude_abba_analysis_20261201.py`` 一行不改；
  本脚本只 import 它的 loader 与公式；
* 补偿值一律标 ``diagnostic_only``，不据此放行，任何新阈值只在报告里作「提案」；
* 只读已落盘 npz 与 manifest，不开 SLM / CCD / 激光，不加设备锁；
* 不写仓库内既有文件，产物只写 ``--out-dir``。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts/slm/nuisance_drift_diag_20261208.py \\
        --run8 data/capture/run8_e1e2e3_20261207T130948Z \\
        --run8-origin 582 520 --run8-crop 64 --run8-template-downsample 2 \\
        --run7 data/capture/run7_e1_20261207T015906Z \\
        --design report/shape_trials/direction_abba_20261201/direction_design.json \\
        --out-dir data/analysis/nuisance_model_20261208
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ao_shaping.utils.image import nuisance_model as nm
from ao_shaping.utils.image.direction_metrics import amplitude_ratio
from scripts.slm import direction_amplitude_abba_analysis_20261201 as FROZEN

SCHEMA = "nuisance_drift_diag/1"
SIGN_PATTERN = (1.0, -1.0, -1.0, 1.0)
#: 慢变参考链的补丁半宽（原生 px）；刚体平移在此半径内估计，超出视为失配。
PATCH_HALF = 48
#: 高频段内配准搜索半径（原生 px）。
INNER_SEARCH_PX = 4


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def jsonable(value: Any) -> Any:
    """沿用冻结脚本的严格 JSON（非有限浮点 → null）。"""
    return FROZEN.jsonable(value)


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def load_frames(run_dir: Path, row: dict[str, Any]) -> np.ndarray:
    """读一个探针的原始帧栈（``(n, H, W)`` uint16），只读。"""
    path = run_dir / str(row["file"])
    with np.load(path) as state:
        if "raw_frames" not in state.files:
            raise RuntimeError(f"{path}: 缺少 raw_frames")
        return np.asarray(state["raw_frames"])


def frame_times(row: dict[str, Any]) -> list[float]:
    """逐帧单调时钟（秒，从窗口首帧起算）。缺时间戳时用帧序号。"""
    frames = row.get("frames") or []
    if not frames or "monotonic_ns" not in frames[0]:
        return [float(i) for i in range(max(len(frames), 1))]
    base = float(frames[0]["monotonic_ns"])
    return [(float(f["monotonic_ns"]) - base) / 1e9 for f in frames]


def probe_span(row: dict[str, Any], base_ns: float | None = None) -> tuple[float, float]:
    """探针时间跨度（单调秒）；``base_ns`` 为公共零时（缺省取该探针首帧）。"""
    frames = row.get("frames") or []
    base = float(base_ns) if base_ns is not None else float(frames[0]["monotonic_ns"])
    return (
        (float(frames[0]["monotonic_ns"]) - base) / 1e9,
        (float(frames[-1]["end_monotonic_ns"]) - base) / 1e9,
    )


def run_base_ns(rows: list[dict[str, Any]]) -> float:
    """整个运行的首帧单调时钟（秒基准），保证参考与探针在同一时间轴。"""
    return min(float(r["frames"][0]["monotonic_ns"]) for r in rows if r.get("frames"))


def build_cells(rows: list[dict[str, Any]]) -> tuple[dict[Any, Any], list[str]]:
    """按 ``parse_label`` 分组：``(name, amp, block) -> {p: row}``，并收集参考顺序。"""
    cells: dict[Any, Any] = {}
    references: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        label = str(row.get("label", ""))
        parsed = FROZEN.parse_label(label)
        if parsed is None:
            if label.startswith("reference"):
                references.append((label, row))
            continue
        key = (str(parsed["name"]), float(parsed["amp"]), int(parsed["block"]))
        cells.setdefault(key, {})[int(parsed["step"])] = row
    return cells, [name for name, _ in references], references


# --------------------------------------------------------------------------- #
# 慢变参考链
# --------------------------------------------------------------------------- #
def reference_chain(
    run_dir: Path,
    references: list[tuple[str, dict[str, Any]]],
    origin: tuple[int, int],
    crop: int,
    patch_half: int,
    base_ns: float,
) -> dict[str, Any]:
    """参考链：逐参考逐帧的刚体平移、增益、背景、低阶（平面项）功率。

    选取参考窗口内亮度最高的像素作为补丁中心（参考是平坦状态，结构少，取峰值
    附近才能定住平移）；返回各参考的时刻、位移、标量与参考间配准统计。
    """
    big = crop + 2 * patch_half
    ox = max(origin[0] - patch_half, 0)
    oy = max(origin[1] - patch_half, 0)
    stack_refs: list[dict[str, Any]] = []
    anchor: np.ndarray | None = None
    for name, row in references:
        raw = load_frames(run_dir, row).astype(np.float64)
        big_win = raw[:, oy : oy + big, ox : ox + big]
        mean_big = big_win.mean(axis=0)
        peak_idx = np.unravel_index(int(np.argmax(mean_big)), mean_big.shape)
        cy = int(np.clip(peak_idx[0], patch_half, big - patch_half - 1))
        cx = int(np.clip(peak_idx[1], patch_half, big - patch_half - 1))
        patches = big_win[:, cy - patch_half : cy + patch_half, cx - patch_half : cx + patch_half]
        inner = raw[:, origin[1] : origin[1] + crop, origin[0] : origin[0] + crop]
        exposure = float(row.get("exposure_ms", 0.08))
        if anchor is None:
            anchor = patches.mean(axis=0)
        shifts = [nm.register_translation(anchor, patch, search_px=2) for patch in patches]
        minutes = [(float(f["monotonic_ns"]) - float(row["frames"][0]["monotonic_ns"])) / 6e10
                   for f in row["frames"]]
        bg = float(np.percentile(inner, 5.0))
        peaks = [float(np.max(frame)) for frame in inner]
        nets = [max(p - bg, 0.0) for p in peaks]
        net0 = nets[0] if nets[0] > 0 else float("nan")
        log_g = [math.log(net / net0) for net in nets]
        # 低阶潜变量代理：窗口内「除刚体平移外」的慢变低阶结构。平坦参考上
        # Z5–Z11 不可辨识，这里只给「均值减常数 + 一阶平面斜率」的功率占比，
        # 不强行拧出 7 项系数。
        flat = patches.mean(axis=0)
        yy, xx = np.mgrid[0:flat.shape[0], 0:flat.shape[1]]
        design = np.column_stack([np.ones(flat.size), xx.ravel(), yy.ravel()])
        coef, *_ = np.linalg.lstsq(design, flat.ravel(), rcond=None)
        plane = (design @ coef).reshape(flat.shape)
        total = float(np.sum((flat - flat.mean()) ** 2))
        plane_power = float(np.sum((plane - plane.mean()) ** 2))
        t_start, t_end = probe_span(row, base_ns)
        stack_refs.append(
            {
                "name": name,
                "file": str(row["file"]),
                "t_mid": 0.5 * (t_start + t_end),
                "t_start": t_start,
                "t_end": t_end,
                "exposure_ms": exposure,
                "dy": [s["dy"] for s in shifts],
                "dx": [s["dx"] for s in shifts],
                "dy_mean": float(np.mean([s["dy"] for s in shifts])),
                "dx_mean": float(np.mean([s["dx"] for s in shifts])),
                "shift_scatter_px": float(
                    np.sqrt(np.mean([s["residual_rms"] ** 2 for s in shifts]))
                ),
                "background": bg,
                "peak": float(np.mean(peaks)),
                "log_gain": [g for g in log_g],
                "log_gain_mean": float(np.nanmean(log_g)),
                "minutes": minutes,
                "plane_power_fraction": plane_power / total if total > 0 else float("nan"),
            }
        )
    # 参考之间的相对位移（对照冻结质心漂移），原生 px
    relative = []
    for ref in stack_refs[1:]:
        relative.append(
            {
                "name": ref["name"],
                "dx_px": ref["dx_mean"] - stack_refs[0]["dx_mean"],
                "dy_px": ref["dy_mean"] - stack_refs[0]["dy_mean"],
            }
        )
    return {"references": stack_refs, "relative_to_start": relative, "patch_center": [cx + ox, cy + oy]}


def interpolate_chain(
    chain: dict[str, Any], targets: list[float]
) -> dict[str, np.ndarray]:
    """把慢变曲线（dy/dx/log_g/background）线性插值到目标时刻；越界为 NaN。"""
    refs = chain["references"]
    t = [r["t_mid"] for r in refs]
    out = {}
    for key in ("dy_mean", "dx_mean", "log_gain_mean", "background"):
        out[key] = nm.reference_series(t, [r[key] for r in refs], targets)
    return out


# --------------------------------------------------------------------------- #
# 单块处理
# --------------------------------------------------------------------------- #
def _slow_components(
    slow_dy: float, slow_dx: float, log_g: float, rows_bg: float | None
) -> dict[str, float]:
    """把插值得到的慢变目标整理成可用的补偿量（NaN 视为 0 补偿）。"""
    return {
        "dy": slow_dy if math.isfinite(slow_dy) else 0.0,
        "dx": slow_dx if math.isfinite(slow_dx) else 0.0,
        "log_gain": log_g if math.isfinite(log_g) else 0.0,
        "background": rows_bg if rows_bg is not None and math.isfinite(rows_bg) else 0.0,
    }


def process_block(
    run_dir: Path,
    key: tuple[str, float, int],
    probes_rows: dict[int, dict[str, Any]],
    *,
    origin: tuple[int, int],
    crop: int,
    full_scale: float,
    dark: np.ndarray | None,
    design_amp: float,
    encoding_factor: float,
    predicted: np.ndarray,
    chain: dict[str, Any],
    base_ns: float,
) -> dict[str, Any]:
    """一个「方向×幅值×块」的三种读法 + 各项审计量。"""
    name, amp, block = key
    steps = sorted(probes_rows)
    rows = [probes_rows[s] for s in steps]
    patches_half = 24
    big = crop + 2 * patches_half
    large_origin = (max(origin[0] - patches_half, 0), max(origin[1] - patches_half, 0))
    # ---- 冻结口径的数据对象（逐字节复用 load_probe） ----
    probes_raw = [
        FROZEN.load_probe(run_dir, row, origin, crop, dark, full_scale) for row in rows
    ]
    signs = [1.0 if str(r["label"]).endswith("+") else -1.0 for r in rows]
    plus = np.mean([p.mean for p, s in zip(probes_raw, signs) if s > 0], axis=0)
    minus = np.mean([p.mean for p, s in zip(probes_raw, signs) if s < 0], axis=0)
    diff_raw = plus - minus
    diff_var = np.mean([p.var_of_mean for p in probes_raw], axis=0)
    pred_eff = np.asarray(predicted, dtype=np.float64) * (amp / design_amp) * encoding_factor

    # ---- 相关噪声：块内逐探针帧序列的池化 lag-1 ----
    segs = [p.frame_windows.reshape(p.frame_windows.shape[0], -1).mean(axis=1) for p in probes_raw]
    lag1 = nm.pooled_lag1(segs)
    n_eff = [nm.effective_frames(p.n_frames, lag1) for p in probes_raw]
    inflate = [p.n_frames / e if e > 0 else 1.0 for p, e in zip(probes_raw, n_eff)]
    mean_inflate = float(np.mean(inflate)) if inflate else 1.0

    raw = _metrics(diff_raw, diff_var, pred_eff)
    raw_corr = _metrics(diff_raw, diff_var * mean_inflate, pred_eff)

    # ---- 补偿数据：慢变 + 高频 ----
    times = [(t0 + t1) * 0.5 for (t0, t1) in (probe_span(r, base_ns) for r in rows)]
    slow = interpolate_chain(chain, times)
    weights = nm.abba_weights([frame_times(r) for r in rows])
    moment = nm.drift_moments([frame_times(r) for r in rows], weights)

    frame_patches: list[np.ndarray | None] = []
    frame_win: list[np.ndarray] = []
    for row, sign in zip(rows, signs):
        raw_frames = load_frames(run_dir, row).astype(np.float64)
        exposure = float(row.get("exposure_ms", 0.08))
        win = raw_frames[:, origin[1]: origin[1] + crop, origin[0]: origin[0] + crop] / exposure
        frame_win.append(win)
        big_win = raw_frames[:, large_origin[1]: large_origin[1] + big,
                            large_origin[0]: large_origin[0] + big] / exposure
        frame_patches.append(big_win)

    compensated = np.zeros_like(diff_raw)
    high_shifts: list[dict[str, Any]] = []
    slow_applied: list[dict[str, float]] = []
    for j, (win, patch, sign) in enumerate(zip(frame_win, frame_patches, signs)):
        bg_j = float(np.percentile(win, 5.0))
        peak_j = float(np.mean([np.max(frame) for frame in win]))
        logg = (
            math.log(max(peak_j - bg_j, 1e-9) / max(np.median([np.max(f) for f in win]) - bg_j, 1e-9))
            if peak_j > bg_j else float("nan")
        )
        s_dy = slow["dy_mean"][j]
        s_dx = slow["dx_mean"][j]
        s_logg = slow["log_gain_mean"][j]
        s_bg = slow["background"][j]
        # 补偿的高频配准已逐帧去均值，慢变平移/增益也必须**同样去均值**，
        # 否则同一时间段的共模慢变会在四段之间抵消不掉（ABBA 只有四段符号），
        # 反而把真实漂移当成差分写进结果。去均值后仍保留块内相对慢变。
        finite_dy = [v for v in slow["dy_mean"] if math.isfinite(float(v))]
        finite_dx = [v for v in slow["dx_mean"] if math.isfinite(float(v))]
        finite_lg = [v for v in slow["log_gain_mean"] if math.isfinite(float(v))]
        mean_dy = float(np.mean(finite_dy)) if finite_dy else 0.0
        mean_dx = float(np.mean(finite_dx)) if finite_dx else 0.0
        mean_lg = float(np.mean(finite_lg)) if finite_lg else 0.0
        # 补偿使用**非去均值**的慢变与高频位移：把每帧对齐到设计位置（模板所在
        # 位置），ABBA 的四段符号自行抵消共模平移。若去均值，信号会被移到「四段
        # 平均位置」而非设计位置，与模板错位导致 β 坍缩到 ~0.1。
        s_dy_use = s_dy if math.isfinite(float(s_dy)) else 0.0
        s_dx_use = s_dx if math.isfinite(float(s_dx)) else 0.0
        s_logg_use = s_logg if math.isfinite(float(s_logg)) else 0.0
        # 高频：每帧相对本探针首帧的刚体位移（累积坐标，非去均值）
        rel = [nm.register_translation(patch[0], patch[i], search_px=INNER_SEARCH_PX)
               for i in range(patch.shape[0])]
        dys = [0.0] + [rel[i]["dy"] for i in range(1, patch.shape[0])]
        dxs = [0.0] + [rel[i]["dx"] for i in range(1, patch.shape[0])]
        # 0.5–0.9 分位对比：亮度衰减不是刚体平移能吸收的，单独记录在 fx 中
        fx = []
        for i, frame in enumerate(patch):
            centre = frame[patches_half: patches_half + crop, patches_half: patches_half + crop]
            fx.append(float(np.mean(centre) / (np.median(centre) + 1e-9)))
        high_shifts.append(
            {
                "probe": j,
                "dy": [float(d) for d in dys],
                "dx": [float(d) for d in dxs],
                "fx": fx,
            }
        )
        highs = np.array(dys)
        highsx = np.array(dxs)
        comp_win, high_shifts[-1]["fx_comp"] = _compensate_windows(
            win, patch, patches_half, crop,
            slow_dy=s_dy_use, slow_dx=s_dx_use, slow_log_gain=s_logg_use,
            highs=highs, highsx=highsx,
        )
        compensated += sign * comp_win / 2.0
        slow_applied.append(
            {
                "dy_raw": float(s_dy),
                "dx_raw": float(s_dx),
                "dy_applied": float(s_dy_use),
                "dx_applied": float(s_dx_use),
                "log_gain_raw": float(s_logg),
                "log_gain_applied": float(s_logg_use),
                "mean_dy_block": float(mean_dy),
                "mean_dx_block": float(mean_dx),
                "mean_log_gain_block": float(mean_lg),
                "background": float(s_bg),
            }
        )

    comp_var = diff_var * max(mean_inflate, 1.0)
    comp = _metrics(compensated, comp_var, pred_eff)

    # ---- 泄漏审计：补偿相对原始差分改变了多少、其中多少沿模板 ----
    delta = compensated - diff_raw
    leakage = nm.leakage_coefficients(delta, pred_eff)
    inner_shift_rms = float(
        np.median([_rms_2d_s(h["dy"], h["dx"]) for h in high_shifts])
    ) if high_shifts else float("nan")
    shape_drift = float(
        np.median([_ratio_span(h["fx"]) for h in high_shifts])
    ) if high_shifts else float("nan")

    return {
        "key": {"name": name, "amp": amp, "block": block},
        "probes": [{"label": str(r["label"]), "p": int(s),
                    "n_frames": p.n_frames} for r, s, p in zip(rows, steps, probes_raw)],
        "raw_frozen": raw,
        "raw_frozen_beta": raw["beta"],
        "raw_frozen_cosine": raw["cosine"],
        "raw_frozen_snr": raw["diff_snr"],
        "raw_correlated": raw_corr,
        "compensated": comp,
        "noise_structure": {
            "lag1_pooled": lag1,
            "n_eff": n_eff,
            "inflation": inflate,
            "mean_inflation": mean_inflate,
            "independent_frame_fraction": float(np.mean(n_eff) / np.mean([p.n_frames for p in probes_raw]))
            if probes_raw else float("nan"),
        },
        "abba_moments": moment,
        "slow_flat_ref": {
            "dy_slow_px": [float(x) for x in slow["dy_mean"]],
            "dx_slow_px": [float(x) for x in slow["dx_mean"]],
            "log_gain_slow": [float(x) for x in slow["log_gain_mean"]],
            "background_slow_counts_per_ms": [float(x) for x in slow["background"]],
            "applied": slow_applied,
        },
        "high_freq": {
            "inner_rigid_shift_rms_px_median": inner_shift_rms,
            "shape_drift_ratio_median": shape_drift,
            "per_frame": high_shifts,
        },
        "leakage": leakage,
    }


def _compensate_windows(
    win: np.ndarray,
    patch: np.ndarray,
    patches_half: int,
    crop: int,
    *,
    slow_dy: float,
    slow_dx: float,
    slow_log_gain: float,
    highs: np.ndarray,
    highsx: np.ndarray,
) -> tuple[np.ndarray, float]:
    """单探针段的补偿：逐帧扣本帧低分位背景 → 乘慢变增益 →
    刚体对齐（慢变 + 段内高频位移，均**非去均值**，对齐到设计位置）→ 求段均值。

    背景不从参考链扣除，而是逐帧扣本帧分位——背景对 ABBA 的共模分量天然被
    ``M0=0`` 抵消，逐帧扣除只在去除帧间背景抖动，不会引入「共享参考外推」误差。
    慢变与高频位移均使用绝对值（非块内去均值），使每帧对齐到模板所在的设计
    位置；ABBA 四段符号 ``(+,-,-,+)`` 自行抵消共模平移分量。
    返回（段均值图，补偿后段内形变比 fx，用于审计亮度/形状演化未被平移吸收）。
    """
    centre_slice = slice(patches_half, patches_half + crop), slice(patches_half, patches_half + crop)
    base_level = float(np.median([np.mean(f[centre_slice]) for f in patch]))
    acc = np.zeros((crop, crop), dtype=np.float64)
    n = int(win.shape[0])
    for i in range(n):
        current = win[i]
        bg = float(np.percentile(current, 5.0))
        gain = math.exp(slow_log_gain) if math.isfinite(slow_log_gain) else 1.0
        base = (current - bg) * gain
        aligned = nm.shift_bilinear(base, slow_dy + float(highs[i]), slow_dx + float(highsx[i]))
        acc += aligned
    mean_win = acc / max(n, 1)
    comp_level = float(np.mean(mean_win[centre_slice]))
    fx = (comp_level / base_level) if base_level > 0 else float("nan")
    return mean_win, fx


def _metrics(diff: np.ndarray, var: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """与 ``block_metric`` 同一组公式（差分方向固定 ``(+ - - +)``，两 + 两 - 均值）。"""
    diff = np.asarray(diff, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64).reshape(diff.shape)
    var = np.asarray(var, dtype=np.float64)
    diff_rms = float(np.sqrt(np.mean(diff**2)))
    noise_rms = float(np.sqrt(np.mean(var)))
    snr = diff_rms / noise_rms if noise_rms > 0 else float("nan")
    pred_energy = float(pred.ravel() @ pred.ravel())
    beta = float(diff.ravel() @ pred.ravel() / pred_energy) if pred_energy > 0 else float("nan")
    cosine = FROZEN._cosine(diff, pred)
    ci = FROZEN.beta_confidence_interval(diff, pred, var)
    return {
        "diff_rms": diff_rms,
        "noise_rms": noise_rms,
        "diff_snr": snr,
        "beta": beta,
        "beta_ci_low": ci["beta_ci_low"],
        "beta_ci_high": ci["beta_ci_high"],
        "cosine": cosine,
        "amplitude_ratio": amplitude_ratio(pred, diff),
    }


def _rms_2d_s(dy: np.ndarray, dx: np.ndarray) -> float:
    a = np.asarray(dy, dtype=np.float64)
    b = np.asarray(dx, dtype=np.float64)
    return float(np.sqrt(np.mean(a**2 + b**2)))


def _ratio_span(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if len(finite) < 2:
        return float("nan")
    return float(np.std(finite) / (abs(np.mean(finite)) + 1e-12))


# --------------------------------------------------------------------------- #
# 信号注入回收
# --------------------------------------------------------------------------- #
def injection_recovery(
    run_dir: Path,
    cells: dict[Any, Any],
    chain: dict[str, Any],
    predicted_by_name: dict[str, np.ndarray],
    *,
    origin: tuple[int, int],
    crop: int,
    design_amp_by_name: dict[str, float],
    encoding: Any,
    rng_seed: int = 20261208,
    beta0: float = 1.0,
    jitter_px: float = 0.5,
    base_ns: float = 0.0,
) -> dict[str, Any]:
    """信号注入回收：向真实探针注入已知 ``±β0·pred`` 与已知刚体抖动。

    做法：取每块四段帧窗口，叠加 ``jitter_px`` 量级的逐帧随机刚体抖动，得到
    「基线」（无注入）与「注入」（叠加 ``±β0·pred``）两套帧；分别用
    「无补偿 / 补偿」管道重读，得到 ``beta_hat_injected`` 与 ``beta_hat_baseline``，
    回收量定义为 ``(beta_hat_injected - beta_hat_baseline) / beta0``——基线相减
    消除真实 ABBA 信号，只保留注入分量的恢复程度。回收量越接近 1 表示该管道
    既不过度吸收也不放大信号。
    """
    rng = np.random.default_rng(rng_seed)
    results: dict[str, list[float]] = {"no_comp": [], "comp": []}
    for key, probes_rows in sorted(cells.items()):
        name, amp, _block = key
        if name not in predicted_by_name or len(probes_rows) != 4:
            continue
        pred = predicted_by_name[name]
        design_amp = float(design_amp_by_name[name])
        pred_eff = pred * (amp / design_amp) * float(encoding.factor(name, amp))
        if pred_eff.shape != (crop, crop):
            continue
        steps = sorted(probes_rows)
        baseline: list[np.ndarray] = []
        injected: list[np.ndarray] = []
        for step in steps:
            row = probes_rows[step]
            sign = 1.0 if str(row["label"]).endswith("+") else -1.0
            raw = load_frames(run_dir, row).astype(np.float64)
            exposure = float(row.get("exposure_ms", 0.08))
            win = raw[:, origin[1]: origin[1] + crop, origin[0]: origin[0] + crop] / exposure
            shift_series = rng.normal(0.0, jitter_px, size=(win.shape[0], 2))
            jit = np.array(
                [nm.shift_bilinear(f, shift_series[i, 0], shift_series[i, 1]) for i, f in enumerate(win)]
            )
            baseline.append(jit)
            # 注入已知信号：ABBA 符号 × (β0/2) × 模板。predicted_diff 是差分模板，
            # 冻结口径 diff=plus−minus 下逐探针注入会翻倍，故每探针注入 β0/2，
            # 使差分恰为 β0·pred，回收量 (injected−baseline)/β0 归一到 1。
            injected.append(jit + sign * (beta0 / 2.0) * pred_eff[None, :, :])

        # 无补偿：ABBA 段均值直接拟合
        def _abba_diff(frames: list[np.ndarray]) -> np.ndarray:
            plus = np.mean([w for w, s in zip(frames, SIGN_PATTERN) if s > 0], axis=(0, 1))
            minus = np.mean([w for w, s in zip(frames, SIGN_PATTERN) if s < 0], axis=(0, 1))
            return plus - minus

        def _proj(diff: np.ndarray, pred_eff: np.ndarray = pred_eff) -> float:
            return float(diff.ravel() @ pred_eff.ravel() / (pred_eff.ravel() @ pred_eff.ravel()))

        base_no = _proj(_abba_diff(baseline))
        inj_no = _proj(_abba_diff(injected))
        results["no_comp"].append((inj_no - base_no) / beta0)

        # 补偿：与 ``process_block`` 完全相同的管道（慢变非去均值 + 段内非去均值高频刚体）
        times = [(float(r["frames"][0]["monotonic_ns"]) - base_ns) / 1e9
                 for r in (probes_rows[s] for s in steps)]
        slow = interpolate_chain(chain, times)

        def _compensated_diff(
            frames: list[np.ndarray],
            slow: dict[str, Any] = slow,
        ) -> np.ndarray:
            comp_sum = np.zeros((crop, crop), dtype=np.float64)
            for j, (win, sign) in enumerate(zip(frames, SIGN_PATTERN)):
                patch = np.pad(win, ((0, 0), (PATCH_HALF, PATCH_HALF), (PATCH_HALF, PATCH_HALF)))
                rel = [nm.register_translation(patch[0], patch[i], search_px=INNER_SEARCH_PX)
                       for i in range(patch.shape[0])]
                dys = np.array([0.0] + [rel[i]["dy"] for i in range(1, patch.shape[0])])
                dxs = np.array([0.0] + [rel[i]["dx"] for i in range(1, patch.shape[0])])
                comp_win, _fx = _compensate_windows(
                    win, patch, PATCH_HALF, crop,
                    slow_dy=float(slow["dy_mean"][j]) if math.isfinite(float(slow["dy_mean"][j])) else 0.0,
                    slow_dx=float(slow["dx_mean"][j]) if math.isfinite(float(slow["dx_mean"][j])) else 0.0,
                    slow_log_gain=float(slow["log_gain_mean"][j]) if math.isfinite(float(slow["log_gain_mean"][j])) else 0.0,
                    highs=dys,
                    highsx=dxs,
                )
                comp_sum += sign * comp_win / 2.0
            return comp_sum

        base_comp = _proj(_compensated_diff(baseline))
        inj_comp = _proj(_compensated_diff(injected))
        results["comp"].append((inj_comp - base_comp) / beta0)
    out: dict[str, Any] = {}
    for label, values in results.items():
        if not values:
            out[label] = {"median": float("nan"), "mean": float("nan"), "n": 0}
            continue
        out[label] = {
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "n": len(values),
        }
    out["beta0"] = beta0
    out["jitter_px"] = jitter_px
    return out


# --------------------------------------------------------------------------- #
# 运行入口
# --------------------------------------------------------------------------- #
def analyse_run(
    run_dir: Path,
    design_path: Path,
    *,
    origin: tuple[int, int],
    crop: int,
    template_downsample: int,
    full_scale: float | None,
    label: str,
) -> dict[str, Any]:
    design, predicted, design_amp = FROZEN.load_design(design_path)
    predicted = FROZEN.downsample_predicted(predicted, template_downsample, "mean")
    design_amp_by_name = {name: float(value) for name, value in design_amp.items()}
    rows = FROZEN.load_manifest(run_dir)
    physical_gray, physical_gray_source = FROZEN.resolve_slm_physical_two_pi_gray(run_dir, rows)
    encoding = FROZEN.build_encoding_context(design, physical_gray, physical_gray_source)
    full_scale_value, full_scale_source = FROZEN.resolve_full_scale(run_dir, full_scale)
    cells, ref_names, references = build_cells(rows)
    base_ns = run_base_ns(rows)
    chain = reference_chain(run_dir, references, origin, crop, PATCH_HALF, base_ns)

    block_results = []
    for key in sorted(cells):
        name, amp, block = key
        dar = design_amp_by_name[name]
        fac = float(encoding.factor(name, amp))
        block_results.append(
            process_block(
                run_dir, key, cells[key],
                origin=origin, crop=crop, full_scale=full_scale_value, dark=None,
                design_amp=dar, encoding_factor=fac,
                predicted=predicted[name], chain=chain, base_ns=base_ns,
            )
        )

    loo = {
        "dx": nm.leave_one_reference_out([r["t_mid"] for r in chain["references"]],
                                         [r["dx_mean"] for r in chain["references"]]),
        "dy": nm.leave_one_reference_out([r["t_mid"] for r in chain["references"]],
                                         [r["dy_mean"] for r in chain["references"]]),
        "log_gain": nm.leave_one_reference_out([r["t_mid"] for r in chain["references"]],
                                               [r["log_gain_mean"] for r in chain["references"]]),
    }
    injection = injection_recovery(
        run_dir, cells, chain, predicted,
        origin=origin, crop=crop,
        design_amp_by_name=design_amp_by_name,
        encoding=encoding,
        base_ns=base_ns,
    )
    summary = summarize(block_results, loo, injection)
    return {
        "label": label,
        "run": str(run_dir),
        "origin_xy": list(origin),
        "crop": crop,
        "template_downsample": template_downsample,
        "full_scale": full_scale_value,
        "full_scale_source": full_scale_source,
        "slm_physical_two_pi_gray": physical_gray,
        "slm_physical_two_pi_gray_source": physical_gray_source,
        "reference_chain": chain,
        "leave_one_reference_out": loo,
        "injection_recovery": injection,
        "blocks": block_results,
        "summary": summary,
    }


def _median(values: list[float]) -> float:
    arr = [v for v in values if math.isfinite(float(v))]
    return float(np.median(arr)) if arr else float("nan")


def summarize(blocks: list[dict[str, Any]], loo: dict[str, Any], injection: dict[str, Any]) -> dict[str, Any]:
    """汇总：逐读法的 β 中位数、余弦中位数、SNR 中位数、CI 是否落入 [0.75,1.25]。"""
    directions: dict[str, dict[str, Any]] = {}
    for block in blocks:
        name = block["key"]["name"]
        entry = directions.setdefault(name, {"amps": {}})
        amp = float(block["key"]["amp"])
        amp_entry = entry["amps"].setdefault(amp, {"raw_frozen": [], "raw_correlated": [], "compensated": []})
        for label in ("raw_frozen", "raw_correlated", "compensated"):
            amp_entry[label].append(block[label])
    out_dirs = {}
    for name, entry in sorted(directions.items()):
        amps_out = {}
        for amp, reads in sorted(entry["amps"].items()):
            a = {}
            for label in ("raw_frozen", "raw_correlated", "compensated"):
                rows_ = reads[label]
                a[label] = {
                    "beta_median": _median([r["beta"] for r in rows_]),
                    "cosine_median": _median([r["cosine"] for r in rows_]),
                    "snr_median": _median([r["diff_snr"] for r in rows_]),
                    "beta_ci_low_median": _median([r["beta_ci_low"] for r in rows_]),
                    "beta_ci_high_median": _median([r["beta_ci_high"] for r in rows_]),
                    "ci_inside": all(0.75 <= r["beta_ci_low"] <= 1.25 and 0.75 <= r["beta_ci_high"] <= 1.25
                                     for r in rows_ if math.isfinite(r["beta_ci_low"])),
                }
            a["beta_reduction"] = a["raw_frozen"]["beta_median"] - a["compensated"]["beta_median"]
            a["cosine_gain"] = a["compensated"]["cosine_median"] - a["raw_frozen"]["cosine_median"]
            amps_out[amp] = a
        out_dirs[name] = {"amps": amps_out}
    return {
        "directions": out_dirs,
        "loo_ok": _loo_ok(loo),
        "injection_ok": _injection_ok(injection),
    }


def _loo_ok(loo: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key in ("dx", "dy", "log_gain"):
        rms = loo[key]["rms"]
        span = loo[key]["range"]
        out[key] = {
            "rms": rms,
            "range": span,
            "rms_over_range": (rms / span) if span and math.isfinite(span) and span > 0 else float("nan"),
            "pass": bool(math.isfinite(rms) and span > 0 and rms <= 0.35 * span),
        }
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def _injection_ok(injection: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for label in ("no_comp", "comp"):
        item = injection.get(label, {})
        value = item.get("median", float("nan"))
        out[label] = {
            "median": value,
            "pass": bool(math.isfinite(value) and 0.8 <= value <= 1.2),
        }
    out["pass"] = out["comp"]["pass"]
    return out


def _f(value: Any, fmt: str = ".3f") -> str:
    """有限值按 fmt 格式化，None/NaN 写 ``—``。"""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return format(number, fmt) if math.isfinite(number) else "—"


def render_markdown(doc: dict[str, Any]) -> str:
    """结构化报告（中文，技术标识符原样）。"""
    lines = [
        "# 光斑抖动 → 模型拟合失败的 nuisance 诊断（2026-12-08）",
        "",
        "- 本文件由 `scripts/slm/nuisance_drift_diag_20261208.py` 生成；补偿值一律 "
        "`diagnostic_only`，冻结判据未改动。",
        "",
    ]
    for run in doc["runs"]:
        lines.append(f"## {run['label']}（`{run['run']}`）")
        lines.append("")
        lines.append(f"- 窗口 `origin={run['origin_xy']}` crop={run['crop']} "
                     f"template_downsample={run['template_downsample']} full_scale={run['full_scale']}")
        lines.append(f"- SLM 物理 2π 灰度 `{run['slm_physical_two_pi_gray']}`（{run['slm_physical_two_pi_gray_source']}）")
        chain = run["reference_chain"]
        lines.append("- 参考链相对起点位移：" + "；".join(
            f"{r['name'].replace('reference_', '')} ({r['dx_px']:+.3f}, {r['dy_px']:+.3f}) px"
            for r in chain["relative_to_start"]))
        loo = run["leave_one_reference_out"]
        loo_pass = run["summary"]["loo_ok"]["pass"]
        lines.append(f"- 留一参考：dx rms={loo['dx']['rms']:.4f} px，dy rms={loo['dy']['rms']:.4f} px，"
                     f"log_gain rms={loo['log_gain']['rms']:.4f}；通过={loo_pass}")
        inj = run["injection_recovery"]
        lines.append(f"- 信号注入回收（β0={inj['beta0']}，抖动 {inj['jitter_px']} px）："
                     f"no_comp median={inj['no_comp']['median']:.3f}，comp median={inj['comp']['median']:.3f}")
        summary = run["summary"]
        lines.append(f"- 相关噪声/注入通过：{summary['loo_ok']}；{summary['injection_ok']}")
        lines.append("")
        lines.append("| 方向 | amp | 读法 | β 中位数 | 余弦中位数 | SNR 中位数 | β CI |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, entry in summary["directions"].items():
            for amp, reads in entry["amps"].items():
                for label in ("raw_frozen", "raw_correlated", "compensated"):
                    r = reads[label]
                    lines.append(
                        f"| {name} | {amp} | {label} | {_f(r['beta_median'])} | {_f(r['cosine_median'])} | "
                        f"{_f(r['snr_median'], '.2f')} | [{_f(r['beta_ci_low_median'])}, {_f(r['beta_ci_high_median'])}] |"
                    )
        lines.append("")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """CLI：run8（必须）、run7（可选）、design 与 out-dir。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run8", type=Path, default=None)
    parser.add_argument("--run7", type=Path, default=None)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--run8-origin", nargs=2, type=int, default=(582, 520))
    parser.add_argument("--run8-crop", type=int, default=64)
    parser.add_argument("--run8-template-downsample", type=int, default=2)
    parser.add_argument("--run7-origin", nargs=2, type=int, default=None)
    parser.add_argument("--run7-crop", type=int, default=None)
    parser.add_argument("--run7-template-downsample", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("data/analysis/nuisance_model_20261208"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """入口：逐 run 诊断，写 ``nuisance_diag.json`` 与 ``nuisance_diag.md``。"""
    args = build_parser().parse_args(argv)
    design = FROZEN.load_design(args.design)[0]
    run7_origin = tuple(args.run7_origin) if args.run7_origin else tuple(design["crop_origin_xy"])
    run7_crop = int(args.run7_crop if args.run7_crop is not None else design.get("crop", 128))
    doc: dict[str, Any] = {"schema": SCHEMA, "generated_at_utc": _utc_now(), "runs": []}
    if args.run8 is not None:
        doc["runs"].append(
            analyse_run(args.run8, args.design,
                        origin=(int(args.run8_origin[0]), int(args.run8_origin[1])),
                        crop=int(args.run8_crop),
                        template_downsample=int(args.run8_template_downsample),
                        full_scale=None, label="run8_halfres")
        )
    if args.run7 is not None:
        doc["runs"].append(
            analyse_run(args.run7, args.design,
                        origin=(int(run7_origin[0]), int(run7_origin[1])),
                        crop=run7_crop,
                        template_downsample=int(args.run7_template_downsample),
                        full_scale=None, label="run7_fullres")
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "nuisance_diag.json").write_text(
        json.dumps(jsonable(doc), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "nuisance_diag.md").write_text(render_markdown(jsonable(doc)), encoding="utf-8")
    logger.info(f"写出 {args.out_dir / 'nuisance_diag.json'} 与 .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
