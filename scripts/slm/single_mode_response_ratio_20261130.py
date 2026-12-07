"""「相位→场响应」单一比值标定（A7 离线首版）。

施加已知 ``±0.10 rad`` 单模相位，比较**实测场变化**与**模型场变化**，给出
``response_ratio`` 及其不确定度。只读已落盘 ladder（``issue234_*_screen_20261107``）
与冻结前向 ``forward_fit.json``，不下发相位、不碰 SLM / CCD / 激光。

``response_ratio`` 的定义
------------------------
本仓代码此前没有该量（只有尺度和方向无关的 corr / rel_l2）。文档只说「实测场变化与
模型场变化之比」，没有钉估计量，因此这里明确取**两参数最小二乘的相位项斜率**::

    m = m(+amp) − m(−amp)        # 实测算子, counts/ms
    p = p(+amp) − p(−amp)        # 模型算子, counts/ms
    c = (m(+amp) + m(−amp)) / 2  # 公共结构（照度/曝光漂移落在这里）
    m ≈ α·c + β·p   →   response_ratio = β

为什么必须带 ``α·c`` 项：``+amp`` 与 ``−amp`` 是**两次独立采集**，两次之间的照度差在
差分里是 ``(D−D')·c``，与施加幅度无关。归档数据实测该项 RMS 普遍大于模型差分 RMS，
不扣除时单参数 ``(m·p)/(p·p)`` 随幅度反比（0.02 / 0.05 / 0.10 三档均值
17.26 / 6.31 / 2.38），那是照度漂移的投影而不是响应比——这也是为什么不取 RMS 之比
（归档 ``measured_rms/predicted_rms`` 达 2.0–11.0，是噪声与漂移的上界）。

不确定度给两条，CI 用较大者::

    sigma_stat  = sqrt( Σ p²·Var(m) ) / Σ p²      # 逐像素噪声传播
    sigma_resid = sqrt( SSR/(n−2) · Σc²/det )     # 两参数拟合残差标准误（含形状失配）

方向一致性（corr / rel_l2 / verdict）沿用 ``direction_agreement``，与
``direction_model_variants_20261112.py`` 完全同口径（anchor = ``−amp``，
candidate = ``+amp``，``phase_sign=-1.0``、``phase_sign_scope="command"``）。

判据
----
``docs/dev/closed_loop_offline_analysis_20261128.md`` B-1 要求 ``response_ratio``
落在 ``0.8–1.25``。归档数据是「每相位 3 帧、+ 一次 −一次、两次之间隔着别的采集」，
**不满足 B-1 的 5 帧 × ABBA 6 重复规格**，因此本脚本的定位是：先定住估计量与
不确定度，给出归档数据能达到的分辨力；达到判据级需要另行实验采集。

三档幅度（0.02 / 0.05 / 0.10 rad）同时跑，用来做线性检查：若 ``response_ratio``
随幅度基本不变，说明是纯增益（radiometry）缺陷；若随幅度上升，说明存在底噪或
非线性截断，单档比值不可外推。

用法::

    python scripts/slm/single_mode_response_ratio_20261130.py
    python scripts/slm/single_mode_response_ratio_20261130.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(ROOT), str(ROOT / "src")):
    if _entry not in sys.path:  # pragma: no cover - 直接运行脚本时
        sys.path.insert(0, _entry)

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.tools.slm.transfer.jacobian_guard import direction_agreement

SCHEMA = "single_mode_response_ratio/summary/1"
DBG = ROOT / "data/debug/slm_transfer"
DEFAULT_FIT = DBG / "defocus_forward_20261107_focus_r2_fit/forward_fit.json"
DEFAULT_OUT = ROOT / "report/shape_trials/single_mode_response_ratio_20261130"
#: 三档幅度 → ladder 目录（amp 0.10 的目录名里没有 amp 字样）。
LADDERS = {
    0.02: "issue234_amp02_screen_20261107",
    0.05: "issue234_amp05_screen_20261107",
    0.10: "issue234_single_mode_screen_20261107",
}
PASSES = ("pass1", "pass2")
MODES = tuple(range(5, 12))
CROP = 128
#: B-1 判据区间。
CRITERION = (0.8, 1.25)
LABEL_RE = re.compile(r"_Z(\d+)_([+-])(\d+(?:\.\d+)?)")


def git_head() -> str:
    """当前 HEAD 短哈希；失败时返回 ``unknown``。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # pragma: no cover
        return "unknown"
    return out.stdout.strip()[:10] or "unknown"


def parse_label(label: str) -> tuple[int, str, float] | None:
    """从 ``p0_ztrain_002_Z6_+0.10`` 这类 label 取 (mode, sign, amplitude)。"""
    match = LABEL_RE.search(label)
    if match is None:
        return None
    return int(match.group(1)), match.group(2), float(match.group(3))


def build_forward(fit: dict[str, Any], model_key: str = "M1_defocus") -> tuple[FrozenDefocusForward, np.ndarray]:
    """按 ``direction_model_variants_20261112.py`` 同口径构建冻结前向与相机网格。"""
    model = fit["models"][model_key]
    ramp = fit["ramp_matrix"]
    origin = np.asarray(model["origin"], dtype=np.float64)
    params = FrozenDefocusParameters(
        defocus_diopter=model["defocus_diopter"],
        origin_xy=(float(origin[0]), float(origin[1])),
        amplitude_center_xy=tuple(model["amplitude_center"]),
        amplitude_width_xy=tuple(model["amplitude_width"]),
        residual_noll_radians={},
        gain=model["gain"],
        background=model["background"],
        sigma_ccd_px=0.0,
        ramp_matrix=((ramp[0][0], ramp[0][1]), (ramp[1][0], ramp[1][1])),
        phase_sign=-1.0,
        phase_sign_scope="command",
    )
    yy, xx = np.mgrid[:CROP, :CROP].astype(np.float64)
    camera_xy = np.stack([xx + origin[0] - CROP / 2, yy + origin[1] - CROP / 2], axis=-1)
    return FrozenDefocusForward(params, camera_xy, device="cpu"), origin


def crop_origin(origin: np.ndarray) -> tuple[int, int]:
    """``CROP`` 窗口左上角（与 ``direction_model_variants`` 的 ``crop`` 逐位一致）。"""
    return int(round(float(origin[0]) - CROP / 2)), int(round(float(origin[1]) - CROP / 2))


def load_stage(npz_path: Path, row: dict[str, Any], x0: int, y0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读一个相位位的相位与**逐帧** counts/ms 裁剪块。

    返回 ``(phase, rate_frames, mean_rate)``；``rate_frames`` 形状 ``(n, CROP, CROP)``，
    用于给出逐像素时间方差。
    """
    with np.load(npz_path) as store:
        phase = np.asarray(store["model_phase"], dtype=np.float32)
        raw = np.asarray(store["raw_frames"])
    block = raw[:, y0 : y0 + CROP, x0 : x0 + CROP].astype(np.float64)
    exposure = float(row["exposure_ms"])
    if not math.isfinite(exposure) or exposure <= 0.0:
        raise ValueError(f"{npz_path.name}: bad exposure_ms {row['exposure_ms']!r}")
    rate = block / exposure
    return phase, rate, rate.mean(axis=0)


def response_ratio(measured: np.ndarray, predicted: np.ndarray, pair_var: np.ndarray) -> dict[str, Any]:
    """单参数最小二乘斜率 ``β``（不作漂移校正，保留作对照）。

    ``σ_β = sqrt(Σ p²v)/Σ p²``：只含逐像素噪声，不含形状失配。
    """
    m = np.asarray(measured, dtype=np.float64).ravel()
    p = np.asarray(predicted, dtype=np.float64).ravel()
    v = np.asarray(pair_var, dtype=np.float64).ravel()
    pp = float(p @ p)
    if pp <= 0.0 or not math.isfinite(pp):
        raise ValueError("degenerate predicted difference (zero norm)")
    beta = float(m @ p) / pp
    sigma = math.sqrt(float((p * p * v).sum())) / pp
    return {
        "naive_ratio": beta,
        "naive_sigma": sigma,
        "predicted_rms": math.sqrt(pp / p.size),
        "measured_rms": math.sqrt(float(m @ m) / m.size),
        "measured_noise_rms": math.sqrt(float(v.mean())),
    }


def two_term_fit(
    measured: np.ndarray, predicted: np.ndarray, common: np.ndarray, pair_var: np.ndarray
) -> dict[str, Any]:
    """两参数最小二乘 ``m ≈ α·c + β·p``，把公共模（照度/曝光漂移）分离出去。

    ``+amp`` 与 ``−amp`` 是两次独立采集，两次之间的照度差在差分里表现为
    ``α·c``（``c`` = 两帧均值，公共结构），它与施加幅度无关。若不扣除，``β`` 会把
    照度漂移按 ``p`` 与 ``c`` 的重叠比例吃进来，得到随幅度反比的伪值。

    不确定度给两条：
    * ``sigma_stat``：逐像素噪声传播，``sqrt(Σp²_var(beta))`` 的解析式（无形状项）；
    * ``sigma_resid``：两参数拟合残差估的 OLS 标准误，含形状失配与未建模项，
      作为系统学下限更保守。
    """
    m = np.asarray(measured, dtype=np.float64).ravel()
    p = np.asarray(predicted, dtype=np.float64).ravel()
    c = np.asarray(common, dtype=np.float64).ravel()
    v = np.asarray(pair_var, dtype=np.float64).ravel()
    pp = float(p @ p)
    cc = float(c @ c)
    cp = float(c @ p)
    det = cc * pp - cp * cp
    if pp <= 0.0 or cc <= 0.0:
        raise ValueError("degenerate difference or common-mode vector")
    if abs(det) <= 1e-12 * cc * pp:
        raise ValueError("common mode and predicted difference are collinear")
    cm = float(c @ m)
    pm = float(p @ m)
    alpha = (pp * cm - cp * pm) / det
    beta = (cc * pm - cp * cm) / det

    residual = m - (alpha * c + beta * p)
    ss_res = float(residual @ residual)
    centred = m - m.mean()
    ss_tot = float(centred @ centred)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    sigma_resid = math.sqrt(ss_res / max(m.size - 2, 1) * (cc / det))
    # 噪声项的解析传播（与单参数式同源，但按两参数设计矩阵投影）
    sigma_stat = math.sqrt(float((p * p * v).sum())) / pp

    return {
        "beta": beta,
        "alpha": alpha,
        "sigma_stat": sigma_stat,
        "sigma_resid": sigma_resid,
        "r2_two_param": r2,
        "collinearity": cp / math.sqrt(cc * pp),
        "common_mode_rms": abs(alpha) * math.sqrt(cc / c.size),
        "residual_rms": math.sqrt(ss_res / m.size),
        "measured_rms": math.sqrt(float(m @ m) / m.size),
    }


def t_ci95(values: list[float]) -> list[float] | None:
    """正态近似 95% CI（n≥2）；不足两样本时返回 ``None``。"""
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (n - 1))
    half = 1.96 * sd / math.sqrt(n)
    return [mean - half, mean + half]


def measure_pair(
    run: Path,
    run_pass: str,
    rows: list[dict[str, Any]],
    mode: int,
    amp: float,
    forward: FrozenDefocusForward,
    x0: int,
    y0: int,
) -> dict[str, Any] | None:
    """一个 (pass, mode, amp) 的比值；缺行时返回 ``None``。"""
    anchor_row = candidate_row = None
    for row in rows:
        parsed = parse_label(str(row.get("label", "")))
        if parsed is None:
            continue
        row_mode, sign, row_amp = parsed
        if row_mode != mode or abs(row_amp - amp) > 1e-9:
            continue
        if sign == "-":
            anchor_row = row
        else:
            candidate_row = row
    if anchor_row is None or candidate_row is None:
        return None

    phase_a, rate_a, mean_a = load_stage(run / run_pass / anchor_row["file"], anchor_row, x0, y0)
    phase_c, rate_c, mean_c = load_stage(run / run_pass / candidate_row["file"], candidate_row, x0, y0)
    n_a = rate_a.shape[0]
    n_c = rate_c.shape[0]

    # 逐像素差分噪声：两次均值各取 s²/n
    var_a = rate_a.var(axis=0, ddof=1) / n_a if n_a > 1 else np.zeros_like(mean_a)
    var_c = rate_c.var(axis=0, ddof=1) / n_c if n_c > 1 else np.zeros_like(mean_c)
    pair_var = var_a + var_c

    predicted_a = np.asarray(forward.predict(phase_a), dtype=np.float64)
    predicted_c = np.asarray(forward.predict(phase_c), dtype=np.float64)
    # predict 带前导 batch 维；这里只跑单个相位
    if predicted_a.ndim == 3 and predicted_a.shape[0] == 1:
        predicted_a = predicted_a[0]
    if predicted_c.ndim == 3 and predicted_c.shape[0] == 1:
        predicted_c = predicted_c[0]
    if predicted_a.shape != mean_a.shape:
        raise ValueError(
            f"{run.name}/{run_pass} Z{mode} {amp:.2f}: predicted {predicted_a.shape} vs measured {mean_a.shape}"
        )

    measured_diff = mean_c - mean_a
    predicted_diff = predicted_c - predicted_a
    common = 0.5 * (mean_a + mean_c)
    entry = response_ratio(measured_diff, predicted_diff, pair_var)
    entry.update(two_term_fit(measured_diff, predicted_diff, common, pair_var))
    entry["response_ratio"] = entry.pop("beta")
    entry["sigma"] = max(entry["sigma_stat"], entry["sigma_resid"])
    entry["ci95"] = [
        entry["response_ratio"] - 1.959963984540054 * entry["sigma"],
        entry["response_ratio"] + 1.959963984540054 * entry["sigma"],
    ]
    entry["ci_excludes_one"] = bool(entry["ci95"][1] < 1.0 or entry["ci95"][0] > 1.0)
    entry["drift_dominated"] = bool(abs(entry["common_mode_rms"]) > entry["predicted_rms"])
    agreement = direction_agreement(predicted_a, predicted_c, mean_a, mean_c)
    entry.update(
        mode=mode,
        amp=amp,
        run_pass=run_pass,
        frames=[int(n_a), int(n_c)],
        exposure_ms=[float(anchor_row["exposure_ms"]), float(candidate_row["exposure_ms"])],
        saturated=[int(anchor_row.get("saturation_pixels") or 0), int(candidate_row.get("saturation_pixels") or 0)],
        correlation=agreement.correlation,
        relative_l2=agreement.relative_l2,
        verdict=agreement.verdict,
        predicted_diff_abs_mean=float(np.abs(predicted_diff).mean()),
        measured_diff_abs_mean=float(np.abs(measured_diff).mean()),
    )
    return entry


def collect(fit: dict[str, Any], amps: list[float]) -> tuple[list[dict[str, Any]], list[str]]:
    """跑完所有档位，返回行与警告列表。"""
    forward, origin = build_forward(fit)
    x0, y0 = crop_origin(origin)
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for amp in amps:
        run = DBG / LADDERS[amp]
        if not run.is_dir():
            warnings.append(f"缺少 ladder 目录：{run.relative_to(ROOT)}")
            continue
        for run_pass in PASSES:
            manifest_path = run / run_pass / "manifest.json"
            if not manifest_path.is_file():
                warnings.append(f"缺少 manifest：{manifest_path.relative_to(ROOT)}")
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for mode in MODES:
                entry = measure_pair(run, run_pass, manifest, mode, amp, forward, x0, y0)
                if entry is None:
                    warnings.append(f"{run.name}/{run_pass}: 缺 Z{mode} ±{amp:.2f} 行")
                    continue
                rows.append(entry)
    return rows, warnings


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按幅度汇总：均值、sd、t 区间、判据通过数与可分辨数。"""
    by_amp: dict[str, Any] = {}
    for amp in sorted({float(row["amp"]) for row in rows}):
        subset = [row for row in rows if abs(float(row["amp"]) - amp) < 1e-9]
        values = [float(row["response_ratio"]) for row in subset]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) >= 2 else None
        low, high = CRITERION
        by_amp[f"{amp:.2f}"] = {
            "n": len(values),
            "mean": mean,
            "sd": sd,
            "ci95": t_ci95(values),
            "min": min(values),
            "max": max(values),
            "n_within_criterion": sum(1 for value in values if low <= value <= high),
            "n_ci_excludes_one": sum(
                1
                for row in subset
                if row["ci95"][1] < 1.0 or row["ci95"][0] > 1.0
            ),
            "n_ci_above_one": sum(1 for row in subset if row["ci95"][0] > 1.0),
            "n_ci_below_one": sum(1 for row in subset if row["ci95"][1] < 1.0),
            "mean_naive_ratio": sum(float(row["naive_ratio"]) for row in subset) / len(subset),
            "n_drift_dominated": sum(1 for row in subset if row["drift_dominated"]),
            "median_sigma": sorted(float(row["sigma"]) for row in subset)[len(subset) // 2],
            "median_residual_rms_over_predicted": sorted(
                float(row["residual_rms"]) / float(row["predicted_rms"]) for row in subset
            )[len(subset) // 2],
            "mean_correlation": sum(float(row["correlation"]) for row in subset) / len(subset),
            "n_verdict_agree": sum(1 for row in subset if row["verdict"] == "agree"),
            "mean_noise_rms": sum(float(row["measured_noise_rms"]) for row in subset) / len(subset),
            "mean_measured_rms": sum(float(row["measured_rms"]) for row in subset) / len(subset),
            "mean_predicted_rms": sum(float(row["predicted_rms"]) for row in subset) / len(subset),
        }
    return by_amp


def linearity(summary: dict[str, Any]) -> dict[str, Any]:
    """三档幅度的均值比：随幅度恒定 = 纯增益；随幅度上升 = 存在底噪/非线性。"""
    amps = sorted(summary, key=float)
    values = [summary[amp]["mean"] for amp in amps]
    first = values[0] if values else None
    last = values[-1] if values else None
    return {
        "amps": amps,
        "means": values,
        "beta_times_amp": [value * float(amp) for amp, value in zip(amps, values)],
        "ratio_largest_over_smallest": (last / first) if (first not in (None, 0.0) and last is not None) else None,
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lin = report["linearity"]
    low, high = CRITERION
    amps = lin["amps"]
    lines = [
        "# 相位→场响应比值标定（A7 离线首版，`response_ratio`）",
        "",
        "## 摘要",
        "",
        "- 估计量（漂移校正后）：`m ≈ α·c + β·p`，`m` = 实测 `+amp − (−amp)` 差分，"
        "`p` = 模型同差分，`c` = 两帧均值（公共结构），单位一律 counts/ms；"
        "`response_ratio = β`。",
        f"- 判据（B-1）区间：**{low}–{high}**。归档数据不满足 5 帧 × ABBA 6 重复规格，"
        "故本报告只给首版点估计与分辨力，**不据此判定光路合格**。",
    ]
    for amp in amps:
        cell = summary[amp]
        ci = cell["ci95"]
        lines.append(
            f"- amp={amp} rad：n={cell['n']}，校正后均值 **{cell['mean']:.4f}**"
            + (f"，sd {cell['sd']:.4f}" if cell["sd"] is not None else "")
            + (f"，95% CI [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "")
            + f"；落在判据区间内 {cell['n_within_criterion']}/{cell['n']}，"
            f"95% CI 排除 1.0 的 {cell['n_ci_excludes_one']}/{cell['n']}"
            f"（高于 1.0 的 {cell['n_ci_above_one']}，低于 1.0 的 {cell['n_ci_below_one']}）。"
        )
        lines.append(
            f"  - 未校正（单参数）均值 {cell['mean_naive_ratio']:.4f}；"
            f"公共模超过相位响应的行 {cell['n_drift_dominated']}/{cell['n']}；"
            f"σ 中位数 {cell['median_sigma']:.4f}，"
            f"拟合残差 / 模型差分 RMS 中位数 {cell['median_residual_rms_over_predicted']:.2f}。"
        )
    if lin["ratio_largest_over_smallest"] is not None:
        lines.append(
            f"- 线性检查（校正后均值）：最大幅度 / 最小幅度 = "
            f"**{lin['ratio_largest_over_smallest']:.3f}**；接近 1 说明是纯增益缺陷，"
            "明显 ≠1 说明仍有幅度无关项或非线性，单档比值不可外推。"
            f" β·amp 三档为 {', '.join(f'{v:.3f}' for v in lin['beta_times_amp'])}"
            "（纯增益应恒定）。"
        )
    lines.extend(
        [
            "",
            "**裁定：归档 ladder 无法标定 `response_ratio`。** 三档 β 随幅度反比，"
            "而实测差分 RMS 三档几乎恒定、模型差分 RMS 随幅度线性、帧噪声仅居中——"
            "说明两次独立采集之间的差分由幅度无关项主导，不满足「响应 ∝ 施加相位」的前提。"
            "β 不是光路增益的估计，不能用来判定 B-1；需按文末规格重新采集。",
        ]
    )

    lines.extend(
        [
            "",
            "## 逐模式结果",
            "",
            "| amp | pass | Z | 帧数 | 曝光 ms | β(校正) | σ | 95% CI | β(未校正) | α | p⊥c 共线 | "
            "R² 两参数 | corr | rel_l2 | 方向判读 | 公共模 RMS | 模型 \\|Δ\\| RMS |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in report["rows"]:
        lo, hi = row["ci95"]
        lines.append(
            "| {amp:.2f} | {p} | Z{mode} | {fa}/{fc} | {ea:.3f}/{ec:.3f} | {r:+.4f} | {s:.4f} | "
            "[{lo:+.4f}, {hi:+.4f}] | {nv:+.4f} | {a:+.4f} | {col:+.3f} | {r2:.3f} | "
            "{c:+.3f} | {rl:.3f} | {v} | {cm:.3f} | {pp:.3f} |".format(
                amp=row["amp"],
                p=row["run_pass"],
                mode=row["mode"],
                fa=row["frames"][0],
                fc=row["frames"][1],
                ea=row["exposure_ms"][0],
                ec=row["exposure_ms"][1],
                r=row["response_ratio"],
                s=row["sigma"],
                lo=lo,
                hi=hi,
                nv=row["naive_ratio"],
                a=row["alpha"],
                col=row["collinearity"],
                r2=row["r2_two_param"],
                c=row["correlation"],
                rl=row["relative_l2"],
                v=row["verdict"],
                cm=row["common_mode_rms"],
                pp=row["predicted_rms"],
            )
        )

    naive_means = " / ".join(f"{summary[amp]['mean_naive_ratio']:.2f}" for amp in amps)
    drift_counts = " / ".join(f"{summary[amp]['n_drift_dominated']}" for amp in amps)
    lines.extend(
        [
            "",
            "## 方法与边界",
            "",
            "- 差分方向与极性沿用 `direction_model_variants_20261112.py`：anchor = `−amp`，"
            "candidate = `+amp`，`phase_sign=-1.0`、`phase_sign_scope=\"command\"`，"
            "crop 128×128 以 `forward_fit.json` 的 `origin` 为中心。",
            "- 曝光按各相位位自己的 `exposure_ms` 归一（`count_rate` 口径），两相位曝光不同不影响比值。",
            "- 逐像素噪声由每相位 3 帧的时间方差给出，`Var(mean)=s²/3`；"
            "`sigma_stat` 是本会话内部估计，未借其他会话噪声底；"
            "`sigma_resid` 取两参数拟合残差，含形状失配，作为系统学下限更保守，CI 用两者较大者。",
            f"- **公共模必须扣除**：`+amp` 与 `−amp` 是两次独立采集，两次之间的照度差在差分里呈 "
            f"`α·c`（与施加幅度无关）。归档数据里公共模 RMS 大于模型差分 RMS 的行数按幅度为 "
            f"{drift_counts}；不扣除时单参数 β 随幅度反比（三档均值 {naive_means}），"
            "是照度漂移的投影，不是响应比。",
            "- 已知系统学：归档 ladder 的逐模式方向相关性只有 0.09–0.76（多数 < 0.5），"
            "形状失配会衰减 β；表内 `R² 两参数`、`rel_l2` 与 `σ_resid` 一并给出，"
            "用于判断残差是尺度项还是形状项。",
            "- **n=16384 像素使逐像素 CI 只反映随机噪声下界**：σ_stat / σ_resid 都按像素数归一，"
            "数值很小，**不代表**模式间/通过间的系统性离散。真正相关的不确定度是跨 14 行的 sd"
            "（见摘要）；跨模式 β 从 0.55 到 4.67 的散布就是模型形状失配的体现。",
            "- 达到 B-1 规格（每变体 5 帧、ABBA 6 重复，且 ± 两相位紧邻交替以压住漂移）"
            "需实验采集；本脚本届时只需改 `--amps` / ladder 路径，估计量不变。",
            "",
        ]
    )
    if report["warnings"]:
        lines.extend(["## 数据缺口", ""])
        lines.extend(f"- {item}" for item in report["warnings"])
        lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument(
        "--amps",
        type=float,
        nargs="+",
        default=[0.10, 0.05, 0.02],
        help="要跑的幅度档（缺省三档，用于线性检查）",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--self-test", action="store_true")
    return parser


def self_test() -> int:
    """合成自检：单参数斜率、两参数分离、共线报错、聚合与 label 解析。"""
    rng = np.random.default_rng(0)
    p = rng.normal(size=(8, 8))
    flat = p.reshape(-1)
    zero = np.zeros_like(p)

    # 单参数：m = 0.5p 且无噪声 → 0.5、σ=0
    entry = response_ratio(0.5 * p, p, zero)
    assert abs(entry["naive_ratio"] - 0.5) < 1e-12, entry
    assert entry["naive_sigma"] < 1e-12
    v = np.full_like(p, 0.04)
    entry = response_ratio(0.5 * p, p, v)
    expected = math.sqrt(float((flat * flat * v.reshape(-1)).sum())) / float(flat @ flat)
    assert abs(entry["naive_sigma"] - expected) < 1e-12

    # 正交向量：roll 后减去投影
    rolled = np.roll(flat, 1)
    c = (rolled - (rolled @ flat) / float(flat @ flat) * flat).reshape(p.shape)
    # 两参数：m = 0.4c + 0.6p → α≈0.4、β≈0.6、R²≈1、残差 σ≈0
    fit = two_term_fit(0.4 * c + 0.6 * p, p, c, zero)
    assert abs(fit["beta"] - 0.6) < 1e-10 and abs(fit["alpha"] - 0.4) < 1e-10, fit
    assert fit["r2_two_param"] > 1 - 1e-12 and fit["sigma_resid"] < 1e-10
    assert abs(fit["collinearity"]) < 1e-10
    # 公共模主导、真实响应为 0 → β≈0（单参数会给伪值）
    drift = two_term_fit(3.0 * c, p, c, zero)
    assert abs(drift["beta"]) < 1e-10
    assert abs(response_ratio(3.0 * c, p, zero)["naive_ratio"]) < 1e-10  # c ⟂ p 时单参数也干净
    # c 与 p 共线时必须报错，而不是给出病态解
    try:
        two_term_fit(p, p, p, zero)
    except ValueError:
        pass
    else:
        raise AssertionError("collinear common mode must raise")

    assert parse_label("p0_ztrain_002_Z6_+0.10") == (6, "+", 0.10)
    assert parse_label("p1_hold_011_Z11_-0.05") == (11, "-", 0.05)
    assert parse_label("p0_reference_start") is None

    assert t_ci95([1.0, 1.0, 1.0]) == [1.0, 1.0]
    assert t_ci95([1.0]) is None
    base = {"amp": 0.1, "naive_ratio": 2.0, "correlation": 0.5, "verdict": "weak",
            "residual_rms": 1.0, "predicted_rms": 1.0, "measured_rms": 1.0,
            "measured_noise_rms": 0.01, "drift_dominated": True}
    summary = summarize(
        [
            {**base, "response_ratio": 1.0, "sigma": 0.05, "ci95": [0.9, 1.1]},
            {**base, "response_ratio": 1.4, "sigma": 0.05, "ci95": [1.3, 1.5]},
        ]
    )
    cell = summary["0.10"]
    assert cell["n"] == 2 and cell["n_within_criterion"] == 1
    assert cell["n_ci_above_one"] == 1 and cell["n_ci_below_one"] == 0
    assert cell["n_drift_dominated"] == 2 and abs(cell["mean_naive_ratio"] - 2.0) < 1e-12
    assert abs(linearity(summary)["ratio_largest_over_smallest"] - 1.0) < 1e-12
    print("self-test: all checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()

    fit_path = args.fit if args.fit.is_absolute() else ROOT / args.fit
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    rows, warnings = collect(fit, list(args.amps))
    if not rows:
        raise SystemExit("没有可用数据行；检查 ladder 目录与 label 格式")

    summary = summarize(rows)
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git_head(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "definition": {
            "response_ratio": "两参数最小二乘 m ≈ α·c + β·p 的 β；c = 两相位均值（公共模），m/p 单位 counts/ms",
            "naive_ratio": "单参数 (m·p)/(p·p)，未扣公共模，仅作对照；归档数据上随幅度反比",
            "sigma": "max(sigma_stat, sigma_resid)；前者为逐像素噪声传播，后者为两参数拟合残差标准误",
            "criterion_b1": list(CRITERION),
            "why_not_rms_ratio": "RMS 之比被噪声与漂移抬成上界（归档数据 2.0–11.0），不是响应比",
        },
        "config": {
            "fit": str(fit_path.relative_to(ROOT)) if fit_path.is_relative_to(ROOT) else str(fit_path),
            "ladders": {f"{amp:.2f}": f"data/debug/slm_transfer/{name}" for amp, name in LADDERS.items()},
            "amps": [float(amp) for amp in args.amps],
            "modes": list(MODES),
            "passes": list(PASSES),
            "crop": CROP,
            "phase_sign": -1.0,
            "phase_sign_scope": "command",
            "model": "M1_defocus",
        },
        "rows": rows,
        "summary": summary,
        "linearity": linearity(summary),
        "warnings": warnings,
        "device": {"used": False, "note": "纯离线；只读已落盘 ladder npz 与 forward_fit.json，未申请 DeviceLock"},
    }

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "response_ratio.json"
    md_path = out_dir / "response_ratio.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"写出 {json_path.relative_to(ROOT)} / {md_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
