# -*- coding: utf-8 -*-
"""E2/E3 前向模型方向响应的离线重拟合原型（2026-12-08，v2）。

修订说明（v1 → v2）
-------------------
v1 的 M0/M1 余弦恒为 1.000、F 检验为 nan：设计矩阵缺了「常数」列——观测是
**去均值**后的 ABBA 差分，而模板与模糊模板都带非零直流，于是减均值把 98% 以上的
能量移进常数项，任何与模板对不上的像素都被判成「模型解释不了」，余弦退化。
v2 起：所有候选统一在**同一条 y 上**（``y = c_b − mean(c_b)``）拟合，并**保留
常数列**，权重用**标量**（噪声为白噪声近似 ⇒ 加权与减均值相互正交）。余弦定义
改为 RSS 比值平方根（``sqrt(1 − RSS/SSy)``），与冻结脚本的「沿模板能量占比」口径
不同，只用于跨候选比较，不与冻结余弦直接比大小。

它回答什么
---------
2026-12-08 的 nuisance 诊断给出：E1 的 β 偏差有一部分能被刚体漂移解释，而
**E2/E3 在三种读法下余弦都远低于 0.8**，显式 nuisance 不能把余弦推回门槛，
判定为「前向模型方向响应失配」。本脚本在**已落盘数据**上回答下半句：
这种失配**能否被一个低维前向映射修正吸收**，修正参数是否可辨识，是否只对某一块有效。

不解决什么
----------
它不是新模型，也不改冻结判据。真实前向映射（SLM 像素化 + 物理 2π 灰度 +
2f 传播）的任何一步改动都在冻结脚本与光学链路里，**离线不可复核**。本脚本检验
的是一个**上限**：若把方向响应允许为「模板模糊 σ + 残差模糊度 + 每方向增益」，能走多远。

观测模型
--------
::

    c_b(p) = Σ_i w_i X_{b,i}(p)        # 冻结脚本的 ABBA 差分（逐字复用 load_probe）

四个候选（自由度非严格递增，运行前固定）::

    T0  raw           : y = a0 + β·Y                （模板，纯幅值：分析基线）
    T1  blurred       : y = a0 + β·Y − κ·(I − K_σ)Y  （方向共享 σ 取自 SIGMA_GRID）
    T2  blurred+aberr : T1 再叠加 Y 上的离散拉普拉斯/混合导数项（K4 小类）
    M0  flattop       : y = a0 + A·M(r)              （对称平顶模型，环纹形状）

``T1`` 的 σ 以 RSS 选、改善需超过 ``GAIN_EPS``（与 v1 同一规则），因此「无改善」
是可能的合法结论。``M0`` 的环纹参数：内半径 ``r/max_sigma``、边缘宽度 μ、
平顶抖动 η，``max_sigma`` 取窗半宽的 ``FLATTOP_WINDOW_FRACTION``。

死线
----
* 冻结判据与 ``scripts/slm/direction_amplitude_abba_analysis_20261201.py`` 一行不改，
  只 import 其 loader 与公式；不改仓库内既有文件，产物只进 ``--out-dir``；
* 候选、σ 网格、环纹参数网格与判据**预先固定**在本文件顶部常量，运行后不得改；
* 全部结果标 ``diagnostic_only``；不据此放行任何块、不改历史报告；
* 只读已落盘 npz 与 manifest，不开 SLM / CCD / 激光，不加设备锁。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts/slm/direction_response_refit_20261208.py \\
        --run8 data/capture/run8_e1e2e3_20261207T130948Z \\
        --run8-origin 582 520 --run8-crop 64 --run8-template-downsample 2 \\
        --run7 data/capture/run7_e1_20261207T015906Z \\
        --design report/shape_trials/direction_abba_20261201/direction_design.json \\
        --out-dir data/analysis/direction_refit_20261208
"""

from __future__ import annotations

import argparse
import itertools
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
from scripts.slm import direction_amplitude_abba_analysis_20261201 as FROZEN
from scripts.slm.nuisance_drift_diag_20261208 import frame_times

SCHEMA = "direction_response_refit/2"
#: 与冻结脚本完全同域的判据（只读引用，不改）。
GATE_BETA = (0.75, 1.25)
GATE_COSINE = 0.8
#: 选定模糊尺度时 RSS 需改善的最小相对量，否则判「无有益尺度」。
GAIN_EPS = 0.02
#: T1/T2 的固定模糊网格（模板像素）。半宽须小于窗半宽（run8 32、run7 64）。
SIGMA_GRID = (0.5, 1.0, 2.0, 4.0)
#: T2 的像差列：离散拉普拉斯 Y、混合导数 ∂²Y/∂y∂x、两者的 Smirnov 式组合。
ABERRATION_TERMS = ("laplacian", "mixed", "smirnov")
#: ABBA 漂移矩的最大阶次（k = 0..3）；k=0/1 是已容纳通道。
NUISANCE_ORDER = 3
#: 每个方向的块数少于 2 时无法做留一块交叉验证。
MIN_BLOCKS_FOR_CV = 2
#: 平顶模型的固定参数网格：内半径占比、边缘宽度、墙抖动。
FLATTOP_WINDOW_FRACTION = 0.8
FLATTOP_R_FRAC = (0.15, 0.22, 0.30, 0.40, 0.52, 0.65, 0.80)
FLATTOP_MU = (1.0, 2.0, 4.0)
FLATTOP_ETA = (0.0,)
#: 单一 SSy 下限，避免常数向量在数值上接近零时余弦无定义。
SSY_FLOOR = 1e-12


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def jsonable(value: Any) -> Any:
    """沿用冻结脚本的严格 JSON（非有限浮点 → null）。"""
    return FROZEN.jsonable(value)


# --------------------------------------------------------------------------- #
# 统计原语
# --------------------------------------------------------------------------- #
def f_test(rss_base: float, dof_base: int, rss_full: float, dof_full: int) -> dict[str, float]:
    """嵌套模型 F 检验：``base`` 是受限模型、``full`` 是其超集。

    ``F = ((RSS_base − RSS_full)/Δdof) / (RSS_full/dof_full)``，``Δdof = dof_base − dof_full``。
    超集至少多一列才有意义；``RSS_base < RSS_full`` 时 F 夹到 0。
    """
    delta_dof = int(dof_base) - int(dof_full)
    if delta_dof <= 0 or dof_full <= 0:
        return {"F": float("nan"), "p": float("nan"), "delta_dof": float(max(delta_dof, 0))}
    if rss_full > rss_base:
        # 超集的 RSS 不可能高于其受限模型：说明两个设计并不构成嵌套关系。
        return {"F": float("nan"), "p": float("nan"), "delta_dof": float(delta_dof)}
    if rss_full <= 0.0:
        return {"F": float("inf"), "p": 0.0, "delta_dof": float(delta_dof)}
    f_stat = max(rss_base - rss_full, 0.0) / delta_dof / (rss_full / dof_full)
    try:
        from scipy.stats import f as f_dist

        p_value = float(f_dist.sf(f_stat, delta_dof, dof_full))
    except Exception:  # pragma: no cover - 只影响 p 值，不影响统计量
        p_value = float("nan")
    return {"F": float(f_stat), "p": p_value, "delta_dof": float(delta_dof)}


def ls_coefficients(y: np.ndarray, design: np.ndarray) -> dict[str, Any]:
    """无扰动的最小二乘（标量白噪声）。

    换一列（模糊 σ、环纹参数）重算时只用这条路径：``O(p²q + p³)`` 而非反复构造
    加权拟合对象，网格搜索因此可控。返回 RSS、dof、系数与 SSy（以 ``y`` 自身能量计）。
    """
    x = np.asarray(design, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64).ravel()
    n_cols = x.shape[1]
    if n_cols:
        beta, *_ = np.linalg.lstsq(x, target, rcond=None)
        resid = target - x @ beta
    else:
        beta = np.zeros(0)
        resid = target.copy()
    rss = float(resid @ resid)
    ssy = float(target @ target)
    return {
        "rss": rss,
        "dof": max(target.size - n_cols, 0),
        "ssy": ssy,
        "coef": np.asarray(beta, dtype=np.float64).reshape(-1),
        "resid": resid,
    }


def cosine_from_rss(rss: float, ssy: float) -> float:
    """``sqrt(max(0, 1 − RSS/SSy))``；SSy 很小时退回 NaN。"""
    if not math.isfinite(rss) or not math.isfinite(ssy) or ssy <= SSY_FLOOR:
        return float("nan")
    return math.sqrt(max(0.0, 1.0 - rss / ssy))


def radial_flat(gray: np.ndarray, center: tuple[float, float] | None = None) -> dict[str, Any]:
    """按半径分箱的径向剖面：描述环纹位置/宽度，不依赖对称模型假设。"""
    array = np.asarray(gray, dtype=np.float64)
    rows, cols = array.shape
    yc, xc = center if center is not None else ((rows - 1) / 2.0, (cols - 1) / 2.0)
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    radius = np.hypot(yy - yc, xx - xc)
    r_max = float(radius.max())
    bins = np.linspace(0.0, r_max, 16)
    profile = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (radius >= lo) & (radius < hi)
        profile.append(float(array[mask].mean()) if mask.any() else float("nan"))
    values = np.asarray([v for v in profile if math.isfinite(v)])
    return {
        "profile": profile,
        "peak_radius_frac": float(np.nanargmax(profile) / max(len(profile) - 1, 1)) if profile else float("nan"),
        "inner_outer_ratio": float(values[0] / values[-1]) if values.size and values[-1] != 0 else float("nan"),
    }


# --------------------------------------------------------------------------- #
# 模型与候选
# --------------------------------------------------------------------------- #
def blurreduce_column(template: np.ndarray, sigma: float) -> np.ndarray:
    """``−(I − K_σ)Y``：模糊的线性降维（保能量近似）。"""
    blurred = nm.blur_kernel_image(template, sigma)
    return -(np.asarray(template, dtype=np.float64) - blurred)


def aberration_columns(template: np.ndarray) -> dict[str, np.ndarray]:
    """像差列：离散拉普拉斯、混合导数、Smirnov 式组合（均与窗同形）。"""
    y = np.asarray(template, dtype=np.float64)
    dyy = np.zeros_like(y)
    dxx = np.zeros_like(y)
    if y.shape[0] > 2:
        dyy[1:-1, :] = y[2:, :] - 2.0 * y[1:-1, :] + y[:-2, :]
    if y.shape[1] > 2:
        dxx[:, 1:-1] = y[:, 2:] - 2.0 * y[:, 1:-1] + y[:, :-2]
    mixed = np.zeros_like(y)
    if y.shape[0] > 1 and y.shape[1] > 1:
        mixed[1:, 1:] = y[1:, 1:] - y[:-1, 1:] - y[1:, :-1] + y[:-1, :-1]
    lap = dyy + dxx
    # 相邻格上的二阶差分绝对值平均，作为位置相关的权重（Smirnov 式），移回原网格。
    wy = np.zeros_like(y)
    wx = np.zeros_like(y)
    if y.shape[0] > 1:
        wy[:-1, :] += 0.5 * np.abs(dyy[:-1, :])
        wy[1:, :] += 0.5 * np.abs(dyy[1:, :])
    if y.shape[1] > 1:
        wx[:, :-1] += 0.5 * np.abs(dxx[:, :-1])
        wx[:, 1:] += 0.5 * np.abs(dxx[:, 1:])
    smirnov = (wy * dyy) + (wx * dxx)
    return {"laplacian": lap, "mixed": mixed, "smirnov": smirnov}


def flat_top_model(shape: tuple[int, int], r_frac: float, mu: float, eta: float) -> np.ndarray:
    """对称平顶模型：``A = 1 − ½(1 + tanh((r−r0)/μ)) + η·cos(2π r/r0)``，窗中心归一。

    ``A`` 是**相对幅度模板**（各向同性，不含三角对称）：内区为平顶、到半径 r0
    处快速下落，外缘带墙抖动 η（环纹）。r0 = ``r_frac · 半宽 · FLATTOP_WINDOW_FRACTION``。
    """
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    yc, xc = (rows - 1) / 2.0, (cols - 1) / 2.0
    half = max(rows, cols) / 2.0
    radius = np.hypot(yy - yc, xx - xc)
    r0 = max(r_frac * half * FLATTOP_WINDOW_FRACTION, 1e-6)
    width = max(float(mu), 1e-6)
    shape_amp = 1.0 - 0.5 * (1.0 + np.tanh((radius - r0) / width))
    if eta:
        shape_amp = shape_amp + eta * np.cos(2.0 * np.pi * radius / r0)
    return shape_amp


def candidate_design(
    template: np.ndarray,
    sigma: float | None = None,
    aberration: tuple[str, ...] = (),
) -> np.ndarray:
    """常数 + 模糊降维(+像差列)；``σ`` 与像差集在网格上预先给定。"""
    flat = np.asarray(template, dtype=np.float64).ravel()
    shape = np.asarray(template, dtype=np.float64).shape
    columns = [np.ones(flat.size), flat]
    if sigma is not None:
        columns.append(blurreduce_column(template, sigma).ravel())
    if aberration:
        aberr = aberration_columns(np.asarray(template, dtype=np.float64).reshape(shape))
        for term in aberration:
            columns.append(aberr[term].ravel())
    return np.column_stack(columns)


def fit_template(
    y: np.ndarray, template: np.ndarray
) -> dict[str, Any]:
    """T0/T1/T2 的三个模板模型（σ 以 RSS 选，改善需超过 ``GAIN_EPS``）。"""
    target = np.asarray(y, dtype=np.float64).ravel()
    t0 = ls_coefficients(target, candidate_design(template))
    per_sigma: dict[str, float] = {}
    for sigma in SIGMA_GRID:
        per_sigma[f"sigma_{sigma:g}"] = float(ls_coefficients(target, candidate_design(template, sigma))["rss"])
    base = t0["rss"]
    names = list(per_sigma)
    best_name = min(names, key=lambda n: per_sigma[n]) if names else None
    improvement = (base - per_sigma[best_name]) / base if best_name and base > 0 else float("nan")
    selected_sigma = float(best_name.split("_", 1)[1]) if best_name and improvement >= GAIN_EPS else None
    t1 = ls_coefficients(target, candidate_design(template, selected_sigma)) if selected_sigma else t0
    t2 = ls_coefficients(target, candidate_design(template, selected_sigma, ABERRATION_TERMS)) if selected_sigma else t1
    return {
        "target_ssy": t0["ssy"],
        "T0": _pack_fit(t0),
        "T1": {**_pack_fit(t1), "sigma": selected_sigma, "improvement": improvement, "per_sigma": per_sigma},
        "T2": _pack_fit(t2),
        "f_T0_T1": f_test(t0["rss"], t0["dof"], t1["rss"], t1["dof"]),
        "f_T1_T2": f_test(t1["rss"], t1["dof"], t2["rss"], t2["dof"]),
    }


def fit_flat_top(y: np.ndarray, template: np.ndarray) -> dict[str, Any]:
    """M0 平顶：固定网格上选 (r_frac, μ, η)。

    平顶与模板 ``Y`` 形状高度相关（都近似圆对称），故先对 ``Y`` 正交化再把常数
    与平顶列入设计：增益解释的是「模板之外的径向结构」，不与 T0 的 β 争同一能量。
    """
    target = np.asarray(y, dtype=np.float64).ravel()
    center = np.asarray(template, dtype=np.float64).shape
    y_axis = np.asarray(template, dtype=np.float64).ravel()
    y_axis = y_axis - float(np.mean(y_axis))
    norm = float(y_axis @ y_axis)
    best: dict[str, Any] | None = None
    for r_frac, mu, eta in itertools.product(FLATTOP_R_FRAC, FLATTOP_MU, FLATTOP_ETA):
        shape = flat_top_model(center, r_frac, mu, eta).ravel()
        shape = shape - float(np.mean(shape))
        if norm > 0.0:
            shape = shape - (shape @ y_axis / norm) * y_axis
        if float(np.var(shape)) <= 0.0:
            continue
        design = np.column_stack([np.ones(shape.size), shape])
        fit = ls_coefficients(target, design)
        if best is None or fit["rss"] < best["fit"]["rss"]:
            best = {"params": {"r_frac": r_frac, "mu": mu, "eta": eta}, "fit": fit}
    if best is None:
        return {"available": False}
    fit = best["fit"]
    return {
        "available": True,
        "params": best["params"],
        "coef_gain": float(fit["coef"][1]),
        "rss": float(fit["rss"]),
        "dof": int(fit["dof"]),
        "cosine": cosine_from_rss(fit["rss"], fit["ssy"]),
    }


def _pack_fit(fit: dict[str, Any]) -> dict[str, Any]:
    return {
        "rss": float(fit["rss"]),
        "dof": int(fit["dof"]),
        "cosine": cosine_from_rss(fit["rss"], fit["ssy"]),
        "coef": [float(c) for c in fit["coef"]],
    }


# --------------------------------------------------------------------------- #
# ABBA 漂移矩的残余共模
# --------------------------------------------------------------------------- #
def abba_residual_profile(probes_rows: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """未容纳 ABBA 漂移矩（M0、M1）在观测差分里的取值。

    只报告 ``c_b`` 在 M0/M1 上的**取值**（未归一），用于检查「已容纳通道是否确实
    被消去」：M0/M1 接近 0 表示消去干净。不计算能量占比——观测差分里的模板同形
    能量已由模板模型解释，占比口径与本函数「只报矩」的语义不符，故不在此报告。
    """
    steps = sorted(probes_rows)
    basis = nm.abba_nuisance_basis(
        [frame_times(probes_rows[s]) for s in steps], maximum_order=NUISANCE_ORDER
    )
    moments = np.array([basis["M0"], basis["M1"]], dtype=np.float64)
    if not np.any(np.abs(moments) > 0.0):
        return {"M0": float("nan"), "M1": float("nan")}
    return {"M0": float(basis["M0"]), "M1": float(basis["M1"])}


# --------------------------------------------------------------------------- #
# 单运行读取
# --------------------------------------------------------------------------- #
def probe_diff_and_variance(probes: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """四探针 → ABBA 差分与差分方差（冻结口径：两 + 两 − 均值）。"""
    signs = [1.0, -1.0, -1.0, 1.0]
    plus = np.mean([p.mean for p, s in zip(probes, signs) if s > 0], axis=0)
    minus = np.mean([p.mean for p, s in zip(probes, signs) if s < 0], axis=0)
    diff = plus - minus
    variance = np.mean([p.var_of_mean for p in probes], axis=0)
    return diff, variance


def analyse_amp(
    run_dir: Path,
    template: np.ndarray,
    blocks: dict[int, dict[str, Any]],
    origin: tuple[int, int],
    crop: int,
    full_scale: float,
) -> dict[str, Any]:
    """同一方向×幅值：逐块拟合模板模型/平顶模型 + 留一块交叉验证。"""
    per_block: dict[str, Any] = {}
    for block in sorted(blocks):
        probes_rows = blocks[block]
        steps = sorted(probes_rows)
        probes = [
            FROZEN.load_probe(run_dir, probes_rows[s], origin, crop, None, full_scale) for s in steps
        ]
        diff, variance = probe_diff_and_variance(probes)
        y = diff.ravel() - float(np.mean(diff))
        fit = fit_template(y, template)
        fit["flat_top"] = fit_flat_top(y, template)
        fit["abba_residual"] = abba_residual_profile(probes_rows)
        fit["noise_rms"] = float(np.sqrt(np.mean(variance)))
        fit["diff_rms"] = float(np.sqrt(np.mean(diff**2)))
        per_block[str(block)] = fit
    cv = cross_validate(per_block, template)
    return {"blocks": per_block, "cross_validation": cv}


def cross_validate(per_block: dict[str, Any], template: np.ndarray) -> dict[str, Any]:
    """留一块：余块定 σ（共享形状），留出块看 T0/T1 余弦与增益。"""
    blocks = sorted(per_block)
    if len(blocks) < MIN_BLOCKS_FOR_CV:
        return {"available": False, "blocks": len(blocks)}
    rows = []
    for held in blocks:
        train = [b for b in blocks if b != held]
        sigma_totals: dict[str, float] = {}
        for name in per_block[train[0]]["T1"]["per_sigma"]:
            sigma_totals[name] = float(sum(per_block[b]["T1"]["per_sigma"][name] for b in train))
        base_rss = float(sum(per_block[b]["T0"]["rss"] for b in train))
        best_name = min(sigma_totals, key=lambda n: sigma_totals[n])
        improvement = (base_rss - sigma_totals[best_name]) / base_rss if base_rss > 0 else float("nan")
        chosen = float(best_name.split("_", 1)[1]) if improvement >= GAIN_EPS else None
        held_data = per_block[held]
        rows.append(
            {
                "held_block": int(held),
                "train_sigma": chosen,
                "train_beta": float(np.median([per_block[b]["T0"]["coef"][1] for b in train])),
                "held_beta_T0": float(held_data["T0"]["coef"][1]),
                "held_cosine_T0": float(held_data["T0"]["cosine"]),
                "held_cosine_T1": float(held_data["T1"]["cosine"]),
                "held_gain_T1": float(held_data["T1"]["coef"][1]),
                "held_cosine_flat_top": float(held_data["flat_top"].get("cosine", float("nan"))),
            }
        )
    cos0 = [r["held_cosine_T0"] for r in rows if math.isfinite(r["held_cosine_T0"])]
    cos1 = [r["held_cosine_T1"] for r in rows if math.isfinite(r["held_cosine_T1"])]
    return {
        "available": True,
        "blocks": len(blocks),
        "rows": rows,
        "held_cosine_T0_median": float(np.median(cos0)) if cos0 else float("nan"),
        "held_cosine_T1_median": float(np.median(cos1)) if cos1 else float("nan"),
        "frac_held_cosine_T1_ge_gate": float(np.mean([c >= GATE_COSINE for c in cos1])) if cos1 else float("nan"),
        "basins": _basin_sigmas([r["train_sigma"] for r in rows]),
        "template_rms": float(np.sqrt(np.mean(np.asarray(template, dtype=np.float64) ** 2))),
    }


def _basin_sigmas(values: list[float | None]) -> dict[str, Any]:
    """留一选出的 σ 是否一致：「1 个盆地」表示余块总能给同一个 σ。"""
    keys = ["none" if v is None else f"{v:g}" for v in values]
    counts: dict[str, int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return {"sigma_counts": counts, "consistent": len(counts) <= 1}


# --------------------------------------------------------------------------- #
# 单运行分析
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
    """一个运行：逐方向×幅值×块拟合四个候选 + 留一块 + 逐方向模板形状量。"""
    design, predicted, design_amp = FROZEN.load_design(design_path)
    predicted = FROZEN.downsample_predicted(predicted, template_downsample, "mean")
    design_amp_by_name = {name: float(value) for name, value in design_amp.items()}
    rows = FROZEN.load_manifest(run_dir)
    physical_gray, physical_gray_source = FROZEN.resolve_slm_physical_two_pi_gray(run_dir, rows)
    encoding = FROZEN.build_encoding_context(design, physical_gray, physical_gray_source)
    full_scale_value, full_scale_source = FROZEN.resolve_full_scale(run_dir, full_scale)

    cells: dict[tuple[str, float, int], dict[int, dict[str, Any]]] = {}
    for row in rows:
        parsed = FROZEN.parse_label(str(row.get("label", "")))
        if parsed is None:
            continue
        key = (str(parsed["name"]), float(parsed["amp"]), int(parsed["block"]))
        cells.setdefault(key, {})[int(parsed["step"])] = row

    summary: dict[str, Any] = {}
    for (name, amp, block), probes_rows in sorted(cells.items()):
        if len(probes_rows) != 4:
            logger.warning(f"{label}: 跳过不完整块 {(name, amp, block)}（{len(probes_rows)} 段）")
            continue
        summary.setdefault(name, {"template_amp": amp, "blocks": {}})["blocks"].setdefault(
            f"{amp:.3f}", {}
        )[int(block)] = probes_rows

    out_directions: dict[str, Any] = {}
    for name, payload in sorted(summary.items()):
        base_amp = float(payload["template_amp"])
        template0 = np.asarray(predicted[name], dtype=np.float64) * (1.0 / design_amp_by_name[name]) * float(
            encoding.factor(name, base_amp)
        )
        entry: dict[str, Any] = {
            "crop": crop,
            "template_second_difference_rms_per_amp": _second_difference_rms(template0),
            "template_radial": radial_flat(template0),
            "amps": {},
        }
        for amp_key, blocks in sorted(payload["blocks"].items()):
            amp = float(amp_key)
            template = np.asarray(predicted[name], dtype=np.float64) * (amp / design_amp_by_name[name]) * float(
                encoding.factor(name, amp)
            )
            entry["amps"][amp_key] = analyse_amp(
                run_dir, template, blocks, origin, crop, full_scale_value
            )
        out_directions[name] = entry

    return {
        "label": label,
        "run": str(run_dir),
        "origin_xy": list(origin),
        "crop": crop,
        "template_downsample": template_downsample,
        "full_scale": full_scale_value,
        "full_scale_source": full_scale_source,
        "physical_two_pi_gray": physical_gray,
        "physical_two_pi_gray_source": physical_gray_source,
        "nuisance_order": NUISANCE_ORDER,
        "directions": out_directions,
    }


def _second_difference_rms(image: np.ndarray) -> float:
    array = np.asarray(image, dtype=np.float64)
    if array.shape[0] < 3 or array.shape[1] < 3:
        return float("nan")
    dyy = array[2:, 1:-1] - 2.0 * array[1:-1, 1:-1] + array[:-2, 1:-1]
    dxx = array[1:-1, 2:] - 2.0 * array[1:-1, 1:-1] + array[1:-1, :-2]
    return float(np.sqrt(np.mean(dyy**2 + dxx**2)))


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def render_markdown(result: dict[str, Any]) -> str:
    """渲染为中文 Markdown：阅读视图，证据仍以 ``direction_refit.json`` 为准。"""
    lines = [
        "# E2/E3 前向模型方向响应重拟合：离线原型结果（diagnostic_only）",
        "",
        f"**生成**：{result['generated_at']}　**schema**：`{SCHEMA}`",
        "",
        f"候选与固定网格：σ∈{result['sigma_grid']} px（{result['sigma_rule']}）；"
        f"判据引用冻结值 cos≥{GATE_COSINE}、β∈[{GATE_BETA[0]},{GATE_BETA[1]}]；**不用于放行**。",
        "",
    ]
    for run in result["runs"]:
        lines += [
            f"## {run['label']}",
            "",
            f"- 窗口 `origin={run['origin_xy']}` `crop={run['crop']}` `downsample={run['template_downsample']}`",
            f"- 物理 2π 灰度 `{run['physical_two_pi_gray']}`（{run['physical_two_pi_gray_source']}）",
            "",
            "| 方向 | 幅值 | 块 | T0 余弦 | T0 增益 | T1 σ | T1 余弦 | T2 余弦 | 平顶余弦 | F(T0→T1) | F(T1→T2) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, payload in run["directions"].items():
            for amp_key, amp_payload in payload["amps"].items():
                for block, fit in amp_payload["blocks"].items():
                    t1 = fit["T1"]
                    f01 = fit["f_T0_T1"]
                    f12 = fit["f_T1_T2"]
                    sigma = "—" if t1["sigma"] is None else f"{t1['sigma']:g}"
                    lines.append(
                        "| {n} | {a} | {b} | {c0:.3f} | {g0:.3f} | {s} | {c1:.3f} | {c2:.3f} | {cf} | {f01} | {f12} |".format(
                            n=name, a=amp_key, b=block,
                            c0=fit["T0"]["cosine"], g0=fit["T0"]["coef"][1], s=sigma,
                            c1=t1["cosine"], c2=fit["T2"]["cosine"],
                            cf=f"{fit['flat_top'].get('cosine'):.3f}" if fit["flat_top"].get("available") else "—",
                            f01=f"{f01['F']:.1f}" if math.isfinite(f01["F"]) else "—",
                            f12=f"{f12['F']:.1f}" if math.isfinite(f12["F"]) else "—",
                        )
                    )
        lines += ["", "### 留一块交叉验证（余块定 σ，留出块看形状迁移）", ""]
        lines += ["| 方向 | 幅值 | 留出块 | 余块 σ | 余块 β | 留出 β(T0) | 留出 cos(T0) | 留出 cos(T1) | 留出 cos(平顶) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, payload in run["directions"].items():
            for amp_key, amp_payload in payload["amps"].items():
                cv = amp_payload["cross_validation"]
                if not cv.get("available"):
                    lines.append(f"| {name} | {amp_key} | — | — | — | — | — | — | — |")
                    continue
                for row in cv["rows"]:
                    lines.append(
                        f"| {name} | {amp_key} | {row['held_block']} | {row['train_sigma']} | "
                        f"{row['train_beta']:.3f} | {row['held_beta_T0']:.3f} | "
                        f"{row['held_cosine_T0']:.3f} | {row['held_cosine_T1']:.3f} | "
                        f"{row['held_cosine_flat_top']:.3f} |"
                    )
                basin = cv["basins"]
                lines.append(
                    f"| {name} | {amp_key} | **中位** | {basin['sigma_counts']} | — | — | "
                    f"{cv['held_cosine_T0_median']:.3f} | {cv['held_cosine_T1_median']:.3f} | "
                    f"T1 达门槛比例 {cv['frac_held_cosine_T1_ge_gate']:.2f} |"
                )
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """CLI：run8（主）、run7（可选）、design 与 out-dir。"""
    parser = argparse.ArgumentParser(description="E2/E3 方向响应离线重拟合原型")
    parser.add_argument("--run8", type=Path, default=None)
    parser.add_argument("--run7", type=Path, default=None)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--run8-origin", nargs=2, type=int, default=(582, 520))
    parser.add_argument("--run8-crop", type=int, default=64)
    parser.add_argument("--run8-template-downsample", type=int, default=2)
    parser.add_argument("--run7-origin", nargs=2, type=int, default=None)
    parser.add_argument("--run7-crop", type=int, default=None)
    parser.add_argument("--run7-template-downsample", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("data/analysis/direction_refit_20261208"))
    return parser.parse_args(argv)


def _write_outputs(out_dir: Path, result: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "direction_refit.json").write_text(
        json.dumps(jsonable(result), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "direction_refit.md").write_text(render_markdown(result), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """入口：逐运行分析 → 落盘 JSON/MD，返回退出码。"""
    args = parse_args(argv)
    design = json.loads(args.design.read_text(encoding="utf-8"))
    run7_origin = tuple(args.run7_origin) if args.run7_origin else tuple(design["crop_origin_xy"])
    run7_crop = int(args.run7_crop if args.run7_crop is not None else design.get("crop", 128))
    runs: list[dict[str, Any]] = []
    if args.run8 is not None:
        logger.info(f"run8: {args.run8}")
        runs.append(
            analyse_run(
                args.run8, args.design,
                origin=(int(args.run8_origin[0]), int(args.run8_origin[1])),
                crop=int(args.run8_crop),
                template_downsample=int(args.run8_template_downsample),
                full_scale=None, label="run8_halfres",
            )
        )
    if args.run7 is not None:
        logger.info(f"run7: {args.run7}")
        runs.append(
            analyse_run(
                args.run7, args.design,
                origin=(int(run7_origin[0]), int(run7_origin[1])),
                crop=int(run7_crop),
                template_downsample=int(args.run7_template_downsample),
                full_scale=None, label="run7_fullres",
            )
        )
    result = {
        "schema": SCHEMA,
        "generated_at": _utc_now(),
        "status": "diagnostic_only",
        "gate_note": "不改冻结判据、不用于放行；候选与 σ 网格运行前固定",
        "gate_cosine": GATE_COSINE,
        "gate_beta": list(GATE_BETA),
        "gain_eps": GAIN_EPS,
        "sigma_grid": list(SIGMA_GRID),
        "sigma_rule": f"RSS 改善 >= {GAIN_EPS} 才采用，否则 sigma=None",
        "runs": runs,
    }
    _write_outputs(args.out_dir, result)
    logger.info(f"已写出: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())