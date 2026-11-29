"""零相位参考帧补采后的离线重判（2026-11-27）。

输入是 ``scripts/slm/zero_phase_recapture_20261127.py`` 产出的补采目录，模型固定为
``data/debug/model_refit_20261127/fit_full_2/frozen_parameters.json``（不改、不再
拟合）。按 ``zero_phase_exposure_diag_20261127.json`` 的
``verdict.recapture_plan.criterion`` 重判判据 1：

* burst 速率 = 每帧 61 px 框内峰值（框外背景扣除）/ 该帧曝光，取组内中位数；
* 用**相邻 anchor**（ramp_x_64_1，位于 61 px 框外、采样本窗内）的实测/预测速率比
  作为同时刻光强因子 L，把固定模型的零相位速率折算到当前光强；
* 判据 1 残差 = (模型零相位速率 × L) / burst 速率 − 1，要求 |残差| ≤ 20%；
* 3 组 burst 的归一化残差离散 ≤ 10%；
* 曝光回读一致性：逐帧 |回读 − 冻结值| ≤ 0.5 µs。

锚帧模型预测有两种模式，由 ``--anchor-phase`` 选择：

* ``displayed``（默认）：用补采 npz 落盘的 ``model_phase`` 按面板 pitch 展开成
  ``grid_size`` 网格（与 ``panel_phase`` 的 ``_resampled_phase`` 交叉校验），即
  硬件实际显示的 128 控制网格 15 px 台阶；
* ``ideal``：640 网格上的理想连续 ``2πx/64``（2026-11-27 之前的判据写法）。

两种模式的模型锚帧速率不同（约 26290.7 vs 31375.0 counts/ms）。2026-11-27 的审计
（``scripts/slm/audit_anchor_normalization_20261127.py``）确认显示相位才是硬件实际
命令，``ideal`` 会让 L 系统性偏低约 16.2%，因此默认 ``displayed``；``ideal`` 保留
用于对照复现。

判据 1 残差与数据质量分开记录：``verify_light`` 首检与末检差 >10%、首检后相邻差
>10%、或任一 burst 内帧间离散 >10% 时，总判定写 ``INCONCLUSIVE``，不写 ``FAIL``；
criterion 1 的 PASS/FAIL 仍单独给出。

计算路径与 ``diagnose_zero_phase_exposure_20261127.py`` /
``validate_b_model_refit_20261127.py`` 一致：61 px 框、框外中位数背景、
``count_rate`` 的 counts/ms；采样窗沿用参考数据集 ``reference_start`` 的 spot_xy
（模型是在那套相机坐标上冻结的，补采必须保持同一光路，窗口不跟新帧漂移）。

``--self-check`` 用既有 22 样本复现已知数值（+44.10% / +6.29%、按峰值速率归一后
+6.31%），并复现 ``displayed`` / ``ideal`` 两种锚帧模型速率与旧会话 L；它**不把
现有数据当新 burst 判据**，也不写判据 JSON。无新数据时这是唯一可离线跑的路径。

输出默认写到
``data/debug/model_refit_20261127/zero_phase_judgement_20261127_displayed.json``，
不覆盖 2026-11-27 的原始判据 JSON（保留证据链）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BURST_DIR = (
    REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "zero_phase_recapture_1"
)
DEFAULT_FIT = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "fit_full_2"
DEFAULT_REFERENCE_DATASET = (
    REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "short_chain_1_fit"
)
DEFAULT_BASELINE = (
    REPO_ROOT
    / "data"
    / "debug"
    / "model_refit_20261127"
    / "b_validation_20261127_fit2.json"
)
DEFAULT_OUT = (
    REPO_ROOT
    / "data"
    / "debug"
    / "model_refit_20261127"
    / "zero_phase_judgement_retry_20261127.json"
)
DEFAULT_AUDIT = (
    REPO_ROOT
    / "data"
    / "debug"
    / "model_refit_20261127"
    / "anchor_normalization_audit_20261127.json"
)
DEFAULT_ANCHOR_PHASE = "displayed"
ANCHOR_PHASE_MODES = ("displayed", "ideal")
LIGHT_STABILITY_TOL = 0.10

SCHEMA = "ao_shaping.model_refit.zero_phase_judgement/1"
SIDE = 61
SPAN = 160
LAYOUT_ROWS = 1200
LAYOUT_COLS = 1920
ANCHOR_PERIOD = 64
ANCHOR_AXIS = "x"
ANCHOR_AXES = ("x", "y")
ANCHOR_AGREEMENT_TOL = 0.05
LIGHT_WARMUP_RATIO = 1.15
LIGHT_WARMUP_MIN_READINGS = 4
CRITERION1_TOL = 0.20
DISPERSION_TOL = 0.10
EXPOSURE_READBACK_TOL_MS = 0.0005
NEAR_SATURATION = 0.90
FULL_SCALE_EXPECTED = 4095.0
SPOT_OFFSET_WARN_PX = 10.0  # 零级质心相对参考数据集的偏移告警线（采样窗仍是旧的）
SELF_CHECK_TOL = 0.001
EPS = 1e-12
# 2026-11-27 审计（anchor_normalization_audit_20261127.json）的既有数值，只用于
# --self-check 复现；两种锚帧相位模式的模型速率与旧会话 L 必须同时可复现。
EXPECTED_ANCHOR_RATE_BY_MODE = {"displayed": 26290.718952, "ideal": 31374.970421}
EXPECTED_OLD_ANCHOR_L_BY_MODE = {
    "displayed": 0.6523214534830597,
    "ideal": 0.5466140611437831,
}
SELF_CHECK_RATE_REL_TOL = 1e-3


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _box(side: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    half = int(round(float(side))) // 2
    cy, cx = shape[0] // 2, shape[1] // 2
    return cx - half, cy - half, cx + half + 1, cy + half + 1


def _bgsub(window: np.ndarray, side: int) -> dict[str, Any]:
    """采样窗内框外中位数作背景，再 clip 非负（与 A 线/验证脚本同阈值）。"""
    x0, y0, x1, y1 = _box(side, (int(window.shape[0]), int(window.shape[1])))
    mask = np.ones(window.shape, dtype=bool)
    mask[y0:y1, x0:x1] = False
    background = float(np.median(window[mask])) if mask.any() else float(np.median(window))
    return {
        "background_counts": background,
        "bgsub": np.clip(window - background, 0.0, None),
        "box": (x0, y0, x1, y1),
    }


def _peak_in_box(bg: dict[str, Any]) -> float:
    x0, y0, x1, y1 = bg["box"]
    return float(bg["bgsub"][y0:y1, x0:x1].max())


def _peak_in_window(bg: dict[str, Any]) -> float:
    return float(bg["bgsub"].max())


def _resampled_phase(payload: Any, size: int) -> np.ndarray:
    """与 ``fit.load_dataset`` / 验证脚本相同的相位读取路径。"""
    model_phase = np.asarray(payload["model_phase"])
    if model_phase.shape == (size, size) and (
        "panel_gray" in payload or "panel_phase" not in payload
    ):
        return np.asarray(model_phase, dtype=np.float32)
    panel = np.zeros((LAYOUT_ROWS, LAYOUT_COLS), dtype=np.float32)
    panel[:LAYOUT_ROWS] = np.asarray(payload["panel_phase"], dtype=np.float32)
    gy, gx = np.mgrid[:size, :size] * (LAYOUT_COLS / size)
    from scipy.ndimage import map_coordinates

    return np.asarray(map_coordinates(panel, [gy, gx], order=1), dtype=np.float32)


def _displayed_phase(payload: Any, size: int) -> np.ndarray:
    """把落盘的 128 控制网格按面板 pitch 展开成 ``size`` 网格（硬件实际显示）。

    ``model_phase`` 是 SLM 接收的控制网格，面板按 ``1920 // cells`` 像素块重复；
    在 ``size`` 网格上每个控制单元占 ``size // cells`` 个采样。
    """
    model_phase = np.asarray(payload["model_phase"])
    cells = int(model_phase.shape[0])
    if model_phase.shape == (size, size):
        return np.asarray(model_phase, dtype=np.float32)
    if model_phase.shape != (cells, cells) or size % cells:
        raise ValueError(
            f"model_phase 形状 {model_phase.shape} 与 grid_size={size} 不匹配"
        )
    factor = size // cells
    return np.float32(np.repeat(np.repeat(model_phase, factor, 0), factor, 1))


def _anchor_model_phase(
    dataset: Path,
    rows: list[dict[str, Any]],
    size: int,
    mode: str,
    axis: str = "x",
) -> np.ndarray:
    """锚帧模型输入相位：``displayed`` 用实际显示台阶，``ideal`` 用连续 ramp。

    ``axis`` 只影响 ``ideal``：y 锚帧必须用 ``2π·y/64``，不能沿用 x ramp。
    ``displayed`` 直接从该组锚帧落盘的 ``model_phase`` 重建，与轴无关。
    """
    if axis not in ANCHOR_AXES:
        raise ValueError(f"未知锚帧轴: {axis}")
    if mode == "ideal":
        return _ideal_axis_grid(size, axis)
    if mode != "displayed":
        raise ValueError(f"未知 anchor phase 模式: {mode}")
    reference: np.ndarray | None = None
    for row in rows:
        payload = np.load(dataset / row["file"])
        try:
            display = _displayed_phase(payload, size)
            if "panel_phase" in payload:
                # 交叉校验：面板落盘的 panel_phase 必须就是 model_phase 的 pitch 铺开
                # （to_panel 的 repeat(grid, 15)[:1200]），否则显示相位重建不可信。
                model_phase = np.asarray(payload["model_phase"])
                pitch = LAYOUT_COLS // int(model_phase.shape[1])
                panel = np.asarray(payload["panel_phase"])[:LAYOUT_ROWS]
                expected = np.repeat(np.repeat(model_phase, pitch, 0), pitch, 1)[
                    :LAYOUT_ROWS
                ]
                shift = np.abs(
                    np.angle(
                        np.exp(
                            1j
                            * (
                                panel.astype(np.float64)
                                - expected.astype(np.float64)
                            )
                        )
                    )
                )
                if float(shift.max()) > 1e-3:
                    raise ValueError(
                        f"锚帧 {row.get('label')} 的 panel_phase 与 model_phase "
                        f"铺开不一致：max {float(shift.max()):.3e} rad"
                    )
        finally:
            payload.close()
        if reference is None:
            reference = display
        elif not np.allclose(reference, display, atol=1e-6, rtol=0.0):
            raise ValueError(f"锚帧 {row.get('label')} 的相位与首个锚帧不同")
    if reference is None:
        raise ValueError("没有可用的 anchor 行")
    return reference


def _predict(
    model: FrozenDefocusForward, phase: np.ndarray, exposure_ms: float
) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(phase, dtype=np.float32)[None])
    with torch.no_grad():
        out = model.predict(tensor, exposure_ms=float(exposure_ms))
    return np.asarray(out.detach().cpu().numpy()[0], dtype=np.float64)


def _sample_window(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.asarray(
        frame[xy[..., 1].astype(int), xy[..., 0].astype(int)], dtype=np.float64
    )


def _geometric_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(
        np.exp(np.mean(np.log(np.maximum(np.asarray(values, dtype=np.float64), EPS))))
    )


def _ideal_axis_grid(size: int, axis: str = "x") -> np.ndarray:
    """理想连续 ramp：``2π·x/64``（axis=x）或 ``2π·y/64``（axis=y）。"""
    yy, xx = np.mgrid[:size, :size] * (1920 / size)
    coord = xx if axis == "x" else yy
    return np.float32(2 * np.pi * coord / ANCHOR_PERIOD)


def _anchor_grid(size: int) -> np.ndarray:
    """补采脚本同一相位：``ramp_x_64_1``。"""
    return _ideal_axis_grid(size, "x")


def _zero_grid(size: int) -> np.ndarray:
    return np.zeros((size, size), np.float32)


def _reference_window(dataset: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """从参考数据集 ``reference_start`` 的 spot_xy 重建固定采样本窗。"""
    rows = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    reference = next(
        (row for row in rows if row.get("label") == "reference_start"), None
    )
    if reference is None:
        raise ValueError(f"{dataset} 缺少 reference_start，无法定位模型采样窗")
    centre = np.asarray(reference["spot_xy"], dtype=float)
    yy, xx = np.mgrid[-SPAN : SPAN + 1 : 2, -SPAN : SPAN + 1 : 2]
    xy = np.stack((xx + round(float(centre[0])), yy + round(float(centre[1]))), axis=-1)
    return xy, reference


def _row_measurement(
    dataset: Path, row: dict[str, Any], xy: np.ndarray, size: int, *, full_window: bool
) -> dict[str, Any]:
    payload = np.load(dataset / row["file"])
    try:
        raw = np.asarray(payload["raw_frames"], dtype=np.float32)
        phase = _resampled_phase(payload, size)
    finally:
        payload.close()
    exposure = float(row["exposure_ms"])
    per_frame = []
    for frame in raw:
        window = _sample_window(np.asarray(frame, dtype=np.float64), xy)
        bg = _bgsub(window, SIDE)
        peak = _peak_in_window(bg) if full_window else _peak_in_box(bg)
        per_frame.append(peak / exposure)
    mean_window = _sample_window(np.asarray(raw, dtype=np.float64).mean(0), xy)
    mean_bg = _bgsub(mean_window, SIDE)
    mean_peak = (
        _peak_in_window(mean_bg) if full_window else _peak_in_box(mean_bg)
    )
    reads = row.get("frames") or []
    readback = [
        float(item["exposure_ms"]) for item in reads if item.get("exposure_ms") is not None
    ]
    return {
        "file": row["file"],
        "label": row.get("label"),
        "kind": row.get("kind"),
        "burst": row.get("burst"),
        "side": row.get("side"),
        "exposure_ms": exposure,
        "frame_count": int(raw.shape[0]),
        "frame_rates_counts_per_ms": per_frame,
        "median_rate_counts_per_ms": float(np.median(per_frame)),
        "mean_frame_rate_counts_per_ms": float(mean_peak / exposure),
        "mean_frame_peak_counts": float(mean_window.max()),
        "mean_frame_peak_rate_counts_per_ms": float(mean_window.max() / exposure),
        "per_frame_spread_ratio": (
            float(max(per_frame) / min(per_frame)) if min(per_frame) > 0 else None
        ),
        "exposure_readback_ms": readback,
        "exposure_readback_max_abs_dev_ms": (
            max(abs(value - exposure) for value in readback) if readback else None
        ),
        "phase": phase,
        "frame_max_counts": float(np.max(raw)),
        "peak_fraction_full_scale": float(np.max(raw)) / FULL_SCALE_EXPECTED,
    }


def _model_rates(
    model: FrozenDefocusForward,
    phase: np.ndarray,
    exposure_ms: float,
) -> dict[str, float]:
    """模型出值即 counts/ms 速率（采样本窗形状），counts = 速率 × 曝光。

    ``predict(..., exposure_ms=...)`` 的返回值是速率：诊断/验证脚本都写作
    ``_predict(...) * exposure`` 才得到 counts（来源：
    ``bias_counts / exposure_ms`` 项，见 ``FrozenDefocusForward.predict``）。
    """
    predicted = _predict(model, phase, exposure_ms)
    bg = _bgsub(predicted, SIDE)
    peak_box_rate = _peak_in_box(bg)
    peak_window_rate = _peak_in_window(bg)
    return {
        "peak_in_box_rate_counts_per_ms": peak_box_rate,
        "peak_in_window_rate_counts_per_ms": peak_window_rate,
        "peak_in_box_counts": peak_box_rate * exposure_ms,
        "peak_in_window_counts": peak_window_rate * exposure_ms,
    }


def _model_raw_peak(model: FrozenDefocusForward, phase: np.ndarray, exposure_ms: float) -> dict[str, float]:
    """模型未减背景的窗内峰值（与 validate/diagnose 的 raw 阈值逐位对齐）。"""
    rate = float(np.max(_predict(model, phase, exposure_ms)))
    return {"rate_counts_per_ms": rate, "counts": rate * exposure_ms}


def aggregate_burst_rates(rates: list[float]) -> dict[str, float]:
    """组内聚合：中位数作代表值，同时给出离散度供判定。"""
    values = np.asarray(rates, dtype=np.float64)
    median = float(np.median(values))
    return {
        "median": median,
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
        "spread_ratio": float(values.max() / values.min()) if values.min() > 0 else None,
        "relative_spread": (
            float((values.max() - values.min()) / median) if median > 0 else None
        ),
    }


def _light_check_series(burst_dir: Path) -> list[dict[str, Any]]:
    """按文件名顺序（脚本按 1..N 编号）读 verify_light 读数。

    第 1 个读数若是预热高点（读数 ≥4 且首值 / 后续中位数 >1.15），标记
    ``warmup_excluded=True``；原始序列与标记都写进 JSON，首末门改用第 2 个作起点。
    """
    series = []
    for path in sorted(Path(burst_dir).glob("light_check_*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        series.append(
            {
                "file": path.name,
                "t_utc": item.get("timestamp_utc"),
                "exposure_ms": item.get("exposure_ms"),
                "peak_counts": item.get("peak_counts"),
                "counts_per_ms": float(item["counts_per_ms"]),
                "warmup_excluded": False,
            }
        )
    return _mark_warmup(series)


def _mark_warmup(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """标记预热读数：读数 ≥4 且首值 / 后续中位数 >1.15 时只排除第 1 个。"""
    if len(series) >= LIGHT_WARMUP_MIN_READINGS:
        first = series[0]["counts_per_ms"]
        rest_median = float(np.median([item["counts_per_ms"] for item in series[1:]]))
        if rest_median > 0:
            ratio = first / rest_median
            series[0]["warmup_ratio_to_rest_median"] = ratio
            if ratio > LIGHT_WARMUP_RATIO:
                series[0]["warmup_excluded"] = True
    return series


def _effective_light_counts(series: list[dict[str, Any]]) -> list[float]:
    return [
        item["counts_per_ms"] for item in series if not item["warmup_excluded"]
    ]


def _anchor_agreement_gate(
    l_x: float | None, l_y: float | None
) -> dict[str, Any]:
    """双锚帧一致性门：``|L_x−L_y| / mean(L_x,L_y) ≤ 5%``。

    缺少任一轴时记 ``skipped``（旧数据只有一个锚相位），不阻断判定。
    """
    if l_x is None or l_y is None:
        return {
            "status": "skipped",
            "reason": "只有一个锚帧轴，无法做双锚帧一致性检查",
            "l_x": l_x,
            "l_y": l_y,
            "threshold": ANCHOR_AGREEMENT_TOL,
            "pass": True,
        }
    mean = 0.5 * (float(l_x) + float(l_y))
    gap = abs(float(l_x) - float(l_y)) / max(mean, EPS)
    return {
        "status": "checked",
        "l_x": float(l_x),
        "l_y": float(l_y),
        "relative_gap": float(gap),
        "threshold": ANCHOR_AGREEMENT_TOL,
        "pass": bool(gap <= ANCHOR_AGREEMENT_TOL),
    }


def _quality_gates(
    burst_dir: Path,
    burst_results: list[dict[str, Any]],
    *,
    exposure_pass: bool,
    near_saturation: bool,
    frames_ge_5: bool,
    anchor_agreement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """光强前置门：不达门只能 INCONCLUSIVE，不得判 FAIL。

    ``verify_light`` 预热读数排除后，首检与末检差 ≤10%；首检后相邻两次差 ≤10%；
    任一 burst 内帧间离散 ≤10%。曝光回读、近饱和、帧数也作为数据有效性门。
    双锚帧一致性（x/y 的 L 比差 ≤5%）同样计入；单锚相位数据记 skipped。
    """
    series = _light_check_series(burst_dir)
    counts = _effective_light_counts(series)
    warmup = [
        {
            "file": item["file"],
            "counts_per_ms": item["counts_per_ms"],
            "ratio_to_rest_median": item.get("warmup_ratio_to_rest_median"),
        }
        for item in series
        if item["warmup_excluded"]
    ]
    first_last = (
        float(counts[-1] / counts[0] - 1.0) if len(counts) >= 2 else None
    )
    if len(counts) >= 3:
        after_first_adjacent = max(
            abs(float(counts[index + 1] / counts[index] - 1.0))
            for index in range(1, len(counts) - 1)
        )
    else:
        after_first_adjacent = None
    intra = [
        float(item["zero_frames"]["relative_spread"] or 0.0)
        for item in burst_results
    ]
    intra_max = max(intra) if intra else None
    gates = {
        "verify_light_first_last": {
            "value": first_last,
            "threshold": LIGHT_STABILITY_TOL,
            "pass": bool(
                first_last is not None
                and abs(first_last) <= LIGHT_STABILITY_TOL
            ),
        },
        "verify_light_after_first_adjacent": {
            "value": after_first_adjacent,
            "threshold": LIGHT_STABILITY_TOL,
            "pass": bool(
                after_first_adjacent is None
                or after_first_adjacent <= LIGHT_STABILITY_TOL
            ),
        },
        "burst_intra_frame_spread": {
            "values": intra,
            "max": intra_max,
            "threshold": LIGHT_STABILITY_TOL,
            "pass": bool(
                intra_max is not None and intra_max <= LIGHT_STABILITY_TOL
            ),
        },
        "exposure_readback": {"pass": bool(exposure_pass)},
        "no_near_saturation": {"pass": not bool(near_saturation)},
        "frames_ge_5": {"pass": bool(frames_ge_5)},
        "anchor_x_y_agreement": anchor_agreement
        or _anchor_agreement_gate(None, None),
    }
    return {
        "verify_light_series": series,
        "effective_light_counts": counts,
        "warmup_excluded": warmup,
        "gates": gates,
        "pass": all(item["pass"] for item in gates.values()),
    }


def _anchor_factor(
    measurements: list[dict[str, Any]],
    model_rate: float,
    rate_key: str = "median_rate_counts_per_ms",
) -> tuple[float, list[float], list[float], list[float]]:
    """锚帧实测/模型速率比：pre/post 都在时取两者几何均值，否则取所有块。"""
    ratios = [
        float(measurement[rate_key]) / max(float(model_rate), EPS)
        for measurement in measurements
    ]
    pre = [
        ratio
        for measurement, ratio in zip(measurements, ratios, strict=True)
        if measurement["side"] == "pre"
    ]
    post = [
        ratio
        for measurement, ratio in zip(measurements, ratios, strict=True)
        if measurement["side"] == "post"
    ]
    factor = _geometric_mean(pre + post) if pre and post else _geometric_mean(ratios)
    return factor, ratios, pre, post


def _combine_axis_factors(factors: list[float]) -> float:
    """把 x/y 锚帧的 L 合成为一个 burst 光强因子（单轴时原值返回）。"""
    if not factors:
        return 0.0
    if len(factors) == 1:
        return float(factors[0])
    return _geometric_mean(list(factors))


def evaluate_bursts(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(4)
    burst_dir = Path(args.burst_dir)
    fit_dir = Path(args.fit)
    reference_dir = Path(args.reference_dataset)
    manifest_path = burst_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"找不到补采清单: {manifest_path}；先运行 zero_phase_recapture_20261127.py --execute"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    zero_rows = [row for row in manifest if row.get("kind") == "zero"]
    anchor_rows = [row for row in manifest if row.get("kind") == "anchor"]
    if not zero_rows:
        raise ValueError(f"{manifest_path} 没有 kind=zero 的 burst 行")
    if not anchor_rows:
        raise ValueError(f"{manifest_path} 没有 kind=anchor 的 ramp 锚帧行")

    params = load_frozen_parameters(fit_dir / "frozen_parameters.json")
    size = int(params.grid_size)
    xy, reference = _reference_window(reference_dir)
    model = FrozenDefocusForward(params, xy, device="cpu")

    exposures = [float(row["exposure_ms"]) for row in zero_rows + anchor_rows]
    exposure_spread = max(exposures) - min(exposures)
    exposure_consistent = exposure_spread <= EXPOSURE_READBACK_TOL_MS
    readback_dev = max(
        (
            float(item["exposure_ms"]) - float(row["exposure_ms"])
            for row in zero_rows + anchor_rows
            for item in (row.get("frames") or [])
            if item.get("exposure_ms") is not None
        ),
        default=0.0,
        key=abs,
    )

    zero_model = _model_rates(model, _zero_grid(size), exposures[0])
    anchor_phase_mode = str(getattr(args, "anchor_phase", DEFAULT_ANCHOR_PHASE))
    if anchor_phase_mode not in ANCHOR_PHASE_MODES:
        raise ValueError(
            f"anchor_phase 只能是 {ANCHOR_PHASE_MODES}，收到 {anchor_phase_mode}"
        )
    # 旧数据 manifest 的锚帧没有 axis 字段，一律视为 x；新数据按 axis 分 x/y。
    anchor_by_axis: dict[str, list[dict[str, Any]]] = {}
    for row in anchor_rows:
        axis = str(row.get("axis") or ANCHOR_AXIS)
        if axis not in ANCHOR_AXES:
            raise ValueError(f"未知锚帧 axis={axis}（label={row.get('label')}）")
        anchor_by_axis.setdefault(axis, []).append(row)
    anchor_phases = {
        axis: _anchor_model_phase(burst_dir, rows, size, anchor_phase_mode, axis)
        for axis, rows in anchor_by_axis.items()
    }
    anchor_models = {
        axis: _model_rates(model, phase, exposures[0])
        for axis, phase in anchor_phases.items()
    }
    # 两种模式都算一遍并写入 JSON：displayed 是本次判据，ideal 是 2026-11-27 之前
    # 的写法，用来保留对照，不需要再跑一次脚本才能复现。
    anchor_rate_by_axis_and_mode: dict[str, dict[str, float]] = {
        axis: {
            mode: float(
                _model_rates(
                    model,
                    _anchor_model_phase(burst_dir, rows, size, mode, axis),
                    exposures[0],
                )["peak_in_window_rate_counts_per_ms"]
            )
            for mode in ANCHOR_PHASE_MODES
        }
        for axis, rows in anchor_by_axis.items()
    }
    primary_axis = "x" if "x" in anchor_by_axis else sorted(anchor_by_axis)[0]
    anchor_model = anchor_models[primary_axis]
    anchor_rate_by_mode = anchor_rate_by_axis_and_mode[primary_axis]
    zero_model_raw = _model_raw_peak(model, _zero_grid(size), exposures[0])
    anchor_model_raw_by_axis = {
        axis: _model_raw_peak(model, phase, exposures[0])
        for axis, phase in anchor_phases.items()
    }
    anchor_model_raw = anchor_model_raw_by_axis[primary_axis]

    bursts = sorted({int(row["burst"]) for row in zero_rows})
    reference_centre = np.asarray(reference["spot_xy"], dtype=float)
    burst_results = []
    for burst in bursts:
        zero_group = [row for row in zero_rows if int(row["burst"]) == burst]
        anchor_group = [row for row in anchor_rows if int(row["burst"]) == burst]
        zero_spot_offsets = [
            float(np.linalg.norm(np.asarray(row["spot_xy"], dtype=float) - reference_centre))
            for row in zero_group
            if row.get("spot_xy") is not None
        ]
        zero_measurements = [
            _row_measurement(burst_dir, row, xy, size, full_window=False)
            for row in zero_group
        ]
        anchor_measurements_by_axis = {
            axis: [
                _row_measurement(burst_dir, row, xy, size, full_window=True)
                for row in anchor_group
                if str(row.get("axis") or ANCHOR_AXIS) == axis
            ]
            for axis in anchor_by_axis
        }
        # 兼容旧字段：anchor_measurements 仍按文件顺序列全部锚帧（含 x/y）。
        anchor_measurements = [
            measurement
            for axis in anchor_by_axis
            for measurement in anchor_measurements_by_axis[axis]
        ]
        pooled = [
            rate
            for measurement in zero_measurements
            for rate in measurement["frame_rates_counts_per_ms"]
        ]
        burst_rate = aggregate_burst_rates(pooled)
        factors_by_axis: dict[str, float] = {}
        ratios_by_axis: dict[str, list[float]] = {}
        pre_by_axis: dict[str, list[float]] = {}
        post_by_axis: dict[str, list[float]] = {}
        for axis, measurements_axis in anchor_measurements_by_axis.items():
            factor, ratios, pre, post = _anchor_factor(
                measurements_axis,
                anchor_models[axis]["peak_in_window_rate_counts_per_ms"],
            )
            factors_by_axis[axis] = factor
            ratios_by_axis[axis] = ratios
            pre_by_axis[axis] = pre
            post_by_axis[axis] = post
        light_factor = _combine_axis_factors(list(factors_by_axis.values()))
        anchor_ratios = [
            ratio for axis in factors_by_axis for ratio in ratios_by_axis[axis]
        ]
        light_factor_pre = _combine_axis_factors(
            [_geometric_mean(pre) for pre in pre_by_axis.values()]
        )
        light_factor_post = _combine_axis_factors(
            [_geometric_mean(post) for post in post_by_axis.values()]
        )
        residual = (
            zero_model["peak_in_box_rate_counts_per_ms"] * light_factor
            / burst_rate["median"]
            - 1.0
        )
        raw_residual = (
            zero_model["peak_in_box_rate_counts_per_ms"] / burst_rate["median"] - 1.0
        )
        # 协议原文阈值（robust_peak 不扣背景）：同样用相邻锚帧的 raw 速率比归一。
        raw_rates = [
            measurement["mean_frame_peak_rate_counts_per_ms"]
            for measurement in zero_measurements
        ]
        raw_burst_rate = float(np.median(raw_rates))
        raw_factors_by_axis = {
            axis: _anchor_factor(
                measurements_axis,
                anchor_model_raw_by_axis[axis]["rate_counts_per_ms"],
                rate_key="mean_frame_peak_rate_counts_per_ms",
            )[0]
            for axis, measurements_axis in anchor_measurements_by_axis.items()
        }
        raw_light_factor = _combine_axis_factors(list(raw_factors_by_axis.values()))
        raw_peak_residual = (
            zero_model_raw["rate_counts_per_ms"] * raw_light_factor / raw_burst_rate
            - 1.0
        )
        burst_results.append(
            {
                "burst": burst,
                "zero_frames": burst_rate,
                "zero_rows": zero_measurements,
                "anchor_rows": anchor_measurements,
                "anchor_measured_over_model": anchor_ratios,
                "light_factor_from_adjacent_anchors": light_factor,
                "light_factor_by_axis": factors_by_axis,
                "anchor_measured_over_model_by_axis": ratios_by_axis,
                "light_factor_pre": light_factor_pre,
                "light_factor_post": light_factor_post,
                "model_zero_rate_counts_per_ms": zero_model[
                    "peak_in_box_rate_counts_per_ms"
                ],
                "model_zero_peak_counts_at_exposure": zero_model["peak_in_box_counts"],
                "criterion1_residual": residual,
                "criterion1_raw_residual_without_light": raw_residual,
                "criterion1_raw_peak_residual": raw_peak_residual,
                "zero_raw_peak_rate_median_counts_per_ms": raw_burst_rate,
                "light_factor_raw_peak": raw_light_factor,
                "model_zero_raw_peak_rate_counts_per_ms": zero_model_raw[
                    "rate_counts_per_ms"
                ],
                "criterion1_abs_pass": abs(residual) <= CRITERION1_TOL,
                "criterion1_raw_peak_abs_pass": abs(raw_peak_residual)
                <= CRITERION1_TOL,
                "zero_spot_offset_max_px": (
                    float(max(zero_spot_offsets)) if zero_spot_offsets else None
                ),
                "frames_ge_5": burst_rate["median"] > 0
                and all(m["frame_count"] >= 5 for m in zero_measurements),
                "near_saturation": any(
                    m["peak_fraction_full_scale"] >= NEAR_SATURATION
                    for m in zero_measurements + anchor_measurements
                ),
            }
        )

    residuals = [item["criterion1_residual"] for item in burst_results]
    residual_spread = (
        float(max(residuals) - min(residuals)) if residuals else None
    )
    rate_median = float(np.median([item["zero_frames"]["median"] for item in burst_results]))
    rate_spread = (
        float(
            (
                max(item["zero_frames"]["median"] for item in burst_results)
                - min(item["zero_frames"]["median"] for item in burst_results)
            )
            / rate_median
        )
        if rate_median > 0
        else None
    )
    criterion1_pass = bool(burst_results) and all(
        item["criterion1_abs_pass"] for item in burst_results
    )
    dispersion_pass = residual_spread is not None and residual_spread <= DISPERSION_TOL
    near_saturation = any(item["near_saturation"] for item in burst_results)
    spot_offsets = [
        item["zero_spot_offset_max_px"]
        for item in burst_results
        if item["zero_spot_offset_max_px"] is not None
    ]
    max_spot_offset = float(max(spot_offsets)) if spot_offsets else None
    spot_window_warning = (
        max_spot_offset is not None and max_spot_offset > SPOT_OFFSET_WARN_PX
    )
    exposure_gate_ok = judgement_exposure_ok(exposure_consistent, readback_dev)
    l_by_axis = {
        axis: float(
            np.mean(
                [item["light_factor_by_axis"][axis] for item in burst_results]
            )
        )
        for axis in anchor_by_axis
        if all(axis in item["light_factor_by_axis"] for item in burst_results)
    }
    anchor_agreement = _anchor_agreement_gate(l_by_axis.get("x"), l_by_axis.get("y"))
    data_quality = _quality_gates(
        burst_dir,
        burst_results,
        exposure_pass=exposure_gate_ok,
        near_saturation=near_saturation,
        frames_ge_5=all(item["frames_ge_5"] for item in burst_results),
        anchor_agreement=anchor_agreement,
    )
    criterion_overall_pass = bool(
        criterion1_pass
        and dispersion_pass
        and not near_saturation
        and exposure_gate_ok
        and all(item["frames_ge_5"] for item in burst_results)
    )
    # 数据质量门不过时不能写 FAIL：光强不稳会让判据 1 失去可比性，只能等稳定后
    # 重采。criterion 1 自身的 PASS/FAIL 仍单独给出，两者分开记录。
    verdict = (
        "INCONCLUSIVE"
        if not data_quality["pass"]
        else ("PASS" if criterion_overall_pass else "FAIL")
    )
    judgement = {
        "schema": SCHEMA,
        "generated_utc": np.datetime_as_string(
            np.datetime64("now", "us"), timezone="UTC"
        ).replace("T", " "),
        "git_head": _git_head(),
        "tool_freeze": {
            "script_sha256": _sha256(Path(__file__).resolve()),
            "fit_py_sha256": _sha256(
                REPO_ROOT / "src" / "ao_shaping" / "tools" / "slm" / "transfer" / "fit.py"
            ),
        },
        "inputs": {
            "burst_dir": str(burst_dir),
            "fit": str(fit_dir),
            "reference_dataset": str(reference_dir),
            "reference_start_spot_xy": list(
                np.asarray(reference["spot_xy"], dtype=float)
            ),
            "grid_size": size,
            "span": SPAN,
            "side_px": SIDE,
            "anchor_phase": f"ramp_{ANCHOR_AXIS}_{ANCHOR_PERIOD}_1",
            "anchor_phase_by_axis": {
                axis: f"ramp_{axis}_{ANCHOR_PERIOD}_1"
                for axis in sorted(anchor_by_axis)
            },
            "anchor_phase_model": anchor_phase_mode,
            "anchor_phase_model_options": list(ANCHOR_PHASE_MODES),
            "exposure_ms": exposures[0],
            "full_scale": FULL_SCALE_EXPECTED,
        },
        "model": {
            "zero_phase_rate_counts_per_ms": zero_model[
                "peak_in_box_rate_counts_per_ms"
            ],
            "anchor_rate_counts_per_ms": anchor_model[
                "peak_in_window_rate_counts_per_ms"
            ],
            "anchor_rate_by_mode_counts_per_ms": anchor_rate_by_mode,
            "anchor_rate_by_axis_and_mode_counts_per_ms": (
                anchor_rate_by_axis_and_mode
            ),
            "anchor_axes": sorted(anchor_by_axis),
            "primary_anchor_axis": primary_axis,
            "anchor_phase_mode": anchor_phase_mode,
            "frozen_parameters": str(fit_dir / "frozen_parameters.json"),
        },
        "exposure_audit": {
            "exposures_ms": sorted({float(value) for value in exposures}),
            "spread_ms": float(exposure_spread),
            "readback_max_abs_dev_ms": float(readback_dev),
            "tolerance_ms": EXPOSURE_READBACK_TOL_MS,
            "pass": bool(
                exposure_consistent
                and abs(readback_dev) <= EXPOSURE_READBACK_TOL_MS
            ),
        },
        "bursts": [
            {
                key: value
                for key, value in item.items()
                if key not in {"zero_rows", "anchor_rows"}
            }
            | {
                "zero_rows": _public_rows(item["zero_rows"]),
                "anchor_rows": _public_rows(item["anchor_rows"]),
            }
            for item in burst_results
        ],
        "aggregate": {
            "criterion1_threshold": CRITERION1_TOL,
            "criterion1_max_abs_residual": (
                float(max(abs(value) for value in residuals)) if residuals else None
            ),
            "criterion1_raw_peak_max_abs_residual": (
                float(
                    max(
                        abs(item["criterion1_raw_peak_residual"])
                        for item in burst_results
                    )
                )
                if burst_results
                else None
            ),
            "criterion1_pass": criterion1_pass,
            "criterion1_raw_peak_pass": bool(burst_results)
            and all(item["criterion1_raw_peak_abs_pass"] for item in burst_results),
            "residual_spread": residual_spread,
            "dispersion_threshold": DISPERSION_TOL,
            "dispersion_pass": dispersion_pass,
            "burst_rate_relative_spread": rate_spread,
            "near_saturation": near_saturation,
            "sampling_window_max_spot_offset_px": max_spot_offset,
            "sampling_window_offset_warn_px": SPOT_OFFSET_WARN_PX,
            "sampling_window_offset_warning": spot_window_warning,
            "overall_pass": criterion_overall_pass,
            "verdict": verdict,
            "verdict_note": (
                "verdict 为 INCONCLUSIVE 时表示光强前置门未过，判据 1 结果不可比；"
                "criterion1_pass 仍是判据 1 自身的 PASS/FAIL，两者分开记录。"
            ),
            "data_quality": data_quality,
        },
        "caveats": [
            "锚帧模型输入默认用硬件实际显示的相位（model_phase 按面板 pitch 展开）；"
            "ideal 模式的理想连续 ramp 会让锚帧模型速率高约 19.3%、L 系统性偏低约 "
            "16.2%，只保留作对照。",
            "L 来自相邻 ramp 锚帧的实测/预测速率比，吸收本次会话与 fit 会话的光强差；"
            "若 L 持续远离 1（例如 <0.7 或 >1.4），说明本次光强与 fit 会话显著不同，"
            "判据 1 只是「同时刻归一」意义下的结论，需在报告中并列 L。",
            "锚帧用 61 px 框外的采样本窗内峰值；零相位用框内峰值。两者都在同一"
            "161×161 采样本窗、同一 61 px 框定义与同一 backgrounds 阈值下计算。",
            "既有 22 样本没有同时刻锚点，因此旧数据无法重判；--self-check 只复现数值，"
            "不代表补采判据。",
            "判定阈值以框内减背景峰值为主（A 线阈值）；另给 raw 阈值（robust_peak，"
            "不扣背景，协议原文写法）作为并行读数，两者应同量级。",
            "verify_light 首检与末检差 >10%、首检后相邻差 >10% 或任一 burst 内帧间离散 "
            ">10% 时 verdict 写 INCONCLUSIVE：此时光强不稳，判据 1 不可比，等光稳后"
            "重采，不据此判 FAIL。",
            "采样本窗仍固定在参考数据集的 reference_start 质心上（模型就冻结在该"
            "坐标）；补采目录逐块记录 spot_xy，若零级质心相对参考偏移超过 "
            f"{SPOT_OFFSET_WARN_PX:g} px，判定会标 WARN——此时值仍可读，但窗可能"
            "已经截掉光斑一侧，判据 1 会系统性偏低。",
        ],
    }
    return judgement


def _fmt_rel(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}%"


def judgement_exposure_ok(consistent: bool, readback_dev: float) -> bool:
    return bool(consistent and abs(readback_dev) <= EXPOSURE_READBACK_TOL_MS)


def _public_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: value for key, value in row.items() if key != "phase"} for row in rows
    ]


def print_judgement(judgement: dict[str, Any]) -> None:
    print("=" * 78)
    print("零相位参考帧补采 · 判据 1 重判")
    print("=" * 78)
    print(f"目录: {judgement['inputs']['burst_dir']}")
    print(f"冻结模型: {judgement['model']['frozen_parameters']}")
    print(
        f"曝光: {judgement['inputs']['exposure_ms']} ms；"
        f"回读最大偏差 {judgement['exposure_audit']['readback_max_abs_dev_ms'] * 1000:.2f} µs "
        f"→ {'PASS' if judgement['exposure_audit']['pass'] else 'FAIL'}"
    )
    print(
        f"模型零相位速率 {judgement['model']['zero_phase_rate_counts_per_ms']:.1f} "
        f"counts/ms；锚帧速率 {judgement['model']['anchor_rate_counts_per_ms']:.1f} counts/ms "
        f"({judgement['model']['anchor_phase_mode']})"
    )
    for mode, rate in judgement["model"]["anchor_rate_by_mode_counts_per_ms"].items():
        print(f"  锚帧模型速率[{mode}] = {rate:.1f} counts/ms")
    for item in judgement["bursts"]:
        axis_text = ""
        if len(item["light_factor_by_axis"]) > 1:
            axis_text = " [" + ", ".join(
                f"{axis} L={factor:.3f}"
                for axis, factor in sorted(item["light_factor_by_axis"].items())
            ) + "]"
        print(
            f"  burst {item['burst']}: rate={item['zero_frames']['median']:.1f} counts/ms "
            f"(组内 {(item['zero_frames']['relative_spread'] or 0.0) * 100:.1f}%) "
            f"L={item['light_factor_from_adjacent_anchors']:.3f}{axis_text} "
            f"残差={item['criterion1_residual'] * 100:+.2f}% "
            f"(未归一 {item['criterion1_raw_residual_without_light'] * 100:+.2f}%, "
            f"raw 阈值 {item['criterion1_raw_peak_residual'] * 100:+.2f}%) "
            f"{'PASS' if item['criterion1_abs_pass'] else 'FAIL'}"
        )
    aggregate = judgement["aggregate"]
    print(
        f"判据 1: 最大绝对残差 "
        f"{aggregate['criterion1_max_abs_residual'] * 100:.2f}% "
        f"(阈值 {aggregate['criterion1_threshold'] * 100:.0f}%) → "
        f"{'PASS' if aggregate['criterion1_pass'] else 'FAIL'}；"
        f"raw 阈值 {aggregate['criterion1_raw_peak_max_abs_residual'] * 100:.2f}%"
    )
    print(
        f"burst 间离散: {aggregate['residual_spread'] * 100:.2f}% "
        f"(阈值 {aggregate['dispersion_threshold'] * 100:.0f}%) → "
        f"{'PASS' if aggregate['dispersion_pass'] else 'FAIL'}"
    )
    quality = aggregate["data_quality"]["gates"]
    first_last = quality["verify_light_first_last"]
    after_first = quality["verify_light_after_first_adjacent"]
    intra = quality["burst_intra_frame_spread"]
    print(
        "光强前置门（预热排除后）: "
        f"首末 {_fmt_rel(first_last['value'])} "
        f"({'PASS' if first_last['pass'] else 'FAIL'})；"
        f"首检后相邻 {_fmt_rel(after_first['value'])} "
        f"({'PASS' if after_first['pass'] else 'FAIL'})；"
        f"burst 内最大 {_fmt_rel(intra['max'])} "
        f"({'PASS' if intra['pass'] else 'FAIL'}) "
        f"(阈值均 {first_last['threshold'] * 100:.0f}%)"
    )
    agreement = quality["anchor_x_y_agreement"]
    if agreement["status"] == "skipped":
        agreement_text = "skipped（只有一个锚帧轴）"
    else:
        agreement_text = (
            f"L_x={agreement['l_x']:.3f} L_y={agreement['l_y']:.3f} "
            f"比差 {_fmt_rel(agreement['relative_gap'])} "
            f"(阈值 {agreement['threshold'] * 100:.0f}%) → "
            f"{'PASS' if agreement['pass'] else 'FAIL'}"
        )
    print(f"双锚帧一致性门: {agreement_text}")
    warmup = aggregate["data_quality"]["warmup_excluded"]
    if warmup:
        item = warmup[0]
        print(
            f"预热排除: {len(warmup)} 项，首值 {item['counts_per_ms']:.1f} counts/ms = "
            f"后续中位 {item['ratio_to_rest_median']:.2f}× "
            f"(>{LIGHT_WARMUP_RATIO:g} 判为预热)，首末门从第 2 个读数起算"
        )
    else:
        print("预热排除: 无（首值未明显高于后续）")
    print(
        f"近饱和: {'是' if aggregate['near_saturation'] else '否'}；"
        f"判据 1: {'PASS' if aggregate['criterion1_pass'] else 'FAIL'}；"
        f"总判定: {aggregate['verdict']}"
    )
    offset = aggregate["sampling_window_max_spot_offset_px"]
    print(
        f"采样窗偏移: {'n/a' if offset is None else f'{offset:.2f} px'} "
        f"(告警线 {aggregate['sampling_window_offset_warn_px']:g} px) → "
        f"{'WARN 光路可能移动' if aggregate['sampling_window_offset_warning'] else 'OK'}"
    )
    print("=" * 78)


def self_check(args: argparse.Namespace) -> int:
    """用既有 22 样本复现已知数值；只验证阈值与聚合代码，不产出判据结论。"""
    torch.set_num_threads(4)
    reference_dir = Path(args.reference_dataset)
    fit_dir = Path(args.fit)
    baseline_path = Path(args.baseline)
    params = load_frozen_parameters(fit_dir / "frozen_parameters.json")
    size = int(params.grid_size)
    xy, _reference = _reference_window(reference_dir)
    model = FrozenDefocusForward(params, xy, device="cpu")
    rows = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    zero_rows = [
        row
        for row in rows
        if row.get("label") in {"reference_start", "reference_end"}
    ]
    if len(zero_rows) != 2:
        raise ValueError("参考数据集缺少 reference_start/reference_end")

    checks: list[dict[str, Any]] = []
    measured: dict[str, dict[str, float]] = {}
    for row in zero_rows:
        measurement = _row_measurement(
            reference_dir, row, xy, size, full_window=False
        )
        exposure = float(row["exposure_ms"])
        model_bgsub_rate = _model_rates(model, _zero_grid(size), exposure)[
            "peak_in_box_rate_counts_per_ms"
        ]
        raw_model = _model_raw_peak(model, _zero_grid(size), exposure)
        measured_raw_rate = measurement["mean_frame_peak_rate_counts_per_ms"]
        residual = raw_model["rate_counts_per_ms"] / measured_raw_rate - 1.0
        measured[row["label"]] = {
            "measured_rate": measurement["mean_frame_rate_counts_per_ms"],
            "measured_raw_rate": measured_raw_rate,
            "model_rate": model_bgsub_rate,
            "model_raw_rate": raw_model["rate_counts_per_ms"],
            "model_raw_counts": raw_model["counts"],
            "residual": residual,
            "exposure_ms": exposure,
            "frame_rates": list(measurement["frame_rates_counts_per_ms"]),
            "bgsub_measured_counts": measurement["mean_frame_rate_counts_per_ms"]
            * exposure,
            "bgsub_model_counts": model_bgsub_rate * exposure,
            "raw_measured_counts": measurement["mean_frame_peak_counts"],
        }

    anchor_label = f"ramp_{ANCHOR_AXIS}_{ANCHOR_PERIOD}_1"
    anchor_row = next(
        (row for row in rows if row.get("label") == anchor_label), None
    )
    if anchor_row is None:
        raise ValueError(f"参考数据集缺少 {anchor_label}")
    anchor_measurement = _row_measurement(
        reference_dir, anchor_row, xy, size, full_window=True
    )
    anchor_exposure = float(anchor_row["exposure_ms"])
    payload = np.load(reference_dir / anchor_row["file"])
    try:
        displayed = _displayed_phase(payload, size)
    finally:
        payload.close()
    anchor_phase_by_mode = {"displayed": displayed, "ideal": _anchor_grid(size)}
    for mode, phase in anchor_phase_by_mode.items():
        rate = _model_rates(model, phase, anchor_exposure)[
            "peak_in_window_rate_counts_per_ms"
        ]
        expected_rate = EXPECTED_ANCHOR_RATE_BY_MODE[mode]
        checks.append(
            {
                "check": f"复现锚帧模型速率[{mode}]",
                "computed": rate,
                "expected": expected_rate,
                "abs_diff": abs(rate - expected_rate) / expected_rate,
                "pass": abs(rate - expected_rate) / expected_rate
                <= SELF_CHECK_RATE_REL_TOL,
            }
        )
        light = anchor_measurement["median_rate_counts_per_ms"] / rate
        expected_light = EXPECTED_OLD_ANCHOR_L_BY_MODE[mode]
        checks.append(
            {
                "check": f"复现旧会话锚帧 L[{mode}]",
                "computed": light,
                "expected": expected_light,
                "abs_diff": abs(light - expected_light),
                "pass": abs(light - expected_light) <= SELF_CHECK_TOL,
            }
        )

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_rows = {
        item["label"]: item
        for item in baseline["criteria"]["zero_phase_peak"]["rows"]
    }
    for label, item in measured.items():
        expected = float(baseline_rows[label]["relative_error"])
        checks.append(
            {
                "check": f"复现 {label} 判据 1 残差",
                "computed": item["residual"],
                "expected": expected,
                "abs_diff": abs(item["residual"] - expected),
                "pass": abs(item["residual"] - expected) <= SELF_CHECK_TOL,
            }
        )
        expected_model = float(baseline_rows[label]["model_peak_counts"])
        checks.append(
            {
                "check": f"复现 {label} 模型峰值 counts（raw）",
                "computed": item["model_raw_counts"],
                "expected": expected_model,
                "abs_diff": abs(item["model_raw_counts"] - expected_model) / expected_model,
                "pass": abs(item["model_raw_counts"] - expected_model) / expected_model
                <= SELF_CHECK_TOL,
            }
        )
        expected_model_bgsub = float(baseline_rows[label]["model_bgsub_peak_counts"])
        checks.append(
            {
                "check": f"复现 {label} 模型峰值 counts（bgsub）",
                "computed": item["bgsub_model_counts"],
                "expected": expected_model_bgsub,
                "abs_diff": abs(item["bgsub_model_counts"] - expected_model_bgsub)
                / expected_model_bgsub,
                "pass": abs(item["bgsub_model_counts"] - expected_model_bgsub)
                / expected_model_bgsub
                <= SELF_CHECK_TOL,
            }
        )
        expected_measured = float(baseline_rows[label]["measured_peak_counts"])
        checks.append(
            {
                "check": f"复现 {label} 实测峰值 counts（raw）",
                "computed": item["raw_measured_counts"],
                "expected": expected_measured,
                "abs_diff": abs(item["raw_measured_counts"] - expected_measured)
                / expected_measured,
                "pass": abs(item["raw_measured_counts"] - expected_measured)
                / expected_measured
                <= SELF_CHECK_TOL,
            }
        )
        expected_measured_bgsub = float(
            baseline_rows[label]["measured_bgsub_peak_counts"]
        )
        checks.append(
            {
                "check": f"复现 {label} 实测峰值 counts（bgsub）",
                "computed": item["bgsub_measured_counts"],
                "expected": expected_measured_bgsub,
                "abs_diff": abs(item["bgsub_measured_counts"] - expected_measured_bgsub)
                / expected_measured_bgsub,
                "pass": abs(item["bgsub_measured_counts"] - expected_measured_bgsub)
                / expected_measured_bgsub
                <= SELF_CHECK_TOL,
            }
        )

    start = measured["reference_start"]
    end = measured["reference_end"]
    light_ratio = end["measured_raw_rate"] / start["measured_raw_rate"]
    normalized_start = (
        start["model_raw_rate"] / (start["measured_raw_rate"] * light_ratio) - 1.0
    )
    diag_path = Path(args.diagnose)
    diag = (
        json.loads(diag_path.read_text(encoding="utf-8"))
        if diag_path.is_file()
        else None
    )
    expected_normalized = (
        float(
            diag["verdict"]["criterion1_after_light_normalization"][
                "start_residual_normalized_by_peak_rate"
            ]
        )
        if diag is not None
        else normalized_start
    )
    checks.append(
        {
            "check": "复现按峰值速率归一后的起始帧残差",
            "computed": normalized_start,
            "expected": expected_normalized,
            "abs_diff": abs(normalized_start - expected_normalized),
            "pass": abs(normalized_start - expected_normalized) <= SELF_CHECK_TOL,
            "light_ratio_used": light_ratio,
        }
    )

    # 聚合/离散代码路径：把结束帧的真实逐帧速率扩成 5 帧伪 burst（±2% 抖动），
    # 期望值用独立写法算（排序取中位 + 手工相对离散），不复用被测实现。
    real_rates = list(measured["reference_end"]["frame_rates"])
    replicated = real_rates + [
        real_rates[1] * 1.02,
        real_rates[-1] * 0.98,
    ]
    aggregate = aggregate_burst_rates(replicated)
    ordered = sorted(replicated)
    expected_median = ordered[len(ordered) // 2] if len(ordered) % 2 else float(
        (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2.0
    )
    expected_spread = (max(replicated) - min(replicated)) / expected_median
    checks.append(
        {
            "check": "burst 中位数聚合",
            "computed": aggregate["median"],
            "expected": expected_median,
            "abs_diff": abs(aggregate["median"] - expected_median) / expected_median,
            "pass": abs(aggregate["median"] - expected_median) / expected_median <= 1e-9,
        }
    )
    checks.append(
        {
            "check": "burst 相对离散公式",
            "computed": aggregate["relative_spread"],
            "expected": expected_spread,
            "abs_diff": abs(aggregate["relative_spread"] - expected_spread),
            "pass": abs(aggregate["relative_spread"] - expected_spread) <= 1e-9,
        }
    )

    # ideal 模式 y 锚帧必须用 2π·y/64：y ramp 是 x ramp 的转置，沿列方向递增。
    x_phase = _ideal_axis_grid(size, "x")
    y_phase = _anchor_model_phase(reference_dir, [anchor_row], size, "ideal", "y")
    transpose_diff = float(np.max(np.abs(y_phase - x_phase.T)))
    checks.append(
        {
            "check": "ideal 模式 y ramp 等于 x ramp 转置",
            "computed": transpose_diff,
            "expected": 0.0,
            "abs_diff": transpose_diff,
            "pass": transpose_diff <= 1e-6,
        }
    )
    row_step = float(y_phase[1, 0] - y_phase[0, 0])
    expected_row_step = float(2 * np.pi * (1920 / size) / ANCHOR_PERIOD)
    checks.append(
        {
            "check": "ideal 模式 y ramp 沿行方向步进",
            "computed": row_step,
            "expected": expected_row_step,
            "abs_diff": abs(row_step - expected_row_step),
            "pass": abs(row_step - expected_row_step) <= 1e-9,
        }
    )

    # 双锚帧一致性门：合成 x/y 比差 3% 应 PASS、8% 应 FAIL（阈值 5%）。
    for gap, expected_pass in ((0.03, True), (0.08, False)):
        gate = _anchor_agreement_gate(1.0, 1.0 + gap)
        checks.append(
            {
                "check": f"双锚帧一致性门 L 比差 {gap * 100:.0f}%",
                "computed": 1.0 if gate["pass"] else 0.0,
                "expected": 1.0 if expected_pass else 0.0,
                "abs_diff": 0.0 if gate["pass"] == expected_pass else 1.0,
                "pass": gate["pass"] == expected_pass,
            }
        )

    # 预热排除：首个读数明显高于后续时只排除第 1 个，平稳序列不排除。
    for name, values, expected_excluded in (
        ("预热", [32850.0, 22690.0, 23170.0, 24610.0], True),
        ("平稳", [24000.0, 24100.0, 23900.0, 24050.0], False),
    ):
        synthetic = _mark_warmup(
            [
                {
                    "file": f"light_check_{index + 1}.json",
                    "counts_per_ms": value,
                    "warmup_excluded": False,
                }
                for index, value in enumerate(values)
            ]
        )
        excluded = bool(synthetic[0]["warmup_excluded"])
        checks.append(
            {
                "check": f"{name}序列预热标记",
                "computed": 1.0 if excluded else 0.0,
                "expected": 1.0 if expected_excluded else 0.0,
                "abs_diff": 0.0 if excluded == expected_excluded else 1.0,
                "pass": excluded == expected_excluded,
            }
        )
        effective_length = len(_effective_light_counts(synthetic))
        expected_length = len(values) - 1 if expected_excluded else len(values)
        checks.append(
            {
                "check": f"{name}序列有效读数个数",
                "computed": float(effective_length),
                "expected": float(expected_length),
                "abs_diff": abs(effective_length - expected_length),
                "pass": effective_length == expected_length,
            }
        )

    overall = all(item["pass"] for item in checks)
    print("=" * 78)
    print("self-check：复现既有数值（不产出判据结论）")
    print("=" * 78)
    for item in checks:
        print(
            f"  [{ 'PASS' if item['pass'] else 'FAIL' }] {item['check']}: "
            f"computed={item['computed']:.6g} expected={item['expected']:.6g} "
            f"diff={item['abs_diff']:.3g}"
        )
    print(
        f"\n结论: {'全部复现通过' if overall else '存在未复现项'}；"
        "本模式不把现有数据当新 burst 判据，也不写 JSON。"
    )
    print("=" * 78)
    return 0 if overall else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burst-dir", type=Path, default=DEFAULT_BURST_DIR)
    parser.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--reference-dataset", type=Path, default=DEFAULT_REFERENCE_DATASET)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--diagnose",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "debug"
        / "model_refit_20261127"
        / "zero_phase_exposure_diag_20261127.json",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--anchor-phase",
        choices=ANCHOR_PHASE_MODES,
        default=DEFAULT_ANCHOR_PHASE,
        help=(
            "锚帧模型输入相位：displayed=硬件实际显示台阶（默认）；"
            "ideal=640 网格理想连续 ramp（旧对照）"
        ),
    )
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        return self_check(args)
    try:
        judgement = evaluate_bursts(args)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"输入不合法: {exc}", file=sys.stderr)
        return 2
    print_judgement(judgement)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(judgement, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
