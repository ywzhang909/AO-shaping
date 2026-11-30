"""B 线独立验证：冻结物理预测模型在未参与拟合相位上的 5 项判据（2026-11-27）。

纯离线脚本：只读短链路采集与重拟合产物，不打开 SLM、CCD 或任何设备。
判据定义见 report/shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md：

1. 零相位框内峰值：物理预测模型与实测相对误差 ≤ 20%（同窗同曝光，61 px 框内峰值）。
2. 未参与拟合相位（split == "validation"）去背景峰值：量级比值落在 [0.5, 2]、
   且峰值排序 Spearman ρ ≥ 0.7。
3. 空间形态：验证相位上逐相位 Pearson 相关中位数 ≥ 0.5，归一化剖面相关中位数 ≥ 0.5。
4. 能量重分配：E(box) 趋势 Pearson ≥ 0.5，且模型/实测平均能量占比比值落在 [0.5, 2]。
5. signed-probe 方向相关：8 个 calibration ramp 的模型位移方向与实测方向余弦中位数 ≥ 0.5。

单位口径：实测用 ``radiometry.count_rate``（counts/ms）；物理预测模型的
``predict(..., exposure_ms=...)`` 输出同为 counts/ms（含 gain / background /
bias_counts）。1) 为比较原始 counts 峰值，模型再乘同曝光。

术语遵循项目门禁：一律使用「物理预测模型」「验证集」等术语表登记写法。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.stats import spearmanr

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
)
from ao_shaping.tools.slm.transfer import fit
from ao_shaping.tools.slm.transfer.radiometry import count_rate

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "short_chain_1_fit"
DEFAULT_FIT = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "fit_full_1"
DEFAULT_OUT = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "b_validation_20261127.json"
SCHEMA = "ao_shaping.model_refit.b_validation/1"

# 判据阈值（判据 1、5 由计划文档明确给出；2–4 由计划文字“量级一致 / 排序一致 /
# 趋势一致且方向正确”量化而来，写在这里便于复核）。
ZERO_PHASE_PEAK_REL_ERR_MAX = 0.20
PEAK_RATIO_BOUNDS = (0.5, 2.0)
PEAK_SPEARMAN_MIN = 0.7
SHAPE_PEARSON_MEDIAN_MIN = 0.5
PROFILE_PEARSON_MEDIAN_MIN = 0.5
ENERGY_PEARSON_MIN = 0.5
ENERGY_RATIO_BOUNDS = (0.5, 2.0)
DIRECTION_COSINE_MEDIAN_MIN = 0.5
PANEL_ROWS = 1200
PANEL_COLS = 1920
EPS = 1e-12


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _resampled_phase(payload: Any, size: int) -> np.ndarray:
    """与 ``fit.load_dataset`` 相同的相位读取/重采样路径。"""
    model_phase = np.asarray(payload["model_phase"])
    if model_phase.shape == (size, size) and (
        "panel_gray" in payload or "panel_phase" not in payload
    ):
        return np.asarray(model_phase, dtype=np.float32)
    panel = np.zeros((PANEL_ROWS, PANEL_COLS), dtype=np.float32)
    panel[:PANEL_ROWS] = np.asarray(payload["panel_phase"], dtype=np.float32)
    gy, gx = np.mgrid[:size, :size] * (PANEL_COLS / size)
    return np.asarray(map_coordinates(panel, [gy, gx], order=1), dtype=np.float32)


def _window(centre: np.ndarray, span: int) -> np.ndarray:
    yy, xx = np.mgrid[-span : span + 1 : 2, -span : span + 1 : 2]
    return np.stack((xx + round(float(centre[0])), yy + round(float(centre[1]))), axis=-1)


def _sample_window(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.asarray(
        frame[xy[..., 1].astype(int), xy[..., 0].astype(int)], dtype=np.float64
    )


def _box(side: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    half = int(round(float(side))) // 2
    cy, cx = shape[0] // 2, shape[1] // 2
    return cx - half, cy - half, cx + half + 1, cy + half + 1


def _bgsub(window: np.ndarray, side: int) -> dict[str, Any]:
    """框外（采样窗内、框外）中位数作背景；框内减背景后并夹到非负。

    与 ``gated_uniformity_objective`` 的 A 线口径一致（那里用中位数背景）。
    """
    box = _box(side, (int(window.shape[0]), int(window.shape[1])))
    mask = np.ones(window.shape, dtype=bool)
    mask[box[1] : box[3], box[0] : box[2]] = False
    background = float(np.median(window[mask])
                       if mask.any() else 0.0)
    return {
        "background": background,
        "bgsub": np.clip(window - background, 0.0, None),
        "box": box,
    }


def _peak_in_box(bg: dict[str, Any]) -> float:
    x0, y0, x1, y1 = bg["box"]
    return float(bg["bgsub"][y0:y1, x0:x1].max())


def _fwhm_px(window: np.ndarray, side: int) -> float:
    """中心行（框内）半高全宽，仅作零相位峰型诊断。"""
    bg = _bgsub(window, side)
    x0, y0, x1, y1 = bg["box"]
    row = bg["bgsub"][(y0 + y1) // 2, x0:x1]
    peak = float(row.max())
    if peak <= EPS:
        return 0.0
    above = np.flatnonzero(row >= peak / 2.0)
    return float(above[-1] - above[0] + 1) if above.size else 0.0


def _energy_fraction(bg: dict[str, Any]) -> float:
    x0, y0, x1, y1 = bg["box"]
    box_energy = float(bg["bgsub"][y0:y1, x0:x1].sum())
    total = float(bg["bgsub"].sum())
    return box_energy / (total + EPS)


def _normalized_profiles(bg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """框内过中心的水平 / 垂直归一化剖面。"""
    x0, y0, x1, y1 = bg["box"]
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    horiz = bg["bgsub"][cy, x0:x1]
    vert = bg["bgsub"][y0:y1, cx]
    horiz = horiz / max(float(horiz.max()), EPS)
    vert = vert / max(float(vert.max()), EPS)
    return horiz, vert


def _pearson(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64).ravel()
    b = np.asarray(second, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2 or float(a.std()) < EPS or float(b.std()) < EPS:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _centroid(window: np.ndarray, bg: dict[str, Any], xy: np.ndarray
              ) -> np.ndarray:
    weights = bg["bgsub"]
    total = float(weights.sum())
    if total < EPS:
        raise ValueError("degenerate predicted window: no positive intensity")
    xs = np.asarray(xy[..., 0], dtype=np.float64)
    ys = np.asarray(xy[..., 1], dtype=np.float64)
    return np.array(
        [float((weights * xs).sum() / total), float((weights * ys).sum() / total)]
    )


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    norm = float(np.linalg.norm(first) * np.linalg.norm(second))
    if norm < EPS:
        return 0.0
    return float(np.dot(first, second) / norm)


def _predict(model: FrozenDefocusForward, phase: np.ndarray, exposure_ms: float
             ) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(phase, dtype=np.float32)[None])
    with torch.no_grad():
        out = model.predict(tensor, exposure_ms=float(exposure_ms))
    array = out.detach().cpu().numpy()[0]
    return np.asarray(array, dtype=np.float64)


def _load_manifest_rows(directory: Path) -> list[dict[str, Any]]:
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def _window_from_row(row: dict[str, Any], directory: Path, size: int,
                     xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = np.load(directory / row["file"])
    try:
        phase = _resampled_phase(payload, size)
        frame = np.asarray(payload["raw_frames"], dtype=np.float64).mean(0)
    finally:
        payload.close()
    counts = _sample_window(frame, xy)
    rate = np.asarray(count_rate(counts, row), dtype=np.float64)
    return phase, counts, rate


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(4)
    dataset = Path(args.dataset)
    fit_dir = Path(args.fit)
    span = int(args.span)
    side = int(args.side)

    params = load_frozen_parameters(fit_dir / "frozen_parameters.json")
    size = int(params.grid_size)
    rows, phases, images, xy, _matrix, _ramp_samples, train = fit.load_dataset(
        dataset, size, span
    )
    model = FrozenDefocusForward(params, xy, device="cpu")

    manifest = _load_manifest_rows(dataset)
    reference_rows = [row for row in manifest if str(row["label"]).startswith("reference")]
    reference_spot = fit.spot(next(r for r in manifest if r["label"] == "reference_start"))
    zero_phase = np.zeros((size, size), dtype=np.float32)

    # 1) 零相位框内峰值：模型 counts vs 实测 counts，同窗同曝光。
    zero_details = []
    for row in reference_rows:
        phase_zero, counts_measured, _rate = _window_from_row(row, dataset, size, xy)
        exposure = float(row["exposure_ms"])
        counts_model = _predict(model, phase_zero, exposure) * exposure
        measured_peak = _peak_in_box({"bgsub": counts_measured,
                                      "box": _box(side, counts_measured.shape)})
        model_peak = _peak_in_box({"bgsub": counts_model,
                                   "box": _box(side, counts_model.shape)})
        rel_err = abs(model_peak - measured_peak) / max(abs(measured_peak), EPS)
        bg_meas = _bgsub(counts_measured, side)
        bg_model = _bgsub(counts_model, side)
        zero_details.append({
            "label": row["label"],
            "exposure_ms": exposure,
            "measured_peak_counts": measured_peak,
            "model_peak_counts": model_peak,
            "relative_error": float(rel_err),
            "measured_bgsub_peak_counts": _peak_in_box(bg_meas),
            "model_bgsub_peak_counts": _peak_in_box(bg_model),
            "measured_fwhm_px": _fwhm_px(counts_measured, side),
            "model_fwhm_px": _fwhm_px(counts_model, side),
            "window_mean_ratio_model_over_measured": (
                float(counts_model.mean()) / max(float(counts_measured.mean()), EPS)
            ),
        })
    zero_max_err = max(item["relative_error"] for item in zero_details)
    zero_ok = zero_max_err <= ZERO_PHASE_PEAK_REL_ERR_MAX

    # 验证相位（split == "validation"）。
    validation_indices = [index for index, row in enumerate(rows)
                          if row.get("split") == "validation"]
    if not validation_indices:
        raise ValueError("no validation rows in dataset")
    validation_rows = [rows[index] for index in validation_indices]

    # 2) 去背景峰值、量级与排序。
    peak_details = []
    measured_peaks, model_peaks = [], []
    for row, phase, measured in zip(validation_rows,
                                    phases[validation_indices],
                                    images[validation_indices]):
        exposure = float(row["exposure_ms"])
        predicted = _predict(model, phase, exposure)
        bg_meas = _bgsub(measured, side)
        bg_model = _bgsub(predicted, side)
        measured_peak = _peak_in_box(bg_meas)
        model_peak = _peak_in_box(bg_model)
        measured_peaks.append(measured_peak)
        model_peaks.append(model_peak)
        peak_details.append({
            "label": row["label"],
            "exposure_ms": exposure,
            "measured_bgsub_peak": measured_peak,
            "model_bgsub_peak": model_peak,
            "ratio_model_over_measured": model_peak / max(measured_peak, EPS),
        })
    measured_peaks = np.asarray(measured_peaks)
    model_peaks = np.asarray(model_peaks)
    ratio_mean = float(np.exp(np.mean(np.log(
        np.maximum(model_peaks, EPS) / np.maximum(measured_peaks, EPS)
    ))))
    peak_rho = float(spearmanr(model_peaks, measured_peaks).statistic)
    peak_ok = (PEAK_RATIO_BOUNDS[0] <= ratio_mean <= PEAK_RATIO_BOUNDS[1]
               and peak_rho >= PEAK_SPEARMAN_MIN)

    # 3) 空间形态：逐相位 Pearson + 归一化剖面。
    shape_details = []
    shape_pearson_values, profile_values = [], []
    for row, phase, measured in zip(validation_rows,
                                    phases[validation_indices],
                                    images[validation_indices]):
        exposure = float(row["exposure_ms"])
        predicted = _predict(model, phase, exposure)
        pearson = _pearson(predicted, measured)
        bg_meas = _bgsub(measured, side)
        bg_model = _bgsub(predicted, side)
        profiles = [
            _pearson(model_profile, measured_profile)
            for model_profile, measured_profile in zip(
                _normalized_profiles(bg_model), _normalized_profiles(bg_meas)
            )
        ]
        shape_pearson_values.append(pearson)
        profile_values.append(float(np.mean(profiles)))
        shape_details.append({
            "label": row["label"],
            "pearson": pearson,
            "profile_pearson_horizontal": profiles[0],
            "profile_pearson_vertical": profiles[1],
        })
    shape_median = float(np.median(shape_pearson_values))
    profile_median = float(np.median(profile_values))
    shape_ok = (shape_median >= SHAPE_PEARSON_MEDIAN_MIN
                and profile_median >= PROFILE_PEARSON_MEDIAN_MIN)

    # 4) 能量重分配：E(box) 逐相位趋势与量级。
    energy_details = []
    energy_measured, energy_model = [], []
    for row, phase, measured in zip(validation_rows,
                                    phases[validation_indices],
                                    images[validation_indices]):
        exposure = float(row["exposure_ms"])
        predicted = _predict(model, phase, exposure)
        measured_fraction = _energy_fraction(_bgsub(measured, side))
        model_fraction = _energy_fraction(_bgsub(predicted, side))
        energy_measured.append(measured_fraction)
        energy_model.append(model_fraction)
        energy_details.append({
            "label": row["label"],
            "measured_energy_fraction": measured_fraction,
            "model_energy_fraction": model_fraction,
        })
    energy_correlation = _pearson(np.asarray(energy_model), np.asarray(energy_measured))
    energy_ratio = float(np.mean(energy_model) / max(float(np.mean(energy_measured)), EPS))
    energy_ok = (energy_correlation >= ENERGY_PEARSON_MIN
                 and ENERGY_RATIO_BOUNDS[0] <= energy_ratio <= ENERGY_RATIO_BOUNDS[1])

    # 5) signed-probe 方向相关：calibration ramp 的模型位移 vs 实测位移。
    ramp_rows = [row for row in manifest if str(row["label"]).startswith("ramp_")]
    ramp_span = max(span, 240)
    xy_ramp = _window(reference_spot, ramp_span)
    model_ramp = FrozenDefocusForward(params, xy_ramp, device="cpu")
    baseline_window = _predict(model_ramp, zero_phase, float(ramp_rows[0]["exposure_ms"]))
    baseline_centroid = _centroid(baseline_window, _bgsub(baseline_window, side), xy_ramp)
    direction_details = []
    cosine_values = []
    measured_displacements: dict[str, np.ndarray] = {}
    model_displacements: dict[str, np.ndarray] = {}
    for row in ramp_rows:
        exposure = float(row["exposure_ms"])
        phase, _counts, _rate = _window_from_row(row, dataset, size, xy_ramp)
        predicted = _predict(model_ramp, phase, exposure)
        predicted_centroid = _centroid(predicted, _bgsub(predicted, side), xy_ramp)
        model_shift = predicted_centroid - baseline_centroid
        measured_shift = fit.spot(row) - reference_spot
        measured_displacements[row["label"]] = measured_shift
        model_displacements[row["label"]] = model_shift
        cosine = _cosine(model_shift, measured_shift)
        cosine_values.append(cosine)
        direction_details.append({
            "label": row["label"],
            "measured_shift_px": measured_shift.tolist(),
            "model_shift_px": model_shift.tolist(),
            "cosine": cosine,
            "model_shift_magnitude_px": float(np.linalg.norm(model_shift)),
            "measured_shift_magnitude_px": float(np.linalg.norm(measured_shift)),
        })
    pair_details = []
    pair_cosines = []
    for axis in ("x", "y"):
        for period in ("64", "128"):
            plus = f"ramp_{axis}_{period}_1"
            minus = f"ramp_{axis}_{period}_-1"
            if plus not in model_displacements or minus not in model_displacements:
                continue
            model_pair = model_displacements[plus] - model_displacements[minus]
            measured_pair = measured_displacements[plus] - measured_displacements[minus]
            cosine = _cosine(model_pair, measured_pair)
            pair_cosines.append(cosine)
            pair_details.append({
                "pair": f"{axis}_{period}",
                "cosine": cosine,
                "model_pair_shift_px": model_pair.tolist(),
                "measured_pair_shift_px": measured_pair.tolist(),
            })
    direction_median = float(np.median(cosine_values))
    direction_ok = direction_median >= DIRECTION_COSINE_MEDIAN_MIN

    criteria = {
        "zero_phase_peak": {
            "passed": bool(zero_ok),
            "max_relative_error": float(zero_max_err),
            "threshold": ZERO_PHASE_PEAK_REL_ERR_MAX,
            "rows": zero_details,
        },
        "validation_bgsub_peak": {
            "passed": bool(peak_ok),
            "geometric_mean_ratio_model_over_measured": ratio_mean,
            "ratio_bounds": list(PEAK_RATIO_BOUNDS),
            "spearman_rho": peak_rho,
            "spearman_min": PEAK_SPEARMAN_MIN,
            "rows": peak_details,
        },
        "spatial_shape": {
            "passed": bool(shape_ok),
            "pearson_median": shape_median,
            "pearson_median_min": SHAPE_PEARSON_MEDIAN_MIN,
            "profile_pearson_median": profile_median,
            "profile_pearson_median_min": PROFILE_PEARSON_MEDIAN_MIN,
            "rows": shape_details,
        },
        "energy_redistribution": {
            "passed": bool(energy_ok),
            "trend_pearson": energy_correlation,
            "trend_pearson_min": ENERGY_PEARSON_MIN,
            "mean_energy_ratio_model_over_measured": energy_ratio,
            "energy_ratio_bounds": list(ENERGY_RATIO_BOUNDS),
            "rows": energy_details,
        },
        "signed_probe_direction": {
            "passed": bool(direction_ok),
            "cosine_median": direction_median,
            "cosine_median_min": DIRECTION_COSINE_MEDIAN_MIN,
            "pair_cosine_median": float(np.median(pair_cosines)) if pair_cosines else None,
            "rows": direction_details,
            "pairs": pair_details,
        },
    }
    b_passed = all(item["passed"] for item in criteria.values())

    return {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tool_freeze": {
            "git_head": _git_head(),
            "fit_py_sha256": _sha256(
                REPO_ROOT / "src" / "ao_shaping" / "tools" / "slm" / "transfer" / "fit.py"
            ),
            "predict_source_sha256": _sha256(
                REPO_ROOT / "src" / "ao_shaping" / "algorithm" / "signal_processing"
                / "differentiable_defocus_uniformity.py"
            ),
        },
        "inputs": {
            "dataset": str(dataset),
            "fit": str(fit_dir),
            "span": span,
            "side": side,
            "grid_size": size,
            "checkpoint_parameters": {
                "origin_xy": list(params.origin_xy),
                "gain": float(params.gain),
                "defocus_diopter": float(params.defocus_diopter),
                "sigma_ccd_px": float(params.sigma_ccd_px),
                "bias_counts": float(params.bias_counts),
                "ramp_matrix": [list(map(float, row)) for row in params.ramp_matrix],
            },
            "validation_labels": [row["label"] for row in validation_rows],
        },
        "criteria": criteria,
        "b_passed": bool(b_passed),
    }


def _summary(report: dict[str, Any]) -> list[str]:
    criteria = report["criteria"]
    lines = [
        "B 线独立验证（冻结物理预测模型，未参与拟合相位）",
        f"  1 零相位框内峰值：最大相对误差 "
        f"{criteria['zero_phase_peak']['max_relative_error'] * 100:.1f}%"
        f"（阈值 {ZERO_PHASE_PEAK_REL_ERR_MAX * 100:.0f}%）"
        f" → {'PASS' if criteria['zero_phase_peak']['passed'] else 'FAIL'}",
        "  2 去背景峰值：模型/实测几何均值比 "
        f"{criteria['validation_bgsub_peak']['geometric_mean_ratio_model_over_measured']:.3f}"
        f"，Spearman ρ {criteria['validation_bgsub_peak']['spearman_rho']:.3f}"
        f" → {'PASS' if criteria['validation_bgsub_peak']['passed'] else 'FAIL'}",
        "  3 空间形态：逐相位 Pearson 中位 "
        f"{criteria['spatial_shape']['pearson_median']:.3f}"
        f"，归一化剖面相关中位 {criteria['spatial_shape']['profile_pearson_median']:.3f}"
        f" → {'PASS' if criteria['spatial_shape']['passed'] else 'FAIL'}",
        "  4 能量重分配：趋势 Pearson "
        f"{criteria['energy_redistribution']['trend_pearson']:.3f}"
        f"，平均 E(box) 比值 "
        f"{criteria['energy_redistribution']['mean_energy_ratio_model_over_measured']:.3f}"
        f" → {'PASS' if criteria['energy_redistribution']['passed'] else 'FAIL'}",
        "  5 signed-probe 方向：余弦中位 "
        f"{criteria['signed_probe_direction']['cosine_median']:.3f}"
        f"（阈值 {DIRECTION_COSINE_MEDIAN_MIN:.2f}）"
        f" → {'PASS' if criteria['signed_probe_direction']['passed'] else 'FAIL'}",
        f"总判定 b_passed = {report['b_passed']}",
    ]
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B 线冻结物理预测模型独立验证（离线）")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--span", type=int, default=160)
    parser.add_argument("--side", type=int, default=61)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = evaluate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n".join(_summary(report)))
    print(f"报告：{args.out}")
    # 验收结论写入 JSON 与摘要；脚本正常完成即退出 0，便于流水线区分“运行失败”与“判据未过”。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
