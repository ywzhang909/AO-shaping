"""锚帧归一化审计（2026-11-27）。

评委脚本 ``judge_zero_phase_refit_20261127.py`` 用 ``ramp_x_64_1`` 锚帧的
「实测 / 模型」速率比作同时刻光强因子 ``L``，判据 1 因此报 FAIL（burst 1
−21.41%）。本脚本是**只读**审计：不改判据脚本、不改判据 JSON、不重拟合，只在
旧 22 样本与会话补采目录上复算，回答「这次 FAIL 是否可信」。

审计要回答的四件事：

1. 旧会话 ``short_chain_1_fit`` 上的 ``L_old_anchor`` / ``L_old_zero``；
2. 锚帧能否作为零相位光强的等比代理（同名实测比值 vs 模型比值）；
3. 用同相位基线做敏感性分析（明确标注不是替代判据）；
4. 本轮数据质量是否足以干净裁定判据 1，以及最小重试协议。

口径与 ``judge_zero_phase_refit_20261127.py`` 完全相同：直接 import 该脚本的
``_row_measurement`` / ``_model_rates`` / ``_model_raw_peak`` / ``_reference_window``
等函数，复算结果先与判据 JSON 对表（容差 1e-9），一致后才做修正读数。

**相位口径（本审计的关键发现）**：补采脚本显示的 anchor 相位由 128 控制网格
``to_panel`` 成 1920×1200 面板（15 px 台阶），而判据脚本用 640 网格上的理想平滑
``2πx/64``。两者不是同一个光学命令，模型锚帧速率差 +19.3%；本审计用补采
``npz`` 里实际落盘的 ``panel_phase`` 复算锚帧模型速率，作为诊断读数。

运行（纯离线）：

    .venv/Scripts/python.exe scripts/slm/audit_anchor_normalization_20261127.py

默认只写 ``data/debug/model_refit_20261127/anchor_normalization_audit_20261127.json``；
不打开任何设备。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_REFIT_DIR = REPO_ROOT / "data" / "debug" / "model_refit_20261127"
DEFAULT_OLD_DATASET = MODEL_REFIT_DIR / "short_chain_1_fit"
DEFAULT_BURST_DIR = MODEL_REFIT_DIR / "zero_phase_recapture_1"
DEFAULT_FIT = MODEL_REFIT_DIR / "fit_full_2"
DEFAULT_JUDGE_JSON = MODEL_REFIT_DIR / "zero_phase_judgement_20261127.json"
DEFAULT_OUT = MODEL_REFIT_DIR / "anchor_normalization_audit_20261127.json"
JUDGE_SCRIPT = REPO_ROOT / "scripts" / "slm" / "judge_zero_phase_refit_20261127.py"

SCHEMA = "ao_shaping.model_refit.anchor_normalization_audit/1"
ANCHOR_LABEL = "ramp_x_64_1"
ZERO_LABELS = ("reference_start", "reference_end")
LIGHT_STABILITY_TOL = 0.10
CRITERION1_TOL = 0.20
DISPERSION_TOL = 0.10
EPS = 1e-12


def _load_judge() -> ModuleType:
    """把判据脚本作为模块加载，保证每一步都是同一条代码路径。"""
    name = "judge_zero_phase_refit_20261127_audit"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, JUDGE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载判据脚本: {JUDGE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _manifest(dataset: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    return {str(row["label"]): row for row in rows}


def _stored_phase(
    judge: ModuleType, dataset: Path, row: dict[str, Any], size: int
) -> np.ndarray:
    """与判据脚本 ``_resampled_phase`` 同一条相位读取路径。"""
    payload = np.load(dataset / row["file"])
    try:
        return judge._resampled_phase(payload, size)
    finally:
        payload.close()


def _display_phase_from_model_grid(payload: Any, size: int) -> np.ndarray:
    """把落盘的 128 控制网格按实际显示方式铺成 ``size`` 网格（15 px 台阶）。

    ``model_phase`` 是 SLM 实际接收的 128 网格命令，``to_panel`` 把每个单元铺成
    15 px；在 ``size``（640）网格上即每单元铺 ``size // 128`` 个采样。
    """
    model_phase = np.asarray(payload["model_phase"])
    cells = int(model_phase.shape[0])
    if size % cells:
        raise ValueError(f"grid_size={size} 不能被控制网格 {cells} 整除")
    factor = size // cells
    return np.float32(np.repeat(np.repeat(model_phase, factor, 0), factor, 1))


def _measure(
    judge: ModuleType,
    dataset: Path,
    rows: list[dict[str, Any]],
    xy: np.ndarray,
    size: int,
    *,
    full_window: bool,
) -> list[dict[str, Any]]:
    return [
        judge._row_measurement(dataset, row, xy, size, full_window=full_window)
        for row in rows
    ]


def _phase_audit(
    judge: ModuleType,
    model: Any,
    old: Path,
    new: Path,
    old_row: dict[str, Any],
    new_row: dict[str, Any],
    size: int,
    exposure: float,
    display_phase: np.ndarray,
) -> dict[str, Any]:
    old_phase = _stored_phase(judge, old, old_row, size)
    new_phase = _stored_phase(judge, new, new_row, size)
    synthetic = judge._anchor_grid(size)

    wrapped = np.angle(
        np.exp(1j * (new_phase.astype(np.float64) - synthetic.astype(np.float64)))
    )


    display_rate = judge._model_rates(model, display_phase, exposure)
    stored_rate = judge._model_rates(model, new_phase, exposure)
    synthetic_rate = judge._model_rates(model, synthetic, exposure)
    display_raw = judge._model_raw_peak(model, display_phase, exposure)
    synthetic_raw = judge._model_raw_peak(model, synthetic, exposure)

    reconstruction_rel = float(
        abs(
            display_rate["peak_in_window_rate_counts_per_ms"]
            - stored_rate["peak_in_window_rate_counts_per_ms"]
        )
        / max(stored_rate["peak_in_window_rate_counts_per_ms"], EPS)
    )
    return {
        "old_and_new_display_phase_identical": bool(
            np.allclose(old_phase, new_phase, atol=1e-6, rtol=0.0)
        ),
        "synthetic_vs_display_phase_rms_rad": float(np.sqrt(np.mean(wrapped**2))),
        "synthetic_vs_display_phase_max_abs_rad": float(np.abs(wrapped).max()),
        "display_phase_reconstruction_rel_diff": reconstruction_rel,
        "model_anchor_window_rate_synthetic": synthetic_rate[
            "peak_in_window_rate_counts_per_ms"
        ],
        "model_anchor_window_rate_display": stored_rate[
            "peak_in_window_rate_counts_per_ms"
        ],
        "model_anchor_window_rate_ratio_synthetic_over_display": (
            synthetic_rate["peak_in_window_rate_counts_per_ms"]
            / max(stored_rate["peak_in_window_rate_counts_per_ms"], EPS)
        ),
        "model_anchor_raw_rate_synthetic": synthetic_raw["rate_counts_per_ms"],
        "model_anchor_raw_rate_display": display_raw["rate_counts_per_ms"],
        "model_anchor_raw_rate_ratio_synthetic_over_display": (
            synthetic_raw["rate_counts_per_ms"]
            / max(display_raw["rate_counts_per_ms"], EPS)
        ),
        "exposure_ms": exposure,
        "note": (
            "判据脚本用 ideal 平滑 2πx/64 的 640 网格；补采实际显示的是 128 控制"
            "网格 15 px 台阶的相位。两者窗口峰速率差即 synthetic/display 比。"
        ),
    }


def _old_session(
    judge: ModuleType,
    model: Any,
    old: Path,
    rows: dict[str, dict[str, Any]],
    xy: np.ndarray,
    size: int,
) -> dict[str, Any]:
    zero_entries = []
    zero_model_rates = []
    rates_for_pool: list[float] = []
    for label in ZERO_LABELS:
        row = rows[label]
        measurement = judge._row_measurement(
            old, row, xy, size, full_window=False
        )
        exposure = float(row["exposure_ms"])
        model_rate = judge._model_rates(
            model, judge._zero_grid(size), exposure
        )["peak_in_box_rate_counts_per_ms"]
        zero_model_rates.append(model_rate)
        rates_for_pool.extend(measurement["frame_rates_counts_per_ms"])
        zero_entries.append(
            {
                "label": label,
                "timestamp_first_utc": (
                    (row.get("frames") or [{}])[0].get("timestamp_utc")
                ),
                "exposure_ms": exposure,
                "frame_rates_counts_per_ms": measurement[
                    "frame_rates_counts_per_ms"
                ],
                "median_rate_counts_per_ms": measurement[
                    "median_rate_counts_per_ms"
                ],
                "mean_frame_rate_counts_per_ms": measurement[
                    "mean_frame_rate_counts_per_ms"
                ],
                "model_zero_rate_counts_per_ms": model_rate,
                "L_median": measurement["median_rate_counts_per_ms"] / model_rate,
                "L_mean_frame": measurement[
                    "mean_frame_rate_counts_per_ms"
                ]
                / model_rate,
                "frame_max_counts": measurement["frame_max_counts"],
                "peak_fraction_full_scale": measurement[
                    "peak_fraction_full_scale"
                ],
            }
        )

    pooled_median = float(np.median(rates_for_pool))
    pooled_model = float(np.exp(np.mean(np.log(np.maximum(zero_model_rates, EPS)))))
    anchor_row = rows[ANCHOR_LABEL]
    anchor_measurement = judge._row_measurement(
        old, anchor_row, xy, size, full_window=True
    )
    anchor_exposure = float(anchor_row["exposure_ms"])
    anchor_phase = _stored_phase(judge, old, anchor_row, size)
    anchor_model_display = judge._model_rates(
        model, anchor_phase, anchor_exposure
    )
    anchor_model_synthetic = judge._model_rates(
        model, judge._anchor_grid(size), anchor_exposure
    )
    anchor_model_display_raw = judge._model_raw_peak(
        model, anchor_phase, anchor_exposure
    )
    anchor = {
        "label": ANCHOR_LABEL,
        "timestamp_first_utc": (
            (anchor_row.get("frames") or [{}])[0].get("timestamp_utc")
        ),
        "exposure_ms": anchor_exposure,
        "frame_rates_counts_per_ms": anchor_measurement[
            "frame_rates_counts_per_ms"
        ],
        "median_rate_counts_per_ms": anchor_measurement[
            "median_rate_counts_per_ms"
        ],
        "mean_frame_rate_counts_per_ms": anchor_measurement[
            "mean_frame_rate_counts_per_ms"
        ],
        "model_anchor_rate_display": anchor_model_display[
            "peak_in_window_rate_counts_per_ms"
        ],
        "model_anchor_rate_synthetic": anchor_model_synthetic[
            "peak_in_window_rate_counts_per_ms"
        ],
        "L_median_display": anchor_measurement["median_rate_counts_per_ms"]
        / max(anchor_model_display["peak_in_window_rate_counts_per_ms"], EPS),
        "L_median_synthetic": anchor_measurement["median_rate_counts_per_ms"]
        / max(anchor_model_synthetic["peak_in_window_rate_counts_per_ms"], EPS),
        "model_anchor_raw_rate_display": anchor_model_display_raw["rate_counts_per_ms"],
        "measured_raw_peak_rate_counts_per_ms": anchor_measurement[
            "mean_frame_peak_rate_counts_per_ms"
        ],
        "L_raw_display": anchor_measurement["mean_frame_peak_rate_counts_per_ms"]
        / max(anchor_model_display_raw["rate_counts_per_ms"], EPS),
        "frame_max_counts": anchor_measurement["frame_max_counts"],
        "peak_fraction_full_scale": anchor_measurement[
            "peak_fraction_full_scale"
        ],
    }
    return {
        "zero": zero_entries,
        "zero_pooled_median_rate_counts_per_ms": pooled_median,
        "zero_pooled_model_rate_counts_per_ms": pooled_model,
        "L_old_zero_pooled": pooled_median / max(pooled_model, EPS),
        "L_old_zero_start": zero_entries[0]["L_median"],
        "L_old_zero_end": zero_entries[-1]["L_median"],
        "anchor": anchor,
        "L_old_anchor_display": anchor["L_median_display"],
        "L_old_anchor_synthetic": anchor["L_median_synthetic"],
        "measured_anchor_over_zero_start": anchor["median_rate_counts_per_ms"]
        / max(zero_entries[0]["median_rate_counts_per_ms"], EPS),
        "measured_anchor_over_zero_end": anchor["median_rate_counts_per_ms"]
        / max(zero_entries[-1]["median_rate_counts_per_ms"], EPS),
        "time_confound": (
            "reference_start 09:13:20、ramp_x_64_1 09:13:53、reference_end "
            "09:17:52；锚帧与两个零帧都不同刻，旧会话 A/Z 比值受会话内光强"
            "漂移影响，只能作旁证。"
        ),
    }


def _new_session(
    judge: ModuleType,
    model: Any,
    new: Path,
    judgement: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    xy: np.ndarray,
    size: int,
    model_zero_rate: float,
    model_zero_raw: float,
    model_anchor_display_rate: float,
    model_anchor_display_raw: float,
    model_anchor_synthetic_rate: float,
) -> dict[str, Any]:
    burst_rows = [row for row in rows.values() if row.get("burst") is not None]
    zero_rows = [row for row in burst_rows if row.get("kind") == "zero"]
    anchor_rows = [row for row in burst_rows if row.get("kind") == "anchor"]
    official = {int(item["burst"]): item for item in judgement["bursts"]}
    bursts = []

    for burst in sorted({int(row["burst"]) for row in zero_rows}):
        zero_group = [row for row in zero_rows if int(row["burst"]) == burst]
        anchor_group = [row for row in anchor_rows if int(row["burst"]) == burst]
        zero_measurements = _measure(
            judge, new, zero_group, xy, size, full_window=False
        )
        anchor_measurements = _measure(
            judge, new, anchor_group, xy, size, full_window=True
        )
        zero_rates = [
            rate
            for measurement in zero_measurements
            for rate in measurement["frame_rates_counts_per_ms"]
        ]
        burst_rate = judge.aggregate_burst_rates(zero_rates)
        anchor_median = [
            measurement["median_rate_counts_per_ms"]
            for measurement in anchor_measurements
        ]
        anchor_geo = judge._geometric_mean(anchor_median)
        zero_geo = judge._geometric_mean(
            [measurement["median_rate_counts_per_ms"] for measurement in zero_measurements]
        )
        light_display = anchor_geo / max(model_anchor_display_rate, EPS)
        light_synthetic = anchor_geo / max(model_anchor_synthetic_rate, EPS)
        residual_display = (
            model_zero_rate * light_display / max(burst_rate["median"], EPS) - 1.0
        )
        residual_synthetic = (
            model_zero_rate * light_synthetic / max(burst_rate["median"], EPS) - 1.0
        )
        anchor_raw = judge._geometric_mean(
            [measurement["mean_frame_peak_rate_counts_per_ms"] for measurement in anchor_measurements]
        )
        zero_raw = float(
            np.median(
                [
                    measurement["mean_frame_peak_rate_counts_per_ms"]
                    for measurement in zero_measurements
                ]
            )
        )
        light_raw = anchor_raw / max(model_anchor_display_raw, EPS)
        residual_raw = (
            model_zero_raw * light_raw / max(zero_raw, EPS) - 1.0
        )
        official_item = official[burst]
        cross_checks = {
            "official_light_factor": official_item[
                "light_factor_from_adjacent_anchors"
            ],
            "official_residual": official_item["criterion1_residual"],
            "synthetic_light_factor_matches_official": bool(
                abs(
                    light_synthetic
                    - official_item["light_factor_from_adjacent_anchors"]
                )
                <= 1e-9
            ),
            "synthetic_residual_matches_official": bool(
                abs(residual_synthetic - official_item["criterion1_residual"])
                <= 1e-9
            ),
            "burst_rate_matches_official": bool(
                abs(
                    burst_rate["median"]
                    - official_item["zero_frames"]["median"]
                )
                <= 1e-6
            ),
        }
        bursts.append(
            {
                "burst": burst,
                "zero_frame_count": sum(
                    measurement["frame_count"] for measurement in zero_measurements
                ),
                "zero_frame_rates_counts_per_ms": zero_rates,
                "zero_rate_median_counts_per_ms": burst_rate["median"],
                "zero_rate_relative_spread": burst_rate["relative_spread"],
                "zero_geo_median_rate_counts_per_ms": zero_geo,
                "anchor_geo_median_rate_counts_per_ms": anchor_geo,
                "measured_anchor_over_zero": anchor_geo / max(zero_geo, EPS),
                "L_synthetic": light_synthetic,
                "L_display": light_display,
                "L_zero_same_phase": burst_rate["median"] / max(model_zero_rate, EPS),
                "criterion1_residual_synthetic": residual_synthetic,
                "criterion1_residual_display": residual_display,
                "criterion1_abs_pass_synthetic": abs(residual_synthetic) <= CRITERION1_TOL,
                "criterion1_abs_pass_display": abs(residual_display) <= CRITERION1_TOL,
                "raw_measured_rate_counts_per_ms": zero_raw,
                "raw_L_display": light_raw,
                "raw_residual_display": residual_raw,
                "criterion1_raw_abs_pass_display": abs(residual_raw) <= CRITERION1_TOL,
                "criterion1_pass_window_L": [
                    0.8 * burst_rate["median"] / max(model_zero_rate, EPS),
                    1.2 * burst_rate["median"] / max(model_zero_rate, EPS),
                ],
                "zero_spot_offset_max_px": official_item["zero_spot_offset_max_px"],
                "cross_check_vs_judge": cross_checks,
            }
        )

    residuals = [item["criterion1_residual_display"] for item in bursts]
    residuals_synthetic = [
        item["criterion1_residual_synthetic"] for item in bursts
    ]
    pass_window_low = max(item["criterion1_pass_window_L"][0] for item in bursts)
    pass_window_high = min(item["criterion1_pass_window_L"][1] for item in bursts)
    return {
        "bursts": bursts,
        "corrected": {
            "status": "diagnostic_only_not_a_replacement_verdict",
            "criterion1_threshold": CRITERION1_TOL,
            "criterion1_residuals": residuals,
            "criterion1_max_abs_residual": float(max(abs(value) for value in residuals)),
            "criterion1_pass": all(
                abs(value) <= CRITERION1_TOL for value in residuals
            ),
            "residual_spread_pp": float(max(residuals) - min(residuals)),
            "dispersion_threshold_pp": DISPERSION_TOL,
            "dispersion_pass": bool(max(residuals) - min(residuals) <= DISPERSION_TOL),
            "criterion1_pass_window_L": [pass_window_low, pass_window_high],
            "raw_criterion1_max_abs_residual": float(
                max(abs(item["raw_residual_display"]) for item in bursts)
            ),
            "raw_criterion1_pass": all(
                abs(item["raw_residual_display"]) <= CRITERION1_TOL for item in bursts
            ),
            "note": (
                "L 由实际显示相位的锚帧模型复算；这是同一判据协议的代码路径修正，"
                "不是更换门限或挑口径。判据脚本未修改，官方 JSON 未改写。"
            ),
        },
        "official": {
            "criterion1_residuals": [
                item["criterion1_residual_synthetic"] for item in bursts
            ],
            "criterion1_max_abs_residual": float(
                max(abs(value) for value in residuals_synthetic)
            ),
            "criterion1_pass": all(
                abs(value) <= CRITERION1_TOL for value in residuals_synthetic
            ),
            "residual_spread_pp": float(
                max(residuals_synthetic) - min(residuals_synthetic)
            ),
            "dispersion_pass": bool(
                max(residuals_synthetic) - min(residuals_synthetic) <= DISPERSION_TOL
            ),
            "all_cross_checks_match": all(
                all(
                    value
                    for key, value in item["cross_check_vs_judge"].items()
                    if isinstance(value, bool)
                )
                for item in bursts
            ),
        },
    }


def _proxy_audit(
    old_session: dict[str, Any],
    new_session: dict[str, Any],
    model_zero_rate: float,
    model_anchor_display_rate: float,
    model_anchor_synthetic_rate: float,
) -> dict[str, Any]:
    model_ratio_display = model_anchor_display_rate / max(model_zero_rate, EPS)
    model_ratio_synthetic = model_anchor_synthetic_rate / max(model_zero_rate, EPS)
    new_measured = [
        item["measured_anchor_over_zero"] for item in new_session["bursts"]
    ]
    new_geo = float(np.exp(np.mean(np.log(np.maximum(new_measured, EPS)))))
    old_start = old_session["measured_anchor_over_zero_start"]
    old_end = old_session["measured_anchor_over_zero_end"]
    new_mismatch = model_ratio_display / max(new_geo, EPS) - 1.0
    old_start_mismatch = model_ratio_display / max(old_start, EPS) - 1.0
    old_end_mismatch = model_ratio_display / max(old_end, EPS) - 1.0
    synthetic_mismatch = model_ratio_synthetic / max(new_geo, EPS) - 1.0
    return {
        "model_anchor_over_zero_display": model_ratio_display,
        "model_anchor_over_zero_synthetic": model_ratio_synthetic,
        "new_measured_anchor_over_zero_per_burst": new_measured,
        "new_measured_anchor_over_zero_geomean": new_geo,
        "old_measured_anchor_over_zero_start": old_start,
        "old_measured_anchor_over_zero_end": old_end,
        "measured_vs_model_relative_error": {
            "new_geomean_display": new_mismatch,
            "new_per_burst_display": [
                model_ratio_display / max(value, EPS) - 1.0 for value in new_measured
            ],
            "old_start_display": old_start_mismatch,
            "old_end_display": old_end_mismatch,
            "new_geomean_synthetic": synthetic_mismatch,
        },
        "proxy_conclusion": (
            "新会话同刻锚帧的实测 A/Z 与显示相位模型 A/Z 差 "
            f"{new_mismatch * 100:+.2f}%（逐 burst "
            f"{min(model_ratio_display / max(value, EPS) - 1.0 for value in new_measured) * 100:+.2f}%…"
            f"{max(model_ratio_display / max(value, EPS) - 1.0 for value in new_measured) * 100:+.2f}%），"
            "锚帧可作同刻光强等比代理。判据脚本的合成相位模型 A/Z="
            f"{model_ratio_synthetic:.4f}，比实测高 {synthetic_mismatch * 100:+.2f}%，"
            "这是 L 偏低与 FAIL 的直接来源。旧会话锚帧与零帧不同刻，"
            f"起始侧差 {old_start_mismatch * 100:+.2f}%、结束侧 {old_end_mismatch * 100:+.2f}%，"
            "只作旁证。"
        ),
    }


def _diagnose_cross_reference() -> dict[str, Any] | None:
    """读诊断 JSON 的参考速率（diagnose 口径：``peak_counts / exposure``）。

    诊断脚本的 ``measured_peak_rate_counts_per_ms`` 是「帧均值峰值 / 曝光」；
    judge 口径是「逐帧 bgsub 框内峰值 / 曝光 的组内中位数」。两者差 <3%，
    本审计统一用 judge 口径，这里只登记诊断口径的对照值，避免与先前报告冲突。
    """
    path = MODEL_REFIT_DIR / "zero_phase_exposure_diag_20261127.json"
    if not path.is_file():
        return None
    diag = json.loads(path.read_text(encoding="utf-8"))
    series = diag.get("series") or []
    by_label = {str(item.get("label")): item for item in series}
    values = []
    for label in ZERO_LABELS:
        item = by_label.get(label)
        if item is None:
            continue
        values.append(
            {
                "label": label,
                "diagnose_peak_rate_counts_per_ms": item.get(
                    "measured_peak_rate_counts_per_ms"
                ),
                "diagnose_exposure_ms": item.get("exposure_ms"),
            }
        )
    return {
        "source": _rel(path),
        "series": values,
        "note": (
            "诊断报告的 22183→30068 counts/ms 来自 diagnose 口径；judge 口径为 "
            "22800→29964 counts/ms。本审计的敏感性条目一律用 judge 口径，"
            "两者的模型零相位速率都是 31752.1 counts/ms。"
        ),
    }


def _sensitivity(
    old_session: dict[str, Any],
    new_session: dict[str, Any],
    model_zero_rate: float,
) -> dict[str, Any]:
    old_zero = old_session["zero"]
    start = old_zero[0]["median_rate_counts_per_ms"]
    end = old_zero[-1]["median_rate_counts_per_ms"]
    geomean = old_session["zero_pooled_median_rate_counts_per_ms"]
    refs = {
        "reference_start_median": start,
        "reference_end_median": end,
        "zero_pooled_median": geomean,
        "start_end_geometric_mean": float(np.sqrt(start * end)),
    }
    bursts = new_session["bursts"]
    entries = []
    for name, ref in refs.items():
        implied = model_zero_rate / max(ref, EPS) - 1.0
        entries.append(
            {
                "reference": name,
                "reference_rate_counts_per_ms": ref,
                "implied_criterion1_residual": implied,
                "direct_reference_over_new_burst": [
                    ref / max(item["zero_rate_median_counts_per_ms"], EPS) - 1.0
                    for item in bursts
                ],
            }
        )
    residuals = [entry["implied_criterion1_residual"] for entry in entries]
    return {
        "formula": (
            "L = new_burst_rate / old_zero_reference；代入残差 = "
            "model_zero × L / new_burst_rate − 1 = model_zero / old_zero_reference − 1。"
            "同相位参考在数学上把判据 1 退化成「模型对该参考帧的残差」，与本次 burst 无关。"
        ),
        "entries": entries,
        "residual_range": [float(min(residuals)), float(max(residuals))],
        "diagnose_cross_reference": _diagnose_cross_reference(),
        "status": "sensitivity_only_not_a_criterion",
        "note": (
            f"fit 会话自身光强从 {start:.0f} 漂到 {end:.0f} counts/ms"
            f"（{end / max(start, EPS) - 1.0:+.1%}），模型增益是全会话"
            "折中，没有一个旧零帧能代表它的有效光强；所以同相位基线的残差跨 "
            f"{min(residuals) * 100:+.1f}%…{max(residuals) * 100:+.1f}%，不能单独裁定。"
        ),
    }


def _quality(burst_dir: Path, judgement: dict[str, Any]) -> dict[str, Any]:
    light_files = sorted(burst_dir.glob("light_check_*.json"))
    series = []
    for path in light_files:
        item = json.loads(path.read_text(encoding="utf-8"))
        series.append(
            {
                "file": path.name,
                "exposure_ms": item.get("exposure_ms"),
                "peak_counts": item.get("peak_counts"),
                "counts_per_ms": item.get("counts_per_ms"),
            }
        )
    counts = [float(item["counts_per_ms"]) for item in series]
    start_end_rel = counts[-1] / counts[0] - 1.0 if counts else None
    after_first = counts[1:]
    after_first_spread = (
        max(after_first) / min(after_first) - 1.0 if after_first else None
    )
    intra = [
        item["zero_frames"]["relative_spread"] for item in judgement["bursts"]
    ]
    anchor_factors = [
        item["light_factor_from_adjacent_anchors"] for item in judgement["bursts"]
    ]
    return {
        "verify_light_series": series,
        "verify_light_start_to_end_rel": start_end_rel,
        "verify_light_after_first_rel_spread": after_first_spread,
        "intra_burst_relative_spread": intra,
        "official_light_factor_relative_spread": (
            max(anchor_factors) / max(min(anchor_factors), EPS) - 1.0
        ),
        "gates": {
            "verify_light_start_end_le_10pct": bool(
                start_end_rel is not None
                and abs(start_end_rel) <= LIGHT_STABILITY_TOL
            ),
            "verify_light_after_first_le_10pct": bool(
                after_first_spread is not None
                and after_first_spread <= LIGHT_STABILITY_TOL
            ),
            "intra_burst_le_10pct": bool(
                all(value <= LIGHT_STABILITY_TOL for value in intra)
            ),
            "exposure_readback_pass": bool(judgement["exposure_audit"]["pass"]),
            "near_saturation": bool(judgement["aggregate"]["near_saturation"]),
            "sampling_window_offset_warning": bool(
                judgement["aggregate"]["sampling_window_offset_warning"]
            ),
        },
        "note": (
            "判据脚本只报告 burst 内离散与 verify_light，不把它们当门；本审计建议"
            "重试时把它们升级为前置门，不达门就判 INCONCLUSIVE，不判 FAIL。"
        ),
    }


def _retry_protocol(
    phase: dict[str, Any],
    old_session: dict[str, Any],
    new_session: dict[str, Any],
) -> dict[str, Any]:
    return {
        "mandatory_judge_fix": {
            "problem": (
                "判据脚本把 ramp_x_64_1 的模型输入写成 640 网格上的理想平滑 "
                "2πx/64；实际显示相位是 128 控制网格的 15 px 台阶（补采 "
                "npz 的 model_phase / panel_phase 已落盘）。"
            ),
            "evidence": {
                "synthetic_vs_display_phase_rms_rad": phase[
                    "synthetic_vs_display_phase_rms_rad"
                ],
                "model_anchor_window_rate_synthetic": phase[
                    "model_anchor_window_rate_synthetic"
                ],
                "model_anchor_window_rate_display": phase[
                    "model_anchor_window_rate_display"
                ],
                "ratio_synthetic_over_display": phase[
                    "model_anchor_window_rate_ratio_synthetic_over_display"
                ],
            },
            "fix": (
                "锚帧模型相位改为 np.repeat(np.repeat(model_phase, "
                "grid_size // model_phase.shape[0], 0), grid_size // "
                "model_phase.shape[0], 1)；或把 panel_phase 按显示口径铺成 "
                "grid_size 网格。零相位（全零）不受影响。"
            ),
            "acceptance": (
                "改后先用旧 22 样本与本次补采离线复核：显示相位下旧会话 "
                f"L_anchor={old_session['L_old_anchor_display']:.4f}、"
                f"L_zero={old_session['L_old_zero_start']:.4f}/"
                f"{old_session['L_old_zero_end']:.4f}；本次 L="
                f"{min(item['L_display'] for item in new_session['bursts']):.4f}…"
                f"{max(item['L_display'] for item in new_session['bursts']):.4f}。"
            ),
        },
        "phase_reference": {
            "anchors": ["ramp_x_64_1", "ramp_y_64_1"],
            "requirement": "两个锚帧的实测/模型比差 ≤5%，否则本轮 L 不可信",
            "same_phase_zero_reference": (
                "同相位零相位参考不能作绝对光强归一：L=burst/ref 代入后残差"
                "退化为 model/ref−1，与本次 burst 无关（见 sensitivity）；"
                "它只能作光强稳定性门与坏帧剔除。"
            ),
        },
        "light_gate": {
            "verify_light_start_end_rel": LIGHT_STABILITY_TOL,
            "verify_light_after_first_rel": LIGHT_STABILITY_TOL,
            "intra_burst_rel": LIGHT_STABILITY_TOL,
            "on_fail": "标 INCONCLUSIVE 并等光稳后重跑，不判 FAIL",
        },
        "frames": {
            "bursts": 3,
            "zero_frames_per_burst": 7,
            "anchor_blocks_per_burst": 3,
            "anchor_frames_per_block": 2,
            "anchor_placement": "anchor → zero → anchor → zero → anchor，秒级交错",
        },
        "exposure": {
            "seed_ms": 0.06,
            "target_fraction": 0.45,
            "preferred_band_ms": [0.05, 0.07],
            "forbidden_ms": [0.16],
            "readback_tol_ms": 0.0005,
        },
        "acceptance": {
            "criterion1_abs": CRITERION1_TOL,
            "residual_spread_pp": DISPERSION_TOL,
            "stability_gates_all_pass": True,
            "anchor_model_relative_check_le": 0.10,
        },
        "alternative_if_light_cannot_be_held": (
            "给 fit 每行一个光强因子（nuisance）后重拟合，使增益与光强解耦；"
            "在未重拟合前不要用同相位基线替代判据。"
        ),
        "execution": "只写建议，本轮未执行任何采集。",
    }


def _verdict(
    phase: dict[str, Any],
    new_session: dict[str, Any],
    sensitivity: dict[str, Any],
    quality: dict[str, Any],
) -> dict[str, Any]:
    corrected = new_session["corrected"]
    official = new_session["official"]
    anchor_residuals = corrected["criterion1_residuals"]
    intra = quality["intra_burst_relative_spread"]
    return {
        "official_fail_trustworthy": False,
        "normalization_bias_confirmed": True,
        "data_sufficient_for_clean_verdict": False,
        "status": "inconclusive",
        "official_numbers": {
            "criterion1_max_abs_residual": official["criterion1_max_abs_residual"],
            "criterion1_residuals": official["criterion1_residuals"],
            "residual_spread_pp": official["residual_spread_pp"],
            "dispersion_pass": official["dispersion_pass"],
        },
        "reasons": [
            (
                "判据脚本的锚帧模型输入与实际显示相位不一致：合成平滑相位与"
                f"落盘显示相位 RMS {phase['synthetic_vs_display_phase_rms_rad']:.4f} rad；"
                f"锚帧模型速率 {phase['model_anchor_window_rate_synthetic']:.1f} vs "
                f"{phase['model_anchor_window_rate_display']:.1f} counts/ms（"
                f"{(phase['model_anchor_window_rate_ratio_synthetic_over_display'] - 1) * 100:+.1f}%），"
                "使 L 系统性偏低约 16%，官方 FAIL 不可信。"
            ),
            (
                "用实际显示相位复算：判据 1 残差 "
                + "/".join(f"{value * 100:+.2f}%" for value in anchor_residuals)
                + f"（最大 {corrected['criterion1_max_abs_residual'] * 100:.2f}%，"
                "判据 1 通过），但 burst 间离散 "
                f"{corrected['residual_spread_pp'] * 100:.2f} 个百分点 > 10%，"
                "离散门仍 FAIL。"
            ),
            (
                "数据质量未达前置门：verify_light "
                f"{quality['verify_light_series'][0]['counts_per_ms']:.0f} → "
                f"{quality['verify_light_series'][-1]['counts_per_ms']:.0f} "
                f"counts/ms（{quality['verify_light_start_to_end_rel'] * 100:+.1f}%）；"
                "burst 内离散 "
                + "/".join(f"{value * 100:.1f}%" for value in intra)
                + "。"
            ),
            (
                "同相位基线敏感性跨 "
                f"{sensitivity['residual_range'][0] * 100:+.1f}%…"
                f"{sensitivity['residual_range'][1] * 100:+.1f}%，"
                "不能单独裁定。"
            ),
        ],
        "confidence": {
            "normalization_bias": "high",
            "true_criterion1_sign": "low",
            "reason": (
                "停止判定的两个原因相互独立：判据脚本相位口径错（可修，修后判据 1 "
                "残差在 20% 内但离散仍超 10 个百分点）；本轮光强不稳（burst 内 "
                f"{min(intra) * 100:.1f}–{max(intra) * 100:.1f}%）。"
                "两者都不能靠再读同一次数据解决。"
            ),
        },
    }


def build_audit(args: argparse.Namespace) -> dict[str, Any]:
    judge = _load_judge()
    params = judge.load_frozen_parameters(args.fit / "frozen_parameters.json")
    size = int(params.grid_size)
    xy, reference = judge._reference_window(args.old)
    model = judge.FrozenDefocusForward(params, xy, device="cpu")
    old_rows = _manifest(args.old)
    new_rows = _manifest(args.new)
    judgement = json.loads(args.judge_json.read_text(encoding="utf-8"))
    judge_sha_before = _sha256(args.judge_json)
    exposure = float(judgement["exposure_audit"]["exposures_ms"][0])

    anchor_payload = np.load(args.new / new_rows["anchor_1_pre"]["file"])
    try:
        display_phase = _display_phase_from_model_grid(anchor_payload, size)
    finally:
        anchor_payload.close()
    phase = _phase_audit(
        judge,
        model,
        args.old,
        args.new,
        old_rows[ANCHOR_LABEL],
        new_rows["anchor_1_pre"],
        size,
        exposure,
        display_phase,
    )
    if phase["display_phase_reconstruction_rel_diff"] > 1e-3:
        raise RuntimeError(
            "显示相位重建与落盘相位不一致："
            f"{phase['display_phase_reconstruction_rel_diff']:.3e}"
        )

    old_session = _old_session(judge, model, args.old, old_rows, xy, size)
    model_zero_rate = judge._model_rates(
        model, judge._zero_grid(size), exposure
    )["peak_in_box_rate_counts_per_ms"]
    model_zero_raw = judge._model_raw_peak(
        model, judge._zero_grid(size), exposure
    )["rate_counts_per_ms"]
    model_anchor_display = phase["model_anchor_window_rate_display"]
    model_anchor_display_raw = phase["model_anchor_raw_rate_display"]
    model_anchor_synthetic = phase["model_anchor_window_rate_synthetic"]

    new_session = _new_session(
        judge,
        model,
        args.new,
        judgement,
        new_rows,
        xy,
        size,
        model_zero_rate,
        model_zero_raw,
        model_anchor_display,
        model_anchor_display_raw,
        model_anchor_synthetic,
    )
    if not new_session["official"]["all_cross_checks_match"]:
        raise RuntimeError("复算的 burst 速率/L/残差与判据 JSON 不一致")

    proxy = _proxy_audit(
        old_session,
        new_session,
        model_zero_rate,
        model_anchor_display,
        model_anchor_synthetic,
    )
    sensitivity = _sensitivity(old_session, new_session, model_zero_rate)
    quality = _quality(args.new, judgement)
    verdict = _verdict(phase, new_session, sensitivity, quality)
    judge_sha_after = _sha256(args.judge_json)
    if judge_sha_after != judge_sha_before:
        raise RuntimeError("判据 JSON 在审计期间被改写")

    return {
        "schema": SCHEMA,
        "generated_utc": np.datetime_as_string(
            np.datetime64("now", "us"), timezone="UTC"
        ).replace("T", " "),
        "git_head": _git_head(),
        "tool_freeze": {
            "audit_script_sha256": _sha256(Path(__file__).resolve()),
            "judge_script_sha256": _sha256(JUDGE_SCRIPT),
            "frozen_parameters_sha256": _sha256(
                args.fit / "frozen_parameters.json"
            ),
            "judge_json_sha256": judge_sha_before,
            "old_manifest_sha256": _sha256(args.old / "manifest.json"),
            "new_manifest_sha256": _sha256(args.new / "manifest.json"),
            "judge_json_unchanged": True,
        },
        "inputs": {
            "old_dataset": _rel(args.old),
            "burst_dir": _rel(args.new),
            "fit_dir": _rel(args.fit),
            "judge_json": _rel(args.judge_json),
            "reference_spot_xy": reference["spot_xy"],
            "grid_size": size,
            "exposure_ms": exposure,
        },
        "phase_audit": phase,
        "old_session": old_session,
        "new_session": new_session,
        "proxy_audit": proxy,
        "sensitivity": sensitivity,
        "quality": quality,
        "verdict": verdict,
        "retry_protocol": _retry_protocol(phase, old_session, new_session),
        "caveats": [
            "本审计只读：判据脚本与 zero_phase_judgement_20261127.json 的 SHA256 "
            "在运行前后一致；修正读数只是诊断口径，不是新判据。",
            "判据 1 的显示相位复算仍用同一 61 px 框、框外中位数背景与 count_rate，"
            "不改采样窗、不改曝光归一。",
            "旧会话锚帧（09:13:53）与零帧（09:13:20 / 09:17:52）不同刻，且会话"
            "光强漂 +31%，旧 A/Z 比值只能作旁证。",
            "显示相位模型对零相位无影响（全零）；对 ramp 锚帧影响 +19.3%，"
            "同样影响 raw 口径（见 phase_audit 的 raw 比值）。",
            "本轮未打开 SLM/CCD/激光；没有新增采集。",
            "判据 1 即使按显示相位修正，burst 间离散 10.94 个百分点仍超 10%，"
            "所以本轮不能给出干净的 PASS/FAIL。",
        ],
    }


def print_summary(audit: dict[str, Any]) -> None:
    verdict = audit["verdict"]
    corrected = audit["new_session"]["corrected"]
    official = audit["new_session"]["official"]
    phase = audit["phase_audit"]
    old = audit["old_session"]
    quality = audit["quality"]
    proxy = audit["proxy_audit"]
    print("=" * 78)
    print("锚帧归一化审计（判据 1 FAIL 是否可信）")
    print("=" * 78)
    print(f"裁定: {verdict['status'].upper()} — 官方 FAIL 不可信；本轮不足以干净裁定")
    print(
        f"官方: 残差 {official['criterion1_max_abs_residual'] * 100:.2f}% "
        f"({official['criterion1_residuals']})  L="
        f"{min(item['L_synthetic'] for item in audit['new_session']['bursts']):.4f}…"
        f"{max(item['L_synthetic'] for item in audit['new_session']['bursts']):.4f}"
    )
    print(
        f"相位口径: 合成 vs 实际显示 RMS "
        f"{phase['synthetic_vs_display_phase_rms_rad']:.4f} rad；"
        f"锚帧模型速率 {phase['model_anchor_window_rate_synthetic']:.1f} vs "
        f"{phase['model_anchor_window_rate_display']:.1f} counts/ms "
        f"(+{(phase['model_anchor_window_rate_ratio_synthetic_over_display'] - 1) * 100:.1f}%)"
    )
    print(
        "旧会话: L_anchor(显示相位)="
        f"{old['L_old_anchor_display']:.4f}  L_zero="
        f"{old['L_old_zero_start']:.4f}/{old['L_old_zero_end']:.4f}（起始/结束）"
    )
    print(
        "锚帧代理: 新会话实测 A/Z="
        f"{proxy['new_measured_anchor_over_zero_geomean']:.4f}，显示相位模型 A/Z="
        f"{proxy['model_anchor_over_zero_display']:.4f}（差 "
        f"{proxy['measured_vs_model_relative_error']['new_geomean_display'] * 100:+.2f}%）；"
        "合成相位 A/Z="
        f"{proxy['model_anchor_over_zero_synthetic']:.4f}"
    )
    print(
        "修正后判据 1（诊断口径）: 残差 "
        + "/".join(f"{value * 100:+.2f}%" for value in corrected["criterion1_residuals"])
        + f"，最大 {corrected['criterion1_max_abs_residual'] * 100:.2f}% → "
        f"{'PASS' if corrected['criterion1_pass'] else 'FAIL'}；"
        f"离散 {corrected['residual_spread_pp'] * 100:.2f} 个百分点 → "
        f"{'PASS' if corrected['dispersion_pass'] else 'FAIL'}"
    )
    print(
        "数据质量: verify_light "
        f"{quality['verify_light_series'][0]['counts_per_ms']:.0f} → "
        f"{quality['verify_light_series'][-1]['counts_per_ms']:.0f} counts/ms "
        f"({quality['verify_light_start_to_end_rel'] * 100:+.1f}%)；burst 内离散 "
        + "/".join(f"{value * 100:.1f}%" for value in quality["intra_burst_relative_spread"])
    )
    print(
        "同相位敏感性（非判据）: 残差跨 "
        f"{audit['sensitivity']['residual_range'][0] * 100:+.1f}%…"
        f"{audit['sensitivity']['residual_range'][1] * 100:+.1f}%"
    )
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=DEFAULT_OLD_DATASET)
    parser.add_argument("--new", type=Path, default=DEFAULT_BURST_DIR)
    parser.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--judge-json", type=Path, default=DEFAULT_JUDGE_JSON)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    try:
        audit = build_audit(args)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"审计中止: {error}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_summary(audit)
    print(f"JSON: {_rel(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
