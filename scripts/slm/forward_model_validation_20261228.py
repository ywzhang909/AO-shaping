# -*- coding: utf-8 -*-
"""同光路前向模型离线验证（设备停机期间）。

用 v4 正式采集的 transfer 实测帧，对可用冻结前向模型做留出样本误差与
实测-预测诊断。全程不开相机/SLM，不改动原始数据与冻结判据；结论为离线推断。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _rel in ("", "src"):
    _path = str(ROOT / _rel)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.algorithm.signal_processing.forward_residual_layers import ZeroOrderLayer
from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics
from ao_shaping.utils.wavefront.pupil_gate import PupilGate
from scripts.slm.mil_transfer_frozen_gate_20261222 import (
    FROZEN_ANALYSIS_JSON,
    FROZEN_CAPTURE,
    FROZEN_CONFIG_JSON,
    PLATES_DIR,
    _group_metrics,
    _sha256_array,
    load_frozen_baseline,
)
from scripts.slm.target_phase_inversion_bench_capture_20261211 import _sample_window
from scripts.slm.target_phase_predict_20261211 import _psf_aware_params, panel_grid

logger = logging.getLogger(__name__)

SCHEMA = "forward_model_validation/1"
DEFAULT_CHECKPOINT = (
    ROOT / "data/slm_models/22030108/latest/frozen_parameters.json"
)
TOOL_PLATES_DIR = ROOT / "data/debug/target_phase_tool_20261211/phases"
PUPIL_CENTRE = (1050.0, 712.5)
DEFAULT_GATE_RADIUS = 487.0
DEFAULT_PSF_SIGMA = (16.0 / 2.35482, 14.0 / 2.35482)
SHAPES = ("cross", "star")
REPEATS = 5
GRAY_SCALE = 993.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_checkpoint(path: Path) -> tuple[FrozenDefocusParameters, dict[str, Any]]:
    """读取检查点并返回冻结参数与可追溯元信息。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    params = FrozenDefocusParameters.from_dicts(
        raw,
        raw["ramp_matrix"],
        grid_size=raw["grid_size"],
        fft_size=raw["fft_size"],
        pixel_samples=raw["pixel_samples"],
    ).effective_parameters()
    meta = {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "grid_size": int(raw["grid_size"]),
        "origin_xy": [float(v) for v in raw["origin"]],
        "ramp_matrix": [[float(v) for v in row] for row in raw["ramp_matrix"]],
        "gain": float(raw["gain"]),
        "background": float(raw["background"]),
        "defocus_diopter": float(raw.get("defocus_diopter", 0.0)),
        "sigma_ccd_px": float(raw.get("sigma_ccd_px", 0.0)),
    }
    if "zero_order" in raw:
        meta["zero_order"] = raw["zero_order"]
        meta["psf_sigma_ccd_px"] = list(params.blaze_sigma_actual_ccd_px)
    return params, meta


def plate_provenance(shape: str) -> tuple[np.ndarray, dict[str, Any]]:
    """加载 transfer 相位盘并核对 v4 冻结配置与灰度侧车的一致性。"""
    config = json.loads(FROZEN_CONFIG_JSON.read_text(encoding="utf-8"))
    entry = config["plates"][f"{shape}_transfer"]
    phase_path = Path(entry["phase_path"])
    gray_path = Path(entry["gray_path"])
    rad_path = PLATES_DIR / f"{shape}_transfer_phase_rad.npy"
    rad = np.asarray(np.load(rad_path), dtype=np.float64)
    gray = np.asarray(np.load(gray_path))
    wrapped_gray = np.rint(
        np.remainder(rad, 2.0 * np.pi) * (GRAY_SCALE / (2.0 * np.pi))
    ).astype(gray.dtype)
    gray_sha = hashlib.sha256(gray_path.read_bytes()).hexdigest()
    provenance = {
        "shape": shape,
        "phase_path_in_frozen_config": str(phase_path),
        "phase_path_exists": phase_path.exists(),
        "phase_sha256_in_frozen_config": entry.get("phase_sha256"),
        "gray_path": str(gray_path),
        "gray_path_exists": gray_path.exists(),
        "gray_sha256_in_frozen_config": entry.get("gray_sha256"),
        "gray_sha256_actual": gray_sha,
        "gray_sha256_matches": gray_sha == entry.get("gray_sha256"),
        "phase_rad_path": str(rad_path),
        "phase_rad_sha256": hashlib.sha256(rad_path.read_bytes()).hexdigest(),
        "phase_rad_wraps_to_frozen_gray": bool(np.array_equal(wrapped_gray, gray)),
        "phase_rad_shape": list(rad.shape),
    }
    return rad, provenance


def frames_provenance(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """校验 v4 实测帧文件名与冻结清单 sha256。"""
    expected = {
        str(rec["label"]): str(rec["sha256"])
        for rec in analysis["records"]
        if rec["label"].endswith(tuple(f"_{i:03d}" for i in range(REPEATS)))
    }
    rows = []
    for shape in SHAPES:
        for index in range(REPEATS):
            label = f"{shape}_transfer_{index:03d}"
            path = FROZEN_CAPTURE / f"{label}.npy"
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(
                {
                    "label": label,
                    "path": str(path),
                    "sha256_matches": actual == expected.get(label),
                    "sha256": actual,
                }
            )
    return rows


def sampled_metrics(
    sampled: np.ndarray, objective: Any, frozen: dict[str, Any], shape: str
) -> dict[str, float | None]:
    """在相机采样网格上按冻结分母与目标计算三指标。"""
    m = image_metrics(sampled, objective)
    values = np.asarray(sampled, dtype=np.float64)
    frozen_e0 = float(frozen["total_energy"])
    flat_core_mean = float(frozen["flat_core_mean_by_shape"][shape])
    return {
        "ee_roi": (float(values[objective.box].sum()) / frozen_e0) if frozen_e0 > 0 else 0.0,
        "cv": (
            float(values[objective.core].std()) / flat_core_mean
            if flat_core_mean > 0
            else None
        ),
        "target_pearson": m["target_pearson"],
        "target_peak": float(m["target_peak"]),
        "mean": float(m["mean"]),
        "legacy_per_frame_cv": m["cv"],
        "ee_roi_window_denom": float(m["ee_roi"]),
        "window_peak": float(values.max()),
    }


def fit_affine_nuisance(
    prediction: np.ndarray, measured_samples: Sequence[np.ndarray]
) -> dict[str, float]:
    """最小二乘拟合 实测 ≈ scale * 预测 + offset（仅强度侧 nuisance）。"""
    pred = np.asarray(prediction, dtype=np.float64).ravel()
    blocks = [
        np.column_stack([pred, np.ones_like(pred)])
        for _ in measured_samples
    ]
    design = np.concatenate(blocks, axis=0)
    target = np.concatenate(
        [np.asarray(m, dtype=np.float64).ravel() for m in measured_samples]
    )
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return {"scale": float(coef[0]), "offset": float(coef[1])}


def apply_affine(prediction: np.ndarray, nuisance: dict[str, float]) -> np.ndarray:
    return float(nuisance["scale"]) * np.asarray(prediction, dtype=np.float64) + float(
        nuisance["offset"]
    )


def _diagnostics(prediction: np.ndarray, measured: np.ndarray) -> dict[str, float | None]:
    pred = np.asarray(prediction, dtype=np.float64)
    meas = np.asarray(measured, dtype=np.float64)
    diff = meas - pred
    pred_std = float(pred.std())
    meas_std = float(meas.std())
    pearson = (
        float(np.corrcoef(meas.ravel(), pred.ravel())[0, 1])
        if pred_std > 0 and meas_std > 0
        else None
    )
    return {
        "sampled_pearson": pearson,
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "relative_l2": float(
            np.linalg.norm(diff) / max(np.linalg.norm(meas), 1e-12)
        ),
        "peak_ratio": float(pred.max() / max(meas.max(), 1e-12)),
        "total_ratio": float(pred.sum() / max(meas.sum(), 1e-12)),
    }


def _build_forward(
    variant: str,
    params: FrozenDefocusParameters,
    xy: np.ndarray,
    device: str,
    sigma: tuple[float, float] = DEFAULT_PSF_SIGMA,
) -> FrozenDefocusForward:
    if variant == "bench_gate_psf":
        gated, _ = _psf_aware_params(params, xy, sigma)
        gate = PupilGate(centre_xy_px=PUPIL_CENTRE, radius_px=DEFAULT_GATE_RADIUS)
        return FrozenDefocusForward(
            gated, xy, device=device, pupil_gate=gate, amplitude_gate=gate
        )
    if variant == "plate_generation":
        return FrozenDefocusForward(params, xy, device=device)
    raise ValueError(f"未知前向变体: {variant}")


def _predict(
    forward: FrozenDefocusForward,
    phase_grid: np.ndarray,
    exposure_ms: float,
    device: str,
) -> np.ndarray:
    phase = torch.as_tensor(phase_grid.astype("float32"), device=device)
    with torch.no_grad():
        out = forward.predict(phase, exposure_ms=exposure_ms)
    return out[0].detach().cpu().numpy().astype(np.float64)


def run_validation(
    out_dir: Path,
    *,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    device: str = "cpu",
    exposure_ms: float = 1.2,
    anchor_frames: int = 2,
    variants: Sequence[str] = ("bench_gate_psf", "plate_generation"),
) -> dict[str, Any]:
    """执行离线验证并把 JSON 与中文说明写入 ``out_dir``。"""
    analysis = json.loads(FROZEN_ANALYSIS_JSON.read_text(encoding="utf-8"))
    frozen = analysis["frozen_denominators"]
    params, ckpt_meta = load_checkpoint(checkpoint)
    manifest = json.loads((PLATES_DIR / "manifest.json").read_text(encoding="utf-8"))
    declared_sha = manifest.get("checkpoint_sha256")
    ckpt_meta["declared_in_offzero_manifest"] = declared_sha
    ckpt_meta["matches_plate_generation"] = ckpt_meta["sha256"] == declared_sha

    frames_meta = frames_provenance(analysis)
    plates: dict[str, dict[str, Any]] = {}
    for shape in SHAPES:
        rad, prov = plate_provenance(shape)
        pitch = 1920 // int(ckpt_meta["grid_size"])
        rows = 1200 // pitch if 1200 % pitch == 0 else 0
        grid = panel_grid(rad, int(ckpt_meta["grid_size"]))
        prov["phase_grid_shape"] = list(grid.shape)
        prov["phase_grid_visible_rows"] = int(rows)
        prov["phase_grid_zero_rows"] = int(grid.shape[0] - rows)
        prov["phase_grid_sha256"] = _sha256_array(grid)
        plates[shape] = {"rad": rad, "grid": grid, "provenance": prov}

    baselines = {shape: load_frozen_baseline(shape) for shape in SHAPES}
    measured: dict[str, list[dict[str, Any]]] = {shape: [] for shape in SHAPES}
    for shape in SHAPES:
        baseline = baselines[shape]
        for index in range(REPEATS):
            label = f"{shape}_transfer_{index:03d}"
            frame = np.load(FROZEN_CAPTURE / f"{label}.npy")
            sampled = _sample_window(frame, baseline.camera_xy)
            frozen_metrics = _group_metrics(
                frame, baseline.camera_xy, baseline.objective, frozen, shape
            )
            measured[shape].append(
                {
                    "label": label,
                    "repeat": index,
                    "sampled": sampled,
                    "frozen_metrics": {
                        k: frozen_metrics[k]
                        for k in ("ee_roi", "cv", "target_pearson")
                    },
                    "frozen_metrics_full": frozen_metrics,
                }
            )

    predictions: dict[str, dict[str, np.ndarray]] = {v: {} for v in variants}
    variant_meta: dict[str, dict[str, Any]] = {}
    for variant in variants:
        meta: dict[str, Any] = {
            "description": (
                "PSF-aware 参数 + 相/幅双门控（半径 487 px），与反演/预测链一致"
                if variant == "bench_gate_psf"
                else "原始检查点参数，无门控，与 transfer 相位盘生成时一致"
            ),
            "gate_radius_px": DEFAULT_GATE_RADIUS if variant == "bench_gate_psf" else None,
            "psf_sigma_ccd_px": (
                list(DEFAULT_PSF_SIGMA) if variant == "bench_gate_psf" else None
            ),
        }
        residual = variant == "bench_gate_psf" and "zero_order" in ckpt_meta
        sigma = params.blaze_sigma_actual_ccd_px if residual else DEFAULT_PSF_SIGMA
        if residual:
            meta.update(psf_sigma_ccd_px=list(sigma), zero_order=ckpt_meta["zero_order"],
                        description="双门控、拟合PSF与零级补偿")
        for shape in SHAPES:
            xy = baselines[shape].camera_xy
            forward = _build_forward(variant, params, xy, device, sigma)
            predictions[variant][shape] = _predict(
                forward, plates[shape]["grid"], exposure_ms, device
            )
            if residual:
                layer = ZeroOrderLayer(**ckpt_meta["zero_order"])
                predictions[variant][shape] += layer.pattern(xy, exposure_ms)
        variant_meta[variant] = meta

    # 锚点只取 anchor_shape 的前 anchor_frames 帧；其余全部留出。
    anchor_shape = SHAPES[0]
    anchor_indices = list(range(min(anchor_frames, REPEATS)))
    holdout_plan = {
        shape: list(range(REPEATS)) if shape != anchor_shape else list(
            range(anchor_frames, REPEATS)
        )
        for shape in SHAPES
    }

    variants_out: dict[str, Any] = {}
    for variant in variants:
        nuisance = fit_affine_nuisance(
            predictions[variant][anchor_shape],
            [
                measured[anchor_shape][i]["sampled"]
                for i in anchor_indices
            ],
        )
        frames_out: list[dict[str, Any]] = []
        for shape in SHAPES:
            objective = baselines[shape].objective
            pred_raw = predictions[variant][shape]
            pred_cal = apply_affine(pred_raw, nuisance)
            pred_raw_metrics = sampled_metrics(pred_raw, objective, frozen, shape)
            pred_cal_metrics = sampled_metrics(pred_cal, objective, frozen, shape)
            for row in measured[shape]:
                repeat = row["repeat"]
                split = (
                    "anchor"
                    if shape == anchor_shape and repeat in anchor_indices
                    else "holdout"
                )
                frames_out.append(
                    {
                        "label": row["label"],
                        "shape": shape,
                        "repeat": repeat,
                        "split": split,
                        "measured_frozen_metrics": row["frozen_metrics"],
                        "predicted_metrics_raw": pred_raw_metrics,
                        "predicted_metrics_calibrated": pred_cal_metrics,
                        "diagnostics_raw": _diagnostics(
                            pred_raw, row["sampled"]
                        ),
                        "diagnostics_calibrated": _diagnostics(
                            pred_cal, row["sampled"]
                        ),
                    }
                )

        def _median(
            split: str, path_key: str, rows: list[dict[str, Any]]
        ) -> dict[str, float | None]:
            out: dict[str, float | None] = {}
            for metric in ("ee_roi", "cv", "target_pearson"):
                vals = [
                    f[path_key][metric]
                    for f in rows
                    if f["split"] == split and f[path_key][metric] is not None
                ]
                out[metric] = float(np.median(vals)) if vals else None
            return out

        variants_out[variant] = {
            "meta": variant_meta[variant],
            "nuisance_affine": nuisance,
            "anchor_labels": [
                f"cross_transfer_{i:03d}" for i in anchor_indices
            ],
            "holdout_labels": [
                f["label"] for f in frames_out if f["split"] == "holdout"
            ],
            "measured_frozen_medians": {
                split: _median(split, "measured_frozen_metrics", frames_out)
                for split in ("anchor", "holdout")
            },
            "predicted_raw_medians": {
                split: _median(split, "predicted_metrics_raw", frames_out)
                for split in ("anchor", "holdout")
            },
            "predicted_calibrated_medians": {
                split: _median(split, "predicted_metrics_calibrated", frames_out)
                for split in ("anchor", "holdout")
            },
            "diagnostics_raw_medians": {
                split: {
                    k: (
                        float(
                            np.median(
                                [
                                    f["diagnostics_raw"][k]
                                    for f in frames_out
                                    if f["split"] == split
                                    and f["diagnostics_raw"][k] is not None
                                ]
                            )
                        )
                        if any(
                            f["split"] == split
                            and f["diagnostics_raw"][k] is not None
                            for f in frames_out
                        )
                        else None
                    )
                    for k in (
                        "sampled_pearson",
                        "rmse",
                        "relative_l2",
                        "peak_ratio",
                        "total_ratio",
                    )
                }
                for split in ("anchor", "holdout")
            },
            "diagnostics_calibrated_medians": {
                split: {
                    k: (
                        float(
                            np.median(
                                [
                                    f["diagnostics_calibrated"][k]
                                    for f in frames_out
                                    if f["split"] == split
                                    and f["diagnostics_calibrated"][k] is not None
                                ]
                            )
                        )
                        if any(
                            f["split"] == split
                            and f["diagnostics_calibrated"][k] is not None
                            for f in frames_out
                        )
                        else None
                    )
                    for k in (
                        "sampled_pearson",
                        "rmse",
                        "relative_l2",
                        "peak_ratio",
                        "total_ratio",
                    )
                }
                for split in ("anchor", "holdout")
            },
            "frames": frames_out,
        }

    result = {
        "schema": SCHEMA,
        "created_utc": _utc_now(),
        "device_touched": False,
        "exposure_ms": float(exposure_ms),
        "device": device,
        "checkpoint": ckpt_meta,
        "plates": {k: v["provenance"] for k, v in plates.items()},
        "frames_sha_verified": all(
            row["sha256_matches"] for row in frames_meta
        ),
        "frames_sha": frames_meta,
        "frozen_denominators": frozen,
        "metric_source": analysis["metric_source"],
        "variants": variants_out,
        "conclusion_scope": (
            "离线推断：仅用历史实测帧与可用检查点核对前向误差边界；"
            "检查点与相位盘生成时不一致，不据此改写冻结判据或历史结论。"
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "README.md").write_text(_render_report(result), encoding="utf-8")
    return result


def _fmt(v: float | None, digits: int = 6) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}g}"


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# 同光路前向模型离线验证记录",
        "",
        f"- 生成时间（UTC）：{result['created_utc']}",
        "- 设备状态：未开相机、未开空间光调制器、未改原始数据或冻结判据",
        "- 结论范围：离线推断，仅提供误差边界与诊断，不翻案",
        "",
        "## 检查点与数据溯源",
        "",
        f"- 当前检查点网格：{result['checkpoint']['grid_size']}，"
        f"原点：{result['checkpoint']['origin_xy']}",
        f"- 当前检查点哈希：`{result['checkpoint']['sha256']}`",
        f"- 离轴相位盘清单声明哈希：`{result['checkpoint']['declared_in_offzero_manifest']}`",
        f"- 是否与相位盘生成时一致：{result['checkpoint']['matches_plate_generation']}",
        f"- 实测帧哈希校验：{result['frames_sha_verified']}",
        "",
        "## 相位盘溯源",
        "",
    ]
    for shape, prov in result["plates"].items():
        lines.append(
            f"- {shape}：冻结配置中的相位路径存在={prov['phase_path_exists']}，"
            f"灰度文件哈希匹配={prov['gray_sha256_matches']}，"
            f"离轴相位盘回卷后与灰度一致={prov['phase_rad_wraps_to_frozen_gray']}，"
            f"控制网格可见行={prov['phase_grid_visible_rows']}/{prov['phase_grid_shape'][0]}"
        )
    lines.extend(["", "## 前向变体与留出误差", ""])
    for variant, block in result["variants"].items():
        nuis = block["nuisance_affine"]
        lines.extend(
            [
                f"### {variant}",
                "",
                f"- 说明：{block['meta']['description']}",
                f"- 锚点仿射 nuisance：scale={_fmt(nuis['scale'])}, offset={_fmt(nuis['offset'])}",
                f"- 锚点帧：{', '.join(block['anchor_labels'])}",
                f"- 留出帧：{', '.join(block['holdout_labels'])}",
                "",
                "| 口径 | EE_ROI 中位 | CV 中位 | Pearson 中位 | RMSE 中位 | 相对 L2 中位 | 采样相关中位 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        hold = "holdout"
        meas = block["measured_frozen_medians"][hold]
        pred_raw = block["predicted_raw_medians"][hold]
        pred_cal = block["predicted_calibrated_medians"][hold]
        diag_raw = block["diagnostics_raw_medians"][hold]
        diag_cal = block["diagnostics_calibrated_medians"][hold]
        lines.append(
            f"| 实测冻结（留出） | {_fmt(meas['ee_roi'])} | {_fmt(meas['cv'])} | "
            f"{_fmt(meas['target_pearson'])} | n/a | n/a | n/a |"
        )
        lines.append(
            f"| 预测原始（留出） | {_fmt(pred_raw['ee_roi'])} | {_fmt(pred_raw['cv'])} | "
            f"{_fmt(pred_raw['target_pearson'])} | {_fmt(diag_raw['rmse'])} | "
            f"{_fmt(diag_raw['relative_l2'])} | {_fmt(diag_raw['sampled_pearson'])} |"
        )
        lines.append(
            f"| 预测校准（留出） | {_fmt(pred_cal['ee_roi'])} | {_fmt(pred_cal['cv'])} | "
            f"{_fmt(pred_cal['target_pearson'])} | {_fmt(diag_cal['rmse'])} | "
            f"{_fmt(diag_cal['relative_l2'])} | {_fmt(diag_cal['sampled_pearson'])} |"
        )
        lines.append("")
    lines.extend(
        [
            "## 说明",
            "",
            "- 冻结配置引用的相位文件已不存在，本次以冻结灰度侧车哈希逐点校验后，"
            "用离轴相位盘（与灰度回卷一致）作为相位输入。",
            "- 当前可用检查点与离轴相位盘生成时记录的哈希不一致，网格与原点也不同；"
            "以上预测仅作误差边界与诊断，不能据此改写冻结判据或历史抓结果。",
            "- 冻结三指标阈值仅展示、不放宽；扣台基、扣零级等并列口径不参与判定。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--exposure-ms", type=float, default=1.2)
    parser.add_argument("--anchor-frames", type=int, default=2)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_validation(
        args.out,
        checkpoint=args.checkpoint,
        device=args.device,
        exposure_ms=args.exposure_ms,
        anchor_frames=args.anchor_frames,
    )
    summary = {
        "out": str(args.out),
        "device_touched": result["device_touched"],
        "frames_sha_verified": result["frames_sha_verified"],
        "checkpoint_matches_plate_generation": result["checkpoint"][
            "matches_plate_generation"
        ],
        "variants": {
            k: {
                "nuisance_affine": v["nuisance_affine"],
                "holdout_labels": v["holdout_labels"],
                "measured_frozen_medians": v["measured_frozen_medians"]["holdout"],
                "predicted_raw_medians": v["predicted_raw_medians"]["holdout"],
                "predicted_calibrated_medians": v["predicted_calibrated_medians"][
                    "holdout"
                ],
                "diagnostics_raw_medians": v["diagnostics_raw_medians"]["holdout"],
                "diagnostics_calibrated_medians": v[
                    "diagnostics_calibrated_medians"
                ]["holdout"],
            }
            for k, v in result["variants"].items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
