"""v4 judgement using the frozen 2026-12-11 denominator/metric implementation.

Frozen modules core/model/calibrate/evaluate are untouched.  This script only
calls ``_freeze_denominators`` and ``_group_metrics`` from
``scripts/slm/target_phase_inversion_bench_capture_20261211.py`` and reports
non-background-subtracted ee_roi / core_cv / target_pearson.  Background
subtraction is emitted as a diagnostic only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy

METHODS = ("net", "net_tto", "transfer")
CORE_METRICS = ("ee_roi", "cv", "target_pearson")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen(capture_dir: Path, factor: float, *, plates_dir: Path | None = None
                ) -> tuple[dict[str, Any], dict[str, Any]]:
    """读取冻结分母；``plates_dir`` 只改采样网格/目标掩膜的来源目录，不改指标口径。

    原始采样网格后来从 ``target_phase_tool_20261211/phases`` 移到了
    ``target_phase_offzero_20261211/phases``。离线重放时允许显式指定新目录，
    但必须用 ``--expect-camera-xy-sha256`` 校验哈希与冻结记录一致，避免悄悄换口径。
    """
    source = (plates_dir or Path("data/debug/target_phase_tool_20261211/phases")).resolve()
    args = SimpleNamespace(
        zero_order_radius=40.0,
        plates_dir=str(source),
        target_centre=(1654.8, 1107.1),
        target_side=600.0,
    )
    camera_xy = np.load(Path(args.plates_dir) / "camera_xy.npy", allow_pickle=False)
    rows = json.loads((capture_dir / "capture_manifest.json").read_text(encoding="utf-8"))
    flat_paths = [Path(r["path"]) for r in rows["frames"] if r["label"].startswith("flat_")]
    if len(flat_paths) != 3:
        raise ValueError("v4 平场门禁帧必须恰好 3 帧")
    per_frame = [
        legacy._freeze_denominators(np.load(p, allow_pickle=False), camera_xy,
                                    legacy._measure_spot(np.load(p, allow_pickle=False)), args)
        for p in flat_paths
    ]
    frozen: dict[str, Any] = {
        "total_energy": float(np.median([f["total_energy"] for f in per_frame])) * factor,
        "flat_core_mean_by_shape": {
            shape: float(np.median([f["flat_core_mean_by_shape"][shape] for f in per_frame])) * factor
            for shape in ("cross", "star")
        },
        "flat_centroid_xy": list(np.median(
            np.asarray([f["flat_centroid_xy"] for f in per_frame], dtype=np.float64), axis=0
        )),
        "zero_order_radius_px": 40.0,
        "dark_level_estimated": float(np.median(
            [f["dark_level_estimated"] for f in per_frame]
        )) * factor,
    }
    return frozen, {
        "camera_xy_path": str(Path(args.plates_dir) / "camera_xy.npy"),
        "camera_xy_sha256": sha256(Path(args.plates_dir) / "camera_xy.npy"),
        "plates_dir": str(args.plates_dir),
        "flat_frame_sha256": [sha256(p) for p in flat_paths],
        "native_total_energy": [f["total_energy"] for f in per_frame],
        "native_flat_core_mean_by_shape": {
            shape: [f["flat_core_mean_by_shape"][shape] for f in per_frame]
            for shape in ("cross", "star")
        },
        "extrapolation_factor": factor,
    }


def joint_win(candidate: dict[str, float], reference: dict[str, float]) -> bool:
    return bool(
        candidate["ee_roi"] > reference["ee_roi"]
        and candidate["cv"] < reference["cv"]
        and candidate["target_pearson"] > reference["target_pearson"]
    )


def median_of(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.median([r["metrics"][key] for r in rows]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--plates-dir", type=Path, default=None,
                        help="采样网格与目标掩膜目录（离线重放源目录迁移时使用）")
    parser.add_argument("--expect-camera-xy-sha256", type=str, default=None,
                        help="校验采样网格哈希；指定 --plates-dir 时强烈建议提供")
    args = parser.parse_args(argv)
    capture = args.capture_dir.resolve()
    config_path = capture / "frozen_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    factor = float(cfg["flat_extrapolation_factor"])
    exposure = float(cfg["exposure_ms"])
    flat_exp = float(cfg["flat_exposure_ms"])
    if abs(factor - exposure / flat_exp) > 1e-9 * max(1.0, factor):
        raise ValueError(f"冻结系数 {factor} 与 E_new/E_flat_new={exposure / flat_exp} 不一致")
    plates_dir = args.plates_dir.resolve() if args.plates_dir is not None else None
    frozen, provenance = load_frozen(capture, factor, plates_dir=plates_dir)
    if args.expect_camera_xy_sha256 is not None:
        actual = sha256(Path(provenance["camera_xy_path"]))
        if actual != args.expect_camera_xy_sha256:
            raise ValueError(
                f"采样网格哈希不符：{actual} != {args.expect_camera_xy_sha256}"
            )

    rows = json.loads((capture / "capture_manifest.json").read_text(encoding="utf-8"))
    camera_xy = np.load(provenance["camera_xy_path"], allow_pickle=False)
    metric_dir = (plates_dir if plates_dir is not None else
                  Path(cfg.get("metric_plates_dir", provenance["plates_dir"])))
    objectives = {
        shape: ShapeObjective(np.load(metric_dir / f"target_{shape}.npy"))
        for shape in ("cross", "star")
    }
    records: list[dict[str, Any]] = []
    sha_count = sha_bad = 0
    for row in rows["frames"]:
        label = row["label"]
        path = Path(row["path"])
        actual = sha256(path)
        sha_count += 1
        sha_bad += int(actual != row["sha256"])
        if label.startswith(("flat_", "flatlin_")) or "_" not in label:
            continue
        frame = np.load(path, allow_pickle=False)
        shape = "cross" if label.startswith("cross_") else "star"
        method = label.rsplit("_", 1)[0].split("_", 1)[1]
        repeat = int(label.rsplit("_", 1)[1])
        metrics = legacy._group_metrics(frame, camera_xy, objectives[shape], frozen, shape)
        records.append({
            "label": label, "shape": shape, "method": method, "repeat": repeat,
            "exposure_ms": row["exposure_ms"], "window_peak": row["window_peak"],
            "saturated_px": row["saturated_px"], "sha256": actual, "metrics": metrics,
        })

    grouped: dict[str, list[dict[str, Any]]] = {
        method: [r for r in records if r["method"] == method] for method in METHODS
    }
    medians = {method: {k: median_of(grouped[method], k) for k in CORE_METRICS} for method in METHODS}
    diagnostics = {
        method: float(np.median([r["metrics"]["ee_roi_dark_estimated"] for r in grouped[method]]))
        for method in METHODS
    }
    # 诊断（不参与判定）：冻结 cv = 核心std / 外推平场核心均值，未按本帧信号归一，
    # 暗而平的帧会得低 cv；同时给出自归一 cv 与核心均值以便解读。
    cv_diag = {
        method: {
            "legacy_per_frame_cv_median": float(np.median(
                [r["metrics"]["legacy_per_frame_cv"] for r in grouped[method]])),
            "core_mean_median": float(np.median([r["metrics"]["mean"] for r in grouped[method]])),
        }
        for method in METHODS
    }
    pair_index = {(r["shape"], r["repeat"]): r for r in grouped["transfer"]}
    instance_wins: dict[str, dict[str, Any]] = {}
    for method in METHODS[:2]:
        pairs = []
        for r in grouped[method]:
            ref = pair_index[(r["shape"], r["repeat"])]
            pairs.append({
                "label": r["label"],
                "win": joint_win(r["metrics"], ref["metrics"]),
                "ee_up": bool(r["metrics"]["ee_roi"] > ref["metrics"]["ee_roi"]),
                "cv_down": bool(r["metrics"]["cv"] < ref["metrics"]["cv"]),
                "pearson_up": bool(r["metrics"]["target_pearson"] > ref["metrics"]["target_pearson"]),
            })
        instance_wins[method] = {
            "total": len(pairs), "joint_wins": sum(p["win"] for p in pairs),
            "by_shape": {
                shape: {
                    "total": sum(p["label"].startswith(shape + "_") for p in pairs),
                    "joint_wins": sum(p["win"] and p["label"].startswith(shape + "_") for p in pairs),
                }
                for shape in ("cross", "star")
            },
            "pairs": pairs,
        }

    result = {
        "capture_dir": str(capture),
        "config_sha256": sha256(config_path),
        "capture_manifest_sha256": sha256(capture / "capture_manifest.json"),
        "exposure_ms": exposure,
        "flat_exposure_ms": flat_exp,
        "extrapolation_factor": factor,
        "frozen_denominators": frozen,
        "provenance": provenance,
        "metric_source": cfg.get("metric_source"),
        "negative_result_disclosure": (
            "分子帧曝光 E_new 与平场分母曝光 E_flat_new 不同；"
            "分母由 E_flat_new 线性外推到 E_new，未做背景扣除。"
        ),
        "sha_verify": {"count": sha_count, "bad": sha_bad},
        "group_medians": medians,
        "group_joint_win": {
            method: joint_win(medians[method], medians["transfer"]) for method in METHODS[:2]
        },
        "instance_joint_wins": instance_wins,
        "diagnostic_only_background_subtracted_ee_roi": diagnostics,
        "diagnostic_only_cv_semantics": cv_diag,
        "flat_linearity": rows.get("flat_linearity", "not measured (pre-linearity capture)"),
        "records": records,
    }
    out_json = args.out or capture / "analysis_v4.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("分析写入 {}：SHA={}/{} 坏={}，组胜={}", out_json, sha_count, sha_count,
                sha_bad, result["group_joint_win"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
