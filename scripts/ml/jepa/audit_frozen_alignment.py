#!/usr/bin/env python3
"""JEPA 离线审计：冻结三指标复算、口径对齐与覆盖缺口登记。

只读存档的实测帧与相位盘；不导入设备 SDK、不枚举设备、不申请采集锁。
冻结三指标一律走 ``ml.jepa.bench.frozen_metrics``（最终委托
``ao_shaping.algorithm.signal_processing.multishape_objective`` 的现行原语），
JEPA 原生尺度不变指标只作同一窗口上的口径对照，不参与门禁。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
from ml.jepa.bench.frozen_metrics import (
    CCD_COORDINATE_SYSTEM,
    FROZEN_THRESHOLDS,
    compute_frozen_three,
    diagnostic_pedestal,
    diagnostic_subtracted_three,
    diagnostic_zero_order,
    frozen_verdict,
    native_beam_terms,
    sample_window_ccd,
)


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wrapped_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(np.angle(np.exp(1j * (a - b)))).mean())


def audit(config: dict[str, Any]) -> dict[str, Any]:
    """复算所有形状的冻结三项并登记口径差异；返回可序列化结果。"""
    cfg_thresholds = config["thresholds"]
    for key, value in FROZEN_THRESHOLDS.items():
        if float(cfg_thresholds[key]) != value:
            raise ValueError(f"配置阈值 {key}={cfg_thresholds[key]} 与冻结登记 {value} 不一致")
    paths = config["root_relative_paths"]
    manifest = json.loads(_resolve(paths["capture_manifest"]).read_text(encoding="utf-8"))
    archived = json.loads(_resolve(paths["archived_audit"]).read_text(encoding="utf-8"))
    frozen = manifest["frozen_denominators"]
    geometry = frozen["geometry"]
    if geometry["coordinate_system"] != CCD_COORDINATE_SYSTEM:
        raise ValueError(f"坐标语义不是冻结的 CCD 口径: {geometry['coordinate_system']}")
    camera_xy = np.load(_resolve(paths["camera_xy"]))
    tolerance = float(config["max_drift_vs_archived_audit"])

    result: dict[str, Any] = {
        "scope": config["scope"],
        "thresholds": FROZEN_THRESHOLDS,
        "threshold_source": cfg_thresholds["source"],
        "coordinate_system": geometry["coordinate_system"],
        "target_centre_xy": geometry["target_centre_xy"],
        "target_side_px": geometry["target_side_px"],
        "phase_plates": {},
        "frames": {},
        "diagnostic_scope": config["diagnostic"]["scope"],
        "gate_uses_diagnostics": False,
    }

    for shape in config["shapes"]:
        rad_path = _resolve(paths["phase_rad"].format(shape=shape))
        gray_path = _resolve(paths["phase_gray"].format(shape=shape))
        rad = np.asarray(np.load(rad_path), dtype=np.float64)
        gray = np.asarray(np.load(gray_path), dtype=np.float64)
        if rad.shape != gray.shape:
            raise ValueError(f"{shape}: 相位盘尺寸不一致 rad={rad.shape} gray={gray.shape}")
        plate_sha = _sha256(rad_path)
        registered_sha = manifest["plates_sha256"][f"{shape}_transfer"]
        gray_decoded = (gray / float(config["phase_gray_max"])) * (2.0 * np.pi)
        wrapped_err = _wrapped_error(gray_decoded, rad)
        result["phase_plates"][shape] = {
            "rad_file": str(rad_path.relative_to(ROOT)).replace("\\", "/"),
            "gray_file": str(gray_path.relative_to(ROOT)).replace("\\", "/"),
            "rad_sha256": plate_sha,
            "registered_sha256": registered_sha,
            "sha256_match": plate_sha == registered_sha,
            "gray_max": config["phase_gray_max"],
            "gray_vs_rad_wrapped_rad_mean_error": wrapped_err,
            "gray_representation_ok": bool(wrapped_err <= float(config["max_wrapped_rad_err"])),
        }
        if not result["phase_plates"][shape]["sha256_match"]:
            raise ValueError(f"{shape}: 真实 transfer 相位盘 SHA 与运行登记不一致")
        if not result["phase_plates"][shape]["gray_representation_ok"]:
            raise ValueError(f"{shape}: 灰度盘与弧度盘的 wrapped 误差超限")

        target = np.asarray(np.load(_resolve(paths["target"].format(shape=shape))), dtype=np.float32)
        objective = ShapeObjective(target)
        shape_rows: dict[str, Any] = {}
        for kind in config["kinds"]:
            frame_path = _resolve(paths["frame"].format(shape=shape, kind=kind))
            frame = np.asarray(np.load(frame_path), dtype=np.float64)
            sampled = sample_window_ccd(frame, camera_xy)
            metrics = compute_frozen_three(sampled, objective, frozen, shape)
            verdict = frozen_verdict(metrics)
            archived_row = archived["recomputed"][shape][kind]
            drift = {
                "ee_roi": abs(metrics["ee_roi"] - float(archived_row["ee_roi"])),
                "core_cv": abs(metrics["core_cv"] - float(archived_row["cv"])),
                "target_pearson": abs(metrics["target_pearson"] - float(archived_row["target_pearson"])),
            }
            pedestal = diagnostic_pedestal(
                frame, border_px=int(config["diagnostic"]["pedestal_border_px"])
            )
            diagnostics = diagnostic_subtracted_three(sampled, objective, frozen, shape, pedestal)
            diagnostics["pedestal_estimate"] = pedestal
            diagnostics["zero_order_fraction"] = diagnostic_zero_order(
                frame,
                tuple(float(v) for v in frozen["flat_centroid_xy"]),
                float(frozen["zero_order_radius_px"]),
            )
            row: dict[str, Any] = {
                "frame": str(frame_path.relative_to(ROOT)).replace("\\", "/"),
                "frozen": metrics,
                "verdict": verdict,
                "native_terms_diagnostic_only": native_beam_terms(sampled, objective),
                "diagnostics_only": diagnostics,
                "drift_vs_archived_audit": drift,
                "drift_ok": bool(max(drift.values()) <= tolerance),
            }
            if not row["drift_ok"]:
                raise ValueError(f"{shape}/{kind}: 与存档复核的最大漂移超过 {tolerance}")
            shape_rows[kind] = row
        result["frames"][shape] = shape_rows

    result["joint_gate_by_shape"] = {
        shape: result["frames"][shape][config["reference_kind"]]["verdict"]["joint_pass"]
        for shape in config["shapes"]
    }
    result["verdict"] = "PASS" if all(result["joint_gate_by_shape"].values()) else "FAIL"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="data/debug/jepa_offline_audit_20261222/audit_config.json",
    )
    args = parser.parse_args(argv)
    config_path = _resolve(args.config)
    if not config_path.is_file():
        print(f"配置不存在: {config_path}", file=sys.stderr)
        return 2
    config = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        result = audit(config)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"审计输入错误: {exc}", file=sys.stderr)
        return 2
    out = _resolve(config["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"JEPA 冻结口径审计: verdict={result['verdict']} "
        f"shapes={len(result['frames'])} kinds={len(config['kinds'])} "
        f"gate_uses_diagnostics={result['gate_uses_diagnostics']} out={out.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
