#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""传统 GS 相位恢复族的冻结三指标离线审计入口（纯离线，不触碰设备）。

本脚本只做离线分析：读取已落盘的相位盘、实测帧与冻结分母，复用权威实现
``target_phase_inversion_bench_capture_20261211._group_metrics`` 复算冻结三指标，
不打开 SLM / 相机 / USB，不申请采集锁，不做任何采集。

子命令
------
``calibrate``
    用离轴冻结批次的真实 transfer final 相位盘与配对实测帧定标复算器，
    断言复现 ``live/audit.json`` 的冻结三指标（误差容限 1e-9）。
``gs-audit``
    审计 GS 实测帧能否按冻结三指标判定；缺平场 / 冻结分母 / 目标掩膜 /
    采样网格时明确列为证据缺口，返回 ``insufficient``，不构造冻结三指标。
``dry-run``
    下一轮单模型上机入口的只读门禁自检：plan 校验、设备锁只读检查、
    命令构造；默认不执行，真正执行需 ``--execute --device-release --confirm RUN``。
``simulate``
    模拟设备测试：用已落盘的冻结批次真实帧作为模拟采集输出，走完整冻结
    三指标复算链路；只读磁盘，不打开任何设备、不申请采集锁。

判定口径唯一：EE_ROI↑、核心 CV↓、目标 Pearson↑，三者联合同向才算赢。
扣台基 / 扣零级后的指标只作诊断并列，不参与判定。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# 仓库路径：脚本位于 scripts/slm/，仓库根在两级之上。
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ao_shaping.algorithm.signal_processing.multishape_objective import (  # noqa: E402
    ShapeObjective,
)
from scripts.slm.target_phase_inversion_bench_capture_20261211 import (  # noqa: E402
    _group_metrics,
)

# 冻结三指标权威定义所在文件（审计证据，不复制公式）。
AUTHORITATIVE_METRIC_SOURCE = (
    "scripts/slm/target_phase_inversion_bench_capture_20261211.py::_group_metrics"
)
AUTHORITATIVE_PEARSON_SOURCE = (
    "src/ao_shaping/algorithm/signal_processing/multishape_objective.py::target_pearson"
)

# 离轴冻结批次：真实 transfer final 相位盘 + 配对实测帧 + 冻结分母 + 审计黄金值。
OFFZERO = _REPO / "data" / "debug" / "target_phase_offzero_20261211"
OFFZERO_PHASES = OFFZERO / "phases"
OFFZERO_LIVE = OFFZERO / "live"

# GS 现场批次：真实相位盘 + 实测帧，但与离轴冻结几何不同，且缺冻结分母。
GS_SIDES = _REPO / "data" / "debug" / "hw_gs_square_scans" / "routeB_20261218" / "sides"

# 本车道输出目录。
OUT_DIR = _REPO / "data" / "debug" / "gs_family_frozen_audit_20261222"

SHAPES = ("cross", "star")
FROZEN_KEYS = (
    "total_energy",
    "flat_core_mean_by_shape",
    "flat_centroid_xy",
    "zero_order_radius_px",
    "dark_level_estimated",
)
VERDICT_KEYS = ("ee_roi", "cv", "target_pearson")


def _sha256(path: Path) -> str:
    """返回文件 SHA256（只读）。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_frozen(manifest: dict[str, Any]) -> dict[str, Any]:
    """从采集清单提取冻结分母，缺键直接报错，绝不猜测。"""
    src = manifest["frozen_denominators"]
    missing = [k for k in FROZEN_KEYS if k not in src]
    if missing:
        raise KeyError(f"冻结分母缺键：{missing}")
    return {k: src[k] for k in FROZEN_KEYS}


def _verdict_of(metrics: dict[str, Any]) -> dict[str, float | None]:
    """只抽取冻结三指标，剔除诊断列。"""
    return {k: metrics.get(k) for k in VERDICT_KEYS}


def calibrate(out: Path) -> dict[str, Any]:
    """用真实 transfer final 相位盘定标复算器并复现 audit.json。

    定标不比较相位盘数值本身，而是校验：用冻结分母 + 配对实测帧复算的
    三指标与审计黄金值逐位一致。相位盘 SHA 同时登记，用于证明对照基准
    是 transfer shaping final 而非 blaze 或几何对照。
    """
    manifest = json.loads((OFFZERO_LIVE / "capture_manifest.json").read_text(encoding="utf-8"))
    frozen = _load_frozen(manifest)
    audit = json.loads((OFFZERO_LIVE / "audit.json").read_text(encoding="utf-8"))
    camera_xy = np.load(OFFZERO_PHASES / "camera_xy.npy", allow_pickle=False)

    plate_manifest = json.loads((OFFZERO_PHASES / "manifest.json").read_text(encoding="utf-8"))
    registered_plates = plate_manifest.get("files", {})

    result: dict[str, Any] = {
        "authoritative_metric_source": AUTHORITATIVE_METRIC_SOURCE,
        "authoritative_pearson_source": AUTHORITATIVE_PEARSON_SOURCE,
        "frozen_criteria": "EE_ROI↑ AND core CV↓ AND target Pearson↑（三指标联合同向）",
        "phase_plates": {},
        "shapes": {},
        "max_abs_error": 0.0,
        "pass": True,
    }

    frame_names = {
        "cross": "cross_transfer_frame.npy",
        "star": "star_transfer_frame.npy",
    }
    for shape in SHAPES:
        plate_name = f"{shape}_transfer_phase_rad.npy"
        final_name = f"{shape}_final_phase_rad.npy"
        plate_path = OFFZERO_PHASES / plate_name
        final_path = OFFZERO_PHASES / final_name
        plate_sha = _sha256(plate_path)
        final_sha = _sha256(final_path)
        registered = registered_plates.get(plate_name, {})

        # transfer 与 final 盘应逐字节同一：证明这是 transfer shaping final 相位盘。
        same_transfer_final = plate_sha == final_sha
        registered_match = registered.get("sha256") == plate_sha if registered else None

        target = np.load(OFFZERO_PHASES / f"target_{shape}.npy", allow_pickle=False)
        objective = ShapeObjective(target)
        frame = np.load(OFFZERO_LIVE / "plan" / frame_names[shape], allow_pickle=False)
        recomputed = _verdict_of(_group_metrics(frame, camera_xy, objective, frozen, shape))
        golden = _verdict_of(audit["recomputed"][shape]["transfer"])

        errors = {
            key: abs(float(recomputed[key]) - float(golden[key]))
            for key in VERDICT_KEYS
        }
        shape_pass = same_transfer_final and max(errors.values()) <= 1e-9
        result["max_abs_error"] = max(result["max_abs_error"], *errors.values())
        result["phase_plates"][shape] = {
            "transfer_final_plate": plate_name,
            "transfer_sha256": plate_sha,
            "final_sha256": final_sha,
            "transfer_equals_final": same_transfer_final,
            "manifest_sha256_match": registered_match,
            "shape": list(plate_path and np.load(plate_path, mmap_mode="r").shape),
            "dtype": str(np.load(plate_path, mmap_mode="r").dtype),
        }
        result["shapes"][shape] = {
            "recomputed": recomputed,
            "audit_golden": golden,
            "abs_error": errors,
            "pass": shape_pass,
        }
        result["pass"] = result["pass"] and shape_pass

    out.mkdir(parents=True, exist_ok=True)
    path = out / "calibration.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["written"] = str(path)
    return result


def gs_audit(out: Path) -> dict[str, Any]:
    """审计 GS 实测帧的冻结三指标可用性。

    GS 现场批次的几何（零级中心、目标边长）与离轴冻结批次不同，且未保存
    平场帧、冻结分母、目标掩膜与采样网格。冻结三指标的分母依赖这些资产，
    因此不构造冻结三指标，明确记为证据缺口。旧报告的 PIB / CV / IoU 仅作
    诊断并列，不参与判定。
    """
    result: dict[str, Any] = {
        "verdict": "insufficient",
        "reason": "GS 实测批次无平场帧/冻结分母/目标掩膜/采样网格，且几何与冻结批次不同",
        "authoritative_metric_source": AUTHORITATIVE_METRIC_SOURCE,
        "frozen_denominators_required": list(FROZEN_KEYS),
        "geometry_mismatch": {
            "gs_zero_order_xy_frozen": [1274.0, 1158.0],
            "gs_side_px": 100.0,
            "offzero_zero_order_xy": [1234.0, 1106.0],
            "offzero_target_side_px": 600.0,
        },
        "captures": [],
        "diagnostic_only": [],
    }

    if not GS_SIDES.exists():
        result["reason"] += "；GS 实测目录不存在"
        out.mkdir(parents=True, exist_ok=True)
        path = out / "gs_audit.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        result["written"] = str(path)
        return result

    for side_dir in sorted(GS_SIDES.glob("side_*")):
        metrics_path = side_dir / "metrics.json"
        phase_path = side_dir / "phase_000.npy"
        frame_path = side_dir / "frame_000.npz"
        entry: dict[str, Any] = {
            "config": side_dir.name,
            "phase_plate": str(phase_path.relative_to(_REPO)) if phase_path.exists() else None,
            "phase_sha256": _sha256(phase_path) if phase_path.exists() else None,
        }
        if metrics_path.exists():
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            pre = m.get("preflight", {})
            entry["frozen_geometry"] = {
                "zero_order_xy_frozen": pre.get("zero_order_xy_frozen"),
                "frame_shape_hw": pre.get("frame_shape_hw"),
                "exposure_ms_readback": m.get("exposure_ms_readback"),
            }
            # 只列诊断口径，不进入冻结三指标。
            entry["diagnostic_metrics"] = {
                "model_cv": m.get("model_cv"),
                "model_pib": m.get("model_pib"),
                "measured_cv": m.get("cv"),
                "measured_pib": m.get("pib"),
            }
        entry["missing_for_frozen_verdict"] = [
            "flat_frame",
            "frozen_denominators",
            "target_mask",
            "camera_xy_grid",
        ]
        entry["frozen_verdict"] = None
        result["captures"].append(entry)
        result["diagnostic_only"].append({
            "config": side_dir.name,
            "note": "PIB/CV/IoU 为旧口径诊断，不构成冻结三指标判定",
        })

    out.mkdir(parents=True, exist_ok=True)
    path = out / "gs_audit.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["written"] = str(path)
    return result


def dry_run(out: Path, *, execute: bool = False,
            device_release: bool = False, confirm: str = "") -> dict[str, Any]:
    """下一轮 GS 单模型上机入口的只读门禁自检。

    默认不执行：只校验 plan、相位盘、冻结分母与设备锁只读状态，并构造命令。
    真正执行必须同时提供 ``--execute --device-release --confirm RUN``，且
    必须先完成 ``calibrate`` 定标与本批次平场/冻结分母采集，否则 BLOCKED。
    """
    status: dict[str, Any] = {
        "stage": "dry-run",
        "execute": execute,
        "device_release": device_release,
        "confirm": confirm,
        "commands": [],
        "blockers": [],
        "auto_stop_conditions": [
            "平场峰值超曝光上限或饱和像素 > 0 时停止",
            "零级中心相对冻结值漂移 > 20 px 时停止",
            "采集锁被占用时停止",
            "曝光读数超出 20–1e6 μs 设备范围时停止",
        ],
        "preflight_gates": [
            "GS 目标相位盘须在光瞳内门控，光瞳外保持零相位",
            "须用本批次平场重新冻结 EE_ROI 全帧能量与每形状核心均值",
            "须冻结目标掩膜与 CCD 采样网格并登记 SHA256",
            "三指标分母不得跨批次复用离轴冻结批次",
        ],
    }

    calibration = out / "calibration.json"
    if not calibration.exists():
        status["blockers"].append("未完成 calibrate 定标：先运行 calibrate 子命令")
    else:
        cal = json.loads(calibration.read_text(encoding="utf-8"))
        if not cal.get("pass", False):
            status["blockers"].append("calibrate 定标未通过：复算器与黄金值不一致")

    gs_audit_path = out / "gs_audit.json"
    if gs_audit_path.exists():
        ga = json.loads(gs_audit_path.read_text(encoding="utf-8"))
        if ga.get("verdict") == "insufficient":
            status["blockers"].append(
                "GS 批次冻结分母缺失：上机前须补采平场并冻结三指标分母"
            )

    py = sys.executable
    status["commands"] = [
        f"{py} scripts/slm/gs_family_frozen_audit_20261222.py calibrate",
        f"{py} scripts/slm/gs_family_frozen_audit_20261222.py gs-audit",
        f"{py} scripts/slm/gs_family_frozen_audit_20261222.py dry-run",
    ]

    if execute:
        if not device_release or confirm != "RUN":
            status["blockers"].append("实机执行需同时提供 --device-release 与 --confirm RUN")
        status["status"] = "BLOCKED" if status["blockers"] else "READY"
    else:
        status["status"] = "DRY_RUN"

    out.mkdir(parents=True, exist_ok=True)
    path = out / "dry_run.json"
    path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    status["written"] = str(path)
    return status


def simulate(out: Path) -> dict[str, Any]:
    """模拟设备测试：用已落盘真实帧走完整冻结三指标链路。

    输入是离轴冻结批次的实测帧，仅充当模拟采集输出，用来验证复算链路与
    停止条件判定；本函数不打开 SLM / 相机 / USB，也不申请采集锁。
    """
    manifest = json.loads((OFFZERO_LIVE / "capture_manifest.json").read_text(encoding="utf-8"))
    frozen = _load_frozen(manifest)
    camera_xy = np.load(OFFZERO_PHASES / "camera_xy.npy", allow_pickle=False)
    result: dict[str, Any] = {
        "mode": "simulated_device_no_hardware_access",
        "source": "已落盘离轴冻结批次实测帧（仅作模拟采集输出）",
        "authoritative_metric_source": AUTHORITATIVE_METRIC_SOURCE,
        "shapes": {},
        "pass": True,
    }
    frames = {
        "cross": "cross_transfer_frame.npy",
        "star": "star_transfer_frame.npy",
    }
    for shape in SHAPES:
        target = np.load(OFFZERO_PHASES / f"target_{shape}.npy", allow_pickle=False)
        objective = ShapeObjective(target)
        frame = np.load(OFFZERO_LIVE / "plan" / frames[shape], allow_pickle=False)
        m = _group_metrics(frame, camera_xy, objective, frozen, shape)
        verdict = _verdict_of(m)
        # 模拟自动停止条件检查：饱和 / 零级漂移不应在模拟帧上触发。
        saturated = int(np.count_nonzero(frame >= 65535))
        zero_ok = abs(float(frozen["flat_centroid_xy"][0])
                      - float(manifest["frozen_denominators"]["geometry"]["zero_order_centre_xy"][0])) <= 20
        shape_pass = saturated == 0 and zero_ok and all(
            verdict[k] is not None and np.isfinite(verdict[k]) for k in VERDICT_KEYS
        )
        result["shapes"][shape] = {
            "verdict": verdict,
            "diagnosis_parallel": {
                "ee_roi_dark_estimated": m["ee_roi_dark_estimated"],
                "ee_roi_window_denom": m["ee_roi_window_denom"],
                "zero_order_fraction": m["zero_order_fraction"],
            },
            "saturated_px": saturated,
            "zero_order_drift_ok": zero_ok,
            "pass": shape_pass,
        }
        result["pass"] = result["pass"] and shape_pass

    out.mkdir(parents=True, exist_ok=True)
    path = out / "simulation.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["written"] = str(path)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("calibrate", help="真实 transfer final 相位盘定标 + 黄金值复现")
    sub.add_parser("gs-audit", help="GS 实测帧冻结三指标可用性审计")
    p_dry = sub.add_parser("dry-run", help="单模型上机入口只读门禁自检")
    p_dry.add_argument("--execute", action="store_true")
    p_dry.add_argument("--device-release", action="store_true")
    p_dry.add_argument("--confirm", default="")
    sub.add_parser("simulate", help="模拟设备测试：冻结三指标复算链路端到端自检")
    args = parser.parse_args(argv)

    if args.command == "calibrate":
        result = calibrate(OUT_DIR)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] else 1
    if args.command == "gs-audit":
        result = gs_audit(OUT_DIR)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "simulate":
        result = simulate(OUT_DIR)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] else 1
    result = dry_run(OUT_DIR, execute=args.execute,
                     device_release=args.device_release, confirm=args.confirm)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.execute and result["status"] != "READY":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
