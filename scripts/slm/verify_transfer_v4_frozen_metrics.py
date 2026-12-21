# -*- coding: utf-8 -*-
"""迁移整形 v4 冻结三项判定链离线复核（无设备、只读存档）。

本脚本只处理 **已落盘** 的 ``comparison_v4/formal_capture`` 存档与冻结登记，
不导入任何设备 SDK、不打开相机或 SLM、不枚举设备、不申请采集锁、不修改原始数据。
它回答一个唯一问题：真实 transfer shaping final 相位盘对应的实测帧，按冻结三项
（EE_ROI / 核心区 CV / target_pearson）判定，是否通过冻结门禁。

复核链（每一步都可独立核对）：

1. 帧 SHA：30 个 ``{shape}_{method}_{repeat}.npy`` 逐帧与 ``capture_manifest.json``
   登记哈希一致；
2. 相位盘 SHA：``frozen_config.json`` 登记的 ``*_transfer_gray993.npy`` 与落盘
   文件逐位一致；``*_transfer_phase_rad.npy`` 若缺失，记为 **来源缺口** 但不改写
   gray993 门禁（gray993 才是实际加载 SLM 的码值）；
3. 冻结分母：从 3 帧平场重新计算 total_energy 与 flat_core_mean_by_shape，与
   ``analysis_v4.json`` 登记逐字段核对；
4. 逐帧复算：用冻结实现 ``_group_metrics`` 从原始帧独立复算三项，与
   ``analysis_v4.json`` 的 records 逐字段核对，最大漂移必须为 0；
5. 分组汇总：从 records 重算 group_medians，与 ``analysis_v4.json`` 核对；
6. 冻结判定：只对 transfer 组套用冻结门禁（EE_ROI ≥ 0.5、CV ≤ 1.5、
   Pearson ≥ 0.5），给出 GO / NO-GO。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts\\slm\\verify_transfer_v4_frozen_metrics.py \
        --capture-dir data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture \
        --out data/debug/transfer_v4_offline_audit_20261222/verification.json

退出码：0 = 复核完成且链上全部一致；1 = 哈希/口径漂移或判定失败；2 = 输入错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm.target_phase_net_20261214.analyze_machine_v4 import (
    load_frozen,
    median_of,
    sha256,
)

#: 冻结门禁阈值（来自 target_phase_bench_capture 的运行登记，审计不修改）
EE_ROI_MIN = 0.5
CORE_CV_MAX = 1.5
PEARSON_MIN = 0.5

CORE_METRICS = ("ee_roi", "cv", "target_pearson")
SHAPES = ("cross", "star")


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def verify_chain(
    capture_dir: Path,
    *,
    plates_dir: Path | None = None,
) -> dict[str, Any]:
    """复核 v4 冻结三项判定链；纯函数，不碰设备、不改写任何输入。"""
    capture = _resolve(capture_dir)
    cfg = _load_json(capture / "frozen_config.json")
    analysis = _load_json(capture / "analysis_v4.json")
    manifest = _load_json(capture / "capture_manifest.json")

    factor = float(cfg["flat_extrapolation_factor"])
    exposure = float(cfg["exposure_ms"])
    flat_exposure = float(cfg["flat_exposure_ms"])
    if abs(factor - exposure / flat_exposure) > 1e-9 * max(1.0, factor):
        raise ValueError(f"冻结系数 {factor} 与 E_new/E_flat_new={exposure / flat_exposure} 不一致")

    # (1) 帧 SHA
    frame_sha_rows: list[dict[str, Any]] = []
    for row in manifest["frames"]:
        label = row["label"]
        path = capture / f"{label}.npy"
        actual = sha256(path) if path.is_file() else None
        expected = row.get("sha256")
        frame_sha_rows.append({
            "label": label,
            "expected": expected,
            "actual": actual,
            "ok": bool(actual is not None and actual == expected),
        })
    frame_sha_ok = all(r["ok"] for r in frame_sha_rows)
    frame_sha_count = len(frame_sha_rows)

    # (2) 相位盘 SHA：gray993 必须存在且一致；phase_rad 缺失只记来源缺口
    plate_rows: list[dict[str, Any]] = []
    for shape in SHAPES:
        key = f"{shape}_transfer"
        entry = cfg["plates"][key]
        for kind in ("gray", "phase"):
            path_key = f"{kind}_path"
            sha_key = f"{kind}_sha256"
            expected = entry[sha_key]
            path = _resolve(entry[path_key])
            present = path.is_file()
            actual = sha256(path) if present else None
            ok = bool(present and actual == expected)
            plate_rows.append({
                "plate": key,
                "kind": kind,
                "path": str(path),
                "expected": expected,
                "actual": actual,
                "present": present,
                "ok": ok,
            })
    gray_ok = all(r["ok"] for r in plate_rows if r["kind"] == "gray")
    missing_phase = [r["plate"] for r in plate_rows
                     if r["kind"] == "phase" and not r["present"]]
    phase_mismatch = [r["plate"] for r in plate_rows
                      if r["kind"] == "phase" and r["present"] and not r["ok"]]

    # (3) 冻结分母与采样网格
    source = _resolve(plates_dir) if plates_dir is not None else _resolve(
        analysis["provenance"]["plates_dir"]
    )
    frozen, provenance = load_frozen(capture, factor, plates_dir=source)
    expected_camera_xy_sha = analysis["provenance"]["camera_xy_sha256"]
    camera_xy_sha = sha256(Path(provenance["camera_xy_path"]))
    camera_xy_ok = camera_xy_sha == expected_camera_xy_sha

    denom_rows: list[dict[str, Any]] = []
    for key in ("total_energy", "flat_core_mean_by_shape"):
        recomputed = frozen[key]
        registered = analysis["frozen_denominators"][key]
        if isinstance(recomputed, dict):
            ok = all(
                abs(float(recomputed[s]) - float(registered[s])) <= 1e-9 * max(1.0, abs(float(registered[s])))
                for s in SHAPES
            )
            drift = max(abs(float(recomputed[s]) - float(registered[s])) for s in SHAPES)
        else:
            ok = abs(float(recomputed) - float(registered)) <= 1e-9 * max(1.0, abs(float(registered)))
            drift = abs(float(recomputed) - float(registered))
        denom_rows.append({"key": key, "recomputed": recomputed, "registered": registered,
                           "abs_drift": drift, "ok": ok})
    denominators_ok = all(r["ok"] for r in denom_rows)

    # (4) 逐帧复算三项，与 records 核对
    camera_xy = np.load(provenance["camera_xy_path"], allow_pickle=False)
    objectives = {
        shape: ShapeObjective(np.load(source / f"target_{shape}.npy"))
        for shape in SHAPES
    }
    records = analysis["records"]
    max_drift = {k: 0.0 for k in CORE_METRICS}
    per_record_drift: list[dict[str, Any]] = []
    for record in records:
        frame = np.load(capture / f"{record['label']}.npy", allow_pickle=False)
        recomputed = legacy._group_metrics(
            frame, camera_xy, objectives[record["shape"]], frozen, record["shape"]
        )
        drift = {k: abs(float(recomputed[k]) - float(record["metrics"][k]))
                 for k in CORE_METRICS}
        for k in CORE_METRICS:
            max_drift[k] = max(max_drift[k], drift[k])
        per_record_drift.append({"label": record["label"], "abs_drift": drift})
    records_ok = all(v == 0.0 for v in max_drift.values())

    # (5) 分组中位数核对
    group_recomputed: dict[str, dict[str, float]] = {}
    group_rows: list[dict[str, Any]] = []
    for method in ("net", "net_tto", "transfer"):
        rows = [r for r in records if r["method"] == method]
        medians = {k: median_of(rows, k) for k in CORE_METRICS}
        group_recomputed[method] = medians
        registered = analysis["group_medians"][method]
        drift = {k: abs(medians[k] - float(registered[k])) for k in CORE_METRICS}
        ok = all(v == 0.0 for v in drift.values())
        group_rows.append({"method": method, "recomputed": medians,
                           "registered": registered, "abs_drift": drift, "ok": ok})
    groups_ok = all(r["ok"] for r in group_rows)

    # (6) 冻结判定（只对 transfer 组）
    transfer = group_recomputed["transfer"]
    per_metric = {
        "ee_roi_pass": bool(transfer["ee_roi"] >= EE_ROI_MIN),
        "core_cv_pass": bool(transfer["cv"] <= CORE_CV_MAX),
        "target_pearson_pass": bool(transfer["target_pearson"] >= PEARSON_MIN),
    }
    joint_pass = all(per_metric.values())
    chain_ok = all([frame_sha_ok, gray_ok, camera_xy_ok, denominators_ok,
                    records_ok, groups_ok]) and not phase_mismatch

    return {
        "schema": "transfer_v4_frozen_chain_recheck/1",
        "capture_dir": str(capture),
        "plates_dir": str(source),
        "frame_sha": {"count": frame_sha_count, "ok": frame_sha_ok,
                      "rows": frame_sha_rows},
        "plate_sha": {"gray_ok": gray_ok, "missing_phase": missing_phase,
                      "phase_mismatch": phase_mismatch, "rows": plate_rows},
        "freeze": {"factor": factor, "exposure_ms": exposure,
                   "flat_exposure_ms": flat_exposure,
                   "camera_xy_sha256": camera_xy_sha,
                   "camera_xy_ok": camera_xy_ok,
                   "denominators": denom_rows, "denominators_ok": denominators_ok},
        "recompute": {"max_abs_drift": max_drift, "records_ok": records_ok,
                      "per_record_drift": per_record_drift},
        "group_medians": {"recomputed": group_recomputed, "rows": group_rows,
                          "ok": groups_ok},
        "frozen_gate": {
            "thresholds": {"ee_roi_min": EE_ROI_MIN, "core_cv_max": CORE_CV_MAX,
                           "target_pearson_min": PEARSON_MIN},
            "transfer_metrics": transfer,
            "per_metric": per_metric,
            "joint_pass": joint_pass,
        },
        "verdict": {
            "chain_ok": chain_ok,
            "go": bool(chain_ok and joint_pass),
            "status": "GO" if (chain_ok and joint_pass) else "NO-GO",
        },
        "diagnostics": {
            "note": "扣台基/扣零级及 ee_roi_window_denom/legacy_per_frame_cv 等仅作并列诊断，不参与冻结判定。",
            "joint_win_vs_transfer": analysis.get("group_joint_win", {}),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--plates-dir", type=Path, default=None,
                        help="采样网格/目标掩膜来源目录（默认取 analysis_v4 登记的目录）")
    parser.add_argument("--out", type=Path, default=None, help="复核结果 JSON 输出路径")
    args = parser.parse_args(argv)

    try:
        result = verify_chain(args.capture_dir, plates_dir=args.plates_dir)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"输入错误: {exc}", file=sys.stderr)
        return 2

    if args.out is not None:
        _write_json(_resolve(args.out), result)

    v = result["verdict"]
    g = result["frozen_gate"]
    print(f"chain_ok={v['chain_ok']} status={v['status']} "
          f"frame_sha={result['frame_sha']['count']} "
          f"max_drift={result['recompute']['max_abs_drift']} "
          f"transfer_ee={g['transfer_metrics']['ee_roi']:.6g} "
          f"transfer_cv={g['transfer_metrics']['cv']:.6g} "
          f"transfer_pearson={g['transfer_metrics']['target_pearson']:.6g}")
    if result["plate_sha"]["missing_phase"]:
        print("来源缺口: phase_rad 盘缺失 " + ",".join(result["plate_sha"]["missing_phase"]))
    return 0 if v["chain_ok"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
