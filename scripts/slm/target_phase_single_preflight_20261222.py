"""目标相位方法的离线证据复核与下一轮单模型前置门禁（2026-12-22）。

用途
----
本脚本只读取 ``data/`` 下已落盘的产物，回答两件事：

1. ``verify-offline``：从 ``offline_sota_bench`` 的结果表**独立重算**冻结三项的
   符号、相对真实迁移整形相位盘的差值与联合胜场，并与结果文件中已存储的
   ``summary`` 对账。任何漂移都以非 0 退出，避免把过期数字继续引用。
2. ``preflight``：把下一轮单模型上机必须通过的冻结门禁列成可审计的逐条结果。
   任何硬失败（尤其是光瞳半径 knife-edge 判定）直接给出 NO_GO，不放宽门限、
   不把离线推断伪装成实测。

边界
----
* 本轮设备停机。脚本**没有**任何采集模式，也不导入设备 SDK、不申请采集锁。
* ``--pupil-summary`` 只读既有光瞳判定的 JSON；缺数据时该门禁记为
  ``NOT_EVALUABLE``，不会自动视为通过。
* 冻结判据为 ``EE_ROI↑ / 核心区 CV↓ / 目标 Pearson↑``，三指标联合同向才算赢；
  扣台基与扣零级只作并列诊断，不参与裁定。

用法（仓库根，项目虚拟环境）::

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_single_preflight_20261222.py \\
        verify-offline --results data/debug/offline_sota_bench_20261210/results.json \\
        --out data/debug/target_phase_offline_audit_20261222

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_single_preflight_20261222.py \\
        preflight --capture-manifest data/debug/target_phase_offzero_20261211/live/capture_manifest.json \\
        --pupil-summary data/capture/halfplane_boundary_20261215_y/summary.json \\
        --out data/debug/target_phase_offline_audit_20261222
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

#: 冻结三项与方向（与既有报告口径一致，不得在此放宽或改写）。
METRIC_SIGN: dict[str, str] = {
    "ee_roi": "higher_better",
    "cv": "lower_better",
    "target_pearson": "higher_better",
}
#: 单模型对照中另一侧的固定角色；采集批次里的几何对照不得冒充这一侧。
TRANSFER_ROLE = "transfer_reference"
CANDIDATE_ROLES = ("baseline_adam", "unrolled_tv", "prior_sweep")
#: 物理光瞳半径锚点（面板 px）。few-shot 曾选到 487，属于 1.86 倍失配，不得沿用。
PHYSICAL_PUPIL_RADIUS_PX = 262.0
#: 单模型相位盘必须成对且互异；transfer 侧等于优化器 final 是预期关系。
PLATE_ROLES = ("cross_transfer", "cross_inversion", "star_transfer", "star_inversion")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class PreflightFail(RuntimeError):
    """门禁未通过；调用方据此返回非 0 退出码。"""


def sha256_file(path: Path) -> str:
    """返回文件字节的 SHA-256（用于核对已落盘相位盘是否被改动）。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    """原子写 JSON，避免中途失败留下半份证据。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _better(metric: str, candidate: float, reference: float) -> bool:
    """按冻结方向判断单指标是否更优（相等不算胜）。"""
    if METRIC_SIGN[metric] == "higher_better":
        return candidate > reference
    return candidate < reference


def _joint_win(candidate: dict[str, Any], reference: dict[str, Any]) -> bool:
    """三指标必须同时同向更优；任一指标缺失或相等都不算联合胜。"""
    return all(
        metric in candidate and metric in reference
        and _better(metric, float(candidate[metric]), float(reference[metric]))
        for metric in METRIC_SIGN
    )


def recompute_offline_summary(results: dict[str, Any]) -> dict[str, Any]:
    """从结果表独立重算联合胜场、逐格胜者与候选侧最佳 EE，不读原 ``summary``。"""
    rows = results["table"]
    meta = results.get("meta", {})
    if meta.get("metric_sign") != METRIC_SIGN:
        raise PreflightFail("metric_sign 与冻结判据不一致，拒绝重算")
    if meta.get("delta_definition", "").find("candidate - transfer") < 0:
        raise PreflightFail("delta 定义不是 candidate - transfer，拒绝重算")

    by_cell: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(f"{row['row']}/{row['shape']}", {})[row["method"]] = row

    joint_wins: dict[str, int] = {name: 0 for name in CANDIDATE_ROLES}
    best_by_ee: dict[str, str] = {}
    cells: dict[str, dict[str, Any]] = {}
    drift: list[dict[str, str]] = []
    for key, methods in sorted(by_cell.items()):
        if TRANSFER_ROLE not in methods:
            drift.append({"cell": key, "issue": "缺少 transfer_reference 行"})
            continue
        reference = methods[TRANSFER_ROLE]
        for metric in METRIC_SIGN:
            for name, row in methods.items():
                if name == TRANSFER_ROLE:
                    continue
                if abs(float(row.get(f"d_{metric}", 0.0)) - (
                    float(row.get(metric, reference[metric])) - float(reference[metric])
                )) > 1e-9:
                    drift.append({"cell": key, "method": name, "issue": f"d_{metric} 与指标差值不一致"})
        for name in CANDIDATE_ROLES:
            row = methods.get(name)
            if row is None:
                continue
            win = _joint_win(row, reference)
            if win != bool(row.get("joint_win")):
                drift.append({"cell": key, "method": name, "issue": "joint_win 与三指标重算不一致"})
            if win:
                joint_wins[name] += 1
        candidates = [(name, float(methods[name]["ee_roi"])) for name in CANDIDATE_ROLES if name in methods]
        if candidates:
            best_by_ee[key] = max(candidates, key=lambda item: item[1])[0]
        cells[key] = {
            "transfer": {m: float(reference[m]) for m in METRIC_SIGN},
            "candidate_joint_win": {
                name: bool(methods[name].get("joint_win"))
                for name in CANDIDATE_ROLES if name in methods
            },
            "candidate_count": len(candidates),
        }
    return {
        "summary": {
            "joint_wins": joint_wins,
            "cells": len(cells),
            "best_by_ee": best_by_ee,
        },
        "cells": cells,
        "drift": drift,
        "note": "离线模型空间重算，未扣台基/零级，不构成硬件证明；transfer 侧为真实迁移整形相位盘。",
    }


def verify_offline(results_path: Path, out_dir: Path) -> dict[str, Any]:
    """复核既有离线结果，与文件内 ``summary`` 逐字段对账；漂移即抛错。"""
    if not results_path.exists():
        raise PreflightFail(f"缺少离线结果文件: {results_path}")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    recomputed = recompute_offline_summary(results)
    stored = results.get("summary", {})
    mismatches = [
        key for key in recomputed["summary"]
        if recomputed["summary"][key] != stored.get(key)
    ]
    payload = {
        "results": str(results_path),
        "results_sha256": sha256_file(results_path),
        "recomputed": recomputed,
        "stored_summary": stored,
        "mismatches": mismatches,
        "verdict": "PASS" if not mismatches and not recomputed["drift"] else "DRIFT",
    }
    _atomic_json(out_dir / "offline_verify.json", payload)
    if payload["verdict"] != "PASS":
        raise PreflightFail(f"离线证据对账失败: mismatches={mismatches} drift={recomputed['drift']}")
    return payload


def _gate(gate_id: str, status: str, evidence: str) -> dict[str, str]:
    """构造一条门禁记录；status 取 PASS / HARD_FAIL / NOT_EVALUABLE。"""
    return {"id": gate_id, "status": status, "evidence": evidence}


def check_preflight(
    capture_manifest: dict[str, Any],
    pupil_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """按冻结门禁逐条判定下一轮单模型是否可上机。

    判定只依据 manifest 里已冻结的字段，不读取或推断实测指标的优劣方向；
    指标落后不构成停止，数据质量与光瞳几何硬失败才构成 NO_GO。
    """
    gates: list[dict[str, str]] = []

    mode = capture_manifest.get("mode")
    gates.append(_gate(
        "capture_mode_recorded",
        "PASS" if mode in {"live", "dry_run"} else "HARD_FAIL",
        f"mode={mode!r}；dry_run 证据不得充当实测",
    ))

    hashes = capture_manifest.get("plates_sha256", {})
    valid = all(
        isinstance(hashes.get(role), str) and _SHA256_RE.match(hashes[role]) is not None
        for role in PLATE_ROLES
    )
    gates.append(_gate(
        "plate_hash_integrity",
        "PASS" if valid else "HARD_FAIL",
        "四块单模型相位盘均有合法 SHA-256" if valid else f"相位盘哈希缺失或非法: {sorted(hashes)}",
    ))
    distinct = (
        valid
        and hashes["cross_inversion"] != hashes["cross_transfer"]
        and hashes["star_inversion"] != hashes["star_transfer"]
    )
    gates.append(_gate(
        "inversion_distinct_from_transfer",
        "PASS" if distinct else "HARD_FAIL",
        "反演盘与真实迁移整形盘互异（transfer 等于 final 属预期，不作互异要求）",
    ))

    geometry = capture_manifest.get("geometry_preflight", {})
    ccd = str(geometry.get("coordinate_system", ""))
    gates.append(_gate(
        "ccd_coordinate_semantics",
        "PASS" if ccd == "CCD_xy_not_SLM_xy" else "HARD_FAIL",
        f"coordinate_system={ccd!r}；禁止把 CCD +x 当作 SLM +x",
    ))
    overlap = geometry.get("zero_disc_target_box_overlap")
    clearance = float(geometry.get("target_box_to_zero_disc_clearance_px", 0.0))
    gates.append(_gate(
        "zero_order_target_no_overlap",
        "PASS" if overlap is False and clearance > 0 else "HARD_FAIL",
        f"overlap={overlap!r}, clearance={clearance:.3f} px",
    ))

    window = capture_manifest.get("exposure_window", {})
    low, high = (window.get("target_peak") or [0.0, 0.0])[:2]
    chosen = float(capture_manifest.get("exposure_ms", 0.0))
    converged = window.get("converged_attempt")
    attempts = window.get("attempts", [])
    chosen_attempt = next(
        (a for a in attempts if a.get("exposure_ms") == chosen), None
    )
    exposure_ok = (
        isinstance(converged, int)
        and chosen_attempt is not None
        and low <= float(chosen_attempt.get("peak", 0.0)) <= high
        and int(chosen_attempt.get("saturation_px", 1)) == 0
    )
    gates.append(_gate(
        "exposure_window_converged",
        "PASS" if exposure_ok else "HARD_FAIL",
        f"exposure_ms={chosen}, peak_window=({low},{high}), "
        f"peak={chosen_attempt.get('peak') if chosen_attempt else None}, "
        f"saturation={chosen_attempt.get('saturation_px') if chosen_attempt else None}",
    ))

    probe = capture_manifest.get("probe", {})
    gates.append(_gate(
        "modulation_probe_pass",
        "PASS" if probe.get("pass") is True else "HARD_FAIL",
        f"probe.pass={probe.get('pass')!r}",
    ))

    denom = capture_manifest.get("frozen_denominators", {})
    denom_ok = (
        float(denom.get("total_energy", 0.0)) > 0
        and float(denom.get("ee_roi_denominator", 0.0)) > 0
        and float(denom.get("flat_core_mean", 0.0)) > 0
    )
    gates.append(_gate(
        "frozen_denominators_before_frames",
        "PASS" if denom_ok else "HARD_FAIL",
        f"total_energy={denom.get('total_energy')}, "
        f"ee_roi_denominator={denom.get('ee_roi_denominator')}, "
        f"flat_core_mean={denom.get('flat_core_mean')}",
    ))

    if pupil_summary is None:
        gates.append(_gate(
            "pupil_radius_gate",
            "NOT_EVALUABLE",
            "未提供光瞳判定 JSON；不得据此视为通过",
        ))
    else:
        verdict = str(pupil_summary.get("verdict", ""))
        axes = pupil_summary.get("axis_status", {})
        axis_fail = [
            axis for axis, rec in axes.items()
            if rec.get("two_pass_r_ok") is not True
            or rec.get("two_pass_dstar_ok") is not True
        ]
        # 只复述冻结判据本身，不在此新增或放宽半径阈值；262 px 仅作历史锚点说明。
        radius_ok = verdict == "PASS" and not axis_fail and not pupil_summary.get("criterion_fails")
        gates.append(_gate(
            "pupil_radius_gate",
            "PASS" if radius_ok else "HARD_FAIL",
            f"verdict={verdict}, two_pass_R={pupil_summary.get('two_pass')}, "
            f"two_pass_dstar={pupil_summary.get('two_pass_dstar')}, "
            f"axis_fail={axis_fail}, criterion_fails={pupil_summary.get('criterion_fails')}；"
            f"历史光瞳锚点 {PHYSICAL_PUPIL_RADIUS_PX}px 仅供口径说明",
        ))

    hard = [g for g in gates if g["status"] == "HARD_FAIL"]
    unknown = [g for g in gates if g["status"] == "NOT_EVALUABLE"]
    verdict = "GO" if not hard and not unknown else "NO_GO"
    return {
        "verdict": verdict,
        "gates": gates,
        "hard_fail": [g["id"] for g in hard],
        "not_evaluable": [g["id"] for g in unknown],
        "note": "门限未放宽；指标方向不构成停止，数据质量与光瞳几何硬失败才构成 NO_GO。",
    }


def _cmd_verify(args: argparse.Namespace) -> int:
    payload = verify_offline(Path(args.results), Path(args.out))
    print(f"[verify] {payload['verdict']} cells={payload['recomputed']['summary']['cells']} "
          f"joint_wins={payload['recomputed']['summary']['joint_wins']}")
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.capture_manifest).read_text(encoding="utf-8"))
    pupil = None
    if args.pupil_summary:
        pupil = json.loads(Path(args.pupil_summary).read_text(encoding="utf-8"))
    payload = check_preflight(manifest, pupil)
    payload["capture_manifest"] = str(args.capture_manifest)
    payload["pupil_summary"] = str(args.pupil_summary) if args.pupil_summary else None
    _atomic_json(Path(args.out) / "preflight.json", payload)
    print(f"[preflight] {payload['verdict']} hard_fail={payload['hard_fail']} "
          f"not_evaluable={payload['not_evaluable']}")
    return 0 if payload["verdict"] == "GO" else 2


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器（无采集子命令，本轮设备停机）。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify-offline", help="复核离线结果表并防止数字漂移")
    verify.add_argument("--results", required=True, help="offline_sota_bench 的 results.json")
    verify.add_argument("--out", required=True, help="复核产物目录")
    verify.set_defaults(handler=_cmd_verify)
    pre = sub.add_parser("preflight", help="输出下一轮单模型上机冻结门禁")
    pre.add_argument("--capture-manifest", required=True, help="既有采集 manifest JSON")
    pre.add_argument("--pupil-summary", help="光瞳 knife-edge 判定 JSON")
    pre.add_argument("--out", required=True, help="复核产物目录")
    pre.set_defaults(handler=_cmd_preflight)
    return parser


def main(argv: list[str] | None = None) -> int:
    """入口：只做离线复核与门禁判定，不触碰任何设备。"""
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (PreflightFail, FileNotFoundError, json.JSONDecodeError, KeyError) as exc:
        print(f"[stop] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
