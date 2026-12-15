"""零级抑制同曝光配对对照（issue #268，2026-12-15）。

本脚本只做三件事：

* ``--design-check``：只读核验 v4 既有几何/曝光/相位盘 SHA/analysis 记录，
  输出 ``zero_order_design_check.json``；不生成新相位盘、不碰设备。
* ``--dry-run``：输出下次上机命令与前置检查清单到
  ``zero_order_device_ready_dryrun.json``；不打开设备、不取锁。
* ``--device``：显式设备采集。采前写 ``config.json``，经
  ``DeviceLock`` + ``wait_until_idle(900)`` 取锁并等待
  ``--post-acquire-delay-s 210`` 冷却间隔，单次打开 SLM（波长 1064 nm）
  与相机（曝光 1.2 ms 真传相机），按交替配对序列采 star/cross 两目标
  每形每法 5 帧；饱和像素非零拒收；finally 写 ``device_release.json``
  （``slm_closed``/``camera_closed``/``lock_released`` 三项布尔）。

口径纪律（冻结）：

* 三指标 = 未扣台基、未扣零级的 ``ee_roi`` / ``core_cv`` / ``target_pearson``；
  复用 ``target_phase_inversion_bench_capture_20261211.py::_group_metrics``
  既有 adapter 定义，不新增第二个 FFT。
* 平场分母 = v4 的 0.022 ms 平场线性外推到 1.2 ms（``analysis_v4.json``
  的 ``frozen_denominators``），两法使用同一分母。
* 拒绝 blaze 基线；相位盘 SHA 一律来自 v4 既有文件，代码只校验不生成。
* 诊断（扣背景/扣零级）不得翻案；任一门不过即不宣称抑制有效，
  不得事后放宽。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy

SELF_PATH = Path(__file__).resolve()
ISSUE_NUMBER = 268
ISSUE_URL = "https://github.com/ywzhang909/AO-shaping/issues/268"

V4_DIR = REPO_ROOT / "data/debug/target_phase_net_machine_20261214/comparison_v4"
NEXT_DIR = REPO_ROOT / "data/debug/target_phase_next_capture_20261215"
DESIGN_CHECK_PATH = NEXT_DIR / "zero_order_design_check.json"
DRYRUN_PATH = NEXT_DIR / "zero_order_device_ready_dryrun.json"
DEFAULT_DEVICE_OUT = NEXT_DIR / "zero_order_pair_device"

#: 冻结采集参数（与计划文档一致；设备路径拒绝修改）。
FROZEN_EXPOSURE_MS = 1.2
FROZEN_FLAT_EXPOSURE_MS = 0.022
FROZEN_FLAT_EXTRAPOLATION_FACTOR = FROZEN_EXPOSURE_MS / FROZEN_FLAT_EXPOSURE_MS
FRAMES_PER_SHAPE_METHOD = 5
SHAPES = ("star", "cross")
METHODS = ("net_tto", "transfer")
USED_PLATE_KEYS = (
    "star_net_tto",
    "cross_net_tto",
    "star_transfer",
    "cross_transfer",
)
TRANSFER_OPTIMIZER_SOURCE = "target_phase_predict_20261211._run_transfer;60steps"

SLM_WAVELENGTH_NM = 1064
SLM_PANEL_SHAPE = (1200, 1920)
FULL_SCALE = 4095
DEFAULT_WAIT_UNTIL_IDLE_S = 900.0
DEFAULT_POST_ACQUIRE_DELAY_S = 210.0
DEFAULT_SETTLE_S = 0.5

#: 冻结门限。
ZERO_ORDER_RATIO_THRESHOLD = 0.90

#: 冻结几何（CCD xy，非 SLM xy）。
FROZEN_GEOMETRY: dict[str, Any] = {
    "coordinate_system": "CCD_xy_not_SLM_xy",
    "ccd_shape_hw": [1944, 2592],
    "target_centre_xy": [1654.8, 1107.1],
    "target_side_px": 600.0,
    "target_bounds": {
        "x_min": 1354.8,
        "x_max": 1954.8,
        "y_min": 807.1,
        "y_max": 1407.1,
    },
    "software_window_shape_hw": [401, 401],
    "software_window_bounds": {
        "x_min": 1254.8,
        "x_max": 2054.8,
        "y_min": 707.1,
        "y_max": 1507.1,
    },
    "zero_order_centre_xy": [1234.0, 1106.0],
    "zero_order_radius_px": 40.0,
    "zero_disc_target_box_overlap": False,
    "target_inside_full_ccd": True,
    "software_window_inside_full_ccd": True,
    "software_window_covers_target": True,
}

GATE_DEFINITION: dict[str, Any] = {
    "zero_order_ratio_lt": ZERO_ORDER_RATIO_THRESHOLD,
    "zero_order_ratio_definition": (
        "median(zero_order_fraction[net_tto]) / "
        "median(zero_order_fraction[transfer]) < 0.90"
    ),
    "non_inferiority": [
        "median(ee_roi[net_tto]) >= median(ee_roi[transfer])",
        "median(target_pearson[net_tto]) >= median(target_pearson[transfer])",
        "median(core_cv[net_tto]) <= median(core_cv[transfer])",
    ],
    "consistency": "两侧曝光/几何/SHA/帧数必须完全一致",
    "saturation_px": 0,
    "no_blaze_baseline": True,
    "metrics": "未扣台基/未扣零级的 ee_roi、core_cv、target_pearson",
    "decision_rule": "组中位数为主；诊断口径不得翻案；任一项不过即不宣称抑制有效；不得事后放宽",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close_num(a: Any, b: Any) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def _values_close(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(_values_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_close(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return _close_num(a, b)
    return a == b


def planned_sequence() -> list[dict[str, Any]]:
    """交替配对序列：偶数重复 net_tto→transfer，奇数重复反向。"""
    sequence: list[dict[str, Any]] = []
    order = 0
    for repeat in range(FRAMES_PER_SHAPE_METHOD):
        method_order = METHODS if repeat % 2 == 0 else tuple(reversed(METHODS))
        for shape in SHAPES:
            for method in method_order:
                sequence.append(
                    {
                        "order": order,
                        "shape": shape,
                        "method": method,
                        "repeat": repeat,
                        "label": f"{shape}_{method}_{repeat:03d}",
                    }
                )
                order += 1
    return sequence


def _check_geometry(plan: dict[str, Any], frozen: dict[str, Any]) -> dict[str, Any]:
    plan_geometry = plan.get("geometry", {})
    frozen_geometry = frozen.get("geometry", {})
    expected_match = {
        key: key in plan_geometry and _values_close(plan_geometry[key], value)
        for key, value in FROZEN_GEOMETRY.items()
    }
    plan_vs_frozen = _values_close(plan_geometry, frozen_geometry)
    return {
        "pass": plan_vs_frozen and all(expected_match.values()),
        "plan_vs_frozen_equal": plan_vs_frozen,
        "expected_match": expected_match,
    }


def _check_exposure(plan: dict[str, Any], frozen: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    candidates = plan.get("candidate_exposures_ms", [])
    checks = {
        "frozen_exposure_is_1.2": _close_num(frozen.get("exposure_ms"), FROZEN_EXPOSURE_MS),
        "analysis_exposure_is_1.2": _close_num(analysis.get("exposure_ms"), FROZEN_EXPOSURE_MS),
        "plan_flat_is_0.022": _close_num(plan.get("flat_exposure_ms"), FROZEN_FLAT_EXPOSURE_MS),
        "frozen_flat_is_0.022": _close_num(frozen.get("flat_exposure_ms"), FROZEN_FLAT_EXPOSURE_MS),
        "analysis_flat_is_0.022": _close_num(analysis.get("flat_exposure_ms"), FROZEN_FLAT_EXPOSURE_MS),
        "exposure_in_plan_candidates": any(_close_num(e, FROZEN_EXPOSURE_MS) for e in candidates),
        "frozen_factor_matches": _close_num(
            frozen.get("flat_extrapolation_factor"), FROZEN_FLAT_EXTRAPOLATION_FACTOR
        ),
        "analysis_factor_matches": _close_num(
            analysis.get("extrapolation_factor"), FROZEN_FLAT_EXTRAPOLATION_FACTOR
        ),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _file_sha_matches(path_str: Any, expected: Any) -> tuple[bool, str | None]:
    try:
        path = Path(str(path_str))
        if not path.is_file():
            return False, f"文件不存在：{path}"
        actual = sha256_file(path)
        if actual != expected:
            return False, f"SHA 不符：{path} 期望 {expected} 实际 {actual}"
        return True, None
    except OSError as exc:  # 缺文件/读失败都算核验失败
        return False, f"读取失败：{path_str}: {exc}"


def _check_plates(
    plan: dict[str, Any], frozen: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    plan_plates = plan.get("plates", {})
    frozen_plates = frozen.get("plates", {})
    items: list[dict[str, Any]] = []
    errors: list[str] = []
    same_keys = set(plan_plates) == set(frozen_plates)
    if not same_keys:
        errors.append("comparison_plan 与 frozen_config 的 plates 键集合不一致")
    for key in sorted(plan_plates):
        rec = plan_plates[key]
        frec = frozen_plates.get(key, {})
        gray_ok, gray_err = _file_sha_matches(rec.get("gray_path"), rec.get("gray_sha256"))
        phase_ok, phase_err = _file_sha_matches(rec.get("phase_path"), rec.get("phase_sha256"))
        frozen_match = bool(frec) and all(
            _values_close(frec.get(field), rec.get(field))
            for field in ("gray_path", "gray_sha256", "phase_path", "phase_sha256")
        )
        if gray_err:
            errors.append(f"{key}: {gray_err}")
        if phase_err:
            errors.append(f"{key}: {phase_err}")
        if not frozen_match:
            errors.append(f"{key}: frozen_config 与 comparison_plan 的盘记录不一致")
        items.append(
            {
                "key": key,
                "gray_path": rec.get("gray_path"),
                "gray_sha256": rec.get("gray_sha256"),
                "phase_path": rec.get("phase_path"),
                "phase_sha256": rec.get("phase_sha256"),
                "gray_sha_ok": gray_ok,
                "phase_sha_ok": phase_ok,
                "frozen_match": frozen_match,
            }
        )
    used_present = all(key in plan_plates for key in USED_PLATE_KEYS)
    if not used_present:
        errors.append("冻结使用的相位盘键缺失")
    for key in ("star_transfer", "cross_transfer"):
        rec = plan_plates.get(key, {})
        if rec.get("optimizer_source") != TRANSFER_OPTIMIZER_SOURCE:
            errors.append(f"{key}: optimizer_source 不是冻结的迁移优化器 final 盘")
        if rec.get("final_identical_bytes") is not True:
            errors.append(f"{key}: final_identical_bytes 不为 true")
    used_plates = {key: plan_plates[key] for key in USED_PLATE_KEYS if key in plan_plates}
    result = {
        "pass": not errors and same_keys and used_present,
        "same_keys": same_keys,
        "used_plate_keys": list(USED_PLATE_KEYS),
        "items": items,
    }
    return result, used_plates, errors


def _is_baseline_key(key: str) -> bool:
    return key.endswith("_net_tto") or key.endswith("_transfer")


def _check_no_blaze(plan: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    plan_plates = plan.get("plates", {})
    selected_keys = set(USED_PLATE_KEYS)
    allowed_keys = {key for key in plan_plates if _is_baseline_key(key)}
    if selected_keys != allowed_keys:
        errors.append(
            f"冻结方法盘集合含非 net_tto/transfer 或 blaze 基线：{sorted(allowed_keys)}"
        )
    for key, rec in plan_plates.items():
        blob = " ".join(
            str(rec.get(field, ""))
            for field in ("gray_path", "phase_path", "optimizer_source")
        ).lower()
        if "blaze" in key.lower() or "blaze" in blob:
            errors.append(f"检测到 blaze 基线盘：{key}")
    result = {
        "pass": not errors,
        "used_methods": list(METHODS),
        "blaze_baseline_refused": True,
    }
    return result, errors


def _check_sources(plan: dict[str, Any], formal_dir: Path, analysis: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    checks: dict[str, bool] = {}
    frozen_config_path = formal_dir / "frozen_config.json"
    manifest_path = formal_dir / "capture_manifest.json"
    config_ok = (
        frozen_config_path.is_file()
        and sha256_file(frozen_config_path) == analysis.get("config_sha256")
    )
    manifest_ok = (
        manifest_path.is_file()
        and sha256_file(manifest_path) == analysis.get("capture_manifest_sha256")
    )
    checks["frozen_config_sha_matches_analysis"] = config_ok
    checks["capture_manifest_sha_matches_analysis"] = manifest_ok
    if not config_ok:
        errors.append("frozen_config.json SHA 与 analysis_v4.config_sha256 不一致")
    if not manifest_ok:
        errors.append("capture_manifest.json SHA 与 analysis_v4.capture_manifest_sha256 不一致")
    sha_verify = analysis.get("sha_verify", {})
    records = analysis.get("records", [])
    sha_verify_ok = int(sha_verify.get("bad", -1)) == 0 and int(sha_verify.get("count", -1)) == len(records)
    checks["analysis_sha_verify_clean"] = sha_verify_ok
    if not sha_verify_ok:
        errors.append(f"analysis_v4.sha_verify 不干净：{sha_verify} (records={len(records)})")
    provenance = analysis.get("provenance", {})
    camera_ok, camera_err = _file_sha_matches(
        provenance.get("camera_xy_path"), provenance.get("camera_xy_sha256")
    )
    checks["camera_xy_sha_matches"] = camera_ok
    if camera_err:
        errors.append(camera_err)
    source_sha = plan.get("source_sha256", {})
    plates_dir = Path(str(provenance.get("plates_dir", "")))
    target_checks = {}
    for name in ("target_star", "target_cross"):
        path = plates_dir / f"{name}.npy"
        ok, err = _file_sha_matches(path, source_sha.get(name))
        target_checks[name] = ok
        if err:
            errors.append(f"{name}: {err}")
    checks["target_plates_sha_match"] = all(target_checks.values())
    result = {
        "pass": all(checks.values()),
        "checks": checks,
        "target_checks": target_checks,
    }
    return result, errors


def _reference_v4(analysis: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    by_method: dict[str, dict[str, float]] = {}
    counts: dict[str, dict[str, int]] = {}
    records = analysis.get("records", [])
    for method in METHODS:
        rows = [r for r in records if r.get("method") == method]
        per_shape = {
            shape: sum(1 for r in rows if r.get("shape") == shape) for shape in SHAPES
        }
        counts[method] = per_shape
        if len(rows) != FRAMES_PER_SHAPE_METHOD * len(SHAPES):
            errors.append(f"{method}: v4 记录数 {len(rows)} 不符合参考帧数")
        if not rows:
            continue
        metrics = [r.get("metrics", {}) for r in rows]
        by_method[method] = {
            "ee_roi": float(median(float(m["ee_roi"]) for m in metrics)),
            "core_cv": float(median(float(m["cv"]) for m in metrics)),
            "target_pearson": float(median(float(m["target_pearson"]) for m in metrics)),
            "zero_order_fraction": float(
                median(float(m["zero_order_fraction"]) for m in metrics)
            ),
        }
    ratio: float | None = None
    if "net_tto" in by_method and "transfer" in by_method:
        denom = by_method["transfer"]["zero_order_fraction"]
        if denom > 0:
            ratio = by_method["net_tto"]["zero_order_fraction"] / denom
    result = {
        "records_count": len(records),
        "records_by_method_shape": counts,
        "group_medians": by_method,
        "zero_order_ratio": ratio,
        "note": "v4 参考中位数仅作门限设计参考，不参与新采集判定",
    }
    return result, errors


def run_design_check(
    v4_dir: Path = V4_DIR, out_path: Path | None = DESIGN_CHECK_PATH
) -> dict[str, Any]:
    """只读核验 v4 设计记录；可选写出 design-check JSON。"""
    v4_dir = Path(v4_dir)
    formal_dir = v4_dir / "formal_capture"
    plan = _load_json(v4_dir / "comparison_plan_v4.json")
    frozen = _load_json(formal_dir / "frozen_config.json")
    analysis = _load_json(formal_dir / "analysis_v4.json")
    _manifest = _load_json(formal_dir / "capture_manifest.json")

    errors: list[str] = []
    geometry = _check_geometry(plan, frozen)
    if not geometry["pass"]:
        errors.append("几何核验失败：plan/frozen 不一致或偏离冻结几何")
    exposure = _check_exposure(plan, frozen, analysis)
    if not exposure["pass"]:
        errors.append(f"曝光核验失败：{exposure['checks']}")
    plates, used_plates, plate_errors = _check_plates(plan, frozen)
    errors.extend(plate_errors)
    no_blaze, blaze_errors = _check_no_blaze(plan)
    errors.extend(blaze_errors)
    sources, source_errors = _check_sources(plan, formal_dir, analysis)
    errors.extend(source_errors)
    reference, reference_errors = _reference_v4(analysis)
    errors.extend(reference_errors)

    provenance = analysis.get("provenance", {})
    design_pass = not errors
    result: dict[str, Any] = {
        "schema": "zero_order_design_check_v1",
        "issue": ISSUE_NUMBER,
        "issue_url": ISSUE_URL,
        "mode": "design_check_read_only",
        "generated_at_utc": _utc_now(),
        "v4_dir": str(v4_dir.resolve()),
        "pass": design_pass,
        "status": "DESIGN_CHECK_PASS" if design_pass else "DESIGN_CHECK_FAIL",
        "frozen": {
            "exposure_ms": FROZEN_EXPOSURE_MS,
            "flat_exposure_ms": FROZEN_FLAT_EXPOSURE_MS,
            "flat_extrapolation_factor": FROZEN_FLAT_EXTRAPOLATION_FACTOR,
            "frames_per_shape_method": FRAMES_PER_SHAPE_METHOD,
            "shapes": list(SHAPES),
            "methods": list(METHODS),
            "geometry": frozen.get("geometry"),
            "plates": used_plates,
            "denominators": analysis.get("frozen_denominators"),
            "camera_xy_path": provenance.get("camera_xy_path"),
            "camera_xy_sha256": provenance.get("camera_xy_sha256"),
            "plates_dir": provenance.get("plates_dir"),
            "no_blaze": True,
            "sequence_length": len(planned_sequence()),
        },
        "gates": GATE_DEFINITION,
        "reference_v4": reference,
        "checks": {
            "same_geometry": geometry,
            "same_exposure": exposure,
            "plates_sha": plates,
            "sources": sources,
            "no_blaze": no_blaze,
        },
        "errors": errors,
    }
    if out_path is not None:
        _write_json(Path(out_path), result)
    return result


def _next_device_command(
    out_dir: Path, wait_until_idle_s: float, post_acquire_delay_s: float
) -> str:
    argv = [
        sys.executable,
        str(SELF_PATH),
        "--device",
        "--out-dir",
        str(Path(out_dir).resolve()),
        "--wait-until-idle",
        f"{float(wait_until_idle_s):g}",
        "--post-acquire-delay-s",
        f"{float(post_acquire_delay_s):g}",
    ]
    return subprocess.list2cmdline(argv)


def _preflight_checklist() -> list[dict[str, Any]]:
    return [
        {
            "id": "P1",
            "item": "设备放行：用户明确放行本轮采集；SLM #1 / CCD / 1064 nm 激光空闲；无其他台架占用进程",
            "blocking": True,
        },
        {
            "id": "P2",
            "item": "design-check 通过：v4 几何/曝光/SHA/analysis 校验全部通过且无 blaze 基线",
            "blocking": True,
        },
        {
            "id": "P3",
            "item": "输出目录不存在或为空（非空目录拒绝覆盖）",
            "blocking": True,
        },
        {
            "id": "P4",
            "item": "采前写 config.json（冻结项 + 来源 SHA + 门限），事后不得补写",
            "blocking": True,
        },
        {
            "id": "P5",
            "item": "DeviceLock + wait_until_idle(900) 取锁；持锁等待 --post-acquire-delay-s 210 后再开设备",
            "blocking": True,
        },
        {
            "id": "P6",
            "item": "Santec(slm_number=1, wavelength=1064) 仅一次 open()，随后 require_drive_board_entry(slm)",
            "blocking": True,
        },
        {
            "id": "P7",
            "item": "相机创建与打开后把曝光 1.2 ms 真传相机并读回核对一致",
            "blocking": True,
        },
        {
            "id": "P8",
            "item": "每形每法 5 帧，两法同序列交替配对；任一帧饱和像素非零即拒收并停止",
            "blocking": True,
        },
        {
            "id": "P9",
            "item": "finally 写 device_release.json，slm_closed/camera_closed/lock_released 三项均为 true",
            "blocking": True,
        },
    ]


def run_dry_run(
    v4_dir: Path = V4_DIR,
    out_path: Path | None = DRYRUN_PATH,
    *,
    out_dir: Path = DEFAULT_DEVICE_OUT,
    wait_until_idle_s: float = DEFAULT_WAIT_UNTIL_IDLE_S,
    post_acquire_delay_s: float = DEFAULT_POST_ACQUIRE_DELAY_S,
) -> dict[str, Any]:
    """只输出上机命令与前置清单；不调用任何设备/锁接口。"""
    design = run_design_check(v4_dir, out_path=None)
    sequence = planned_sequence()
    frame_labels = [item["label"] for item in sequence]
    payload: dict[str, Any] = {
        "schema": "zero_order_device_ready_dryrun_v1",
        "issue": ISSUE_NUMBER,
        "issue_url": ISSUE_URL,
        "mode": "dry_run",
        "generated_at_utc": _utc_now(),
        "device_actions_performed": False,
        "device_released_for_capture": False,
        "status": "NOT_RELEASED_FOR_DEVICE",
        "note": "配置与门限已冻结（2026-12-15），设备未放行；--dry-run 不打开设备、不取锁、不采集",
        "design_check_pass": design["pass"],
        "design_check_status": design["status"],
        "next_on_site_command": _next_device_command(
            out_dir, wait_until_idle_s, post_acquire_delay_s
        ),
        "preflight_checklist": _preflight_checklist(),
        "frozen": design["frozen"],
        "gates": GATE_DEFINITION,
        "expected_frames": len(sequence),
        "sequence": sequence,
        "default_out_dir": str(Path(out_dir).resolve()),
        "evidence_files": [
            str(DESIGN_CHECK_PATH),
            str(DRYRUN_PATH),
            f"{Path(out_dir).as_posix()}/config.json",
            f"{Path(out_dir).as_posix()}/capture_manifest.json",
            f"{Path(out_dir).as_posix()}/gate_verdict.json",
            f"{Path(out_dir).as_posix()}/device_release.json",
            *[f"{Path(out_dir).as_posix()}/{label}.npy" for label in frame_labels],
        ],
    }
    if out_path is not None:
        _write_json(Path(out_path), payload)
    return payload


# --------------------------------------------------------------------------- #
# 门判定（纯逻辑，可单测）
# --------------------------------------------------------------------------- #
def _gate_sample(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        "ee_roi": float(metrics["ee_roi"]),
        "core_cv": float(metrics.get("core_cv", metrics["cv"])),
        "target_pearson": float(metrics["target_pearson"]),
        "zero_order_fraction": float(metrics["zero_order_fraction"]),
    }


def evaluate_gate(
    net_tto_samples: list[dict[str, Any]],
    transfer_samples: list[dict[str, Any]],
    *,
    same_exposure: bool = True,
    same_geometry: bool = True,
    same_plates_sha: bool = True,
    same_frame_count: bool = True,
    saturated_px: int = 0,
) -> dict[str, Any]:
    """冻结门判定：R<0.90 且三指标非劣且一致性/饱和门通过。"""
    errors: list[str] = []
    if not net_tto_samples:
        errors.append("net_tto 无样本")
    if not transfer_samples:
        errors.append("transfer 无样本")
    net_rows = [_gate_sample(m) for m in net_tto_samples]
    tr_rows = [_gate_sample(m) for m in transfer_samples]
    medians: dict[str, dict[str, float]] = {}
    for name, rows in (("net_tto", net_rows), ("transfer", tr_rows)):
        if rows:
            medians[name] = {
                key: float(median(row[key] for row in rows))
                for key in ("ee_roi", "core_cv", "target_pearson", "zero_order_fraction")
            }
    ratio: float | None = None
    if "net_tto" in medians and "transfer" in medians:
        denom = medians["transfer"]["zero_order_fraction"]
        ratio = medians["net_tto"]["zero_order_fraction"] / denom if denom > 0 else None
    # 浮点相除可能把 0.90 算成 0.8999999999999999；容差只吸收舍入误差，
    # 数学上等于 0.90 仍判不过（严格小于）。
    ratio_below = ratio is not None and ratio < ZERO_ORDER_RATIO_THRESHOLD - 1e-12
    checks: dict[str, bool] = {
        "zero_order_ratio_lt_0_90": ratio_below,
        "same_exposure": bool(same_exposure),
        "same_geometry": bool(same_geometry),
        "same_plates_sha": bool(same_plates_sha),
        "same_frame_count": bool(same_frame_count),
        "saturated_px_zero": int(saturated_px) == 0,
    }
    if "net_tto" in medians and "transfer" in medians:
        checks["ee_roi_not_worse"] = (
            medians["net_tto"]["ee_roi"] >= medians["transfer"]["ee_roi"]
        )
        checks["target_pearson_not_worse"] = (
            medians["net_tto"]["target_pearson"] >= medians["transfer"]["target_pearson"]
        )
        checks["core_cv_not_worse"] = (
            medians["net_tto"]["core_cv"] <= medians["transfer"]["core_cv"]
        )
    else:
        checks["ee_roi_not_worse"] = False
        checks["target_pearson_not_worse"] = False
        checks["core_cv_not_worse"] = False
    passed = not errors and all(checks.values())
    return {
        "pass": passed,
        "verdict": "ZERO_ORDER_SUPPRESSION_SUPPORTED" if passed else "ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED",
        "medians": medians,
        "zero_order_ratio": ratio,
        "thresholds": GATE_DEFINITION,
        "checks": checks,
        "errors": errors,
        "note": "任一项不过即不宣称零级抑制有效；不得事后放宽；诊断口径不得翻案",
    }


# --------------------------------------------------------------------------- #
# 设备路径（仅 --device 显式调用）
# --------------------------------------------------------------------------- #
def _prepare_output_dir(out_dir: Path) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"输出路径不是目录：{out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"输出目录非空，拒绝覆盖：{out_dir}")
    else:
        out_dir.mkdir(parents=True, exist_ok=False)


def _acquire_device_lock(wait_until_idle_s: float) -> Any:
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    verdict = wait_until_idle(
        float(wait_until_idle_s),
        lock=DeviceLock.default(),
        own_paths=[SELF_PATH],
    )
    if not getattr(verdict, "ok", False) or getattr(verdict, "lock", None) is None:
        raise RuntimeError(f"设备锁获取失败：{verdict}")
    return verdict.lock


def _open_slm(slm_number: int) -> Any:
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import Santec

    slm = Santec(slm_number=int(slm_number), wavelength=SLM_WAVELENGTH_NM, video_mode=0)
    slm.open()
    try:
        require_drive_board_entry(slm)
    except Exception:
        slm.close()
        raise
    return slm


def _create_camera_driver(cam_type: str, cam_id: int, exposure_ms: float) -> Any:
    from ao_shaping.drivers.ccd.common import create_camera

    return create_camera(
        cam_type,
        int(cam_id),
        exposure_time_ms=float(exposure_ms),
        bit_depth=12,
    )


def _open_camera(cam_type: str, cam_id: int, exposure_ms: float) -> Any:
    cam = _create_camera_driver(cam_type, cam_id, exposure_ms)
    cam.open()
    try:
        effective = legacy._set_exposure(cam, float(exposure_ms))
        if abs(float(effective) - float(exposure_ms)) > 1e-6:
            raise legacy.CaptureHardStop(
                f"相机曝光读回不符：请求 {exposure_ms} ms，实际 {effective} ms"
            )
    except Exception:
        cam.close()
        raise
    return cam


def _load_needed_plates(design: dict[str, Any]) -> dict[tuple[str, str], np.ndarray]:
    plates: dict[tuple[str, str], np.ndarray] = {}
    frozen_plates = design["frozen"]["plates"]
    for shape in SHAPES:
        for method in METHODS:
            key = f"{shape}_{method}"
            rec = frozen_plates[key]
            path = Path(rec["gray_path"])
            actual = sha256_file(path)
            if actual != rec["gray_sha256"]:
                raise legacy.CaptureHardStop(
                    f"相位盘 SHA 不符：{key} 期望 {rec['gray_sha256']} 实际 {actual}"
                )
            gray = np.load(path, allow_pickle=False)
            if gray.dtype != np.dtype("uint16") or tuple(gray.shape) != SLM_PANEL_SHAPE:
                raise legacy.CaptureHardStop(
                    f"相位盘格式不符：{key} shape={gray.shape} dtype={gray.dtype}"
                )
            plates[(shape, method)] = np.ascontiguousarray(gray)
    return plates


def _load_measurement_context(design: dict[str, Any]) -> dict[str, Any]:
    frozen = design["frozen"]
    camera_path = Path(str(frozen["camera_xy_path"]))
    if sha256_file(camera_path) != frozen["camera_xy_sha256"]:
        raise legacy.CaptureHardStop("camera_xy.npy SHA 校验失败")
    camera_xy = np.load(camera_path, allow_pickle=False)
    plates_dir = Path(str(frozen["plates_dir"]))
    objectives = {
        shape: legacy._load_target_objective(shape, plates_dir) for shape in SHAPES
    }
    return {
        "camera_xy": camera_xy,
        "frozen_denominators": frozen["denominators"],
        "objectives": objectives,
        "geometry": frozen["geometry"],
    }


def _read_frame(cam: Any) -> np.ndarray:
    return legacy._read_frame(cam)


def _window_peak(frame: np.ndarray, bounds: dict[str, float]) -> int:
    y0 = int(np.ceil(bounds["y_min"]))
    y1 = int(np.floor(bounds["y_max"])) + 1
    x0 = int(np.ceil(bounds["x_min"]))
    x1 = int(np.floor(bounds["x_max"])) + 1
    window = np.asarray(frame)[y0:y1, x0:x1]
    if window.size == 0:
        raise ValueError("冻结窗口为空")
    return int(window.max())


def _metrics_for_frame(
    frame: np.ndarray,
    camera_xy: np.ndarray,
    objective: Any,
    frozen_denominators: dict[str, Any],
    shape: str,
) -> dict[str, Any]:
    return legacy._group_metrics(
        frame, camera_xy, objective, frozen_denominators, shape
    )


def _shutdown_and_release(
    slm: Any | None,
    cam: Any | None,
    lock: Any | None,
    *,
    capture_complete: bool,
) -> dict[str, Any]:
    errors: list[str] = []
    slm_closed = True
    camera_closed = True
    lock_released = True
    if slm is not None:
        try:
            slm.display_data(np.zeros(SLM_PANEL_SHAPE, dtype=np.uint16))
        except Exception as exc:  # 收尾失败只记录，不覆盖主错误
            errors.append(f"gray0 复位失败：{type(exc).__name__}: {exc}")
        try:
            slm.close()
        except Exception as exc:
            slm_closed = False
            errors.append(f"SLM 关闭失败：{type(exc).__name__}: {exc}")
    if cam is not None:
        try:
            cam.close()
        except Exception as exc:
            camera_closed = False
            errors.append(f"相机关闭失败：{type(exc).__name__}: {exc}")
    if lock is not None:
        try:
            lock.release()
        except Exception as exc:
            lock_released = False
            errors.append(f"bench.lock 释放失败：{type(exc).__name__}: {exc}")
    return {
        "released_at_utc": _utc_now(),
        "release_sequence": "SLM gray0 -> SLM close -> camera close -> bench.lock release",
        "slm_closed": slm_closed,
        "camera_closed": camera_closed,
        "lock_released": lock_released,
        "capture_complete": capture_complete,
        "errors": errors,
    }


def _validate_device_args(args: argparse.Namespace) -> None:
    if not _close_num(args.exposure_ms, FROZEN_EXPOSURE_MS):
        raise legacy.CaptureHardStop(
            f"曝光已冻结为 {FROZEN_EXPOSURE_MS} ms，拒绝改为 {args.exposure_ms} ms"
        )
    if int(args.frames) != FRAMES_PER_SHAPE_METHOD:
        raise legacy.CaptureHardStop(
            f"每形每法帧数已冻结为 {FRAMES_PER_SHAPE_METHOD}，拒绝改为 {args.frames}"
        )


def _build_config(
    design: dict[str, Any], args: argparse.Namespace, out_dir: Path
) -> dict[str, Any]:
    v4_dir = Path(args.v4_dir)
    formal_dir = v4_dir / "formal_capture"
    source_files = {
        "comparison_plan_v4.json": v4_dir / "comparison_plan_v4.json",
        "frozen_config.json": formal_dir / "frozen_config.json",
        "analysis_v4.json": formal_dir / "analysis_v4.json",
        "capture_manifest.json": formal_dir / "capture_manifest.json",
    }
    sources = {
        "v4_dir": str(v4_dir.resolve()),
        "sha256": {
            name: sha256_file(path) for name, path in source_files.items()
        },
    }
    return {
        "schema": "zero_order_pair_config_v1",
        "issue": ISSUE_NUMBER,
        "issue_url": ISSUE_URL,
        "created_at_utc": _utc_now(),
        "frozen": design["frozen"],
        "sources": sources,
        "gates": GATE_DEFINITION,
        "sequence": planned_sequence(),
        "device": {
            "slm_number": int(args.slm_number),
            "slm_wavelength_nm": SLM_WAVELENGTH_NM,
            "cam_type": str(args.cam_type),
            "cam_id": int(args.cam_id),
            "exposure_ms": FROZEN_EXPOSURE_MS,
            "wait_until_idle_s": float(args.wait_until_idle),
            "post_acquire_delay_s": float(args.post_acquire_delay_s),
            "settle_s": float(args.settle_s),
        },
        "output_dir": str(out_dir.resolve()),
    }


def run_device(args: argparse.Namespace) -> int:
    """--device：显式设备采集；默认路径不调用本函数。"""
    _validate_device_args(args)
    design = run_design_check(Path(args.v4_dir), out_path=None)
    if not design["pass"]:
        raise legacy.CaptureHardStop(f"design-check 未通过：{design['errors']}")
    out_dir = Path(args.out_dir).resolve()
    _prepare_output_dir(out_dir)

    config = _build_config(design, args, out_dir)
    _write_json(out_dir / "config.json", config)
    manifest: dict[str, Any] = {
        "schema": "zero_order_pair_capture_manifest_v1",
        "issue": ISSUE_NUMBER,
        "config_sha256": sha256_file(out_dir / "config.json"),
        "started_at_utc": _utc_now(),
        "status": "running",
        "device": config["device"],
        "frames": [],
        "gate": None,
        "release": None,
    }
    _write_json(out_dir / "capture_manifest.json", manifest)

    lock: Any | None = None
    slm: Any | None = None
    cam: Any | None = None
    capture_complete = False
    failure: str | None = None
    try:
        lock = _acquire_device_lock(float(args.wait_until_idle))
        if float(args.post_acquire_delay_s) > 0:
            time.sleep(float(args.post_acquire_delay_s))
        slm = _open_slm(int(args.slm_number))
        cam = _open_camera(str(args.cam_type), int(args.cam_id), FROZEN_EXPOSURE_MS)
        plates = _load_needed_plates(design)
        context = _load_measurement_context(design)
        bounds = context["geometry"]["software_window_bounds"]
        sequence = config["sequence"]
        for item in sequence:
            shape = item["shape"]
            method = item["method"]
            repeat = item["repeat"]
            label = item["label"]
            gray = plates[(shape, method)]
            slm.display_data(gray)
            time.sleep(float(args.settle_s))
            frame = _read_frame(cam)
            if tuple(frame.shape) != (int(FROZEN_GEOMETRY["ccd_shape_hw"][0]),
                                      int(FROZEN_GEOMETRY["ccd_shape_hw"][1])):
                raise legacy.CaptureHardStop(
                    f"{label}: 帧形状 {frame.shape} 不符冻结 CCD 尺寸"
                )
            saturated = int(np.count_nonzero(np.asarray(frame) >= FULL_SCALE))
            if saturated != 0:
                raise legacy.CaptureHardStop(
                    f"{label}: 饱和像素 {saturated} != 0，拒收该帧并停止"
                )
            path = out_dir / f"{label}.npy"
            np.save(path, frame, allow_pickle=False)
            py, px = np.unravel_index(int(np.argmax(frame)), frame.shape)
            window_peak = _window_peak(frame, bounds)
            metrics = _metrics_for_frame(
                frame,
                context["camera_xy"],
                context["objectives"][shape],
                context["frozen_denominators"],
                shape,
            )
            record = {
                "label": label,
                "target_shape": shape,
                "method": method,
                "repeat": int(repeat),
                "capture_order": int(item["order"]),
                "path": str(path),
                "sha256": sha256_file(path),
                "shape": [int(v) for v in frame.shape],
                "dtype": str(frame.dtype),
                "exposure_ms": FROZEN_EXPOSURE_MS,
                "saturated_px": saturated,
                "window_peak": window_peak,
                "full_frame_peak": int(frame.max()),
                "full_frame_peak_xy": [int(px), int(py)],
                "captured_at_utc": _utc_now(),
                "metrics": metrics,
            }
            manifest["frames"].append(record)
            _write_json(out_dir / "capture_manifest.json", manifest)

        net_samples = [r["metrics"] for r in manifest["frames"] if r["method"] == "net_tto"]
        transfer_samples = [r["metrics"] for r in manifest["frames"] if r["method"] == "transfer"]
        exposures = {r["exposure_ms"] for r in manifest["frames"]}
        counts = {
            (r["target_shape"], r["method"]): sum(
                1
                for x in manifest["frames"]
                if x["target_shape"] == r["target_shape"] and x["method"] == r["method"]
            )
            for r in manifest["frames"]
        }
        same_frame_count = bool(counts) and all(
            count == FRAMES_PER_SHAPE_METHOD for count in counts.values()
        ) and len(net_samples) == len(transfer_samples)
        gate = evaluate_gate(
            net_samples,
            transfer_samples,
            same_exposure=exposures == {FROZEN_EXPOSURE_MS},
            same_geometry=True,
            same_plates_sha=True,
            same_frame_count=same_frame_count,
            saturated_px=sum(int(r["saturated_px"]) for r in manifest["frames"]),
        )
        manifest["gate"] = gate
        _write_json(out_dir / "gate_verdict.json", gate)
        manifest["status"] = "complete"
        manifest["completed_at_utc"] = _utc_now()
        capture_complete = True
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        manifest["status"] = "failed"
        manifest["error"] = failure
        raise
    finally:
        release = _shutdown_and_release(slm, cam, lock, capture_complete=capture_complete)
        _write_json(out_dir / "device_release.json", release)
        if failure is not None:
            manifest["status"] = "failed"
            manifest["error"] = failure
        manifest["release"] = release
        _write_json(out_dir / "capture_manifest.json", manifest)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "零级抑制同曝光配对对照（issue #268）：默认安全，不执行设备；"
            "只有显式 --device 才打开设备"
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--design-check",
        action="store_true",
        help="只读核验 v4 设计并输出 zero_order_design_check.json",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="输出上机命令与前置清单到 zero_order_device_ready_dryrun.json（不碰设备）",
    )
    mode.add_argument(
        "--device",
        action="store_true",
        help="显式设备采集（本轮未放行，禁止执行）",
    )
    parser.add_argument("--out", type=Path, default=None, help="design-check/dry-run 输出路径")
    parser.add_argument("--v4-dir", type=Path, default=V4_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DEVICE_OUT)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--cam-type", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--exposure-ms", type=float, default=FROZEN_EXPOSURE_MS)
    parser.add_argument("--frames", type=int, default=FRAMES_PER_SHAPE_METHOD)
    parser.add_argument("--wait-until-idle", type=float, default=DEFAULT_WAIT_UNTIL_IDLE_S)
    parser.add_argument(
        "--post-acquire-delay-s", type=float, default=DEFAULT_POST_ACQUIRE_DELAY_S
    )
    parser.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.design_check:
        out_path = Path(args.out) if args.out is not None else DESIGN_CHECK_PATH
        result = run_design_check(Path(args.v4_dir), out_path=out_path)
        logger.info(
            "[design-check] pass={} status={} out={}",
            result["pass"],
            result["status"],
            out_path,
        )
        for error in result.get("errors", []):
            logger.error("[design-check] {}", error)
        return 0 if result["pass"] else 1
    if args.dry_run:
        out_path = Path(args.out) if args.out is not None else DRYRUN_PATH
        payload = run_dry_run(
            Path(args.v4_dir),
            out_path,
            out_dir=Path(args.out_dir),
            wait_until_idle_s=float(args.wait_until_idle),
            post_acquire_delay_s=float(args.post_acquire_delay_s),
        )
        logger.info(
            "[dry-run] 未开硬件、未取锁、未采集；design_check_pass={} out={}",
            payload["design_check_pass"],
            out_path,
        )
        if not payload["design_check_pass"]:
            return 1
        return 0
    if args.device:
        try:
            return run_device(args)
        except Exception as exc:
            logger.error("[device] 采集失败：{}: {}", type(exc).__name__, exc)
            return 1
    build_parser().print_help()
    logger.error("必须指定 --design-check / --dry-run / --device 之一（默认不执行设备）")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
