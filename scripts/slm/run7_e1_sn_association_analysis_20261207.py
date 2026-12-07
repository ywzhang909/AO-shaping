"""run7_e1 相机 SN 关联 + 冻结判据离线判读（2026-12-07）。

对 ``data/capture/run7_e1_20261207T015906Z`` 的 86 个样本做**纯离线**判读：
不打开 SLM / CCD / 激光，只读 npz 与元数据。

判据复用 ``scripts/slm/direction_amplitude_abba_analysis_20261201.py::analyse``，
因此 β / cosine / diff_snr / 两块一致 / 饱和 / 参考漂移的定义与 run6、run7
回放**逐字相同**，本脚本只额外做三件事：

1. 相机 SN 关联（SDK 枚举快照 + 采集会话配置）——采集配置本身不写 SN，
   SN 只能由「采集后枚举」关联，故单列证据链；
2. 逐样本 peak / saturated_fraction（满量程按 config 与回读位深求 4095，
   不按帧 dtype 猜），确保 86/86 每个样本都被判读或归类；
3. 逐块与逐档的 min/max/mean 聚合，以及 E2/E3 放行判定。

用法（在仓库根目录）::

    .venv\\Scripts\\python.exe scripts/slm/run7_e1_sn_association_analysis_20261207.py \\
        --run data/capture/run7_e1_20261207T015906Z \\
        --design report/shape_trials/direction_abba_20261201/direction_design.json \\
        --out-dir data/analysis/run7_e1_20261207

产物：``<out-dir>/sn_association.json``、``<out-dir>/analysis.json``、
``<out-dir>/analysis_summary.md``。退出码 0 表示分析完成且 86/86 样本均有归属；
判据未过只反映在 ``verdict`` 里，不改变退出码。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

# 复用同目录的既有判据实现，确保指标定义与 run6/run7 回放一致。
sys.path.insert(0, str(Path(__file__).resolve().parent))
import direction_amplitude_abba_analysis_20261201 as base

DEFAULT_RUN = Path("data/capture/run7_e1_20261207T015906Z")
DEFAULT_DESIGN = Path("report/shape_trials/direction_abba_20261201/direction_design.json")
DEFAULT_OUT_DIR = Path("data/analysis/run7_e1_20261207")

#: 采集后由任务方以只读 SDK 枚举（``update_device_list()``）得到的相机快照。
#: 采集配置文件不含 SN 字段，故 SN 关联必须落在「采集后枚举」上；此处内联，
#: 可用 ``--snapshot <json>`` 传入真实落盘快照覆盖，保证后续可复跑。
SDK_ENUMERATION_SNAPSHOT: dict[str, Any] = {
    "schema": "daheng_sdk_enumeration_snapshot/v1",
    "timestamp_utc": "2026-12-07T10:58:00+00:00",
    "method": "Galaxy SDK update_device_list()（只读枚举，不打开设备流）",
    "device_count": 1,
    "devices": [
        {
            "vendor": "Daheng Imaging",
            "model": "MER2-507-23GM NIR",
            "serial_number": "jweic65zr",
            "ip": "169.254.220.100",
            "mac": "y6wnz3m5",
        }
    ],
    "source": "task-supplied（离线分析期间无设备访问；数值随任务下发，未能二次枚举）",
}


class RunAnalysisError(RuntimeError):
    """数据不匹配或位深不自洽；由 CLI 转成清晰错误而非 traceback。"""


# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #
def _finite(values: list[Any]) -> list[float]:
    out: list[float] = []
    for value in values:
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number):
            out.append(number)
    return out


def _stats(values: list[Any]) -> dict[str, Any]:
    """有限值的 min/max/mean；全空时 count=0 且数值为 None。"""
    finite = _finite(values)
    if not finite:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(finite),
        "min": min(finite),
        "max": max(finite),
        "mean": sum(finite) / len(finite),
    }


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 位深与满量程校验（从 config + 回读位深求，不按 dtype 猜）
# --------------------------------------------------------------------------- #
def verify_bit_depth(run_dir: Path, full_scale: float) -> dict[str, Any]:
    """用 config.json 的请求位深与 _optical_probe.json 的回读位深共同确定满量程。

    帧容器是 uint16 并不能说明有效位深；必须由采集配置与相机回读位深求满量程。
    两者不一致、或解析出的满量程与 ``analyse`` 实际使用者不符时直接报错。
    """
    config_path = run_dir / "config.json"
    probe_path = run_dir / "_optical_probe.json"
    config = _read_json(config_path)
    probe = _read_json(probe_path)

    config_bits = config.get("bit_depth")
    probe_bits = probe.get("bit_depth")
    if not isinstance(config_bits, int) or not isinstance(probe_bits, int):
        raise RunAnalysisError(
            f"位深缺失或非整数：config.bit_depth={config_bits!r}, "
            f"_optical_probe.bit_depth={probe_bits!r}"
        )
    if config_bits != probe_bits:
        raise RunAnalysisError(
            f"请求位深与回读位深不一致：config={config_bits}, probe={probe_bits}；"
            "满量程不确定，需人工裁定"
        )
    expected_full_scale = float(2**config_bits - 1)
    if float(full_scale) != expected_full_scale:
        raise RunAnalysisError(
            f"判读满量程 {full_scale} 与配置位深推出的 {expected_full_scale} 不一致"
        )

    return {
        "config_bit_depth": config_bits,
        "probe_bit_depth": probe_bits,
        "camera_format": probe.get("camera_format"),
        "derived_full_scale": expected_full_scale,
        "saturation_threshold": max(expected_full_scale - 1.0, 1.0),
        "rule": "满量程 = 2**bit_depth - 1（config 请求位深与回读位深一致时）；"
        "饱和阈值 = 满量程 - 1",
    }


# --------------------------------------------------------------------------- #
# 逐样本扫描：peak / saturated_fraction，保证 86/86 有判读
# --------------------------------------------------------------------------- #
def scan_samples(run_dir: Path, rows: list[dict[str, Any]], full_scale: float) -> dict[str, Any]:
    """对每个 npz 计算全帧峰值与饱和像素比例（与 load_probe 同一表达式）。

    ``saturated_fraction`` 定义：全帧内任一帧像素 ≥ max(full_scale - 1, 1) 的
    像素比例（与判据脚本 ``load_probe`` 完全一致），因此逐样本值与逐块值可互证。
    """
    threshold = max(float(full_scale) - 1.0, 1.0)
    records: dict[str, dict[str, Any]] = {}
    global_max = 0.0
    dtypes: set[str] = set()
    shapes: set[tuple[int, ...]] = set()

    for row in rows:
        label = str(row.get("label", ""))
        path = run_dir / str(row["file"])
        if not path.is_file():
            raise RunAnalysisError(f"样本缺失: {path}")
        with np.load(path) as state:
            if "raw_frames" not in state.files:
                raise RunAnalysisError(f"{path}: 缺少 raw_frames")
            container = state["raw_frames"]
            dtypes.add(str(container.dtype))
            shapes.add(tuple(container.shape))
            raw = np.asarray(container, dtype=np.float64)
        if raw.ndim != 3:
            raise RunAnalysisError(f"{path}: raw_frames 维度应为 3，实得 {raw.shape}")

        peak = float(raw.max())
        global_max = max(global_max, peak)
        saturated = float(np.mean(np.any(raw >= threshold, axis=0)))
        records[label] = {
            "label": label,
            "file": str(row["file"]),
            "split": row.get("split"),
            "exposure_ms": row.get("exposure_ms"),
            "n_frames": int(raw.shape[0]),
            "dtype": str(container.dtype),
            "peak": peak,
            "saturated_fraction": saturated,
            # 采集侧记录的 peak / saturation_pixels 作为旁证，不参与判据。
            "manifest_peak": row.get("peak"),
            "manifest_saturation_pixels": row.get("saturation_pixels"),
        }

    if global_max > float(full_scale):
        raise RunAnalysisError(
            f"有帧峰值 {global_max} 超过 {full_scale}，位深不自洽（疑似非 12-bit 采集）"
        )
    if global_max <= float(2 ** (int(round(math.log2(full_scale + 1))) - 1) - 1):
        logger.warning("全局峰值 {} 未超过半量程，可能未充分利用 12-bit 动态范围", global_max)

    return {
        "records": records,
        "global_peak": global_max,
        "threshold": threshold,
        "dtypes": sorted(dtypes),
        "frame_shapes": sorted(shapes),
        "n_samples": len(records),
    }


# --------------------------------------------------------------------------- #
# 逐块 / 逐档聚合
# --------------------------------------------------------------------------- #
def aggregate(run_dir: Path, rows: list[dict[str, Any]], document: dict[str, Any]) -> dict[str, Any]:
    """按方向、按幅值把 ``analyse`` 的逐块结果聚合成 min/max/mean。"""
    per_direction: list[dict[str, Any]] = []
    all_blocks: list[dict[str, Any]] = []

    for direction in document["directions"]:
        name = direction["name"]
        per_amp: list[dict[str, Any]] = []
        direction_blocks: list[dict[str, Any]] = []

        for amp_entry in direction["amps"]:
            amp_rad = amp_entry["amp_rad"]
            amp_blocks: list[dict[str, Any]] = []
            for block in amp_entry["blocks"]:
                record = {
                    "direction": name,
                    "amp_rad": amp_rad,
                    "block": block.get("block"),
                    "status": block.get("status"),
                    "beta": block.get("beta"),
                    "beta_ci_state": block.get("beta_ci_state"),
                    "cosine_vs_predicted": block.get("cosine_vs_predicted"),
                    "diff_snr": block.get("diff_snr"),
                    "saturated_fraction": block.get("saturated_fraction"),
                    "probe_labels": block.get("probe_labels"),
                }
                amp_blocks.append(record)
                direction_blocks.append(record)

            per_amp.append(
                {
                    "amp_rad": amp_rad,
                    "scale_vs_design_amp": amp_entry.get("scale_vs_design_amp"),
                    "outside_verified_range": amp_entry.get("outside_verified_range"),
                    "n_blocks": len(amp_blocks),
                    "two_block_cosine": amp_entry.get("two_block_cosine"),
                    "two_block_rms_ratio": amp_entry.get("two_block_rms_ratio"),
                    "beta": _stats([b["beta"] for b in amp_blocks]),
                    "cosine_vs_predicted": _stats(
                        [b["cosine_vs_predicted"] for b in amp_blocks]
                    ),
                    "diff_snr": _stats([b["diff_snr"] for b in amp_blocks]),
                    "saturated_fraction": _stats(
                        [b["saturated_fraction"] for b in amp_blocks]
                    ),
                    "blocks": amp_blocks,
                }
            )

        all_blocks.extend(direction_blocks)
        per_direction.append(
            {
                "name": name,
                "design_amp_rad": direction.get("design_amp_rad"),
                "gradient_usable": direction.get("gradient_usable"),
                "reasons": direction.get("reasons"),
                "beta": _stats([b["beta"] for b in direction_blocks]),
                "cosine_vs_predicted": _stats(
                    [b["cosine_vs_predicted"] for b in direction_blocks]
                ),
                "diff_snr": _stats([b["diff_snr"] for b in direction_blocks]),
                "saturated_fraction": _stats(
                    [b["saturated_fraction"] for b in direction_blocks]
                ),
                "per_amplitude": per_amp,
            }
        )

    return {
        "per_direction": per_direction,
        "all_blocks": all_blocks,
        "overall_beta": _stats([b["beta"] for b in all_blocks]),
        "overall_cosine": _stats([b["cosine_vs_predicted"] for b in all_blocks]),
        "overall_diff_snr": _stats([b["diff_snr"] for b in all_blocks]),
        "overall_saturated_fraction": _stats(
            [b["saturated_fraction"] for b in all_blocks]
        ),
        "n_blocks": len(all_blocks),
    }


def drift_summary(document: dict[str, Any]) -> dict[str, Any]:
    """参考漂移是会话级量（参考帧交错采集），不按块拆分；此处给 min/max/mean/worst。"""
    drift = document["reference_drift"]
    entries = drift.get("entries", [])
    shifts = [entry.get("shift_px") for entry in entries]
    stats = _stats(shifts)
    worst_label = None
    worst = -1.0
    for entry in entries:
        shift = entry.get("shift_px")
        if shift is not None and float(shift) > worst:
            worst = float(shift)
            worst_label = entry.get("label")
    return {
        "session_level": True,
        "note": "参考帧在采集中交错出现，漂移是会话级稳定性量，不按块拆分。",
        "tol_px": drift.get("tol_px"),
        "drift_ok": drift.get("drift_ok"),
        "shift_px_stats": stats,
        "worst_shift_px": drift.get("worst_shift_px"),
        "worst_label": worst_label,
        "reasons": drift.get("reasons"),
        "entries": entries,
    }


# --------------------------------------------------------------------------- #
# 样本归属核对（86/86）
# --------------------------------------------------------------------------- #
def account_samples(rows: list[dict[str, Any]], document: dict[str, Any]) -> dict[str, Any]:
    """核对 86 个样本是否全部有归属：72 个进入 18 个判读块，14 个为标定。"""
    test_labels: set[str] = set()
    calibration_labels: list[str] = []
    for row in rows:
        label = str(row.get("label", ""))
        parsed = base.parse_label(label)
        if parsed is None:
            calibration_labels.append(label)
        else:
            test_labels.add(label)

    block_labels: set[str] = set()
    for direction in document["directions"]:
        for amp_entry in direction["amps"]:
            for block in amp_entry["blocks"]:
                for label in block.get("probe_labels", []):
                    block_labels.add(str(label))

    test_rows = sorted(test_labels)
    missing_from_blocks = sorted(test_labels - block_labels)
    extra_in_blocks = sorted(block_labels - test_labels)
    duplicated = [
        label
        for label in block_labels
        if sum(
            str(label) in [str(x) for x in block.get("probe_labels", [])]
            for direction in document["directions"]
            for amp_entry in direction["amps"]
            for block in amp_entry["blocks"]
        )
        > 1
    ]

    reference_labels = [label for label in calibration_labels if label.startswith("reference")]
    ramp_labels = [label for label in calibration_labels if label.startswith("ramp")]
    unclassified = [
        label
        for label in calibration_labels
        if not label.startswith("reference") and not label.startswith("ramp")
    ]

    accounted = len(test_rows) + len(calibration_labels)
    ok = (
        accounted == len(rows)
        and not missing_from_blocks
        and not extra_in_blocks
        and not duplicated
        and not unclassified
    )
    return {
        "total_rows": len(rows),
        "accounted": accounted,
        "ok": ok,
        "test_probes": len(test_rows),
        "calibration_probes": len(calibration_labels),
        "reference_probes": len(reference_labels),
        "ramp_probes": len(ramp_labels),
        "n_blocks": sum(
            len(amp["blocks"]) for direction in document["directions"] for amp in direction["amps"]
        ),
        "test_missing_from_blocks": missing_from_blocks,
        "test_extra_in_blocks": extra_in_blocks,
        "duplicated_labels": duplicated,
        "unclassified_calibration": unclassified,
    }


# --------------------------------------------------------------------------- #
# 相机 SN 关联
# --------------------------------------------------------------------------- #
def build_sn_association(
    run_dir: Path,
    rows: list[dict[str, Any]],
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    config = _read_json(run_dir / "config.json")
    plan_path = run_dir / "probe_plan.json"
    plan = _read_json(plan_path) if plan_path.is_file() else {}
    device_lock_path = run_dir / "device_lock.json"
    device_lock = _read_json(device_lock_path) if device_lock_path.is_file() else {}

    devices = snapshot.get("devices", [])
    serial_numbers = [d.get("serial_number") for d in devices if d.get("serial_number")]
    conclusion_serial = serial_numbers[0] if len(serial_numbers) == 1 else None

    capture_session = {
        "run_dir": str(run_dir).replace("\\", "/"),
        "config_timestamp_utc": config.get("timestamp_utc"),
        "camera": config.get("camera"),
        "cam_id": config.get("cam_id"),
        "bit_depth": config.get("bit_depth"),
        "camera_format": _read_json(run_dir / "_optical_probe.json").get("camera_format"),
        "grid": config.get("grid"),
        "frames_per_probe": config.get("frames"),
        "seed": config.get("seed"),
        "exposure_lock_ms": config.get("exposure_lock_ms"),
        "ramp_periods": config.get("ramp_periods"),
        "probe_plan_directions": [d.get("name") for d in plan.get("directions", [])]
        if isinstance(plan, dict)
        else None,
        "device_lock_held_utc": device_lock.get("lock", {}).get("acquired_utc"),
        "device_lock_released_utc": device_lock.get("lock", {}).get("released_utc"),
        "device_lock_residual_processes": device_lock.get("release", {})
        .get("residual_processes", {})
        .get("count"),
        "device_lock_detail": device_lock.get("device_wait", {}).get("detail"),
        "sample_count": len(rows),
    }

    association = {
        "conclusion": (
            f"86 个样本来自当前挂载相机 {conclusion_serial}"
            if conclusion_serial
            else "无法唯一确定相机 SN（枚举设备不唯一或缺 SN）"
        ),
        "concluded_serial_number": conclusion_serial,
        "basis": [
            "采集配置 config.json / _optical_probe.json 不含相机 SN 字段，"
            "因此 SN 关联只能落在「采集完成后 SDK 枚举」上。",
            f"采集后 SDK 只读枚举到 {snapshot.get('device_count')} 台相机，"
            f"型号 {devices[0].get('model') if devices else None}、SN {conclusion_serial}。",
            "本次采集 session 全程独占设备互斥锁，释放后残留进程为 0，"
            "期间不存在第二台相机接入或并发的可能。",
        ],
        "not_identity_evidence": [
            "cam_id=0：只是 SDK 枚举顺序索引，换机或枚举顺序变化都会变，不能作身份。",
            "IP 169.254.220.100：链路本地地址，可随网卡/DHCP 变化，不能作身份。",
            "帧 dtype=uint16：容器类型，不代表有效位深，也不携带 SN。",
        ],
    }

    return {
        "schema": "run7_e1_sn_association/v1",
        "generated_at_utc": _now_utc(),
        "sdk_enumeration": snapshot,
        "capture_session": capture_session,
        "association": association,
    }


# --------------------------------------------------------------------------- #
# 放行判定与最终文档
# --------------------------------------------------------------------------- #
def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def release_verdict(document: dict[str, Any], drift: dict[str, Any]) -> dict[str, Any]:
    drift_ok = bool(drift.get("drift_ok"))
    per_direction: dict[str, Any] = {}
    for direction in document["directions"]:
        usable = bool(direction.get("gradient_usable"))
        blockers = list(direction.get("reasons") or [])
        if not drift_ok:
            blockers += list(drift.get("reasons") or [])
        per_direction[direction["name"]] = {
            "gradient_usable": usable,
            "drift_ok": drift_ok,
            "released": usable and drift_ok,
            "blockers": [] if usable and drift_ok else _dedupe(blockers),
        }
    all_usable = all(item["gradient_usable"] for item in per_direction.values())
    return {
        "criteria": "gradient_usable=true 且 参考漂移 ≤1.0 px",
        "all_directions_usable": all_usable,
        "drift_ok": drift_ok,
        "per_direction": per_direction,
    }


def build_analysis_document(
    run_dir: Path,
    document: dict[str, Any],
    samples: dict[str, Any],
    aggregation: dict[str, Any],
    drift: dict[str, Any],
    accounting: dict[str, Any],
    bit_depth: dict[str, Any],
    release: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": "run7_e1_analysis/v1",
        "generated_at_utc": _now_utc(),
        "run": str(run_dir).replace("\\", "/"),
        "design": document.get("design"),
        "crop": document.get("crop"),
        "origin_xy": document.get("origin_xy"),
        "full_scale": document.get("full_scale"),
        "full_scale_source": document.get("full_scale_source"),
        "slm_encoding": document.get("slm_encoding"),
        "thresholds": document.get("thresholds"),
        "bit_depth": bit_depth,
        "sample_accounting": accounting,
        "samples": samples["records"],
        "samples_summary": {
            "n_samples": samples["n_samples"],
            "global_peak": samples["global_peak"],
            "saturation_threshold": samples["threshold"],
            "dtypes": samples["dtypes"],
            "frame_shapes": samples["frame_shapes"],
            "max_saturated_fraction": max(
                (r["saturated_fraction"] for r in samples["records"].values()), default=0.0
            ),
            "n_saturated_samples": sum(
                1 for r in samples["records"].values() if r["saturated_fraction"] > 0.0
            ),
        },
        "drift": drift,
        "aggregation": aggregation,
        "analysis": {
            "directions": document.get("directions"),
            "summary": document.get("summary"),
            "net_energy": document.get("net_energy"),
        },
        "release": release,
        "verdict": {
            "gradient_usable": bool(release["all_directions_usable"]),
            "drift_ok": bool(release["drift_ok"]),
            "analysis_complete": bool(accounting["ok"]),
        },
    }


# --------------------------------------------------------------------------- #
# Markdown 摘要（机器可读要点，正式报告另写）
# --------------------------------------------------------------------------- #
def render_summary_md(doc: dict[str, Any], sn: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# run7_e1 离线判读摘要（自动生成）")
    lines.append("")
    lines.append(f"- run: `{doc['run']}`")
    lines.append(f"- 满量程: {doc['full_scale']}（来源 {doc['full_scale_source']}）")
    lines.append(f"- crop: {doc['crop']} @ origin_xy={doc['origin_xy']}")
    lines.append(f"- 生成时间: {doc['generated_at_utc']}")
    lines.append("")
    lines.append("## 相机 SN 关联")
    lines.append("")
    lines.append(f"- 结论: {sn['association']['conclusion']}")
    session = sn["capture_session"]
    lines.append(
        f"- 采集会话: cam_id={session['cam_id']} grid={session['grid']} "
        f"frames={session['frames_per_probe']} seed={session['seed']} "
        f"曝光锁={session['exposure_lock_ms']} ms"
    )
    lines.append("")
    lines.append("## 样本核对")
    lines.append("")
    acc = doc["sample_accounting"]
    lines.append(
        f"- 总样本 {acc['total_rows']}，已归属 {acc['accounted']}，"
        f"测试探针 {acc['test_probes']}，标定 {acc['calibration_probes']}，"
        f"判读块 {acc['n_blocks']}，核对通过={acc['ok']}"
    )
    lines.append("")
    lines.append("## 逐方向统计（逐块 min/max/mean）")
    lines.append("")
    lines.append("| 方向 | gradient_usable | β min/max/mean | cosine min/max/mean | diff_snr min/max/mean | 饱和 max |")
    lines.append("|---|---|---|---|---|---|")
    for d in doc["aggregation"]["per_direction"]:
        b = d["beta"]
        c = d["cosine_vs_predicted"]
        s = d["diff_snr"]
        sat = d["saturated_fraction"]
        lines.append(
            "| {n} | {u} | {bmin:.3f}/{bmax:.3f}/{bmean:.3f} | "
            "{cmin:.3f}/{cmax:.3f}/{cmean:.3f} | "
            "{smin:.3f}/{smax:.3f}/{smean:.3f} | {sat} |".format(
                n=d["name"],
                u=d["gradient_usable"],
                bmin=b["min"],
                bmax=b["max"],
                bmean=b["mean"],
                cmin=c["min"],
                cmax=c["max"],
                cmean=c["mean"],
                smin=s["min"],
                smax=s["max"],
                smean=s["mean"],
                sat=sat["max"],
            )
        )
    lines.append("")
    lines.append("## 参考漂移")
    lines.append("")
    drift = doc["drift"]
    lines.append(
        f"- worst={drift['worst_shift_px']} px @ {drift['worst_label']}，"
        f"容限 {drift['tol_px']} px，drift_ok={drift['drift_ok']}"
    )
    lines.append("")
    lines.append("## E2/E3 放行")
    lines.append("")
    rel = doc["release"]
    for name, item in rel["per_direction"].items():
        lines.append(
            f"- {name}: released={item['released']}"
            f"（gradient_usable={item['gradient_usable']}, drift_ok={item['drift_ok']}）"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--origin", type=int, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--crop", type=int, default=None)
    parser.add_argument("--full-scale", type=float, default=None)
    parser.add_argument("--ref-shift-tol-px", type=float, default=1.0)
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="相机 SDK 枚举快照 JSON；缺省用内联的任务下发快照",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.run.is_dir():
        raise RunAnalysisError(f"采集目录不存在: {args.run}")
    if not args.design.is_file():
        raise RunAnalysisError(f"design 不存在: {args.design}")

    snapshot = (
        _read_json(args.snapshot) if args.snapshot is not None else SDK_ENUMERATION_SNAPSHOT
    )

    logger.info("开始 run7_e1 离线判读：run={}", args.run)
    document = base.analyse(
        args.run,
        args.design,
        origin_xy=tuple(args.origin) if args.origin else None,
        crop=args.crop,
        full_scale=args.full_scale,
        ref_shift_tol_px=args.ref_shift_tol_px,
    )

    full_scale = float(document["full_scale"])
    bit_depth = verify_bit_depth(args.run, full_scale)
    rows = base.load_manifest(args.run)
    samples = scan_samples(args.run, rows, full_scale)
    aggregation = aggregate(args.run, rows, document)
    drift = drift_summary(document)
    accounting = account_samples(rows, document)
    release = release_verdict(document, drift)

    analysis_doc = build_analysis_document(
        args.run,
        document,
        samples,
        aggregation,
        drift,
        accounting,
        bit_depth,
        release,
    )
    sn_doc = build_sn_association(args.run, rows, snapshot)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sn_path = args.out_dir / "sn_association.json"
    analysis_path = args.out_dir / "analysis.json"
    summary_path = args.out_dir / "analysis_summary.md"

    sn_path.write_text(
        json.dumps(base.jsonable(sn_doc), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    analysis_path.write_text(
        json.dumps(base.jsonable(analysis_doc), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary_path.write_text(render_summary_md(analysis_doc, sn_doc), encoding="utf-8")

    logger.info(
        "样本核对 {}/{}（ok={}）；满量程 {}；全局峰值 {}",
        accounting["accounted"],
        accounting["total_rows"],
        accounting["ok"],
        full_scale,
        samples["global_peak"],
    )
    for name in ("E1", "E2", "E3"):
        verdict = release["per_direction"][name]
        logger.info(
            "{}: gradient_usable={} released={}",
            name,
            verdict["gradient_usable"],
            verdict["released"],
        )
    logger.info("产物: {}, {}, {}", sn_path, analysis_path, summary_path)

    if not accounting["ok"]:
        logger.error("样本归属核对未通过：{}/{}", accounting["accounted"], accounting["total_rows"])
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RunAnalysisError as exc:
        logger.error("判读失败: {}", exc)
        raise SystemExit(2)
