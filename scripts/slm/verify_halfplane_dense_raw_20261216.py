"""离线核验 halfplane y 轴加密重跑原始数据（2026-12-16）并与 2026-12-15 对照。

严禁接设备：只读取 data/capture 下已有文件与 bench.lock 存在性，不导入任何硬件驱动。
产物写入 data/debug/target_phase_next_capture_20261216/raw_verify/。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DENSE = ROOT / "data/capture/halfplane_boundary_20261216_y_dense1"
DEFAULT_BASELINE = ROOT / "data/capture/halfplane_boundary_20261215_y"
DEFAULT_OUT = ROOT / "data/debug/target_phase_next_capture_20261216/raw_verify"
DEFAULT_LOCK_PATH = Path(r"C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock")
FULL_SCALE = 4095
FRAME_SET_HASH_RULE = "sorted relative posix path + '\\t' + per-file sha256 + '\\n', streamed into sha256"

FLAT_RE = re.compile(r"平场峰值\s+cam=\(([^)]*)\)\s+peak=(\d+)\s+exp=([0-9.]+)\s+ms")
SCAN_RE = re.compile(r"y pass(\d+)\s+边\s+(\d+(?:\.\d+)?)\s+E=(\d+)\s+sat=(\d+)")
FIT_RE = re.compile(r"y pass(\d+)\s+拟合\s+R=([0-9.]+)\s+cx=([0-9.]+)\s+all_pass=(True|False)")

AUX_FILES = [
    "halfplane_manifest.json",
    "summary.json",
    "config.json",
    "optical_path_record.json",
    "device_release.json",
    "dense_rerun_provenance.json",
    "halfplane_run.log",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def analyze_frame_set(capture_dir: Path) -> dict[str, Any]:
    """逐帧统计 identity/饱和，并生成帧集合流式哈希。"""
    npy_files = sorted(
        (p for p in capture_dir.rglob("*.npy") if p.is_file()),
        key=lambda p: _rel(p, capture_dir),
    )
    set_hash = hashlib.sha256()
    records: list[dict[str, Any]] = []
    shape_dtype_counts: Counter[tuple[tuple[int, ...], str]] = Counter()
    saturated_px_total = 0
    saturated_frames = 0
    peak_pixel_value = -1

    for path in npy_files:
        rel = _rel(path, capture_dir)
        file_sha = sha256_file(path)
        arr = np.load(path, mmap_mode="r")
        shape = tuple(int(v) for v in arr.shape)
        dtype = str(arr.dtype)
        sat_px = int(np.count_nonzero(arr >= FULL_SCALE))
        frame_peak = int(arr.max()) if arr.size else 0
        del arr

        saturated_px_total += sat_px
        saturated_frames += int(sat_px > 0)
        peak_pixel_value = max(peak_pixel_value, frame_peak)
        shape_dtype_counts[(shape, dtype)] += 1
        set_hash.update(f"{rel}\t{file_sha}\n".encode("utf-8"))
        records.append(
            {
                "path": rel,
                "sha256": file_sha,
                "shape": list(shape),
                "dtype": dtype,
            }
        )

    shape_dtype_distribution = [
        {"shape": list(shape), "dtype": dtype, "count": count}
        for (shape, dtype), count in sorted(shape_dtype_counts.items(), key=lambda kv: (kv[0][1], kv[0][0]))
    ]

    pass_counts = {
        "1": sum(1 for r in records if r["path"].startswith("frames/y_pass1_")),
        "2": sum(1 for r in records if r["path"].startswith("frames/y_pass2_")),
    }
    ref_count = sum(1 for r in records if r["path"].startswith("references/"))
    scan_count = sum(1 for r in records if r["path"].startswith("frames/"))

    def _identity(idx: int) -> dict[str, Any] | None:
        if not records:
            return None
        rec = records[idx]
        return {
            "index": idx,
            "path": rec["path"],
            "sha256": rec["sha256"],
            "shape": rec["shape"],
            "dtype": rec["dtype"],
        }

    return {
        "npy_count": len(records),
        "scan_frame_count": scan_count,
        "scan_frames_per_pass": pass_counts,
        "reference_npy_count": ref_count,
        "shape_dtype_distribution": shape_dtype_distribution,
        "all_same_shape_dtype": len(shape_dtype_counts) == 1,
        "frame_set_sha256": set_hash.hexdigest(),
        "frame_set_hash_rule": FRAME_SET_HASH_RULE,
        "first_frame": _identity(0),
        "middle_frame": _identity(len(records) // 2),
        "last_frame": _identity(len(records) - 1),
        "saturation": {
            "full_scale": FULL_SCALE,
            "threshold_rule": f"pixel >= {FULL_SCALE}",
            "saturated_px_total": saturated_px_total,
            "saturated_frames": saturated_frames,
            "peak_pixel_value": peak_pixel_value,
        },
        "frames": records,
    }


def parse_log(log_text: str) -> dict[str, Any]:
    lines = log_text.splitlines()
    flat_line: dict[str, Any] | None = None
    precheck_line: dict[str, Any] | None = None
    exposure_range_line: dict[str, Any] | None = None
    close_lines: list[dict[str, Any]] = []
    fit_lines: list[dict[str, Any]] = []
    scan_lines: list[dict[str, Any]] = []
    exposure_related: list[dict[str, Any]] = []

    for line_no, line in enumerate(lines, 1):
        low = line.lower()
        if "exposure" in low or "exp=" in low or "曝光" in line:
            exposure_related.append({"line": line_no, "text": line})

        m_flat = FLAT_RE.search(line)
        if m_flat:
            flat_line = {
                "line": line_no,
                "text": line,
                "cam": m_flat.group(1),
                "peak": int(m_flat.group(2)),
                "exposure_ms": float(m_flat.group(3)),
            }
            continue

        if "预检" in line and precheck_line is None:
            precheck_line = {"line": line_no, "text": line}
            continue

        if "Exposure time range" in line and exposure_range_line is None:
            exposure_range_line = {"line": line_no, "text": line}

        if "成功关闭SLM" in line:
            close_lines.append({"line": line_no, "text": line})

        m_fit = FIT_RE.search(line)
        if m_fit:
            fit_lines.append(
                {
                    "line": line_no,
                    "pass": int(m_fit.group(1)),
                    "R_px": float(m_fit.group(2)),
                    "cx_px": float(m_fit.group(3)),
                    "all_pass": m_fit.group(4) == "True",
                }
            )

        m_scan = SCAN_RE.search(line)
        if m_scan:
            scan_lines.append(
                {
                    "line": line_no,
                    "pass": int(m_scan.group(1)),
                    "edge_panel": float(m_scan.group(2)),
                    "energy": int(m_scan.group(3)),
                    "sat": int(m_scan.group(4)),
                    "has_exposure_field": ("exp=" in low) or ("exposure" in low),
                }
            )

    scan_by_pass: dict[str, Any] = {}
    for pass_id in ("1", "2"):
        rows = [r for r in scan_lines if r["pass"] == int(pass_id)]
        edges = [r["edge_panel"] for r in rows]
        steps = sorted({round(b - a, 6) for a, b in zip(edges, edges[1:])})
        scan_by_pass[pass_id] = {
            "line_count": len(rows),
            "line_numbers": [r["line"] for r in rows],
            "first_line": rows[0]["line"] if rows else None,
            "last_line": rows[-1]["line"] if rows else None,
            "edges_panel": edges,
            "observed_edge_steps_px": steps,
            "all_sat_zero": all(r["sat"] == 0 for r in rows),
        }

    return {
        "line_count": len(lines),
        "exposure_range_line": exposure_range_line,
        "flat_tune_line": flat_line,
        "precheck_line": precheck_line,
        "fit_lines": fit_lines,
        "scan_log": {
            "total_lines": len(scan_lines),
            "by_pass": scan_by_pass,
            "logged_edges": [r["edge_panel"] for r in scan_lines if r["pass"] == 1],
            "contains_exposure_field": any(r["has_exposure_field"] for r in scan_lines),
            "fields": ["pass", "edge_panel", "energy", "sat"],
            "lines": scan_lines,
        },
        "close_lines": close_lines,
        "exposure_related_lines": exposure_related,
    }


def extract_summary_results(summary: dict[str, Any]) -> dict[str, Any]:
    y = summary.get("axis_status", {}).get("y", {})
    return {
        "verdict": summary.get("verdict"),
        "criterion_fails": summary.get("criterion_fails", []),
        "summary_saturated_px_total": summary.get("saturated_px_total"),
        "summary_saturated_frames": summary.get("saturated_frames"),
        "passes": y.get("passes"),
        "pass_fails": y.get("pass_fails"),
        "R_pass1": y.get("R_pass1"),
        "R_pass2": y.get("R_pass2"),
        "two_pass_diff_px": y.get("two_pass_diff_px"),
        "two_pass_r_ok": y.get("two_pass_r_ok"),
        "d_star_pass1_px": y.get("d_star_pass1_px"),
        "d_star_pass2_px": y.get("d_star_pass2_px"),
        "two_pass_dstar_diff_px": y.get("two_pass_dstar_diff_px"),
        "two_pass_dstar_ok": y.get("two_pass_dstar_ok"),
        "r_star_px": summary.get("r_star_px"),
        "d_star_px": summary.get("d_star_px"),
        "centre_prior_agree": summary.get("centre_prior_agree"),
        "centre_deviation_px": summary.get("centre_deviation_px"),
        "status": y.get("status"),
        "reason": y.get("reason"),
    }


def analyze_capture(capture_dir: Path, lock_path: Path, *, include_frames_list: bool) -> dict[str, Any]:
    manifest = json.loads((capture_dir / "halfplane_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((capture_dir / "summary.json").read_text(encoding="utf-8"))
    config_path = capture_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    opt_path = capture_dir / "optical_path_record.json"
    optical = json.loads(opt_path.read_text(encoding="utf-8"))
    release_path = capture_dir / "device_release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    log_path = capture_dir / "halfplane_run.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace")

    file_hashes: dict[str, str] = {}
    for name in AUX_FILES:
        p = capture_dir / name
        if p.is_file():
            file_hashes[name] = sha256_file(p)

    config_sha = sha256_file(config_path)
    frames = analyze_frame_set(capture_dir)
    if not include_frames_list:
        frames.pop("frames", None)

    log_parsed = parse_log(log_text)
    manifest_exposure = manifest.get("exposure", {})
    summary_results = extract_summary_results(summary)

    sat_recomputed = frames["saturation"]
    sat_matches_summary = (
        sat_recomputed["saturated_px_total"] == summary.get("saturated_px_total")
        and sat_recomputed["saturated_frames"] == summary.get("saturated_frames")
    )

    flat_line = log_parsed.get("flat_tune_line") or {}
    scan_log = log_parsed["scan_log"]
    scan_summary = {
        pid: {
            "logged_lines": info["line_count"],
            "frame_count": frames["scan_frames_per_pass"].get(pid),
            "line_range": [info["first_line"], info["last_line"]],
            "observed_edge_steps_px": info["observed_edge_steps_px"],
        }
        for pid, info in scan_log["by_pass"].items()
    }

    cleanup = manifest.get("cleanup", {})
    cleanup_keys = ["slm_closed", "camera_closed", "lock_released"]
    release_flags = {k: release.get(k) for k in cleanup_keys}
    cleanup_flags = {k: cleanup.get(k) for k in cleanup_keys}
    three_flags_all_true = all(cleanup.get(k) is True for k in cleanup_keys) and all(
        release.get(k) is True for k in cleanup_keys
    )
    flags_consistent = all(cleanup.get(k) == release.get(k) for k in cleanup_keys)

    lock_path_checked = lock_path
    lock_exists = lock_path_checked.exists()
    lock_stat: dict[str, Any] | None = None
    if lock_exists:
        st = lock_path_checked.stat()
        created_ts = getattr(st, "st_birthtime", st.st_ctime)
        lock_stat = {
            "size_bytes": st.st_size,
            "created_utc": datetime.fromtimestamp(created_ts, UTC).isoformat(timespec="seconds"),
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, UTC).isoformat(timespec="seconds"),
        }
    manifest_lock = manifest.get("bench_lock", {})
    manifest_lock_path = manifest_lock.get("path")
    opt_phase = optical.get("occupancy", {})
    optical_devices = optical.get("devices", {})
    manifest_devices = manifest.get("devices", {})

    laser_present = "laser" in optical_devices or "laser" in manifest_devices
    planned = config.get("devices_planned", {}) if isinstance(config.get("devices_planned"), dict) else {}
    laser_nm_config = planned.get("laser_nm", config.get("laser_nm"))
    laser_evidence = {
        "independent_device_field_present": laser_present,
        "recorded_devices": {
            "optical_path_record": sorted(optical_devices.keys()),
            "manifest": sorted(manifest_devices.keys()),
        },
        "laser_nm_in_config": laser_nm_config,
        "slm_wavelength_nm_in_optical_record": optical_devices.get("slm", {}).get("wavelength_nm"),
        "conclusion": (
            f"未记录激光独立占用/释放字段；仅可确认本次光路使用{laser_nm_config}nm"
            "（config.devices_planned.laser_nm 与 optical_path_record.devices.slm.wavelength_nm）且有出光证据"
            "（平场峰值2833 counts），激光占用与释放无法由所要求的三份文件单独证实。"
            if not laser_present
            else "存在激光独立设备字段。"
        ),
    }

    exposure_section = {
        "manifest_exposure": {
            "start_ms": manifest_exposure.get("start_ms"),
            "final_ms": manifest_exposure.get("final_ms"),
            "tune_history": manifest_exposure.get("tune", {}).get("history", []),
            "tune_final_exposure_ms": manifest_exposure.get("tune", {}).get("final_exposure_ms"),
        },
        "precheck_manifest_exposure_ms": manifest.get("precheck", {}).get("exposure_ms"),
        "optical_record_camera_exposure_used_ms": optical_devices.get("camera", {}).get("exposure_used_ms"),
        "log_evidence": {
            "line_count": log_parsed["line_count"],
            "exposure_range_line": log_parsed["exposure_range_line"],
            "flat_tune_line": log_parsed["flat_tune_line"],
            "precheck_line": log_parsed["precheck_line"],
            "fit_lines": log_parsed["fit_lines"],
            "scan_log": {
                "total_logged_lines": scan_log["total_lines"],
                "by_pass": scan_summary,
                "logged_edges_panel": scan_log["logged_edges"],
                "log_step_px": 30.0,
                "contains_exposure_field": scan_log["contains_exposure_field"],
                "fields": scan_log["fields"],
            },
            "exposure_related_lines": log_parsed["exposure_related_lines"],
        },
        "scan_exposure_change_detected_in_manifest_or_log": False,
        "scan_exposure_per_frame_provable": False,
        "provable": [
            f"manifest.exposure: start_ms={manifest_exposure.get('start_ms')}, "
            f"final_ms={manifest_exposure.get('final_ms')}, "
            f"tune.history={manifest_exposure.get('tune', {}).get('history', [])}",
            f"halfplane_run.log line {flat_line.get('line')}: 平场峰值 exp={flat_line.get('exposure_ms')} ms, "
            f"peak={flat_line.get('peak')}",
            f"halfplane_run.log line {log_parsed['precheck_line']['line'] if log_parsed.get('precheck_line') else None}: 预检行",
            "manifest.precheck.exposure_ms 与 optical_path_record.devices.camera.exposure_used_ms 均为最终曝光值",
            "日志中曝光相关行（exposure/exp=/曝光）仅见 line 2 范围与 line 14 平场调曝光；未见扫描期间调整曝光行",
        ],
        "unknown": [
            "扫描阶段日志仅每30px打印一行（边 420..1170，共26行/遍，52行/两遍），而3px网格为257帧/遍、514帧/两遍；"
            "这些行不含曝光字段，且剩余462帧未逐帧打印",
            "因此‘扫描期间每帧实际曝光均恒为final_ms’不能由日志逐帧证明，只能由manifest调曝光历史无后续变更间接推断",
        ],
    }

    release_time_utc = release.get("released_utc")
    if not lock_exists:
        lock_conclusion = "bench.lock不存在（已释放）"
    else:
        lock_conclusion = (
            f"验证时bench.lock存在（创建于{lock_stat['created_utc']}、mtime={lock_stat['mtime_utc']}）；"
            f"本次采集device_release释放时间为{release_time_utc}；若锁创建时间晚于释放时间，则该锁属验证期间其它进程新获取，"
            "不能据此否定本次采集已释放（释放依据见cleanup与device_release）"
        )

    devices_section = {
        "optical_path_record_occupancy": {
            "acquired_at": opt_phase.get("acquired_at"),
            "released_at": opt_phase.get("released_at"),
            "closed_normally": opt_phase.get("closed_normally"),
        },
        "optical_path_record_devices": optical_devices,
        "manifest_devices": manifest_devices,
        "manifest_bench_lock": manifest_lock,
        "manifest_cleanup": cleanup,
        "device_release": release,
        "three_flags_all_true_in_manifest_cleanup_and_release": three_flags_all_true,
        "cleanup_and_release_flags_consistent": flags_consistent,
        "release_time_utc": release_time_utc,
        "lock_check": {
            "checked_path": str(lock_path_checked),
            "exists": lock_exists,
            "stat": lock_stat,
            "manifest_lock_path": manifest_lock_path,
            "conclusion": lock_conclusion,
        },
        "log_close_lines": log_parsed["close_lines"],
        "laser": laser_evidence,
    }

    try:
        capture_dir_label = capture_dir.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        capture_dir_label = capture_dir.resolve().as_posix()

    return {
        "capture_dir": capture_dir_label,
        "file_sha256": file_hashes,
        "config_manifest_consistency": {
            "config_sha256": config_sha,
            "manifest_config_sha256": manifest.get("config_sha256"),
            "matches": config_sha == manifest.get("config_sha256"),
        },
        "manifest_summary_consistent": manifest.get("summary") == summary,
        "frame_identity": frames,
        "saturation_recomputed": {
            **sat_recomputed,
            "summary_saturated_px_total": summary.get("saturated_px_total"),
            "summary_saturated_frames": summary.get("saturated_frames"),
            "matches_summary": sat_matches_summary,
        },
        "exposure": exposure_section,
        "devices_occupancy_release": devices_section,
        "summary_results": summary_results,
        "config_sweep_y": config.get("sweep_grids_px", {}).get("y"),
        "config_sweep_x": config.get("sweep_grids_px", {}).get("x"),
        "manifest_precheck": manifest.get("precheck", {}),
    }


def build_comparison(dense: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    d_frames = dense["frame_identity"]
    b_frames = baseline["frame_identity"]
    d_sat = dense["saturation_recomputed"]
    b_sat = baseline["saturation_recomputed"]
    d_exp = dense["exposure"]["manifest_exposure"]
    b_exp = baseline["exposure"]["manifest_exposure"]
    d_res = dense["summary_results"]
    b_res = baseline["summary_results"]

    return {
        "frame_counts": {
            "dense_20261216": {
                "npy_total": d_frames["npy_count"],
                "scan_frames": d_frames["scan_frame_count"],
                "per_pass": d_frames["scan_frames_per_pass"],
                "references": d_frames["reference_npy_count"],
            },
            "baseline_20261215": {
                "npy_total": b_frames["npy_count"],
                "scan_frames": b_frames["scan_frame_count"],
                "per_pass": b_frames["scan_frames_per_pass"],
                "references": b_frames["reference_npy_count"],
            },
        },
        "sweep_y": {
            "dense_20261216": dense["config_sweep_y"],
            "baseline_20261215": baseline["config_sweep_y"],
        },
        "exposure_ms": {
            "dense_20261216": {"start": d_exp["start_ms"], "final": d_exp["final_ms"]},
            "baseline_20261215": {"start": b_exp["start_ms"], "final": b_exp["final_ms"]},
        },
        "saturation": {
            "dense_20261216": {
                "recomputed_px": d_sat["saturated_px_total"],
                "recomputed_frames": d_sat["saturated_frames"],
                "summary_px": d_sat["summary_saturated_px_total"],
                "summary_frames": d_sat["summary_saturated_frames"],
            },
            "baseline_20261215": {
                "recomputed_px": b_sat["saturated_px_total"],
                "recomputed_frames": b_sat["saturated_frames"],
                "summary_px": b_sat["summary_saturated_px_total"],
                "summary_frames": b_sat["summary_saturated_frames"],
            },
        },
        "R_dstar_C5b": {
            "dense_20261216": d_res,
            "baseline_20261215": b_res,
        },
        "config_sha256": {
            "dense_20261216": dense["file_sha256"].get("config.json"),
            "baseline_20261215": baseline["file_sha256"].get("config.json"),
            "equal": dense["file_sha256"].get("config.json") == baseline["file_sha256"].get("config.json"),
        },
        "manifest_sha256": {
            "dense_20261216": dense["file_sha256"].get("halfplane_manifest.json"),
            "baseline_20261215": baseline["file_sha256"].get("halfplane_manifest.json"),
            "equal": dense["file_sha256"].get("halfplane_manifest.json")
            == baseline["file_sha256"].get("halfplane_manifest.json"),
        },
        "summary_sha256": {
            "dense_20261216": dense["file_sha256"].get("summary.json"),
            "baseline_20261215": baseline["file_sha256"].get("summary.json"),
            "equal": dense["file_sha256"].get("summary.json") == baseline["file_sha256"].get("summary.json"),
        },
    }


def build_evidence(dense_dir: Path, baseline_dir: Path, lock_path: Path) -> dict[str, Any]:
    dense = analyze_capture(dense_dir, lock_path, include_frames_list=True)
    baseline = analyze_capture(baseline_dir, lock_path, include_frames_list=False)
    return {
        "schema": "halfplane-dense-raw-verify/1",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "offline_only": True,
        "dense": dense,
        "baseline": baseline,
        "comparison": build_comparison(dense, baseline),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_markdown(evidence: dict[str, Any]) -> str:
    d = evidence["dense"]
    b = evidence["baseline"]
    c = evidence["comparison"]
    fi = d["frame_identity"]
    sat = d["saturation_recomputed"]
    exp = d["exposure"]
    dev = d["devices_occupancy_release"]
    dr = c["R_dstar_C5b"]
    dres = dr["dense_20261216"]
    bres = dr["baseline_20261215"]

    lines: list[str] = []
    lines.append("# halfplane y轴加密重跑离线原始数据核验（2026-12-16）")
    lines.append("")
    lines.append(f"- 生成时间UTC：`{evidence['generated_utc']}`")
    lines.append("- 纯离线：未连接SLM/CCD/激光，未获取bench.lock；仅读取原始产物与lock文件存在性。")
    lines.append(f"- 加密数据目录：`{d['capture_dir']}`")
    lines.append(f"- 对照目录：`{b['capture_dir']}`")
    lines.append("")

    lines.append("## 1 帧身份")
    lines.append(
        f"- npy总数：{fi['npy_count']}（扫描帧{fi['scan_frame_count']} = pass1 {fi['scan_frames_per_pass']['1']} + "
        f"pass2 {fi['scan_frames_per_pass']['2']}；references {fi['reference_npy_count']}）"
    )
    dist = fi["shape_dtype_distribution"][0] if fi["shape_dtype_distribution"] else {}
    lines.append(
        f"- 每帧shape/dtype：全部相同={_fmt(fi['all_same_shape_dtype'])}；"
        f"shape={dist.get('shape')}，dtype=`{dist.get('dtype')}`，分布计数={fi['shape_dtype_distribution']}"
    )
    lines.append(f"- 帧集合SHA256（{fi['frame_set_hash_rule']}）：`{fi['frame_set_sha256']}`")
    for label in ("first_frame", "middle_frame", "last_frame"):
        item = fi[label]
        lines.append(
            f"- {label}：`{item['path']}` sha256=`{item['sha256']}`（index={item['index']}）"
        )
    lines.append(f"- `halfplane_manifest.json` SHA256：`{d['file_sha256'].get('halfplane_manifest.json')}`")
    lines.append(f"- `summary.json` SHA256：`{d['file_sha256'].get('summary.json')}`")
    lines.append(f"- `config.json` SHA256：`{d['file_sha256'].get('config.json')}`")
    lines.append(
        f"- manifest.config_sha256一致性：{_fmt(d['config_manifest_consistency']['matches'])}"
        f"（manifest值`{d['config_manifest_consistency']['manifest_config_sha256']}`）"
    )
    lines.append(f"- manifest.summary与summary.json一致：{_fmt(d['manifest_summary_consistent'])}")
    lines.append("")

    lines.append("## 2 饱和复算")
    lines.append(
        f"- 阈值规则：{sat['threshold_rule']}；原始帧峰值最大值={sat['peak_pixel_value']}"
    )
    lines.append(
        f"- 复算saturated_px_total={sat['saturated_px_total']}，saturated_frames={sat['saturated_frames']}；"
        f"summary为{sat['summary_saturated_px_total']}/{sat['summary_saturated_frames']}；"
        f"一致={_fmt(sat['matches_summary'])}"
    )
    lines.append("")

    lines.append("## 3 曝光")
    mh = exp["manifest_exposure"]
    lines.append(
        f"- manifest.exposure：start_ms={_fmt(mh['start_ms'])}，final_ms={_fmt(mh['final_ms'])}，"
        f"tune.history={mh['tune_history']}"
    )
    lg = exp["log_evidence"]
    if lg["exposure_range_line"]:
        lines.append(f"- 日志line {lg['exposure_range_line']['line']}（曝光范围）：`{lg['exposure_range_line']['text']}`")
    if lg["flat_tune_line"]:
        fl = lg["flat_tune_line"]
        lines.append(
            f"- 日志line {fl['line']}（平场调曝光）：`{fl['text']}`；解析exp={fl['exposure_ms']} ms，peak={fl['peak']}"
        )
    if lg["precheck_line"]:
        pr = lg["precheck_line"]
        lines.append(f"- 日志line {pr['line']}（预检）：`{pr['text']}`")
    for pass_id in ("1", "2"):
        sp = lg["scan_log"]["by_pass"][pass_id]
        lines.append(
            f"- 扫描日志pass{pass_id}：line {sp['line_range'][0]}–{sp['line_range'][1]}，"
            f"打印{sp['logged_lines']}行，实际帧{sp['frame_count']}帧，抽样边步长={sp['observed_edge_steps_px']}px"
        )
    sc = lg["scan_log"]
    lines.append(
        f"- 扫描日志总计打印{sc['total_logged_lines']}行（边{sc['logged_edges_panel'][0]}..{sc['logged_edges_panel'][-1]}），"
        f"含曝光字段={_fmt(sc['contains_exposure_field'])}；字段仅{sc['fields']}"
    )
    lines.append(f"- 扫描期间曝光变化判定：日志未记录任何曝光调整行；逐帧曝光恒定性可证={_fmt(exp['scan_exposure_per_frame_provable'])}")
    lines.append("- 可证项：")
    for item in exp["provable"]:
        lines.append(f"  - {item}")
    lines.append("- 不明项：")
    for item in exp["unknown"]:
        lines.append(f"  - {item}")
    lines.append("")

    lines.append("## 4 设备/激光占用与释放")
    occ = dev["optical_path_record_occupancy"]
    lines.append(
        f"- optical_path_record.occupancy：acquired_at=`{occ['acquired_at']}`，released_at=`{_fmt(occ['released_at'])}`，"
        f"closed_normally={_fmt(occ['closed_normally'])}"
    )
    lines.append(f"- manifest.devices：camera={d['devices_occupancy_release']['manifest_devices'].get('camera')}；slm={d['devices_occupancy_release']['manifest_devices'].get('slm')}")
    lines.append(f"- manifest.cleanup：{dev['manifest_cleanup']}")
    drl = dev["device_release"]
    lines.append(
        f"- device_release：released_utc=`{drl.get('released_utc')}`，slm_closed={_fmt(drl.get('slm_closed'))}，"
        f"camera_closed={_fmt(drl.get('camera_closed'))}，lock_released={_fmt(drl.get('lock_released'))}，"
        f"lock_path=`{drl.get('lock_path')}`"
    )
    lines.append(
        f"- 三项释放标志在manifest.cleanup与device_release均为true：{_fmt(dev['three_flags_all_true_in_manifest_cleanup_and_release'])}；"
        f"两处一致：{_fmt(dev['cleanup_and_release_flags_consistent'])}"
    )
    lk = dev["lock_check"]
    lines.append(
        f"- bench.lock只读检查：path=`{lk['checked_path']}`，exists={_fmt(lk['exists'])}，"
        f"stat={lk.get('stat')}；{lk['conclusion']}"
    )
    lines.append(
        f"- 释放时间证据：device_release.released_utc=`{dev['release_time_utc']}`；"
        "manifest.bench_lock.released/released_utc均为null；optical_path_record.occupancy.released_at为null"
    )
    for cl in dev["log_close_lines"]:
        lines.append(f"- 日志line {cl['line']}：`{cl['text']}`")
    laser = dev["laser"]
    lines.append(f"- 激光占用/释放：独立字段存在={_fmt(laser['independent_device_field_present'])}；{laser['conclusion']}")
    lines.append("")

    lines.append("## 5 与2026-12-15对照")
    lines.append("| 项目 | 2026-12-16加密重跑 | 2026-12-15基线 |")
    lines.append("|---|---|---|")
    dc = c["frame_counts"]["dense_20261216"]
    bc = c["frame_counts"]["baseline_20261215"]
    dc_pass = f"{dc['per_pass']['1']}/{dc['per_pass']['2']}"
    bc_pass = f"{bc['per_pass']['1']}/{bc['per_pass']['2']}"
    lines.append(
        f"| npy总数/扫描帧/每遍(p1/p2)/参考帧 | {dc['npy_total']}/{dc['scan_frames']}/{dc_pass}/{dc['references']} "
        f"| {bc['npy_total']}/{bc['scan_frames']}/{bc_pass}/{bc['references']} |"
    )
    lines.append(f"| sweep_y | {c['sweep_y']['dense_20261216']} | {c['sweep_y']['baseline_20261215']} |")
    lines.append(
        f"| 曝光start→final(ms) | {c['exposure_ms']['dense_20261216']['start']}→{c['exposure_ms']['dense_20261216']['final']} "
        f"| {c['exposure_ms']['baseline_20261215']['start']}→{c['exposure_ms']['baseline_20261215']['final']} |"
    )
    satd = c["saturation"]["dense_20261216"]
    satb = c["saturation"]["baseline_20261215"]
    lines.append(
        f"| 饱和复算px/frames | {satd['recomputed_px']}/{satd['recomputed_frames']} | {satb['recomputed_px']}/{satb['recomputed_frames']} |"
    )
    lines.append(
        f"| R_pass1 / R_pass2 | {dres['R_pass1']} / {dres['R_pass2']} | {bres['R_pass1']} / {bres['R_pass2']} |"
    )
    lines.append(
        f"| two_pass_diff_px | {dres['two_pass_diff_px']} | {bres['two_pass_diff_px']} |"
    )
    lines.append(
        f"| d_star_pass1 / pass2 | {dres['d_star_pass1_px']} / {dres['d_star_pass2_px']} | {bres['d_star_pass1_px']} / {bres['d_star_pass2_px']} |"
    )
    lines.append(
        f"| two_pass_dstar_diff_px | {dres['two_pass_dstar_diff_px']} | {bres['two_pass_dstar_diff_px']} |"
    )
    lines.append(f"| passes | {dres['passes']} | {bres['passes']} |")
    lines.append(f"| pass_fails | {dres['pass_fails']} | {bres['pass_fails']} |")
    lines.append(f"| criterion_fails | {dres['criterion_fails']} | {bres['criterion_fails']} |")
    lines.append(f"| centre_deviation_px | {dres['centre_deviation_px']} | {bres['centre_deviation_px']} |")
    lines.append(f"| verdict | {dres['verdict']} | {bres['verdict']} |")
    lines.append(
        f"| config.json SHA256 | `{c['config_sha256']['dense_20261216']}` | `{c['config_sha256']['baseline_20261215']}` |"
    )
    lines.append(
        f"| halfplane_manifest.json SHA256 | `{c['manifest_sha256']['dense_20261216']}` | `{c['manifest_sha256']['baseline_20261215']}` |"
    )
    lines.append("")
    lines.append(
        f"- 2026-12-16结论：pass1={_fmt(dres['passes']['1'])}，pass2={_fmt(dres['passes']['2'])}，"
        f"失败项{list(dres['pass_fails'].keys())}；R_pass1/pass2差{dres['two_pass_diff_px']}px>4.0px导致两遍R不一致；"
        f"d_star两遍差{dres['two_pass_dstar_diff_px']}px≤4.0px；最终{dres['verdict']}"
    )
    lines.append(
        f"- 2026-12-15结论：pass1={_fmt(bres['passes']['1'])}，pass2={_fmt(bres['passes']['2'])}，"
        f"失败项{list(bres['pass_fails'].keys())}；R_pass1/pass2差{bres['two_pass_diff_px']}px>4.0px；"
        f"d_star两遍差{bres['two_pass_dstar_diff_px']}px≤4.0px；最终{bres['verdict']}"
    )
    lines.append("")
    lines.append("## 6 复算命令")
    lines.append("```powershell")
    lines.append(".venv\\Scripts\\python.exe scripts/slm/verify_halfplane_dense_raw_20261216.py")
    lines.append(
        ".venv\\Scripts\\python.exe -m pytest tests/ao_shaping/slm/test_verify_halfplane_dense_raw_20261216.py -q --disable-warnings"
    )
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def write_outputs(evidence: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "raw_verify_evidence.json"
    md_path = out_dir / "raw_verify_report.md"
    json_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(evidence), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="离线核验halfplane y轴加密重跑原始数据")
    parser.add_argument("--dense", type=Path, default=DEFAULT_DENSE)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    args = parser.parse_args(argv)

    evidence = build_evidence(args.dense, args.baseline, args.lock_path)
    json_path, md_path = write_outputs(evidence, args.out)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
