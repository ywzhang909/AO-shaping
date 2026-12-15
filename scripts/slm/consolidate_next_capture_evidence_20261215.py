# -*- coding: utf-8 -*-
"""离线固化 2026-12-15 两批采集证据（只读，不接触任何设备）。

汇总对象：
1. 新几何调制预检 ``data/capture/modulation_precheck_postrotation_20261215``；
2. #267 y 轴半平面边界测量 ``data/capture/halfplane_boundary_20261215_y``。

脚本只读取文件、计算 SHA256、解析 ``.npy`` 头部并输出 JSON 与中文 Markdown，
不会打开/占用 SLM、CCD、激光，也不会获取 ``bench.lock``。
硬失败判定原样保留（``PUPIL_RADIUS_HARD_FAIL`` / ``hard_fail``），不改写、不放宽门限。
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRECHECK_DIR = REPO_ROOT / "data/capture/modulation_precheck_postrotation_20261215"
DEFAULT_HALFPLANE_DIR = REPO_ROOT / "data/capture/halfplane_boundary_20261215_y"
DEFAULT_OUT_DIR = REPO_ROOT / "data/debug/target_phase_next_capture_20261215"

EXPECTED_FRAME_COUNT = 104
SHAPE = (1944, 2592)
DTYPE = "<u2"

REFERENCE_FILES: dict[str, str] = {
    "flat_start": "flat_start.npy",
    "precheck_f0": "precheck_f0.npy",
    "precheck_f2": "precheck_f2.npy",
    "tilt_ref_y_pass1": "tilt_ref_y_pass1.npy",
    "tilt_ref_y_pass2": "tilt_ref_y_pass2.npy",
}

POLICY_NOTE = "硬失败，门限未放宽、未重采"
AGGREGATE_SHA_DEFINITION = "sha256 of concatenated raw bytes of frames in sorted filename order"

_REQUIRED_CLEANUP_KEYS = ("slm_closed", "camera_closed", "lock_released")
_REQUIRE_HALFPLANE = (
    "halfplane_manifest.json",
    "config.json",
    "summary.json",
    "device_release.json",
)


class EvidenceError(RuntimeError):
    """证据文件缺失、损坏或结构不符合预期时抛出的清晰错误。"""


def sha256_file(path: Path) -> str:
    """流式计算单个文件的 SHA256。"""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise EvidenceError(f"缺少必需文件：{label}（{path}）")
    return path


def _require_dir(path: Path, label: str) -> Path:
    if not path.is_dir():
        raise EvidenceError(f"缺少必需目录：{label}（{path}）")
    return path


def _read_json(path: Path, label: str) -> dict[str, Any]:
    _require_file(path, label)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise EvidenceError(f"JSON 解析失败：{label}（{path}）：{exc}") from exc
    if not isinstance(data, dict):
        raise EvidenceError(f"JSON 顶层必须为对象：{label}（{path}）")
    return data


def parse_npy_header(path: Path) -> dict[str, Any]:
    """解析 .npy 头部（不加载数组数据），返回 shape/dtype/字节数。"""
    _require_file(path, "npy 文件")
    with path.open("rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise EvidenceError(f"不是合法的 .npy 文件（魔数不符）：{path}")
        version = fh.read(2)
        if len(version) != 2:
            raise EvidenceError(f".npy 头部截断（缺少版本号）：{path}")
        major = version[0]
        if major == 1:
            raw_len = fh.read(2)
            if len(raw_len) != 2:
                raise EvidenceError(f".npy 头部截断（缺少头长度）：{path}")
            header_len = struct.unpack("<H", raw_len)[0]
            prefix_len = 10
        elif major in (2, 3):
            raw_len = fh.read(4)
            if len(raw_len) != 4:
                raise EvidenceError(f".npy 头部截断（缺少头长度）：{path}")
            header_len = struct.unpack("<I", raw_len)[0]
            prefix_len = 12
        else:
            raise EvidenceError(f"不支持的 .npy 版本 {major}：{path}")
        header_raw = fh.read(header_len)
        if len(header_raw) != header_len:
            raise EvidenceError(f".npy 头部截断（头内容不足）：{path}")
    try:
        header = ast.literal_eval(header_raw.decode("latin1"))
    except (SyntaxError, ValueError, UnicodeDecodeError) as exc:
        raise EvidenceError(f".npy 头部无法解析：{path}：{exc}") from exc
    if not isinstance(header, dict):
        raise EvidenceError(f".npy 头部不是字典：{path}")
    for key in ("descr", "fortran_order", "shape"):
        if key not in header:
            raise EvidenceError(f".npy 头部缺少字段 {key}：{path}")
    descr = header["descr"]
    if not isinstance(descr, str):
        raise EvidenceError(f".npy descr 不是字符串：{path}")
    shape_raw = header["shape"]
    if not isinstance(shape_raw, tuple) or not all(isinstance(v, int) for v in shape_raw):
        raise EvidenceError(f".npy shape 非法：{path} -> {shape_raw!r}")
    shape = [int(v) for v in shape_raw]
    itemsize = _dtype_itemsize(descr, path)
    header_bytes = prefix_len + header_len
    n_elements = 1
    for dim in shape:
        n_elements *= dim
    expected_bytes = header_bytes + n_elements * itemsize
    return {
        "shape": shape,
        "dtype": descr,
        "fortran_order": bool(header["fortran_order"]),
        "itemsize": itemsize,
        "header_bytes": header_bytes,
        "expected_bytes": int(expected_bytes),
    }


def _dtype_itemsize(descr: str, path: Path) -> int:
    """从简单数值 dtype（如 '<u2'）解析元素字节数。"""
    if len(descr) >= 3 and descr[0] in "<>|=" and descr[1].isalpha():
        digits = "".join(ch for ch in descr[2:] if ch.isdigit())
        if digits:
            return int(digits)
    raise EvidenceError(f"不支持的 dtype 描述符 {descr!r}：{path}")


def _scan_frames(frames_dir: Path) -> dict[str, Any]:
    """逐帧只读计算 SHA256、解析头部并生成聚合 SHA。"""
    _require_dir(frames_dir, "frames 目录")
    frame_paths = sorted(
        (p for p in frames_dir.iterdir() if p.is_file() and p.suffix == ".npy"),
        key=lambda p: p.name,
    )
    if not frame_paths:
        raise EvidenceError(f"frames 目录中没有任何 .npy 帧：{frames_dir}")
    expected_count = int(EXPECTED_FRAME_COUNT)
    if len(frame_paths) != expected_count:
        raise EvidenceError(
            f"帧数不符：实际 {len(frame_paths)} 帧，预期 {expected_count} 帧（{frames_dir}）"
        )

    aggregate = hashlib.sha256()
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    common_shape: list[int] | None = None
    common_dtype: str | None = None
    common_bytes: int | None = None
    for path in frame_paths:
        header = parse_npy_header(path)
        actual_bytes = path.stat().st_size
        if actual_bytes != header["expected_bytes"]:
            raise EvidenceError(
                f"帧文件大小与头部不符：{path.name} 实际 {actual_bytes} 字节，"
                f"头部期望 {header['expected_bytes']} 字节"
            )
        if common_shape is None:
            common_shape = header["shape"]
            common_dtype = header["dtype"]
            common_bytes = actual_bytes
        else:
            if header["shape"] != common_shape or header["dtype"] != common_dtype:
                raise EvidenceError(
                    f"帧 {path.name} 的 shape/dtype 与首帧不一致："
                    f"{header['shape']}/{header['dtype']} vs {common_shape}/{common_dtype}"
                )
            if actual_bytes != common_bytes:
                raise EvidenceError(
                    f"帧 {path.name} 字节数与其他帧不一致：{actual_bytes} vs {common_bytes}"
                )
        frame_digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                frame_digest.update(chunk)
                aggregate.update(chunk)
        total_bytes += actual_bytes
        entries.append(
            {
                "name": path.name,
                "bytes": actual_bytes,
                "shape": header["shape"],
                "dtype": header["dtype"],
                "sha256": frame_digest.hexdigest(),
            }
        )
    assert common_shape is not None and common_dtype is not None and common_bytes is not None
    return {
        "dir": "frames",
        "expected_frame_count": expected_count,
        "frame_count": len(entries),
        "shape": common_shape,
        "dtype": common_dtype,
        "bytes_per_frame": common_bytes,
        "total_bytes": total_bytes,
        "first_frame": entries[0]["name"],
        "first_frame_sha256": entries[0]["sha256"],
        "last_frame": entries[-1]["name"],
        "last_frame_sha256": entries[-1]["sha256"],
        "aggregate_sha256": aggregate.hexdigest(),
        "aggregate_sha256_definition": AGGREGATE_SHA_DEFINITION,
        "sha256_list": entries,
    }


def _scan_references(references_dir: Path) -> dict[str, Any]:
    """只读计算五个参考帧的 SHA256 与头部信息。"""
    _require_dir(references_dir, "references 目录")
    result: dict[str, Any] = {}
    for key, filename in REFERENCE_FILES.items():
        path = references_dir / filename
        _require_file(path, f"参考帧 {key}（references/{filename}）")
        header = parse_npy_header(path)
        actual_bytes = path.stat().st_size
        if actual_bytes != header["expected_bytes"]:
            raise EvidenceError(
                f"参考帧大小与头部不符：{filename} 实际 {actual_bytes} 字节，"
                f"头部期望 {header['expected_bytes']} 字节"
            )
        result[key] = {
            "file": f"references/{filename}",
            "bytes": actual_bytes,
            "shape": header["shape"],
            "dtype": header["dtype"],
            "sha256": sha256_file(path),
        }
    return result


def _collect_modulation_precheck(precheck_dir: Path) -> dict[str, Any]:
    manifest_path = _require_file(precheck_dir / "manifest.json", "调制预检 manifest.json")
    manifest = _read_json(manifest_path, "调制预检 manifest.json")
    config_path = precheck_dir / "config.json"
    config_present = config_path.is_file()
    config_sha = sha256_file(config_path) if config_present else None

    judge = manifest.get("judge")
    if not isinstance(judge, dict):
        raise EvidenceError(f"调制预检 manifest 缺少 judge 对象：{manifest_path}")
    checks = judge.get("checks")
    if not isinstance(checks, dict):
        raise EvidenceError(f"调制预检 manifest 的 judge.checks 缺失：{manifest_path}")
    required_checks = ("P1", "P2", "P3", "P4", "P5", "R0_pair")
    missing_checks = [k for k in required_checks if k not in checks]
    if missing_checks:
        raise EvidenceError(f"调制预检 judge.checks 缺少 {missing_checks}：{manifest_path}")

    passes_raw = manifest.get("passes")
    if not isinstance(passes_raw, dict) or not {"pass1", "pass2"} <= set(passes_raw):
        raise EvidenceError(f"调制预检 manifest 缺少 passes.pass1/pass2：{manifest_path}")
    passes: dict[str, Any] = {}
    saturation_total = 0
    for name in ("pass1", "pass2"):
        raw = passes_raw[name]
        try:
            sat = raw["saturated_px"]
            sat_total = int(sum(int(v) for v in sat.values()))
            passes[name] = {
                "R_raw": raw["R"]["raw"],
                "R_bgsub": raw["R"]["bgsub"],
                "R_n_px": raw["R"].get("n_px"),
                "E": raw["E"],
                "B_raw": raw["B"]["raw"],
                "B_bgsub": raw["B"]["bgsub"],
                "B_n_px": raw["B"].get("n_px"),
                "saturated_px": sat,
                "saturated_px_total": sat_total,
                "exposure_ms": raw["exposure_ms"],
                "R0_px": raw.get("R0_px"),
                "f0_argmax": raw.get("f0_argmax"),
                "centroid": raw.get("centroid"),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise EvidenceError(f"调制预检 pass {name} 字段缺失或非法：{exc}") from exc
        saturation_total += sat_total

    manifest_frames: dict[str, Any] = {}
    frames_raw = manifest.get("frames")
    if isinstance(frames_raw, dict):
        for key, entry in frames_raw.items():
            if not isinstance(entry, dict):
                manifest_frames[key] = entry
                continue
            copy_entry = dict(entry)
            rel = entry.get("file")
            match: bool | None = None
            if isinstance(rel, str):
                frame_path = precheck_dir / rel
                if frame_path.is_file():
                    match = sha256_file(frame_path) == entry.get("sha256")
            copy_entry["disk_sha256_matches_manifest"] = match
            manifest_frames[key] = copy_entry

    r_post = manifest.get("R_post")
    judge_r_post = judge.get("R_post")
    if r_post is None:
        r_post = judge_r_post
    return {
        "dir": _display_path(precheck_dir),
        "schema": manifest.get("schema"),
        "verdict": manifest.get("verdict"),
        "hard_fail": manifest.get("hard_fail"),
        "R_post": r_post,
        "judge": {
            "verdict": judge.get("verdict"),
            "R_post": judge_r_post,
            "checks": {k: checks[k] for k in required_checks},
            "gate_center": judge.get("gate_center", manifest.get("gate_center")),
        },
        "checks": {k: checks[k] for k in required_checks},
        "passes": passes,
        "saturation": {
            "pass1_saturated_px_total": passes["pass1"]["saturated_px_total"],
            "pass2_saturated_px_total": passes["pass2"]["saturated_px_total"],
            "saturated_px_total": saturation_total,
        },
        "exposure": manifest.get("exposure"),
        "occupancy": manifest.get("occupancy"),
        "device_lock": manifest.get("device_lock"),
        "cleanup": manifest.get("cleanup"),
        "devices": manifest.get("devices"),
        "started_utc": manifest.get("started_utc"),
        "finished_utc": manifest.get("finished_utc"),
        "frames_manifest": manifest_frames,
        "manifest_sha256": sha256_file(manifest_path),
        "config_present": config_present,
        "config_sha256": config_sha,
        "argv": manifest.get("argv"),
        "argv_command": _argv_command(manifest.get("argv")),
    }


def _collect_halfplane_y(halfplane_dir: Path) -> dict[str, Any]:
    for filename in _REQUIRE_HALFPLANE:
        _require_file(halfplane_dir / filename, f"半平面 y 证据 {filename}")
    manifest_path = halfplane_dir / "halfplane_manifest.json"
    config_path = halfplane_dir / "config.json"
    summary_path = halfplane_dir / "summary.json"
    release_path = halfplane_dir / "device_release.json"
    manifest = _read_json(manifest_path, "halfplane_manifest.json")
    config = _read_json(config_path, "config.json")
    summary = _read_json(summary_path, "summary.json")
    release = _read_json(release_path, "device_release.json")

    computed_config_sha = sha256_file(config_path)
    manifest_config_sha = manifest.get("config_sha256")
    if manifest_config_sha is not None and manifest_config_sha != computed_config_sha:
        raise EvidenceError(
            "config_sha256 不匹配：manifest 记录 "
            f"{manifest_config_sha}，实际文件 {computed_config_sha}（{config_path}）"
        )

    axis_status = summary.get("axis_status")
    if not isinstance(axis_status, dict) or not isinstance(axis_status.get("y"), dict):
        raise EvidenceError(f"summary.json 缺少 axis_status.y：{summary_path}")
    y_status = axis_status["y"]

    if "verdict" not in summary:
        raise EvidenceError(f"summary.json 缺少 verdict：{summary_path}")
    for key in ("R_pass1", "R_pass2", "two_pass_diff_px", "two_pass_r_ok",
                "d_star_pass1_px", "d_star_pass2_px", "two_pass_dstar_diff_px",
                "two_pass_dstar_ok", "status"):
        if key not in y_status:
            raise EvidenceError(f"summary.json 的 axis_status.y 缺少 {key}：{summary_path}")

    cleanup = manifest.get("cleanup")
    if not isinstance(cleanup, dict):
        raise EvidenceError(f"halfplane_manifest.json 缺少 cleanup：{manifest_path}")
    cleanup_state = {k: cleanup.get(k) for k in _REQUIRED_CLEANUP_KEYS}
    release_state = {
        "released_utc": release.get("released_utc"),
        **{k: release.get(k) for k in _REQUIRED_CLEANUP_KEYS},
    }
    all_closed_and_released = all(cleanup_state[k] is True for k in _REQUIRED_CLEANUP_KEYS) and all(
        release_state[k] is True for k in _REQUIRED_CLEANUP_KEYS
    )

    frames = _scan_frames(halfplane_dir / "frames")
    references = _scan_references(halfplane_dir / "references")

    method = manifest.get("method") if isinstance(manifest.get("method"), dict) else {}
    expected_from_config = _expected_frame_count_from_config(config)
    frames["expected_frame_count_from_config"] = expected_from_config
    if expected_from_config is not None and expected_from_config != EXPECTED_FRAME_COUNT:
        raise EvidenceError(
            "config 推导的帧数与预期不符："
            f"{expected_from_config} vs {EXPECTED_FRAME_COUNT}（{config_path}）"
        )

    bench_lock = manifest.get("bench_lock") if isinstance(manifest.get("bench_lock"), dict) else {}
    centre_deviation = summary.get("centre_deviation_px")
    centre_deviation_y = (
        centre_deviation.get("y") if isinstance(centre_deviation, dict) else centre_deviation
    )

    return {
        "dir": _display_path(halfplane_dir),
        "schema": manifest.get("schema"),
        "verdict": summary.get("verdict"),
        "status": y_status.get("status"),
        "reason": y_status.get("reason"),
        "criterion_fails": summary.get("criterion_fails"),
        "passes_status": y_status.get("passes"),
        "pass_fails": y_status.get("pass_fails"),
        "R_pass1": y_status.get("R_pass1"),
        "R_pass2": y_status.get("R_pass2"),
        "two_pass_diff_px": y_status.get("two_pass_diff_px"),
        "two_pass_r_ok": y_status.get("two_pass_r_ok"),
        "two_pass_r_tol_px": method.get("two_pass_r_tol", y_status.get("two_pass_r_tol_px")),
        "d_star_pass1_px": y_status.get("d_star_pass1_px"),
        "d_star_pass2_px": y_status.get("d_star_pass2_px"),
        "two_pass_dstar_diff_px": y_status.get("two_pass_dstar_diff_px"),
        "two_pass_dstar_ok": y_status.get("two_pass_dstar_ok"),
        "two_pass_dstar_tol_px": y_status.get("two_pass_dstar_tol_px", method.get("two_pass_dstar_tol")),
        "two_pass_ok": y_status.get("two_pass_ok"),
        "r_star_px": y_status.get("r_star_px"),
        "d_star_px": y_status.get("d_star_px"),
        "cx_pass1": y_status.get("cx_pass1"),
        "cx_pass2": y_status.get("cx_pass2"),
        "centre_prior_agree": summary.get("centre_prior_agree"),
        "centre_deviation_px": {"y": centre_deviation_y},
        "saturated_px_total": summary.get("saturated_px_total"),
        "saturated_frames": summary.get("saturated_frames"),
        "exposure": manifest.get("exposure"),
        "precheck": manifest.get("precheck"),
        "method": method,
        "config_sha256": computed_config_sha,
        "manifest_config_sha256": manifest_config_sha,
        "config_sha256_match": (
            None if manifest_config_sha is None else manifest_config_sha == computed_config_sha
        ),
        "manifest_sha256": sha256_file(manifest_path),
        "summary_sha256": sha256_file(summary_path),
        "device_release_sha256": sha256_file(release_path),
        "cleanup": cleanup_state,
        "device_release": release_state,
        "all_closed_and_released": all_closed_and_released,
        "occupancy": {
            "started_utc": manifest.get("started"),
            "lock_acquired_utc": bench_lock.get("acquired_utc"),
            "manifest_lock_released_utc": bench_lock.get("released_utc"),
            "device_release_released_utc": release.get("released_utc"),
            "completed_utc": summary.get("completed"),
            "lock_path": bench_lock.get("path"),
        },
        "argv": manifest.get("argv"),
        "argv_command": _argv_command(manifest.get("argv")),
        "frames": frames,
        "references": references,
    }


def _expected_frame_count_from_config(config: dict[str, Any]) -> int | None:
    grids = config.get("sweep_grids_px")
    passes_per_axis = config.get("passes_per_axis")
    if isinstance(grids, dict):
        y_grid = grids.get("y")
        if isinstance(y_grid, dict) and isinstance(y_grid.get("n_points"), int):
            if isinstance(passes_per_axis, int):
                return int(y_grid["n_points"]) * int(passes_per_axis)
    return None


def collect_evidence(precheck_dir: Path, halfplane_dir: Path) -> dict[str, Any]:
    """读取两批证据目录并返回结构化证据字典（纯只读）。"""
    precheck_dir = Path(precheck_dir)
    halfplane_dir = Path(halfplane_dir)
    if not precheck_dir.is_dir():
        raise EvidenceError(f"缺少调制预检目录：{precheck_dir}")
    if not halfplane_dir.is_dir():
        raise EvidenceError(f"缺少半平面 y 证据目录：{halfplane_dir}")
    return {
        "schema": "next-capture-evidence/1",
        "offline_only": True,
        "device_operations_performed": False,
        "policy_note": POLICY_NOTE,
        "expected_frame_shape": list(SHAPE),
        "expected_frame_dtype": DTYPE,
        "sources": {
            "modulation_precheck": _display_path(precheck_dir),
            "halfplane_y": _display_path(halfplane_dir),
        },
        "modulation_precheck": _collect_modulation_precheck(precheck_dir),
        "halfplane_y": _collect_halfplane_y(halfplane_dir),
    }


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _argv_command(argv: Any) -> str | None:
    if isinstance(argv, list) and all(isinstance(v, str) for v in argv):
        return " ".join(argv)
    return None


def _fmt(value: Any, digits: int = 6) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{digits}f}".rstrip("0").rstrip(".")
    if value is None:
        return "—"
    return str(value)


def _bool_cn(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "—"


def render_markdown(evidence: dict[str, Any]) -> str:
    """渲染中文 Markdown 汇总（技术标识符、数值、路径、SHA 原样保留）。"""
    mod = evidence["modulation_precheck"]
    hp = evidence["halfplane_y"]
    frames = hp["frames"]

    lines: list[str] = []
    lines.append("# 目标相位下一批采集证据固化（2026-12-15，离线只读）")
    lines.append("")
    lines.append(
        "> 本汇总仅离线读取已有采集文件，未执行任何设备操作：未打开/占用 SLM、CCD、激光，"
        "未获取 `bench.lock`，未运行 `--device` 或 `--simulate` 采集。"
    )
    lines.append("")
    lines.append("## 1. 结论摘要")
    lines.append("")
    lines.append(
        f"- **{POLICY_NOTE}**。新几何调制预检 `verdict={mod['verdict']}`；"
        f"#267 y 轴判定 `verdict={hp['verdict']}`、`status={hp['status']}`，"
        "判定原样保留，未改写为通过、门限未放宽、未重采。"
    )
    lines.append(
        f"- y 轴两遍 R 差 `|ΔR|={hp['two_pass_diff_px']} px`，"
        f"大于门限 `{hp['two_pass_r_tol_px']} px`（`two_pass_r_ok={_bool_cn(hp['two_pass_r_ok'])}`），"
        f"失败项 `criterion_fails={json.dumps(hp['criterion_fails'], ensure_ascii=False)}`。"
    )
    lines.append(
        f"- y 轴两遍 d* 差 `|Δd*|={hp['two_pass_dstar_diff_px']} px` ≤ "
        f"`{hp['two_pass_dstar_tol_px']} px`（`two_pass_dstar_ok={_bool_cn(hp['two_pass_dstar_ok'])}`）；"
        f"`two_pass_ok={_bool_cn(hp['two_pass_ok'])}`。"
    )
    lines.append(
        f"- 全部帧 `{frames['frame_count']}` 帧（预期 `{frames['expected_frame_count']}`），"
        f"shape=`{tuple(frames['shape'])}`，dtype=`{frames['dtype']}`，每帧 `{frames['bytes_per_frame']}` 字节；"
        f"饱和 `saturated_px_total={hp['saturated_px_total']}`、"
        f"`saturated_frames={hp['saturated_frames']}`。"
    )
    lines.append(
        f"- 设备清理/释放：`cleanup` 三项与 `device_release` 三项全部为 true："
        f"`all_closed_and_released={_bool_cn(hp['all_closed_and_released'])}`。"
    )
    lines.append("")

    lines.append("## 2. 新几何调制预检（modulation_precheck_postrotation_20261215）")
    lines.append("")
    lines.append(f"- 目录：`{mod['dir']}`")
    lines.append(f"- `manifest.json` SHA256：`{mod['manifest_sha256']}`")
    lines.append(
        f"- `config.json`：present=`{_bool_cn(mod['config_present'])}`，"
        f"SHA256：`{mod['config_sha256']}`"
    )
    lines.append(
        f"- `verdict={mod['verdict']}`，`hard_fail={json.dumps(mod['hard_fail'], ensure_ascii=False)}`，"
        f"`R_post={mod['R_post']}`"
    )
    checks = mod["checks"]
    lines.append(
        "- 判定布尔："
        + "，".join(f"`{key}={_bool_cn(checks[key])}`" for key in ("P1", "P2", "P3", "P4", "P5", "R0_pair"))
    )
    lines.append("")
    lines.append("| pass | R (raw) | R (bgsub) | E | B (raw) | B (bgsub) | 饱和像素总数 | 曝光 (ms) | R0 (px) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name in ("pass1", "pass2"):
        p = mod["passes"][name]
        lines.append(
            f"| {name} | {p['R_raw']} | {p['R_bgsub']} | {p['E']} | {p['B_raw']} | "
            f"{p['B_bgsub']} | {p['saturated_px_total']} | {p['exposure_ms']} | {_fmt(p['R0_px'], 6)} |"
        )
    lines.append("")
    exposure = mod.get("exposure") or {}
    lines.append(
        f"- 曝光：initial_ms=`{_fmt(exposure.get('initial_ms'))}`，"
        f"final_ms=`{_fmt(exposure.get('final_ms'))}`，cap_ms=`{_fmt(exposure.get('cap_ms'))}`；"
        f"饱和：`saturated_px_total={mod['saturation']['saturated_px_total']}`。"
    )
    occ = mod.get("occupancy") or {}
    lock = mod.get("device_lock") or {}
    lines.append(
        "- 占用/释放时间："
        f"`lock_started_utc={_fmt(occ.get('lock_started_utc'))}`，"
        f"`lock_acquired_utc={_fmt(lock.get('acquired_utc'))}`，"
        f"`ccd_started_utc={_fmt(occ.get('ccd_started_utc'))}`，"
        f"`slm_started_utc={_fmt(occ.get('slm_started_utc'))}`，"
        f"`released_utc={_fmt(occ.get('released_utc'))}`，"
        f"`device_lock.released={_bool_cn(lock.get('released'))}`。"
    )
    cleanup_mod = mod.get("cleanup") or {}
    lines.append(
        "- cleanup："
        + "，".join(f"`{k}={_bool_cn(cleanup_mod.get(k))}`" for k in cleanup_mod)
    )
    if mod.get("frames_manifest"):
        lines.append(
            "- manifest 列出的帧："
            + "，".join(
                f"`{k}` sha 与磁盘一致=`{_bool_cn(v.get('disk_sha256_matches_manifest'))}`"
                for k, v in mod["frames_manifest"].items()
                if isinstance(v, dict)
            )
        )
    lines.append(f"- 命令原文（manifest.argv）：`{mod['argv_command']}`")
    lines.append(f"- 参数列表：`{json.dumps(mod['argv'], ensure_ascii=False)}`")
    lines.append("")

    lines.append("## 3. #267 y 轴半平面边界测量（halfplane_boundary_20261215_y）")
    lines.append("")
    lines.append(f"- 目录：`{hp['dir']}`")
    lines.append(
        f"- **判定原样保留**：`verdict={hp['verdict']}`，`status={hp['status']}`，"
        f"`reason={hp['reason']}`；**{POLICY_NOTE}**。"
    )
    lines.append(
        f"- `criterion_fails={json.dumps(hp['criterion_fails'], ensure_ascii=False)}`；"
        f"`passes_status={json.dumps(hp['passes_status'], ensure_ascii=False)}`；"
        f"`pass_fails={json.dumps(hp['pass_fails'], ensure_ascii=False)}`。"
    )
    lines.append(f"- `config_sha256`：`{hp['config_sha256']}`（manifest 校验一致=`{_bool_cn(hp['config_sha256_match'])}`）")
    lines.append(f"- `halfplane_manifest.json` SHA256：`{hp['manifest_sha256']}`")
    lines.append(f"- `summary.json` SHA256：`{hp['summary_sha256']}`")
    lines.append(f"- `device_release.json` SHA256：`{hp['device_release_sha256']}`")
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("| --- | --- |")
    lines.append(f"| verdict | `{hp['verdict']}` |")
    lines.append(f"| status | `{hp['status']}` |")
    lines.append(f"| R_pass1 (px) | `{hp['R_pass1']}` |")
    lines.append(f"| R_pass2 (px) | `{hp['R_pass2']}` |")
    lines.append(f"| \\|ΔR\\| (px) | `{hp['two_pass_diff_px']}` |")
    lines.append(f"| two_pass_r_tol_px | `{hp['two_pass_r_tol_px']}` |")
    lines.append(f"| two_pass_r_ok | `{_bool_cn(hp['two_pass_r_ok'])}` |")
    lines.append(f"| d*_pass1 (px) | `{hp['d_star_pass1_px']}` |")
    lines.append(f"| d*_pass2 (px) | `{hp['d_star_pass2_px']}` |")
    lines.append(f"| \\|Δd*\\| (px) | `{hp['two_pass_dstar_diff_px']}` |")
    lines.append(f"| two_pass_dstar_tol_px | `{hp['two_pass_dstar_tol_px']}` |")
    lines.append(f"| two_pass_dstar_ok | `{_bool_cn(hp['two_pass_dstar_ok'])}` |")
    lines.append(f"| two_pass_ok | `{_bool_cn(hp['two_pass_ok'])}` |")
    lines.append(f"| centre_prior_agree | `{_bool_cn(hp['centre_prior_agree'])}` |")
    lines.append(f"| centre_deviation_px.y (px) | `{hp['centre_deviation_px']['y']}` |")
    lines.append(f"| saturated_px_total | `{hp['saturated_px_total']}` |")
    lines.append(f"| saturated_frames | `{hp['saturated_frames']}` |")
    lines.append("")
    hp_exposure = hp.get("exposure") or {}
    lines.append(
        f"- 曝光（manifest.exposure）：start_ms=`{_fmt(hp_exposure.get('start_ms'))}`，"
        f"final_ms=`{_fmt(hp_exposure.get('final_ms'))}`。"
    )
    hp_occ = hp.get("occupancy") or {}
    lines.append(
        "- 占用/释放时间："
        f"`started_utc={_fmt(hp_occ.get('started_utc'))}`，"
        f"`lock_acquired_utc={_fmt(hp_occ.get('lock_acquired_utc'))}`，"
        f"`manifest_lock_released_utc={_fmt(hp_occ.get('manifest_lock_released_utc'))}`，"
        f"`device_release_released_utc={_fmt(hp_occ.get('device_release_released_utc'))}`，"
        f"`completed_utc={_fmt(hp_occ.get('completed_utc'))}`。"
    )
    hp_cleanup = hp.get("cleanup") or {}
    hp_release = hp.get("device_release") or {}
    lines.append(
        "- `cleanup`（manifest）："
        + "，".join(f"`{k}={_bool_cn(hp_cleanup.get(k))}`" for k in _REQUIRED_CLEANUP_KEYS)
    )
    lines.append(
        "- `device_release`："
        + "，".join(
            [f"`released_utc={_fmt(hp_release.get('released_utc'))}`"]
            + [f"`{k}={_bool_cn(hp_release.get(k))}`" for k in _REQUIRED_CLEANUP_KEYS]
        )
    )
    lines.append(f"- 命令原文（manifest.argv）：`{hp['argv_command']}`")
    lines.append(f"- 参数列表：`{json.dumps(hp['argv'], ensure_ascii=False)}`")
    lines.append("")

    lines.append("## 4. 帧证据")
    lines.append("")
    lines.append(f"- 帧目录：`{hp['dir']}/frames/`")
    lines.append(f"- 帧数：`{frames['frame_count']}`（预期 `{frames['expected_frame_count']}`）")
    lines.append(f"- 聚合 SHA256：`{frames['aggregate_sha256']}`")
    lines.append(f"- 聚合定义：{frames['aggregate_sha256_definition']}")
    lines.append(f"- 首帧：`{frames['first_frame']}`，SHA256：`{frames['first_frame_sha256']}`")
    lines.append(f"- 末帧：`{frames['last_frame']}`，SHA256：`{frames['last_frame_sha256']}`")
    lines.append(
        f"- npy 头部：shape=`{tuple(frames['shape'])}`，dtype=`{frames['dtype']}`，"
        f"每帧字节数=`{frames['bytes_per_frame']}`，总字节数=`{frames['total_bytes']}`"
    )
    lines.append(f"- 逐帧 SHA256 共 {len(frames['sha256_list'])} 条，完整列表见 evidence_summary.json 的 `halfplane_y.frames.sha256_list`。")
    lines.append("")
    lines.append("### 参考帧 SHA256")
    lines.append("")
    lines.append("| 参考帧 | 文件 | SHA256 | 字节数 | shape | dtype |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for key in REFERENCE_FILES:
        ref = hp["references"][key]
        lines.append(
            f"| {key} | `{ref['file']}` | `{ref['sha256']}` | {ref['bytes']} | "
            f"`{tuple(ref['shape'])}` | `{ref['dtype']}` |"
        )
    lines.append("")

    lines.append("## 5. 复现命令与文件路径")
    lines.append("")
    lines.append("- 离线汇总脚本（不接触设备）：")
    lines.append("")
    lines.append("  ```powershell")
    lines.append("  .venv\\Scripts\\python.exe scripts/slm/consolidate_next_capture_evidence_20261215.py")
    lines.append("  ```")
    lines.append("")
    lines.append("- 原始采集命令原文（调制预检，来自 `manifest.argv`）：")
    lines.append("")
    lines.append(f"  `{mod['argv_command']}`")
    lines.append("")
    lines.append("- 原始采集命令原文（半平面 y，来自 `halfplane_manifest.json` 的 `argv`）：")
    lines.append("")
    lines.append(f"  `{hp['argv_command']}`")
    lines.append("")
    lines.append("- 证据文件路径：")
    lines.append(f"  - `{mod['dir']}/manifest.json`")
    lines.append(f"  - `{mod['dir']}/config.json`")
    lines.append(f"  - `{hp['dir']}/halfplane_manifest.json`")
    lines.append(f"  - `{hp['dir']}/config.json`")
    lines.append(f"  - `{hp['dir']}/summary.json`")
    lines.append(f"  - `{hp['dir']}/device_release.json`")
    lines.append(f"  - `{hp['dir']}/frames/`（{frames['frame_count']} 帧）")
    lines.append(f"  - `{hp['dir']}/references/`（5 个参考帧）")
    lines.append("- 输出文件：")
    lines.append("  - `data/debug/target_phase_next_capture_20261215/evidence_summary.json`")
    lines.append("  - `data/debug/target_phase_next_capture_20261215/evidence_summary.md`")
    lines.append("")
    return "\n".join(lines)


def write_outputs(evidence: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "evidence_summary.json"
    md_path = out_dir / "evidence_summary.md"
    json_text = json.dumps(evidence, ensure_ascii=False, indent=2) + "\n"
    md_text = render_markdown(evidence)
    json_path.write_text(json_text, encoding="utf-8", newline="\n")
    md_path.write_text(md_text, encoding="utf-8", newline="\n")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="离线汇总 2026-12-15 两批采集证据（只读，不访问设备）"
    )
    parser.add_argument("--precheck-dir", type=Path, default=DEFAULT_PRECHECK_DIR)
    parser.add_argument("--halfplane-dir", type=Path, default=DEFAULT_HALFPLANE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    try:
        evidence = collect_evidence(args.precheck_dir, args.halfplane_dir)
        json_path, md_path = write_outputs(evidence, args.out_dir)
    except EvidenceError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    print(f"已写出：{json_path}")
    print(f"已写出：{md_path}")
    print(f"半平面 y 判定：{evidence['halfplane_y']['verdict']} / {evidence['halfplane_y']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
