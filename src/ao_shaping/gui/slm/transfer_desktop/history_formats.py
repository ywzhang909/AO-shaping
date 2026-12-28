"""非 ``*.pkl`` 离线历史归档的发现、读取与光路标定字段提取。

本模块只读、不碰设备，供历史归档回放页在 :mod:`archive_replay` 之外适配
新增格式 (旧 ``*.pkl`` 仍由 ``archive_replay.discover_archives/load_archive``
负责, 这里 ``discover_history`` **只列新增非 pkl 格式**):

* **统一回放会话** (``kind="replay_v1"``): 由
  :class:`ao_shaping.utils.io.replay_archive.ReplayArchiveWriter` 落盘的
  ``session.json`` + ``records.jsonl`` + ``frames/`` + ``phases/``;
  兼容字段上带 ``schema`` 的同一格式。
* **持续整形会话** (``kind="continuous_shaping"``): ``frames/`` / ``phases/``
  + ``records.jsonl`` 的旧布局, 读取时按相位与帧记录顺序配对。
* **WS-OPMPC 会话归档** (``kind="ws_opmpc"``): 目录下由
  :class:`ao_shaping.tools.slm.ws_opmpc.recording.WSOPMPCRecorder` 落盘的
  ``ws_opmpc_record.json`` + ``ws_opmpc_rounds.jsonl`` + 帧/相位 ``.npy``;
  兼容旧版只保存 ``rXXXX_<shape>[_init].npy`` 帧的 ``ws_opmpc_*`` 目录。
* **Zernike 闭环归档** (``kind="zernike_closed_loop"``): ``closed_loop`` 下
  一组 ``iter*/metrics.json`` (可带 ``phase_gray.npy`` / ``w_lam.npy``),
  标定信息从上层 ``manifest.json`` 指向的 ``report_*.json`` 补齐。
* **离轴 JSON 归档**: 离轴阶段 0/1 与动态闭环脚本的
  ``*record*.json`` (``kind="offaxis_record"``) 与 ``records.jsonl``
  (``kind="offaxis_records"``), 读取实测帧/相位记录并提取 ROI、载波、
  光瞳、曝光等实际记录的标定字段。

所有标定字段均按归档实际内容填写, 缺项不补默认值; 读取失败由调用方兜底。
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

from ao_shaping.gui.slm.transfer_desktop.archive_replay import (
    ArchiveEntry,
    ArchivePayload,
    ArchiveRecord,
    preview_max_gray,
)
from ao_shaping.tools.slm.ws_opmpc.recording import (
    ROUNDS_NAME,
    WS_RECORD_NAME,
)

from ao_shaping.utils.io.replay_archive import RECORDS_FILE, REPLAY_SCHEMA, SESSION_FILE

__all__ = [
    "KIND_CONTINUOUS",
    "REPLAY_SCHEMA",
    "KIND_OFFAXIS_RECORD",
    "KIND_OFFAXIS_RECORDS",
    "KIND_WS_OPMPC",
    "KIND_ZERNIKE_CLOSED_LOOP",
    "calibration_fields",
    "discover_history",
    "load_history",
]

KIND_CONTINUOUS = "continuous_shaping"
KIND_WS_OPMPC = "ws_opmpc"
KIND_ZERNIKE_CLOSED_LOOP = "zernike_closed_loop"
KIND_OFFAXIS_RECORD = "offaxis_record"
KIND_OFFAXIS_RECORDS = "offaxis_records"

_DUMP_DIRNAME = "dump"
_OFFAXIS_PATH_TOKENS = ("offaxis", "off_axis", "dynamic_closed_loop")
_ITER_RE = re.compile(r"^iter(\d+)(?:_(.+))?$")
_WS_FRAME_FILE_RE = re.compile(r"^r\d+_.+\.npy$")
_WS_FRAME_RE = re.compile(r"^r(\d+)_([^_]+)(?:_(.+))?$")
_COLLECTED_FILE_NAMES = (
    "record.json",
    "stage0_record.json",
    "preflight_record.json",
    "dry_run_record.json",
    "config.json",
    "optical_path_record.json",
    "manifest.json",
)


# ------------------------------------------------------------------ 通用小工具
def _relative(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.name


def _in_dump(relative: str) -> bool:
    return relative.replace("\\", "/").split("/", 1)[0] == _DUMP_DIRNAME


def _dir_totals(directory: Path) -> tuple[int, float]:
    total = 0
    latest = 0.0
    try:
        for child in directory.rglob("*"):
            if not child.is_file():
                continue
            try:
                st = child.stat()
            except OSError:
                continue
            total += int(st.st_size)
            latest = max(latest, float(st.st_mtime))
    except OSError:
        pass
    if latest <= 0.0:
        try:
            latest = float(directory.stat().st_mtime)
        except OSError:
            latest = 0.0
    return total, latest


def _file_stat(path: Path) -> tuple[int, float]:
    try:
        st = path.stat()
        return int(st.st_size), float(st.st_mtime)
    except OSError:
        return 0, 0.0


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return None


def _npy(path: Path) -> np.ndarray | None:
    if not path.is_file() or path.suffix.lower() != ".npy":
        return None
    try:
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    except (OSError, ValueError, EOFError, TypeError):
        return None


def _child_file(root: Path, name: Any) -> Path | None:
    if not isinstance(name, str) or not name.strip():
        return None
    candidate = Path(name)
    path = candidate if candidate.is_absolute() else root / candidate
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return path


def _phase_from_gray(gray: np.ndarray) -> np.ndarray:
    max_gray = float(preview_max_gray()) or 1023.0
    return np.asarray(gray, dtype=np.float32) / max_gray * (2.0 * math.pi)


def _scalar_value(value: Any) -> Any | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, str):
        return value if len(value) <= 200 else None
    if isinstance(value, (list, tuple)) and len(value) <= 16:
        if all(isinstance(item, (int, float, bool, str)) for item in value):
            return list(value)
    return None


def _row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    skip = {
        "label",
        "path",
        "frame",
        "phase",
        "phase_file",
        "utc",
        "sha256",
        "array_sha256",
    }
    out: dict[str, Any] = {}
    for key, value in row.items():
        if key in skip:
            continue
        scalar = _scalar_value(value)
        if scalar is not None:
            out[str(key)] = scalar
    return out


def _flatten_scalars(obj: Any, out: dict[str, Any] | None = None, prefix: str = "", depth: int = 0) -> dict[str, Any]:
    if out is None:
        out = {}
    if depth > 4 or len(out) >= 120:
        return out
    if isinstance(obj, dict):
        for key, value in obj.items():
            k = str(key)
            if k in {
                "command",
                "script_sha256",
                "git_head",
                "stage0_script_sha256",
                "stage0_record_sha256",
                "stage1_record_sha256",
                "stage0_record_path",
                "stage1_record_path",
                "args",
                "events",
                "frames",
                "tiers",
            }:
                continue
            name = f"{prefix}.{k}" if prefix else k
            if isinstance(value, dict):
                _flatten_scalars(value, out, name, depth + 1)
            elif isinstance(value, list):
                if k == "errors":
                    out[f"{name}_count"] = len(value)
                else:
                    scalar = _scalar_value(value)
                    if scalar is not None:
                        out[name] = scalar
            else:
                scalar = _scalar_value(value)
                if scalar is None:
                    continue
                if isinstance(scalar, str):
                    if len(scalar) > 160 or k.endswith("_path") or k.endswith("sha256"):
                        continue
                if isinstance(scalar, float) and not math.isfinite(scalar):
                    continue
                out[name] = scalar
    return out


# --------------------------------------------------------------- 发现 (只枚举)
def _is_ws_frame_name(name: str) -> bool:
    return (
        name.endswith(".npy")
        and _WS_FRAME_FILE_RE.match(name) is not None
        and not name[:-4].endswith("_phase")
    )


def _ws_frame_files(directory: Path) -> list[Path]:
    try:
        candidates = list(directory.iterdir())
    except OSError:
        return []
    return sorted(
        path
        for path in candidates
        if path.is_file() and _is_ws_frame_name(path.name)
    )


def _is_ws_archive_dir(directory: Path) -> bool:
    return (
        (directory / WS_RECORD_NAME).is_file()
        or (directory / ROUNDS_NAME).is_file()
        or bool(_ws_frame_files(directory))
    )


def _looks_offaxis_path(path: Path) -> bool:
    text = path.as_posix().lower()
    return any(token in text for token in _OFFAXIS_PATH_TOKENS)


def _looks_offaxis_record_json(path: Path) -> bool:
    try:
        if path.stat().st_size > 4 * 1024 * 1024:
            return False
    except OSError:
        return False
    obj = _read_json(path)
    if not isinstance(obj, dict):
        return False
    if "stage1c_carrier_roi" in obj or "stage1b_pupil" in obj:
        return True
    if "roi_candidates" in obj or "exposure_ladder_ms" in obj:
        return True
    if isinstance(obj.get("geometry"), dict) and "exposure" in obj and "tiers" in obj:
        return True
    if "stage2_static" in obj or "stage4_dynamic" in obj:
        return True
    return False


def _looks_offaxis_jsonl(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    return False
                return "label" in row and (
                    "path" in row or "phase_file" in row or "abba_index" in row
                )
    except (OSError, ValueError):
        return False
    return False


def discover_history(root: str | Path) -> list[ArchiveEntry]:
    """递归列出 ``root`` 下新增格式的归档条目 (不列 ``*.pkl``)。

    根不存在或不是目录时返回空表; 排序与 ``discover_archives`` 一致:
    按修改时间从新到旧, 同时间按相对路径升序。
    """
    base = Path(root)
    if not base.is_dir():
        return []
    entries: dict[Path, ArchiveEntry] = {}

    def add_dir(directory: Path, kind: str) -> None:
        if not directory.is_dir():
            return
        relative = _relative(directory, base) if directory != base else directory.name
        if _in_dump(relative):
            return
        size, mtime = _dir_totals(directory)
        entries[directory] = ArchiveEntry(
            path=directory,
            relative=relative,
            kind=kind,
            size_bytes=size,
            mtime=mtime,
        )

    def add_file(path: Path, kind: str) -> None:
        if not path.is_file():
            return
        relative = _relative(path, base)
        if _in_dump(relative):
            return
        size, mtime = _file_stat(path)
        entries[path] = ArchiveEntry(
            path=path,
            relative=relative,
            kind=kind,
            size_bytes=size,
            mtime=mtime,
        )

    # 一次目录遍历收集三类归档所需的目录与文件, 避免多次 rglob 扫描整棵树。
    ws_dirs: set[Path] = set()
    zernike_dirs: set[Path] = set()
    offaxis_files: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(base):
        directory = Path(dirpath)
        if directory == base:
            dirnames[:] = [name for name in dirnames if name != _DUMP_DIRNAME]
        names = set(filenames)
        if RECORDS_FILE in names:
            manifest = _read_json(directory / SESSION_FILE) if SESSION_FILE in names else None
            if isinstance(manifest, dict) and manifest.get("schema") == REPLAY_SCHEMA:
                add_dir(directory, REPLAY_SCHEMA)
                continue
            if ("slm_state.jsonl" in names or "config.json" in names) and {"frames", "phases"}.issubset(dirnames):
                add_dir(directory, KIND_CONTINUOUS)
                continue
        has_frames = any(_is_ws_frame_name(name) for name in names)
        if (
            WS_RECORD_NAME in names
            or ROUNDS_NAME in names
            or (directory.name.startswith("ws_opmpc_") and has_frames)
        ):
            ws_dirs.add(directory)
        if directory.name.startswith("iter") and "metrics.json" in names:
            zernike_dirs.add(directory.parent)
        for name in names:
            path = directory / name
            if name == "records.jsonl":
                if _looks_offaxis_path(path) or _looks_offaxis_jsonl(path):
                    offaxis_files.append((path, KIND_OFFAXIS_RECORDS))
            elif name == "record.json" or (
                name.endswith("_record.json") and name != WS_RECORD_NAME
            ):
                if _looks_offaxis_path(path) or _looks_offaxis_record_json(path):
                    offaxis_files.append((path, KIND_OFFAXIS_RECORD))

    for directory in ws_dirs:
        add_dir(directory, KIND_WS_OPMPC)
    for directory in zernike_dirs:
        add_dir(directory, KIND_ZERNIKE_CLOSED_LOOP)
    for path, kind in offaxis_files:
        add_file(path, kind)

    ordered = sorted(entries.values(), key=lambda e: (-e.mtime, e.relative))
    return ordered


# --------------------------------------------------------------- 读取 (按需解码)
def _is_zernike_run_dir(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(
        child.is_dir()
        and child.name.startswith("iter")
        and (child / "metrics.json").is_file()
        for child in directory.iterdir()
    )


def _iter_sort_key(directory: Path) -> tuple[int, int, str]:
    match = _ITER_RE.match(directory.name)
    number = int(match.group(1)) if match else 10**9
    is_before = 1 if "before" in directory.name else 0
    return number, is_before, directory.name


def _load_ws_history(entry: ArchiveEntry) -> ArchivePayload:
    root = Path(entry.path)
    if not root.is_dir():
        root = root.parent
    rounds_path = root / ROUNDS_NAME
    records: list[ArchiveRecord] = []
    bad_rounds = 0
    if rounds_path.is_file():
        try:
            lines = rounds_path.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            lines = []
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad_rounds += 1
                continue
            if not isinstance(row, dict):
                bad_rounds += 1
                continue
            frame_name = row.get("frame")
            ccd = _child_file(root, frame_name) if frame_name else None
            phase_name = row.get("phase")
            phase_path = _child_file(root, phase_name) if phase_name else None
            phase = _npy(phase_path) if phase_path is not None else None
            metrics = row.get("metrics")
            metrics_dict = dict(metrics) if isinstance(metrics, dict) else {}
            for key in (
                "round",
                "shape",
                "suffix",
                "wall_ms",
                "solve_ms",
                "compose_ms",
                "exposure_ms",
                "gain",
            ):
                value = row.get(key)
                if value is not None:
                    metrics_dict.setdefault(key, value)
            label = str(row.get("label") or f"{row.get('shape', '?')} 轮 {row.get('round', '?')}")
            records.append(
                ArchiveRecord(
                    index=len(records),
                    label=label,
                    ccd_path=ccd,
                    phase=phase,
                    metrics=metrics_dict,
                )
            )
        if records:
            notice = f"跳过 {bad_rounds} 条损坏的轮次记录" if bad_rounds else ""
            return ArchivePayload(entry, records, "ws_opmpc", notice)

    frames = _ws_frame_files(root)
    for frame_path in frames:
        stem = frame_path.stem
        match = _WS_FRAME_RE.match(stem)
        round_index = int(match.group(1)) if match else len(records)
        shape = match.group(2) if match else "unknown"
        suffix = match.group(3) if match and match.group(3) else "round"
        phase_path = frame_path.with_name(f"{stem}_phase.npy")
        phase = _npy(phase_path) if phase_path.is_file() else None
        metrics = {
            "round": round_index,
            "shape": shape,
            "suffix": suffix,
            "frame": frame_path.name,
            "size_bytes": _file_stat(frame_path)[0],
        }
        records.append(
            ArchiveRecord(
                index=len(records),
                label=f"{shape} 轮 {round_index} ({suffix})",
                ccd_path=frame_path,
                phase=phase,
                metrics=metrics,
            )
        )
    if records:
        notice = "该归档仅保存 CCD 帧与已有相位文件, 缺少同批会话元数据"
        if bad_rounds:
            notice = f"跳过 {bad_rounds} 条损坏的轮次记录; {notice}"
        return ArchivePayload(entry, records, "ws_opmpc_frames", notice)
    if bad_rounds:
        return ArchivePayload(
            entry, records, "ws_opmpc", f"该 WS-OPMPC 归档没有可回放记录 (跳过 {bad_rounds} 条损坏行)"
        )
    return ArchivePayload(entry, records, "ws_opmpc", "该 WS-OPMPC 归档没有可回放记录")


def _load_zernike_history(entry: ArchiveEntry) -> ArchivePayload:
    run_dir = Path(entry.path)
    if not run_dir.is_dir():
        run_dir = run_dir.parent
    try:
        children = list(run_dir.iterdir())
    except OSError:
        children = []
    iter_dirs = sorted(
        (
            child
            for child in children
            if child.is_dir()
            and child.name.startswith("iter")
            and (child / "metrics.json").is_file()
        ),
        key=_iter_sort_key,
    )
    records: list[ArchiveRecord] = []
    skipped = 0
    for iter_dir in iter_dirs:
        metrics_obj = _read_json(iter_dir / "metrics.json")
        if not isinstance(metrics_obj, dict):
            skipped += 1
            continue
        metrics = dict(metrics_obj)
        phase = None
        gray_path = iter_dir / "phase_gray.npy"
        if gray_path.is_file():
            gray = _npy(gray_path)
            if gray is not None:
                phase = _phase_from_gray(gray)
        match = _ITER_RE.match(iter_dir.name)
        suffix = match.group(2) if match and match.group(2) else ""
        number = match.group(1) if match else str(len(records))
        label = f"iter {number}" + (f" ({suffix})" if suffix else "")
        records.append(
            ArchiveRecord(
                index=len(records),
                label=label,
                ccd_path=_record_ccd_path(iter_dir, metrics) or next(
                    (iter_dir / name for name in ("ccd.npy", "frame.npy", "capture.npz") if (iter_dir / name).is_file()),
                    None,
                ),
                phase=phase,
                metrics=metrics,
            )
        )
    if not records:
        notice = "该 Zernike 闭环归档没有可读取的迭代记录"
        if skipped:
            notice += f" (跳过 {skipped} 个损坏目录)"
        return ArchivePayload(entry, records, "zernike_closed_loop", notice)
    has_phase = any(record.phase is not None for record in records)
    notices: list[str] = []
    if not has_phase:
        notices.append("该闭环归档仅保存波前与指标, 没有 SLM 上屏相位")
    if skipped:
        notices.append(f"跳过 {skipped} 个损坏的迭代目录")
    return ArchivePayload(entry, records, "zernike_closed_loop", "; ".join(notices))


def _record_ccd_path(root: Path, row: dict[str, Any]) -> Path | None:
    for key in ("path", "frame"):
        candidate = _child_file(root, row.get(key))
        if candidate is not None:
            return candidate
    label = row.get("label")
    if isinstance(label, str) and label:
        for name in (f"{label}.npy", f"frames/{label}.npy"):
            candidate = _child_file(root, name)
            if candidate is not None and candidate.is_file():
                return candidate
    return None


def _load_record_metrics_json(entry: ArchiveEntry) -> ArchivePayload:
    path = Path(entry.path)
    if not path.is_file():
        path = path / "record.json"
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError(f"归档 JSON 顶层不是对象: {path}")
    root = path.parent
    records: list[ArchiveRecord] = []
    frames = obj.get("frames")
    if isinstance(frames, list) and any(isinstance(row, dict) for row in frames):
        for row in frames:
            if not isinstance(row, dict):
                continue
            ccd = _record_ccd_path(root, row)
            phase_name = row.get("phase_file") or row.get("phase")
            phase_path = _child_file(root, phase_name) if isinstance(phase_name, str) else None
            phase = _npy(phase_path) if phase_path is not None else None
            records.append(
                ArchiveRecord(
                    index=len(records),
                    label=str(row.get("label") or f"frame {len(records)}"),
                    ccd_path=ccd,
                    phase=phase,
                    metrics=_row_metrics(row),
                )
            )
    if not records:
        summary = _flatten_scalars(obj)
        purpose = obj.get("purpose")
        label = (
            str(purpose)
            if isinstance(purpose, str) and len(purpose) <= 80
            else f"{root.name} / {path.name}"
        )
        records.append(
            ArchiveRecord(
                index=0,
                label=label,
                ccd_path=None,
                phase=None,
                metrics=summary,
            )
        )
    notice = ""
    errors = obj.get("errors")
    if isinstance(errors, list) and errors:
        notice = f"归档记录了 {len(errors)} 条执行错误"
    return ArchivePayload(entry, records, "offaxis_record", notice)


def _load_records_jsonl(entry: ArchiveEntry) -> ArchivePayload:
    path = Path(entry.path)
    session = path.is_dir()
    if session:
        path = path / RECORDS_FILE
    root = path.parent
    records: list[ArchiveRecord] = []
    phase_cache: dict[Path, np.ndarray | None] = {}

    def load_phase(phase_name: Any) -> np.ndarray | None:
        if not isinstance(phase_name, str) or not phase_name.lower().endswith(".npy"):
            return None
        phase_path = _child_file(root, phase_name)
        if phase_path is None:
            return None
        if phase_path not in phase_cache:
            phase_cache[phase_path] = _npy(phase_path)
        return phase_cache[phase_path]

    active_phase: str | None = None
    pending: dict[str, Any] | None = None

    def append_record(row: dict[str, Any]) -> None:
        ccd = None if row.get("kind") == "phase" else _record_ccd_path(root, row)
        phase = load_phase(row.get("phase_file") or row.get("phase"))
        label = row.get("label") or row.get("name") or (ccd.stem if ccd else f"record {len(records)}")
        metrics = _row_metrics(row)
        if isinstance(row.get("metrics"), dict):
            metrics.update(row["metrics"])
        records.append(ArchiveRecord(index=len(records), label=str(label), ccd_path=ccd, phase=phase, metrics=metrics))

    skipped = 0
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        lines = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        if not isinstance(row, dict):
            skipped += 1
            continue
        if session:
            kind = row.get("kind")
            if kind in ("phase", "frame"):
                # 旧持续整形保存的是生成机器上的路径，只在当前归档内重定位。
                name = row.get(kind) or row.get("path")
                if isinstance(name, str) and entry.kind == KIND_CONTINUOUS:
                    row[kind] = f"{kind}s/{PureWindowsPath(name).name}"
                row.pop("path", None)
                if kind == "phase":
                    if pending is not None:
                        append_record(pending)
                    pending = row
                    active_phase = row.get("phase")
                    continue
                if "phase" not in row:
                    row["phase"] = active_phase
                if row.get("phase") == active_phase:
                    pending = None
            elif not any(row.get(key) for key in ("frame", "phase", "metrics")):
                continue
        append_record(row)
    if pending is not None:
        append_record(pending)
    notices: list[str] = []
    if not records:
        notices.append("该 JSONL 归档没有可回放记录")
    if skipped:
        notices.append(f"跳过 {skipped} 条损坏记录")
    return ArchivePayload(entry, records, entry.kind if session else KIND_OFFAXIS_RECORDS, "; ".join(notices))


def load_history(entry: ArchiveEntry) -> ArchivePayload:
    """读取一条新增格式历史归档并返回 ``archive_replay.ArchivePayload``。

    传入旧 ``*.pkl`` 条目或其他未知格式时抛 ``ValueError``, 由界面回退到
    ``archive_replay.load_archive``。
    """
    path = Path(entry.path)
    kind = entry.kind
    if kind in (REPLAY_SCHEMA, KIND_CONTINUOUS):
        return _load_records_jsonl(entry)
    if kind == KIND_WS_OPMPC or (path.is_dir() and _is_ws_archive_dir(path)):
        return _load_ws_history(entry)
    if kind == KIND_ZERNIKE_CLOSED_LOOP or _is_zernike_run_dir(path):
        return _load_zernike_history(entry)
    if kind == KIND_OFFAXIS_RECORDS or (
        path.is_file() and path.suffix.lower() == ".jsonl"
    ):
        return _load_records_jsonl(entry)
    if kind == KIND_OFFAXIS_RECORD or (
        path.is_file() and path.suffix.lower() == ".json"
    ):
        return _load_record_metrics_json(entry)
    raise ValueError(f"不是新增历史格式条目: {path}")


# --------------------------------------------------------------- 标定字段提取
def calibration_fields(entry: ArchiveEntry) -> dict[str, str]:
    """按归档实际落盘内容提取光路标定字段 (缺项不补默认值)。

    实现位于同目录 :mod:`history_calibration`。
    """
    from ao_shaping.gui.slm.transfer_desktop.history_calibration import (
        calibration_fields as _impl,
    )

    return _impl(entry)
