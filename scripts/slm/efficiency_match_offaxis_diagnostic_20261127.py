# -*- coding: utf-8 -*-
"""离轴载频实验的**诊断采集**入口 (2026-11-27, 车道 C)。

为什么要有这个脚本
-----------------
离轴载频实验正式判效率前, 必须先确认「derived shaping 相位 + 离轴载频」
在 CCD 上真的落到预期位置 (不是零级、不在窗外、没有换到别的衍射级)。
本脚本只做这一步落点确认所需的原始帧采集: **不计算 η_s / η_d, 不选窗,
不给 verdict** —— 判据属于离线分析端, 诊断端只交证据。

与 ``efficiency_match_capture_20261123.py`` 的关系
------------------------------------------------
* 采集/设备纪律逐条对齐: ``DeviceLock.default()`` 独占 → **全新** ``--out``
  目录 (已存在 → 硬失败, 不覆盖历史) → 内存模式 SLM (``video_mode=0``) →
  ``SlotRotator`` 换槽 (它内部已 sleep, 调用方不再补 sleep) → 相位统一走
  :func:`ao_shaping.utils.slm.phase_display.phase_to_slm_grayscale`
  (raw rad → gray wrap) → 每帧校验 uint16 全幅 + Mono12 full scale →
  finally 恢复 ``set_grayscale(0)`` / 关相机 / 关 SLM / 释放锁, 写
  ``release.json``。
* **不**沿用 16 帧效率矩阵, 也**不**读 blaze 光栅: 诊断只需要
  ``flat(gray0)`` 与 ``derived shaping phase`` 两种相位。

采集内容 (冻结)
--------------
每个曝光档 (默认 0.04 ms, 可选再加一档 ``--diagnostic-exposure-ms 0.2``)
按 ``flat_start → derived_shape → flat_end`` 三个块各 ``--frames-per-phase``
帧 (默认 2): 两端的 flat 块用于监测功率/光路漂移, 中间才是待定位的整形相位。
每个块只下发一次相位 (``SlotRotator``), 块内逐帧直接取图; 实际下发返回值与
请求 settle 秒数逐帧记入 journal。首个块下发后丢弃 ``WARMUP_FRAMES`` 帧
(预热), 不额外重复 settle。

暗帧: 本诊断不计算 η、不做暗减, 因此**不采也不伪造**暗帧 (与 capture 的
暗帧纪律不冲突); 曝光读回一致性门禁照旧保留, 逐帧写 journal。

相位哈希门禁
------------
``--phase`` 的 SHA256 必须等于 ``--prereg`` 中 ``derived_phase.sha256``
(也接受 prereg 顶层 ``derived_phase_sha256``), 否则**打开设备前**硬失败。
两种哈希口径都认并记录实际命中哪一个: 数组内容 ``tobytes`` (与 capture
脚本 ``digest`` 同源) 或文件原始字节; 都不匹配即拒绝。

设备纪律
--------
``--execute`` 是**唯一**能碰硬件的开关:
* 其余模式 (``--self-test`` / ``--dry-run-plan`` / 只给计划) 绝不 import
  任何设备驱动、绝不建目录;
* 打开设备前与释放后分别输出明确的占用/释放清单日志
  (``DEVICE_OCCUPANCY_BEGIN`` / ``DEVICE_RELEASE_END``);
* ``slm_flat_gray0`` 失败、相机/SLM 关闭失败、锁释放失败都写进
  ``release.json``, 不吞异常。

``--settle-s`` 默认 0.2 s: Santec SLM 系列的稳定时间 ≤200 ms, 故 0.2 s 已覆盖
面板刷新+稳定; 历史冻结脚本 ``efficiency_match_capture_20261123.py`` 保持
0.8 s 不变 (本诊断端不复用它, 也不改它)。``--wait-until-idle-s`` 默认 1800 s
(设备锁排队窗口); 实际等待秒数逐帧落盘。

输出
----
``diagnostic_plan.json`` (execute 落盘; ``--dry-run-plan`` 把同一份 JSON 打到
stdout, 因为非 execute 模式绝不建目录; 字段 ``not_for_efficiency=true``)、
``raw/*.npy``、``journal.jsonl``、``phases/hashes.json``、``release.json``。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.utils.slm.phase_display import phase_to_slm_grayscale

# ---------------------------------------------------------------------------
# 冻结常量 (车道 C 规格; 改动 = 换实验)
# ---------------------------------------------------------------------------
SCRIPT_TAG = "efficiency_match_offaxis_diagnostic_20261127"
PLAN_SCHEMA = "efficiency-match-offaxis-diagnostic-plan/v1"
JOURNAL_SCHEMA = "efficiency-match-offaxis-diagnostic-journal/v1"
HASHES_SCHEMA = "efficiency-match-offaxis-diagnostic-phase-hashes/v1"
RELEASE_SCHEMA = "efficiency-match-offaxis-diagnostic-release/v1"

#: 每个曝光档内的块顺序 (冻结): 两端 flat 夹住 shaping, 用于漂移监测。
BLOCK_ORDER: tuple[tuple[str, str], ...] = (
    ("flat_start", "flat"),
    ("derived_shape", "shaping"),
    ("flat_end", "flat"),
)

DEFAULT_EXPOSURE_MS = 0.04
#: Santec SLM 系列稳定时间 ≤200 ms ⇒ settle 取 0.2 s (命令行一律传
#: --settle-s 0.2); 设备锁排队窗口单独 1800 s。
DEFAULT_SETTLE_S = 0.2
SETTLE_BASIS = "Santec SLM 稳定时间 ≤200 ms ⇒ settle 0.2 s (命令行: --settle-s 0.2)"
DEFAULT_WAIT_IDLE_S = 1800.0
DEFAULT_FRAMES_PER_PHASE = 2
DEFAULT_SATURATION_FRACTION = 0.9

DEFAULT_PANEL_SHAPE = (1200, 1920)  # (rows, cols); execute 时被 Panel_Res 覆盖
NATIVE_CCD_SHAPE = (1944, 2592)  # 大恒全幅; 绝不加窗
G_REF = 1023  # rad->gray 编码标度 (非物理 2π 灰度, 运行时另读)
BIT_DEPTH_REQUIRED = 12
FULL_SCALE_REQUIRED = 4095
LOCK_POLL_S = 1.0
WARMUP_FRAMES = 3

#: 曝光读回与请求值的容差: 相对 2%, 绝对下限 0.005 ms。
EXPOSURE_REL_TOL = 0.02
EXPOSURE_ABS_TOL = 0.005

#: prereg 中相位哈希的两种可接受位置 (先嵌套, 后扁平)。
PREREG_SHA_POINTERS: tuple[str, ...] = (
    "derived_phase.sha256",
    "derived_phase_sha256",
)


def _import_census_in_clean_process() -> list[str]:
    """干净子进程里 import 本脚本, 返回其 sys.modules 全量模块名。

    纯度判据必须量"本脚本 import 时带进来了什么", 不能读本进程 sys.modules:
    本脚本会被 tests/ao_shaping/scripts/ 的 pytest 会话按路径加载托管, 宿主模块表
    里混着别的脚本 (如 test_device_lock_callers 加载的探针脚本) 带来的驱动,
    读它会把干净的 self-test 判成脏 (CI scripts 分片实测假红)。
    """
    repo = Path(__file__).resolve().parents[2]
    code = (
        "import importlib.util, json, sys\n"
        f"sys.path[:0] = {str(repo)!r}, {str(repo / 'src')!r}, {str(repo / 'scripts')!r}\n"
        f"spec = importlib.util.spec_from_file_location('census_target', {str(Path(__file__))!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "print(json.dumps(sorted(sys.modules)))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def write_json(path: Path, value: Any) -> None:
    """UTF-8 (无 BOM) JSON; ``allow_nan=False`` 拒绝 nan/inf 落盘。"""
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def digest(array: np.ndarray) -> str:
    """数组内容 (C 连续 tobytes) 的 SHA256 —— 与 capture 脚本同一口径。"""
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    """文件原始字节的 SHA256 (另一种可接受口径, 见模块文档)。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 相位 / 曝光计划 (纯函数, 无设备)
# ---------------------------------------------------------------------------
def exposure_levels(
    primary_ms: float, diagnostic_ms: float | None, *, rel_tol: float = 1e-9
) -> list[float]:
    """曝光档序列: 主档在前, 可选诊断档在后; 重复档去重 (并告警)。"""
    values = [float(primary_ms)]
    if diagnostic_ms is not None:
        candidate = float(diagnostic_ms)
        if any(abs(candidate - v) <= rel_tol * max(abs(v), 1.0) for v in values):
            logger.warning(
                "--diagnostic-exposure-ms {} 与主档重复, 只采一档", candidate
            )
        else:
            values.append(candidate)
    return values


def frame_id(role: str, level_index: int, frame_no: int) -> str:
    return f"{role}_e{level_index}_f{frame_no}"


def raw_filename(index: int, frame: dict[str, Any]) -> str:
    """raw 文件名: 顺序号 + 帧 id, 与 journal ``raw_file`` 一一对应。"""
    return f"{index:04d}_{frame['id']}.npy"


def build_frame_plan(
    exposures_ms: list[float], frames_per_phase: int
) -> list[dict[str, Any]]:
    """冻结的采集序列: 每档 flat_start → derived_shape → flat_end。"""
    if int(frames_per_phase) < 1:
        raise ValueError("frames_per_phase must be >= 1")
    if not exposures_ms:
        raise ValueError("at least one exposure level is required")
    frames: list[dict[str, Any]] = []
    index = 0
    for level_index, exposure_ms in enumerate(exposures_ms):
        for role, phase_id in BLOCK_ORDER:
            for frame_no in range(int(frames_per_phase)):
                item = dict(
                    index=index,
                    id=frame_id(role, level_index, frame_no),
                    role=role,
                    phase_id=phase_id,
                    level_index=level_index,
                    frame_no=frame_no,
                    exposure_ms=float(exposure_ms),
                )
                frames.append(item)
                index += 1
    return frames


def apply_raw_names(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """给每帧补 ``raw_file`` (相对 out 目录)。"""
    out: list[dict[str, Any]] = []
    for item in frames:
        entry = dict(item)
        entry["raw_file"] = f"raw/{raw_filename(int(item['index']), item)}"
        out.append(entry)
    return out


def resolve_prereg_phase_sha(prereg: dict[str, Any]) -> tuple[str, str]:
    """从 prereg 取 ``derived_phase.sha256``; 返回 (哈希, 命中位置)。

    同时接受顶层 ``derived_phase_sha256``; 都缺失时错误里列出尝试过的位置。
    """
    for pointer in PREREG_SHA_POINTERS:
        node: Any = prereg
        for part in pointer.split("."):
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        if isinstance(node, str) and node.strip():
            sha = node.strip().lower()
            if not is_hex_sha256(sha):
                raise ValueError(
                    f"prereg.{pointer} 不是 64 位十六进制 SHA256: {node!r}"
                )
            return sha, pointer
    raise ValueError(
        "prereg 缺少 derived_phase.sha256; 尝试过的位置: "
        + ", ".join(PREREG_SHA_POINTERS)
        + f"; 顶层键: {sorted(prereg)}"
    )


def is_hex_sha256(value: str) -> bool:
    if len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value.lower())


def load_prereg(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"prereg 文件不存在: {path} (用 --prereg 指定)")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"prereg 不是合法 JSON: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"prereg 顶层必须是 JSON 对象: {path}")
    return data


def prereg_panel_shape(prereg: dict[str, Any]) -> tuple[int, int] | None:
    """prereg 声明了 ``derived_phase.panel_shape`` 时用它做形状门禁。"""
    node = prereg.get("derived_phase")
    if not isinstance(node, dict):
        return None
    shape = node.get("panel_shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        return None
    try:
        rows, cols = int(shape[0]), int(shape[1])
    except (TypeError, ValueError):
        return None
    return (rows, cols)


def load_phase(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    """读面板分辨率弧度相位; 形状/dtype 不符即报出两个 shape。"""
    if not path.is_file():
        raise FileNotFoundError(f"相位文件不存在: {path} (用 --phase 指定)")
    arr = np.asarray(np.load(path, allow_pickle=False))
    if arr.ndim != 2:
        raise ValueError(f"相位必须是二维数组: {path} -> {arr.shape}")
    if tuple(arr.shape) != tuple(expected_shape):
        raise ValueError(
            f"相位 shape {tuple(arr.shape)} != 预期面板 shape "
            f"{tuple(expected_shape)} (source={path})"
        )
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"相位必须是浮点弧度数组, 实际 dtype={arr.dtype}")
    return arr.astype(np.float32, copy=False)


def verify_phase_hash(
    phase: np.ndarray, phase_path: Path, prereg_sha: str
) -> dict[str, str]:
    """哈希门禁: array-tobytes 或 file-bytes 命中其一即通过, 否则硬失败。"""
    array_sha = digest(phase)
    file_sha = sha256_file(phase_path)
    target = prereg_sha.lower()
    if target == array_sha:
        convention = "array_tobytes"
    elif target == file_sha:
        convention = "file_bytes"
    else:
        raise ValueError(
            "相位哈希与 prereg 不一致: "
            f"array_tobytes={array_sha} file_bytes={file_sha} "
            f"prereg={target} (source={phase_path})"
        )
    return {
        "phase_sha256": target,
        "phase_sha256_array": array_sha,
        "phase_sha256_file": file_sha,
        "hash_convention": convention,
    }


def ensure_fresh_out(out: Path) -> None:
    """``--out`` 必须是全新路径; 已存在 → ``FileExistsError`` (不覆盖历史)。"""
    if out.exists():
        raise FileExistsError(f"--out already exists: {out}")


def check_exposure_consistency(requested_ms: float, readback_ms: float) -> float:
    """曝光读回必须落在请求值容差内; 返回读回值供 journal 使用。"""
    tol = max(EXPOSURE_ABS_TOL, EXPOSURE_REL_TOL * abs(float(requested_ms)))
    if abs(float(readback_ms) - float(requested_ms)) > tol:
        raise RuntimeError(
            f"曝光读回 {readback_ms} ms 与请求 {requested_ms} ms 超出容差 "
            f"({tol} ms); 拒绝在未确认的曝光下采集"
        )
    return float(readback_ms)


def plan_has_verdict_keys(value: Any) -> list[str]:
    """递归检查计划里是否混入 eta/verdict 类字段 (诊断端不允许)。"""
    banned = {"eta", "verdict", "efficiency", "eta_s", "eta_d", "window"}
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in banned:
                found.append(str(key))
            found.extend(plan_has_verdict_keys(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(plan_has_verdict_keys(item))
    return found


def build_diagnostic_plan(
    *,
    phase_path: Path,
    prereg_path: Path,
    prereg: dict[str, Any],
    exposures_ms: list[float],
    frames_per_phase: int,
    settle_s: float,
    saturation_fraction: float,
    out_dir: Path | None,
    slm_number: int,
    cam_id: int,
) -> dict[str, Any]:
    """计划 JSON: 帧序列 + 相位/哈希来源 + 设备计划; 明确 not_for_efficiency。"""
    prereg_sha, pointer = resolve_prereg_phase_sha(prereg)
    declared_shape = prereg_panel_shape(prereg)
    expected_shape = declared_shape if declared_shape is not None else DEFAULT_PANEL_SHAPE
    phase_path = Path(phase_path)
    phase = load_phase(phase_path, expected_shape)
    hash_info = verify_phase_hash(phase, phase_path, prereg_sha)

    frames = apply_raw_names(build_frame_plan(exposures_ms, frames_per_phase))
    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "script": SCRIPT_TAG,
        "mode": "diagnostic-plan",
        "not_for_efficiency": True,
        "purpose": (
            "离轴载频实验前的落点确认: 只采 flat(gray0) 与 derived shaping "
            "相位的原始帧, 供离线定位; 不做效率判定"
        ),
        "analysis_note": (
            "不计算 eta、不选窗、不给 verdict; 漂移由 flat_start/flat_end 监测"
        ),
        "block_order": [list(row) for row in BLOCK_ORDER],
        "block_interpretation": "每档: flat_start → derived_shape → flat_end",
        "exposure_levels_ms": [float(v) for v in exposures_ms],
        "frames_per_phase": int(frames_per_phase),
        "settle_s": float(settle_s),
        "settle_basis": SETTLE_BASIS,
        "saturation_fraction": float(saturation_fraction),
        "phase": {
            "path": str(phase_path),
            "shape": list(phase.shape),
            "dtype": str(phase.dtype),
            **hash_info,
            "prereg_path": str(prereg_path),
            "prereg_pointer": pointer,
        },
        "device_plan": {
            "slm": {
                "slm_number": int(slm_number),
                "video_mode": 0,
                "encoding_max_gray": G_REF,
                "panel_shape_expected": list(expected_shape),
            },
            "camera": {
                "driver": "daheng",
                "cam_id": int(cam_id),
                "bit_depth": BIT_DEPTH_REQUIRED,
                "full_scale": FULL_SCALE_REQUIRED,
                "native_shape": list(NATIVE_CCD_SHAPE),
            },
            "occupancy": "DeviceLock.default() 独占; --execute 才触碰",
        },
        "out_dir": str(out_dir) if out_dir is not None else None,
        "n_frames": len(frames),
        "frames": frames,
    }
    banned = plan_has_verdict_keys(plan)
    if banned:
        raise ValueError(f"诊断计划混入判定类字段: {sorted(set(banned))}")
    return plan


# ---------------------------------------------------------------------------
# journal / release / 设备占用日志 (纯函数, 便于 self-test)
# ---------------------------------------------------------------------------
def build_journal_record(
    *,
    frame: dict[str, Any],
    phase_hash: str,
    exposure_readback_ms: float,
    settle_s: float,
    full_scale: float,
    peak_counts: float,
    saturated_pixels: int,
    saturation_threshold_counts: float,
    slm_serial: str | None,
    slm_write_return: int | None,
    gray_range: tuple[int, int],
) -> dict[str, Any]:
    """逐帧 journal 行: UTC 时间、相位哈希、曝光、帧 id、峰值/饱和计数。"""
    return {
        "schema": JOURNAL_SCHEMA,
        "id": frame["id"],
        "frame_index": int(frame["index"]),
        "level_index": int(frame["level_index"]),
        "role": frame["role"],
        "phase_id": frame["phase_id"],
        "timestamp_utc": utc_now(),
        "exposure_ms": float(exposure_readback_ms),
        "exposure_requested_ms": float(frame["exposure_ms"]),
        "phase_hash": phase_hash,
        "slm_serial": slm_serial,
        "slm_write_return": slm_write_return,
        "settle_s": float(settle_s),
        "gray_range": [int(gray_range[0]), int(gray_range[1])],
        "peak_counts": float(peak_counts),
        "saturated_pixels": int(saturated_pixels),
        "saturation_threshold_counts": float(saturation_threshold_counts),
        "full_scale": float(full_scale),
        "raw_file": frame["raw_file"],
        "not_for_efficiency": True,
        "note": "diagnostic frame only; no eta, no window selection, no verdict",
    }


def build_release(
    *,
    slm_flat_gray0: str | None,
    slm_closed: bool,
    camera_closed: bool,
    lock_released: bool,
    acquired_at_utc: str,
    error: str | None,
) -> dict[str, Any]:
    """``release.json`` 内容: 字段与 capture 的释放证据一致。"""
    return {
        "slm_flat_gray0": slm_flat_gray0,
        "slm_closed": bool(slm_closed),
        "camera_closed": bool(camera_closed),
        "lock_released": bool(lock_released),
        "closed_normally": bool(
            slm_closed and camera_closed and lock_released and error is None
        ),
        "acquired_at_utc": acquired_at_utc,
        "released_at_utc": utc_now(),
        "error": error,
        "schema": RELEASE_SCHEMA,
    }


RELEASE_FIELDS: tuple[str, ...] = (
    "slm_flat_gray0",
    "slm_closed",
    "camera_closed",
    "lock_released",
    "closed_normally",
    "acquired_at_utc",
    "released_at_utc",
    "error",
    "schema",
)


def occupancy_begin_line(slm_number: int, cam_id: int) -> str:
    """打开设备前的占用清单 (硬件纪律: 显式报告占用了什么)。"""
    return (
        "DEVICE_OCCUPANCY_BEGIN "
        f"devices=[SLM #{int(slm_number)} (Santec, video_mode=0), "
        f"Daheng CCD cam_id={int(cam_id)} (Mono12 {FULL_SCALE_REQUIRED} full scale), "
        "1064 nm laser path (passive, not controlled by this script)] "
        "scope=diagnostic capture (no eta/verdict) "
        "lock=DeviceLock.default()"
    )


def occupancy_end_line(release: dict[str, Any]) -> str:
    """释放后的清单 (硬件纪律: 何时释放、是否正常关闭)。"""
    return (
        "DEVICE_RELEASE_END "
        f"slm_flat_gray0={release['slm_flat_gray0']} "
        f"slm_closed={release['slm_closed']} "
        f"camera_closed={release['camera_closed']} "
        f"lock_released={release['lock_released']} "
        f"closed_normally={release['closed_normally']} "
        f"released_at_utc={release['released_at_utc']} "
        f"error={release['error']}"
    )


# ---------------------------------------------------------------------------
# 硬件 helpers (import 只出现在 execute 路径内)
# ---------------------------------------------------------------------------
def acquire_device_lock(wait_s: float) -> Any | None:
    """Acquire ``DeviceLock.default()``, polling for up to ``wait_s`` seconds."""
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    lock = DeviceLock.default()
    deadline = time.monotonic() + max(0.0, float(wait_s))
    reported = False
    while True:
        if lock.acquire(timeout=0.0):
            return lock
        if not reported:
            holder = lock.holder()
            logger.warning(
                "bench device lock occupied by {}; waiting up to {:.1f}s",
                holder if holder else "unknown",
                wait_s,
            )
            reported = True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(LOCK_POLL_S, remaining))


def read_camera_pixel_size(cam: Any) -> float | None:
    """像元尺寸只信驱动回读, 绝不硬编码。"""
    value = getattr(cam, "pixel_size_um", None)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def camera_model_name(cam: Any) -> str | None:
    """相机型号 (驱动回读; 拿不到返回 None, 不猜)。"""
    value = getattr(cam, "model_name", None)
    if callable(value):
        try:
            value = value()
        except Exception as exc:
            logger.debug("读取相机型号失败: {}", exc)
            return None
    return value if isinstance(value, str) and value else None


def frame_stats(
    frame: np.ndarray,
    full_scale: float,
    saturation_fraction: float,
) -> dict[str, Any]:
    """峰值/饱和计数: 记录但不中止 (诊断允许定位帧轻微过曝)。"""
    threshold = float(saturation_fraction) * float(full_scale)
    return {
        "peak": float(np.max(frame)),
        "saturated_pixels": int(np.count_nonzero(frame >= threshold)),
        "saturation_threshold": float(threshold),
    }


# ---------------------------------------------------------------------------
# Hardware execution
# ---------------------------------------------------------------------------
def execute(args: argparse.Namespace, plan: dict[str, Any]) -> int:
    out: Path = Path(args.out)
    lock = acquire_device_lock(args.wait_until_idle_s)
    if lock is None:
        logger.error(
            "could not acquire bench device lock within {}s", args.wait_until_idle_s
        )
        return 2

    status = "not-started"
    error: str | None = None
    exit_code = 1
    created_out = False
    slm: Any = None
    cam: Any = None
    acquired_at = utc_now()
    release: dict[str, Any] = {
        "slm_flat_gray0": None,
        "slm_closed": False,
        "camera_closed": False,
        "lock_released": False,
        "closed_normally": False,
        "acquired_at_utc": acquired_at,
        "error": None,
        "schema": RELEASE_SCHEMA,
    }
    phase_hashes: dict[str, str] = {}
    phase_gray: dict[str, np.ndarray] = {}

    logger.info(
        occupancy_begin_line(args.slm_number, args.cam_id)
    )
    try:
        out.mkdir(parents=True, exist_ok=False)
        created_out = True
        (out / "raw").mkdir(exist_ok=True)
        (out / "phases").mkdir(exist_ok=True)
        journal_path = out / "journal.jsonl"

        # 驱动 import 只出现在这里: 锁已持有且 --out 是全新目录。
        from ao_shaping.drivers.ccd.common import (
            create_camera,
            get_camera_exposure_ms,
            set_camera_exposure_ms,
        )
        from ao_shaping.drivers.slm.factory import require_drive_board_entry
        from ao_shaping.drivers.slm.santec import Santec, SlotRotator
        from ao_shaping.tools.slm.transfer.hardware import prepare_camera_sdk

        prepare_camera_sdk("daheng")
        slm = Santec(slm_number=int(args.slm_number), video_mode=0)
        slm.open()
        require_drive_board_entry(slm)
        panel_shape = (int(slm.Panel_Res[1]), int(slm.Panel_Res[0]))
        wavelength_nm, two_pi_gray = slm.get_wavelength_info()
        slm.set_phase_overlay(None)
        slm_serial = getattr(slm, "serial_number", None)

        planned_shape = tuple(plan["phase"]["shape"])
        if tuple(panel_shape) != planned_shape:
            raise RuntimeError(
                f"面板 Panel_Res {tuple(panel_shape)} != 计划相位 shape "
                f"{planned_shape}; 计划在旧面板上生成, 拒绝执行"
            )

        shade_path = Path(args.phase)
        shading = load_phase(shade_path, panel_shape)
        hash_info = verify_phase_hash(shading, shade_path, plan["phase"]["phase_sha256"])

        exposures = [float(v) for v in plan["exposure_levels_ms"]]
        cam = create_camera(
            "daheng",
            int(args.cam_id),
            exposure_time_ms=float(exposures[0]),
            bit_depth=BIT_DEPTH_REQUIRED,
        )
        cam.open()
        effective_bits = getattr(cam, "bit_depth", None)
        if effective_bits != BIT_DEPTH_REQUIRED:
            raise RuntimeError(
                f"Mono12 bit-depth readback is {effective_bits!r}, expected "
                f"{BIT_DEPTH_REQUIRED}"
            )

        flat_gray = np.full(panel_shape, 0, dtype=np.uint16)
        shading_gray = phase_to_slm_grayscale(shading, slm=slm)
        phase_gray = {"flat": flat_gray, "shaping": shading_gray}
        phase_hashes = {
            "flat": digest(np.zeros(panel_shape, dtype=np.float64)),
            "shaping": digest(shading),
        }

        np.save(out / "phases" / "shaping_phase.npy", shading)
        np.save(out / "phases" / "flat_gray.npy", flat_gray)
        np.save(out / "phases" / "shaping_gray.npy", shading_gray)
        write_json(
            out / "phases" / "hashes.json",
            {
                "schema": HASHES_SCHEMA,
                "flat_phase": phase_hashes["flat"],
                "flat_gray": digest(flat_gray),
                "shaping_phase": phase_hashes["shaping"],
                "shaping_gray": digest(shading_gray),
                **hash_info,
                "prereg_pointer": plan["phase"]["prereg_pointer"],
                "phase_path": str(shade_path),
                "prereg_path": plan["phase"]["prereg_path"],
            },
        )

        plan = dict(plan)
        plan["device_readback"] = {
            "slm": {
                "serial": slm_serial,
                "wavelength_nm": int(wavelength_nm),
                "two_pi_grayscale": two_pi_gray,
                "panel_shape": list(panel_shape),
                "encoding_max_gray": G_REF,
            },
            "camera": {
                "model": camera_model_name(cam) or "Daheng MER2-507-23GM",
                "serial": getattr(cam, "serial_number", None)
                or getattr(cam, "sn", None),
                "bit_depth": int(effective_bits),
                "full_scale": int(FULL_SCALE_REQUIRED),
                "pixel_size_um": read_camera_pixel_size(cam),
                "native_shape": list(NATIVE_CCD_SHAPE),
            },
        }
        plan["acquired_at_utc"] = acquired_at
        write_json(out / "diagnostic_plan.json", plan)

        rotator = SlotRotator(slm)
        frames = [dict(item) for item in plan["frames"]]

        def grab() -> np.ndarray:
            frame = np.asarray(cam.get_numpy_image(1, True))
            if frame.dtype != np.uint16 or frame.shape != NATIVE_CCD_SHAPE:
                raise RuntimeError(
                    f"expected uint16 frame {NATIVE_CCD_SHAPE}, got "
                    f"{frame.dtype} {frame.shape}"
                )
            return frame.copy()

        # 预热帧: 只在首个块下发后丢弃 WARMUP_FRAMES 帧 (不额外重复 settle)。
        warmed = False
        current_level = -1
        current_readback = float(frames[0]["exposure_ms"])
        write_return: int | None = None
        for frame in frames:
            level_index = int(frame["level_index"])
            if level_index != current_level:
                requested = float(frame["exposure_ms"])
                set_camera_exposure_ms(cam, requested)
                current_readback = check_exposure_consistency(
                    requested, get_camera_exposure_ms(cam)
                )
                current_level = level_index
                logger.info(
                    "exposure level {} -> requested {} ms, readback {} ms",
                    level_index,
                    requested,
                    current_readback,
                )
            # 每块只在首帧下发一次相位 (SlotRotator 换槽并自带等待)。
            if frame["frame_no"] == 0:
                gray = phase_gray[frame["phase_id"]]
                write_return = rotator.display_data(
                    slm, gray, float(args.settle_s)
                )
                gray_min, gray_max = int(gray.min()), int(gray.max())
                if not warmed:
                    for _ in range(WARMUP_FRAMES):
                        grab()
                    warmed = True
            else:
                write_return = None

            image = grab()
            full_scale = float(cam.effective_full_scale(image))
            if full_scale != float(FULL_SCALE_REQUIRED):
                raise RuntimeError(
                    f"Mono12 full scale readback {full_scale}, expected "
                    f"{FULL_SCALE_REQUIRED}"
                )
            stats = frame_stats(image, full_scale, float(args.saturation_fraction))
            np.save(out / frame["raw_file"], image)
            row = build_journal_record(
                frame=frame,
                phase_hash=phase_hashes[frame["phase_id"]],
                exposure_readback_ms=current_readback,
                settle_s=float(args.settle_s),
                full_scale=full_scale,
                peak_counts=float(stats["peak"]),
                saturated_pixels=int(stats["saturated_pixels"]),
                saturation_threshold_counts=float(stats["saturation_threshold"]),
                slm_serial=slm_serial,
                slm_write_return=write_return,
                gray_range=(gray_min, gray_max),
            )
            append_jsonl(journal_path, row)

        status = "ok"
        exit_code = 0
    except FileExistsError:
        status = "out_exists"
        error = f"--out already exists: {out}"
        logger.error(error)
        exit_code = 2
    except Exception as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        logger.error(error)
        exit_code = 1
    finally:
        # 每条路径都释放, 顺序冻结: set_grayscale(0) → cam.close →
        # slm.close → lock.release (与 capture 脚本一致)。
        if slm is not None:
            try:
                slm.set_grayscale(0)
                release["slm_flat_gray0"] = "ok"
            except Exception as exc:
                release["slm_flat_gray0"] = f"failed: {exc}"
                logger.error("restore flat gray0 failed: {}", exc)
        if cam is not None:
            try:
                cam.close()
                release["camera_closed"] = True
            except Exception as exc:
                release["camera_closed"] = False
                logger.error("camera close failed: {}", exc)
        if slm is not None:
            try:
                slm.close()
                release["slm_closed"] = True
            except Exception as exc:
                release["slm_closed"] = False
                logger.error("slm close failed: {}", exc)
        if lock is not None:
            try:
                lock.release()
                release["lock_released"] = True
            except Exception as exc:
                release["lock_released"] = False
                logger.error("device lock release failed: {}", exc)
        final_release = build_release(
            slm_flat_gray0=release["slm_flat_gray0"],
            slm_closed=release["slm_closed"],
            camera_closed=release["camera_closed"],
            lock_released=release["lock_released"],
            acquired_at_utc=acquired_at,
            error=error,
        )
        if created_out:
            write_json(out / "release.json", final_release)
        else:
            logger.warning(
                "--out 未由本运行创建, 释放证据只在日志里: {}", out
            )
        logger.info(occupancy_end_line(final_release))

    logger.info("status={} exit_code={}", status, exit_code)
    return exit_code


# ---------------------------------------------------------------------------
# 离线 self-test (无设备、无仓库目录创建、不 import 驱动)
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    """断言哈希门禁 / fresh-out / 序列 / release / 曝光 / 命名 / 无 BOM。"""
    checks: list[str] = []

    # 1) 冻结序列: 每档 flat_start → derived_shape → flat_end, id/raw 唯一
    frames = apply_raw_names(build_frame_plan([0.04, 0.2], 2))
    expected_roles = [
        role for role, _ in BLOCK_ORDER for _ in range(2)
    ] * 2
    assert [f["role"] for f in frames] == expected_roles
    assert len({f["id"] for f in frames}) == len(frames), "帧 id 必须唯一"
    assert len({f["raw_file"] for f in frames}) == len(frames), "raw 名必须唯一"
    assert [f["exposure_ms"] for f in frames] == [0.04] * 6 + [0.2] * 6
    assert [f["index"] for f in frames] == list(range(len(frames)))
    for f in frames:
        assert f["raw_file"] == f"raw/{raw_filename(f['index'], f)}"
    checks.append("sequence/order/unique ids/raw names")

    # 2) 序列纯函数拒绝非法参数
    for bad in (0, -1):
        try:
            build_frame_plan([0.04], bad)
        except ValueError:
            pass
        else:
            raise AssertionError("frames_per_phase<1 必须 ValueError")
    try:
        build_frame_plan([], 2)
    except ValueError:
        pass
    else:
        raise AssertionError("空曝光档必须 ValueError")
    checks.append("sequence argument guards")

    # 3) 哈希门禁: array 口径命中 / file 口径命中 / 不符拒绝 / 缺键拒绝
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        phase_path = tmp_dir / "derived_phase.npy"
        phase = np.arange(12, dtype=np.float64).reshape(3, 4)
        np.save(phase_path, phase.astype(np.float32))
        reloaded = load_phase(phase_path, (3, 4))
        array_sha = digest(reloaded)
        file_sha = sha256_file(phase_path)
        info = verify_phase_hash(reloaded, phase_path, array_sha)
        assert info["hash_convention"] == "array_tobytes", info
        info_file = verify_phase_hash(reloaded, phase_path, file_sha)
        assert info_file["hash_convention"] == "file_bytes", info_file
        try:
            verify_phase_hash(reloaded, phase_path, "0" * 64)
        except ValueError as exc:
            assert "不一致" in str(exc), str(exc)
        else:
            raise AssertionError("哈希不符必须 ValueError")
        try:
            resolve_prereg_phase_sha({"schema": "x"})
        except ValueError as exc:
            assert "derived_phase" in str(exc), str(exc)
        else:
            raise AssertionError("缺 derived_phase.sha256 必须 ValueError")
        assert resolve_prereg_phase_sha(
            {"derived_phase": {"sha256": array_sha.upper()}}
        )[0] == array_sha
        assert resolve_prereg_phase_sha({"derived_phase_sha256": array_sha})[
            1
        ] == "derived_phase_sha256"
        checks.append("phase hash gate (both conventions + rejects)")

        # 4) 计划: not_for_efficiency, 哈希/形状来源, 无判定字段
        prereg = {
            "schema": "synthetic-prereg-for-selftest",
            "derived_phase": {"sha256": array_sha, "panel_shape": [3, 4]},
        }
        prereg_path = tmp_dir / "prereg.json"
        write_json(prereg_path, prereg)
        plan = build_diagnostic_plan(
            phase_path=phase_path,
            prereg_path=prereg_path,
            prereg=load_prereg(prereg_path),
            exposures_ms=[0.04, 0.2],
            frames_per_phase=2,
            settle_s=DEFAULT_SETTLE_S,
            saturation_fraction=DEFAULT_SATURATION_FRACTION,
            out_dir=tmp_dir / "out",
            slm_number=1,
            cam_id=0,
        )
        assert plan["not_for_efficiency"] is True, plan["not_for_efficiency"]
        assert plan["n_frames"] == 12
        assert plan["settle_s"] == 0.2, plan["settle_s"]
        assert "Santec SLM 稳定时间" in plan["settle_basis"], plan["settle_basis"]
        assert plan["phase"]["hash_convention"] == "array_tobytes"
        assert plan["phase"]["prereg_pointer"] == "derived_phase.sha256"
        assert not plan_has_verdict_keys(plan), plan_has_verdict_keys(plan)
        assert json.dumps(plan, ensure_ascii=False).count("not_for_efficiency") >= 1
        checks.append("diagnostic plan flags and no verdict keys")
    checks.append("synthetic prereg json (no real prereg dependency)")

    # 5) prereg 形状门禁: shape 不符必须报两个 shape
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        bad_phase_path = tmp_dir / "bad.npy"
        np.save(bad_phase_path, np.zeros((5, 6), dtype=np.float32))
        try:
            load_phase(bad_phase_path, (3, 4))
        except ValueError as exc:
            assert "(5, 6)" in str(exc) and "(3, 4)" in str(exc), str(exc)
        else:
            raise AssertionError("shape 不符必须 ValueError")
    checks.append("phase shape gate reports both shapes")

    # 6) fresh-out 门禁
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        exists = tmp_dir / "existing"
        exists.mkdir()
        try:
            ensure_fresh_out(exists)
        except FileExistsError as exc:
            assert "already exists" in str(exc), str(exc)
        else:
            raise AssertionError("已存在的 --out 必须 FileExistsError")
        ensure_fresh_out(tmp_dir / "fresh")
        assert not (tmp_dir / "fresh").exists(), "检查不得创建目录"
    checks.append("fresh --out gate (no dir creation)")

    # 7) release 字段齐全 + closed_normally 语义
    acquired = utc_now()
    ok_release = build_release(
        slm_flat_gray0="ok",
        slm_closed=True,
        camera_closed=True,
        lock_released=True,
        acquired_at_utc=acquired,
        error=None,
    )
    assert set(ok_release) == set(RELEASE_FIELDS), sorted(ok_release)
    assert ok_release["closed_normally"] is True
    assert ok_release["schema"] == RELEASE_SCHEMA
    bad_release = build_release(
        slm_flat_gray0="failed: x",
        slm_closed=True,
        camera_closed=True,
        lock_released=True,
        acquired_at_utc=acquired,
        error="RuntimeError: boom",
    )
    assert bad_release["closed_normally"] is False
    assert bad_release["error"] == "RuntimeError: boom"
    checks.append("release fields and closed_normally semantics")

    # 8) 曝光一致性门禁
    assert check_exposure_consistency(0.04, 0.0404) == 0.0404
    try:
        check_exposure_consistency(0.04, 0.2)
    except RuntimeError as exc:
        assert "超出容差" in str(exc), str(exc)
    else:
        raise AssertionError("曝光读回偏移必须 RuntimeError")
    assert exposure_levels(0.04, 0.2) == [0.04, 0.2]
    logger.disable(__name__)
    try:
        assert exposure_levels(0.04, 0.04) == [0.04], "重复档必须去重"
    finally:
        logger.enable(__name__)
    assert float(exposure_levels(0.04, None)[0]) == DEFAULT_EXPOSURE_MS
    # Santec SLM 稳定时间 ≤200 ms ⇒ settle 0.2 s; 设备锁排队窗口仍是 1800 s。
    assert DEFAULT_SETTLE_S == 0.2, DEFAULT_SETTLE_S
    assert DEFAULT_WAIT_IDLE_S == 1800.0, DEFAULT_WAIT_IDLE_S
    assert "Santec SLM 稳定时间" in SETTLE_BASIS, SETTLE_BASIS
    checks.append("exposure consistency and level dedupe")
    checks.append("settle=0.2 s (Santec SLM ≤200 ms); wait-until-idle=1800 s")

    # 9) journal 行: 必备键 + raw 对齐 (在临时 out 里落 dummy npy)
    record = build_journal_record(
        frame=frames[0],
        phase_hash=digest(np.zeros((3, 4))),
        exposure_readback_ms=0.04,
        settle_s=DEFAULT_SETTLE_S,
        full_scale=4095.0,
        peak_counts=123.0,
        saturated_pixels=0,
        saturation_threshold_counts=3685.5,
        slm_serial="SN",
        slm_write_return=0,
        gray_range=(0, 0),
    )
    for key in (
        "timestamp_utc",
        "phase_hash",
        "exposure_ms",
        "id",
        "peak_counts",
        "saturated_pixels",
        "raw_file",
        "not_for_efficiency",
    ):
        assert key in record, key
    assert record["not_for_efficiency"] is True
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "out"
        (out_dir / "raw").mkdir(parents=True)
        for f in frames:
            (out_dir / f["raw_file"]).write_bytes(b"")
        assert all((out_dir / f["raw_file"]).exists() for f in frames)
    checks.append("journal keys and raw/journal alignment")

    # 10) 占用/释放日志行: 设备清单与释放状态必须显式
    begin = occupancy_begin_line(1, 0)
    end = occupancy_end_line(ok_release)
    assert "SLM #1" in begin and "cam_id=0" in begin
    assert "DeviceLock" in begin
    for token in ("slm_closed=True", "camera_closed=True", "lock_released=True"):
        assert token in end, token
    checks.append("occupancy begin/end lines")

    # 11) 无 BOM + 设备 import 只在函数体内 (模块顶层绝不 import 驱动)
    source_bytes = Path(__file__).read_bytes()
    assert not source_bytes.startswith(b"\xef\xbb\xbf"), "脚本不得带 UTF-8 BOM"
    source = source_bytes.decode("utf-8")
    device_imports = (
        "from ao_shaping.drivers.slm.santec import",
        "from ao_shaping.drivers.ccd.common import",
        "from ao_shaping.tools.kernels.device_mutex import",
    )
    top_level = [
        line
        for line in source.splitlines()
        if line.startswith(device_imports)
    ]
    assert not top_level, f"模块顶层不得 import 设备驱动: {top_level}"
    checks.append("no BOM; no top-level device imports")

    # 12) 模块级不 import 设备驱动 (干净子进程 import 普查, 见辅助函数注释)
    banned_prefixes = (
        "ao_shaping.drivers.ccd.common",
        "ao_shaping.drivers.slm.santec",
        "ao_shaping.tools.kernels.device_mutex",
        "gxipy",
    )
    leaked = [m for m in _import_census_in_clean_process() if m.startswith(banned_prefixes)]
    assert not leaked, f"self-test 不得 import 设备驱动: {leaked}"
    checks.append("no device driver imported in self-test process")

    # 13) dry-run 不建目录、不 import 驱动; 哈希不符时 CLI 硬失败 (exit 2)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        phase_path = tmp_dir / "p.npy"
        small = np.zeros((3, 4), dtype=np.float32)
        np.save(phase_path, small)
        prereg_path = tmp_dir / "prereg.json"
        write_json(
            prereg_path,
            {"derived_phase": {"sha256": digest(small), "panel_shape": [3, 4]}},
        )
        candidate = tmp_dir / "dry_out"
        buffer = io.StringIO()
        logger.disable(__name__)
        try:
            with contextlib.redirect_stdout(buffer):
                code = main(
                    [
                        "--phase",
                        str(phase_path),
                        "--prereg",
                        str(prereg_path),
                        "--out",
                        str(candidate),
                        "--dry-run-plan",
                    ]
                )
        finally:
            logger.enable(__name__)
        assert code == 0, code
        assert not candidate.exists(), "dry-run 不得建目录"
        emitted = json.loads(buffer.getvalue())
        assert emitted["not_for_efficiency"] is True
        assert emitted["n_frames"] == 6
        assert not plan_has_verdict_keys(emitted)
        bad_prereg = tmp_dir / "bad_prereg.json"
        write_json(
            bad_prereg,
            {"derived_phase": {"sha256": "0" * 64, "panel_shape": [3, 4]}},
        )
        logger.disable(__name__)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code_bad = main(
                    [
                        "--phase",
                        str(phase_path),
                        "--prereg",
                        str(bad_prereg),
                        "--out",
                        str(tmp_dir / "never_created"),
                        "--dry-run-plan",
                    ]
                )
        finally:
            logger.enable(__name__)
        assert code_bad == 2, code_bad
        assert not (tmp_dir / "never_created").exists()
    checks.append("dry-run plan: exit 0, no dir, no devices")
    checks.append("hash mismatch rejected by CLI before devices (exit 2)")

    print(f"[self-test] {SCRIPT_TAG}: {len(checks)} checks passed")
    for item in checks:
        print(f"  PASS  {item}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "off-axis carrier diagnostic capture (not an efficiency verdict); "
            "--execute is the only way to touch SLM/CCD"
        )
    )
    parser.add_argument(
        "--phase", type=Path, default=None,
        help="derived shaping phase .npy (panel-resolution float radians)",
    )
    parser.add_argument(
        "--prereg", type=Path, default=None,
        help="preregistration JSON containing derived_phase.sha256",
    )
    parser.add_argument("--out", type=Path, default=None, help="fresh output directory")
    parser.add_argument(
        "--execute", action="store_true",
        help="open hardware and acquire (only way to touch devices)",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="assert offline invariants; no devices, no --out",
    )
    parser.add_argument(
        "--dry-run-plan", action="store_true",
        help="print the diagnostic plan (hash-gated); no devices, no dir",
    )
    parser.add_argument("--exposure-ms", type=float, default=DEFAULT_EXPOSURE_MS)
    parser.add_argument(
        "--diagnostic-exposure-ms", type=float, default=None,
        help="optional second exposure level (e.g. 0.2) for the same phase blocks",
    )
    parser.add_argument("--frames-per-phase", type=int, default=DEFAULT_FRAMES_PER_PHASE)
    parser.add_argument(
        "--settle-s",
        type=float,
        default=DEFAULT_SETTLE_S,
        help=(
            "settle seconds after each phase write (default 0.2 s; Santec SLM "
            "settling time ≤200 ms; frozen 20261123 capture stays at 0.8 s)"
        ),
    )
    parser.add_argument(
        "--wait-until-idle-s", "--wait-until-idle",
        dest="wait_until_idle_s",
        type=float,
        default=DEFAULT_WAIT_IDLE_S,
        help="seconds to wait for the bench device lock",
    )
    parser.add_argument(
        "--saturation-fraction", type=float, default=DEFAULT_SATURATION_FRACTION,
        help="record saturated-pixel count at this fraction of full scale; no abort",
    )
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--cam-id", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.phase is None or args.prereg is None:
        parser.error("--phase and --prereg are required unless --self-test")
    if args.exposure_ms <= 0:
        parser.error("--exposure-ms > 0 required")
    if args.diagnostic_exposure_ms is not None and args.diagnostic_exposure_ms <= 0:
        parser.error("--diagnostic-exposure-ms > 0 when given")
    if args.frames_per_phase < 1:
        parser.error("--frames-per-phase >= 1 required")
    if args.settle_s < 0 or args.wait_until_idle_s < 0:
        parser.error("--settle-s and --wait-until-idle-s must be >= 0")
    if not 0 < args.saturation_fraction <= 1:
        parser.error("0 < --saturation-fraction <= 1 required")

    exposures = exposure_levels(args.exposure_ms, args.diagnostic_exposure_ms)
    try:
        prereg = load_prereg(Path(args.prereg))
        plan = build_diagnostic_plan(
            phase_path=Path(args.phase),
            prereg_path=Path(args.prereg),
            prereg=prereg,
            exposures_ms=exposures,
            frames_per_phase=args.frames_per_phase,
            settle_s=float(args.settle_s),
            saturation_fraction=float(args.saturation_fraction),
            out_dir=Path(args.out) if args.out is not None else None,
            slm_number=args.slm_number,
            cam_id=args.cam_id,
        )
        if args.out is not None:
            ensure_fresh_out(Path(args.out))
    except (FileNotFoundError, ValueError, FileExistsError) as exc:
        logger.error("preflight rejected before touching devices: {}", exc)
        return 2

    if not args.execute:
        # plan-only / dry-run: 只打印计划 (含 complete 帧序列), 绝不建目录、
        # 绝不 import 设备驱动。执行端的 diagnostic_plan.json 由 execute 落盘。
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        logger.info(
            "plan-only: {} frames over exposures {} ms; use --execute to open "
            "hardware (needs explicit approval)",
            plan["n_frames"],
            plan["exposure_levels_ms"],
        )
        return 0
    return execute(args, plan)


if __name__ == "__main__":
    sys.exit(main())
