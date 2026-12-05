#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""issue #247 面板态/同 gray 复测 + issue #238 串扰核探针采集。

对应 ``docs/dev/issue_validity_verdict_20261127.md`` §6.2 / §6.3：

P. ``panel_routing_reprobe`` —— #247：只读面板态 dump + SDK 符号存在性探测 +
   同一 ramp_x gray（SHA-256 与 S1 ``grating_x`` 相同）在两条显示路径下重复采集：
   ``display_data``（slot 0）与 ``_write_memory(slot 1) + _display_memory(slot 1)``。
   用于判定轴路由/缩放是否随显示路径或面板态变化且可复现。
X. ``crosstalk_probe`` —— #238：flat 参考 + 稀疏单像元 π 凸起 + 3×3 块 π 凸起，
   同一 grid 位置；串扰耦合比离线对照仿真得出，本脚本只采帧、不在线判耦合。

口径（禁止重写公式，全部复用冻结源）
-----------------------------------
* 灰度 wrap 唯一入口：``issue247_geometry_capture_20261120.phase_to_gray``；2π 灰度
  标度取统一采集脚本 ``_two_pi_gray_scale()``（S1 flat 冻结值）。
* ramp_x gray 复用统一采集脚本 ``_probe_gray("ramp_x")``，与 §4.1 C 字节相同。
* 无信号/饱和门：复用统一采集脚本 ``_gate_frame``（S1 同源阈值）。
* 设备打开 / 释放 / 台面锁 / 位深 / 满量程：复用统一采集脚本同一契约。

fail-closed
-----------
饱和 / 平场无信号 / 帧形状不符 / 灰度完整性校验失败时该 stage 非 ok，缺失值写
``null``，绝不用重复帧冒充测量值。单像元 / 3×3 块探针允许弱信号（预期内），只记录
门控结果、不因此判 stage 失败。

退出码：0 = 全部所选 stage ok；1 = 任一 stage 非 ok；2 = 等不到台面锁。
默认 dry-run 只打印 plan，不触碰硬件。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name!r} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_UNIFIED = _load_module(
    "_capture_missing_unified",
    Path(__file__).resolve().with_name("capture_missing_data_unified_20261127.py"),
)

BIT_DEPTH_REQUIRED: int = _UNIFIED.BIT_DEPTH_REQUIRED
DEFAULT_PANEL_SHAPE: tuple[int, int] = _UNIFIED.DEFAULT_PANEL_SHAPE
EXIT_ERROR: int = _UNIFIED.EXIT_ERROR
EXIT_NO_LOCK: int = _UNIFIED.EXIT_NO_LOCK
EXIT_OK: int = _UNIFIED.EXIT_OK
FULL_SCALE_REQUIRED: float = _UNIFIED.FULL_SCALE_REQUIRED
NATIVE_CCD_SHAPE: tuple[int, int] = _UNIFIED.NATIVE_CCD_SHAPE
acquire_device_lock = _UNIFIED.acquire_device_lock
digest = _UNIFIED.digest
flat_phase = _UNIFIED.flat_phase
phase_to_gray = _UNIFIED.phase_to_gray
stage_a_panel_state = _UNIFIED.stage_a_panel_state
write_json = _UNIFIED.write_json
_capture_frame = _UNIFIED._capture_frame
_flat_gray = _UNIFIED._flat_gray
_gate_frame = _UNIFIED._gate_frame
_jsonable = _UNIFIED._jsonable
_open_devices = _UNIFIED._open_devices
_probe_gray = _UNIFIED._probe_gray
_save_frame = _UNIFIED._save_frame
_two_pi_gray_scale = _UNIFIED._two_pi_gray_scale

PLAN_SCHEMA = "issue247-238-probes-plan/v1"
SUMMARY_SCHEMA = "issue247-238-probes-summary/v1"
RELEASED_SCHEMA = "unified-missing-data-capture-released/v1"

#: 采集前的面板双读门（``scripts/slm/panel_double_read_gate_20261204.py``）。
#: 默认**常开**：判据 = 同一次 open 会话内连续两次只读面板态都 ``ok`` 且
#: ``addressing_fingerprint`` 逐位等于冻结基线（2026-11-28 基线）。
#: 不提供关闭开关 —— 门是预注册判据，不是可调阈值。
PANEL_GATE_SCRIPT = "panel_double_read_gate_20261204.py"
PANEL_GATE_BASELINE = (
    "c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152"
)
PANEL_GATE_NAME = "panel_gate.json"

STAGE_ORDER: tuple[str, ...] = ("P", "X")
STAGE_LABELS: dict[str, str] = {
    "P": "panel_routing_reprobe",
    "X": "crosstalk_probe",
}

#: P：同一 gray 的显示路径序列（标签稳定，供离线对照）。
P_SEQUENCE: tuple[str, ...] = (
    "display_data_slot0",
    "display_data_slot0",
    "display_data_slot0",
    "write_slot1_display_memory",
    "display_data_slot0_restore",
)
P_MEMORY_SLOT: int = 1

#: P：只探测符号存在性（GetProcAddress），绝不调用未知签名函数。
SDK_SYMBOL_CANDIDATES: tuple[str, ...] = (
    "SLM_Ctrl_ReadVI",
    "SLM_Ctrl_ReadT",
    "SLM_Ctrl_ReadSU",
    "SLM_Ctrl_ReadPanelInfo",
    "SLM_Ctrl_ReadRotation",
    "SLM_Ctrl_ReadAddressing",
    "SLM_Ctrl_ReadDisplayMode",
    "SLM_Disp_Data",
    "SLM_Disp_Memory",
    "SLM_Disp_WriteMemory",
    "SLM_Disp_ReadMemory",
    "SLM_Disp_GetInfo",
)

#: X：稀疏 grid（面板行列索引），单像元与 3×3 块共用同一批中心。
X_GRID_ROWS: tuple[int, ...] = (300, 600, 900)
X_GRID_COLS: tuple[int, ...] = (480, 960, 1440)
X_PROBE_NAMES: tuple[str, ...] = ("flat", "single_pi", "block3_pi")


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #


def _journal(journal: Any, event: str, **data: Any) -> None:
    if journal is None:
        return
    _UNIFIED._journal(journal, event, **data)


def _utcnow() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _status_from_gates(gates: list[dict[str, Any]], require_signal: bool = True) -> str:
    """门控优先级固定：饱和 > 无信号。弱信号探针用 require_signal=False。"""
    if any(g["saturated"] for g in gates):
        return "saturated"
    if require_signal and any(not g["has_signal"] for g in gates):
        return "no_signal"
    return "ok"


def x_probe_gray(name: str, shape: tuple[int, int] = DEFAULT_PANEL_SHAPE) -> np.ndarray:
    """X 探针 uint16 灰度：flat / 稀疏单像元 π / 3×3 块 π（经唯一 wrap 点）。"""
    scale = _two_pi_gray_scale()
    if name == "flat":
        return _flat_gray(shape)
    if name not in ("single_pi", "block3_pi"):
        raise ValueError(f"未知 X 探针: {name!r}")
    bump = np.zeros(shape, dtype=np.float64)
    for row in X_GRID_ROWS:
        for col in X_GRID_COLS:
            if name == "single_pi":
                bump[row, col] = np.pi
            else:
                bump[row - 1 : row + 2, col - 1 : col + 2] = np.pi
    return phase_to_gray(flat_phase(shape) + bump, scale)


def _p_display(slm: Any, label: str, gray: np.ndarray) -> dict[str, Any]:
    """执行一条 P 显示路径；返回实际动作与 SDK 错误（不抛给采集循环）。"""
    if label.startswith("display_data_slot0"):
        slm.display_data(gray)
        return {"action": "display_data", "slot": 0, "error": None}
    if label == "write_slot1_display_memory":
        write_fn = getattr(slm, "_write_memory", None)
        disp_fn = getattr(slm, "_display_memory", None)
        if not callable(write_fn) or not callable(disp_fn):
            return {
                "action": "write_slot1_display_memory",
                "slot": P_MEMORY_SLOT,
                "error": "driver memory path not available",
            }
        try:
            write_fn(P_MEMORY_SLOT, gray)
            disp_fn(P_MEMORY_SLOT)
            return {
                "action": "write_slot1_display_memory",
                "slot": P_MEMORY_SLOT,
                "error": None,
            }
        except Exception as exc:  # SDK 错误必须记录，不得冒充已显示
            return {
                "action": "write_slot1_display_memory",
                "slot": P_MEMORY_SLOT,
                "error": f"{type(exc).__name__}: {exc}",
            }
    raise ValueError(f"未知 P 显示路径: {label!r}")


def _read_displayed_memory(slm: Any) -> Any:
    fn = getattr(slm, "get_displayed_memory_number", None)
    if not callable(fn):
        return None
    try:
        return _jsonable(fn())
    except Exception:
        return None


def _sdk_symbol_presence(slm: Any) -> dict[str, bool]:
    """只解析符号地址，不调用；用于记录面板旋转/寻址态读取入口是否存在。"""
    lib = getattr(slm, "_slm", None)
    presence: dict[str, bool] = {}
    for name in SDK_SYMBOL_CANDIDATES:
        if lib is None:
            presence[name] = False
            continue
        try:
            getattr(lib, name)
            presence[name] = True
        except Exception:
            presence[name] = False
    return presence


# --------------------------------------------------------------------------- #
# Stage P —— #247 面板态 + 同 gray 复测
# --------------------------------------------------------------------------- #


def stage_p_panel_routing(
    slm: Any,
    cam: Any,
    out: Path,
    journal: Any,
    settle_s: float,
    full_scale: float,
    exposure_actual: float,
    frames: int,
    common: dict[str, Any],
) -> dict[str, Any]:
    """同一 ramp_x gray 在两条显示路径下重复采集，记录轴路由原始帧。"""
    stage_dir = out / "stage_p_panel_routing"
    raw_dir = stage_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 只读面板态（复用统一脚本 stage A，不写 panel、不改判据）。
    panel_state = stage_a_panel_state(slm, out, journal, common)
    symbols = _sdk_symbol_presence(slm)

    gray = _probe_gray("ramp_x", DEFAULT_PANEL_SHAPE)
    gray_sha = digest(gray)

    entries: list[dict[str, Any]] = []
    all_gates: list[dict[str, Any]] = []
    for index, label in enumerate(P_SEQUENCE):
        action = _p_display(slm, label, gray)
        displayed_memory = _read_displayed_memory(slm)
        frames_record: list[dict[str, Any]] = []
        if action["error"] is None:
            for frame_index in range(int(frames)):
                frame = _capture_frame(cam, settle_s)
                gate = _gate_frame(frame, full_scale)
                all_gates.append(gate)
                file_name = _save_frame(
                    raw_dir, f"{index:02d}_{label}_{frame_index:02d}.npy", frame
                )
                frames_record.append({"file": file_name, "gate": gate})
        entries.append(
            {
                "index": index,
                "label": label,
                "action": action,
                "displayed_memory_number": displayed_memory,
                "frames": frames_record,
            }
        )

    status = _status_from_gates(all_gates, require_signal=True)
    record: dict[str, Any] = {
        "stage": "P",
        "name": STAGE_LABELS["P"],
        "blocking_issues": ["#247"],
        "status": status,
        "error": None if status == "ok" else f"stage P status={status}",
        "exposure_ms_actual": exposure_actual,
        "ramp_x_gray_sha256": gray_sha,
        "panel_shape_rows_cols": list(common.get("panel_shape", DEFAULT_PANEL_SHAPE)),
        "sdk_symbol_presence": symbols,
        "panel_state_stage": panel_state.get("status"),
        "sequence": entries,
        "note": (
            "同一 ramp_x gray 在 display_data(slot 0) 与 write+display memory(slot 1) "
            "两条路径下重复采集；轴路由 / pitch 离线重算，不在线改判 #247 判据。"
            "SDK 符号只探测存在性，未调用未知签名函数。"
        ),
    }
    write_json(stage_dir / "routing_meta.json", record)
    _journal(journal, "stage_p_panel_routing", status=status,
             entries=len(entries), gray_sha256=gray_sha)
    return record


# --------------------------------------------------------------------------- #
# Stage X —— #238 串扰核探针
# --------------------------------------------------------------------------- #


def stage_x_crosstalk(
    slm: Any,
    cam: Any,
    out: Path,
    journal: Any,
    settle_s: float,
    full_scale: float,
    exposure_actual: float,
    frames: int,
) -> dict[str, Any]:
    """flat / 单像元 π / 3×3 块 π 探针采集；串扰耦合离线对照仿真。"""
    stage_dir = out / "stage_x_crosstalk"
    raw_dir = stage_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    probes: dict[str, Any] = {}
    flat_gates: list[dict[str, Any]] = []
    other_gates: list[dict[str, Any]] = []
    for name in X_PROBE_NAMES:
        gray = x_probe_gray(name, DEFAULT_PANEL_SHAPE)
        gray_sha = digest(gray)
        slm.display_data(gray)
        frames_record: list[dict[str, Any]] = []
        for frame_index in range(int(frames)):
            frame = _capture_frame(cam, settle_s)
            gate = _gate_frame(frame, full_scale)
            file_name = _save_frame(raw_dir, f"{frame_index:02d}_{name}.npy", frame)
            frames_record.append({"file": file_name, "gate": gate})
            if name == "flat":
                flat_gates.append(gate)
            else:
                other_gates.append(gate)
        probes[name] = {"gray_sha256": gray_sha, "frames": frames_record}

    status = _status_from_gates(flat_gates + other_gates, require_signal=False)
    if status == "ok":
        status = _status_from_gates(flat_gates, require_signal=True)
    record: dict[str, Any] = {
        "stage": "X",
        "name": STAGE_LABELS["X"],
        "blocking_issues": ["#238"],
        "status": status,
        "error": None if status == "ok" else f"stage X status={status}",
        "exposure_ms_actual": exposure_actual,
        "grid_rows": list(X_GRID_ROWS),
        "grid_cols": list(X_GRID_COLS),
        "bump_phase_rad": float(np.pi),
        "probes": probes,
        "note": (
            "flat 参考 + 同一 grid 的单像元 π 与 3×3 块 π 凸起；单像元/块允许弱信号"
            "（预期内），只记录门控。相邻像元耦合比离线对照仿真得出，耦合 ≤1% 峰值"
            "则 3×3/5×5 串扰核可省；本轮不在线判耦合、不改判 #238 判据。"
        ),
    }
    write_json(stage_dir / "crosstalk_meta.json", record)
    _journal(journal, "stage_x_crosstalk", status=status,
             probes=list(X_PROBE_NAMES))
    return record


# --------------------------------------------------------------------------- #
# plan / execute
# --------------------------------------------------------------------------- #


def _load_panel_gate_module() -> Any:
    """加载面板双读门模块（按路径加载，避免 ``scripts`` 包不在 sys.path 时失效）。"""
    spec = importlib.util.spec_from_file_location(
        "_issue247_238_panel_gate",
        Path(__file__).resolve().with_name(PANEL_GATE_SCRIPT),
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {PANEL_GATE_SCRIPT!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_panel_gate(
    *,
    slm_number: int,
    wait_until_idle_s: float,
) -> tuple[dict[str, Any], int]:
    """跑面板双读门；返回 ``(门文档, 退出码)``。

    门**常开**（无关闭开关）：同一次 open 会话内连续两次只读面板态都须
    ``overall_status == "ok"`` 且 ``addressing_fingerprint`` 逐位等于冻结基线。
    只读：复用 ``panel_state_dump_20261128`` 的只读原语，不写面板。
    """
    gate = _load_panel_gate_module()
    document, exit_code = gate.run_gate(
        slm_number=int(slm_number),
        max_table=gate.FROZEN_MAX_TABLE,
        wait_until_idle_s=float(wait_until_idle_s),
        gap_s=gate.DEFAULT_GAP_S,
        baseline=PANEL_GATE_BASELINE,
    )
    return document, int(exit_code)


def selected_stages(args: argparse.Namespace) -> list[str]:
    raw = str(args.stages).upper()
    if raw == "ALL":
        return list(STAGE_ORDER)
    picked = [c for c in raw if c in STAGE_ORDER]
    if not picked:
        raise ValueError(f"--stages 需为 ALL 或 {'/'.join(STAGE_ORDER)} 子集，收到 {args.stages!r}")
    return [c for c in STAGE_ORDER if c in picked]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/debug/issue247_238_probes_20261128")
    p.add_argument("--execute", action="store_true", help="默认 dry-run；加此开关才开设备")
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--exposure-ms", type=float, default=0.087)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--settle-s", type=float, default=0.5)
    p.add_argument("--wait-until-idle", type=float, default=120.0)
    p.add_argument(
        "--post-acquire-delay-s",
        type=float,
        default=210.0,
        metavar="S",
        help=(
            "面板双读门 close 之后、开采集设备之前持锁空等的秒数；"
            "门本身 open/close 一次（只读），故门→采集必须隔 ≥200 s"
            "（SLM #1 背靠背 open/close 间隔 <200 s 会假死）"
        ),
    )
    p.add_argument("--stages", default="ALL")
    return p


def plan(args: argparse.Namespace) -> dict[str, Any]:
    stage_specs = []
    for letter in selected_stages(args):
        if letter == "P":
            stage_specs.append(
                {
                    "stage": "P",
                    "name": STAGE_LABELS["P"],
                    "blocking_issues": ["#247"],
                    "sequence": list(P_SEQUENCE),
                    "memory_slot": P_MEMORY_SLOT,
                    "sdk_symbol_candidates": list(SDK_SYMBOL_CANDIDATES),
                    "gray": "ramp_x（与 S1 grating_x 字节相同）",
                }
            )
        elif letter == "X":
            stage_specs.append(
                {
                    "stage": "X",
                    "name": STAGE_LABELS["X"],
                    "blocking_issues": ["#238"],
                    "probes": list(X_PROBE_NAMES),
                    "grid_rows": list(X_GRID_ROWS),
                    "grid_cols": list(X_GRID_COLS),
                    "bump_phase_rad": float(np.pi),
                }
            )
    return {
        "schema": PLAN_SCHEMA,
        "out": Path(args.out).as_posix(),
        "slm_number": int(args.slm_number),
        "cam_type": str(args.cam_type),
        "cam_id": int(args.cam_id),
        "exposure_ms": float(args.exposure_ms),
        "frames": int(args.frames),
        "settle_s": float(args.settle_s),
        "wait_until_idle_s": float(args.wait_until_idle),
        "panel_shape_rows_cols": list(DEFAULT_PANEL_SHAPE),
        "native_ccd_shape_rows_cols": list(NATIVE_CCD_SHAPE),
        "bit_depth": int(BIT_DEPTH_REQUIRED),
        "full_scale": float(FULL_SCALE_REQUIRED),
        "two_pi_gray_scale": _two_pi_gray_scale(),
        "stage_order": list(STAGE_ORDER),
        "stages_selected": selected_stages(args),
        "stages": stage_specs,
        "panel_gate": {
            "enabled": True,
            "script": PANEL_GATE_SCRIPT,
            "baseline_addressing_fingerprint": PANEL_GATE_BASELINE,
            "readouts": 2,
            "abort_on_failure": True,
            "post_gate_delay_s": float(args.post_acquire_delay_s),
        },
        "exit_codes": {"ok": EXIT_OK, "error": EXIT_ERROR, "no_lock": EXIT_NO_LOCK},
    }


def execute(args: argparse.Namespace, plan_record: dict[str, Any]) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "plan.json", plan_record)
    journal = (out / "capture_journal.jsonl").open("a", encoding="utf-8")

    lock = acquire_device_lock(float(args.wait_until_idle))
    if lock is None:
        released = {
            "schema": RELEASED_SCHEMA,
            "slm_closed": False,
            "camera_closed": False,
            "lock_released": False,
            "status": "no_lock",
            "error": f"bench DeviceLock busy after {args.wait_until_idle}s",
            "released_at_utc": _utcnow(),
        }
        write_json(out / "released.json", released)
        _journal(journal, "device_lock", status="no_lock")
        journal.close()
        print(json.dumps({"overall_status": "no_lock", "out": str(out)},
                         ensure_ascii=False))
        return EXIT_NO_LOCK
    _journal(journal, "device_lock", status="acquired")

    # 面板双读门（常开）：在第一次开设备之前复核面板寻址态。
    # 门自己开/关一次 SLM（只读）；门失败 ⇒ 中止采集，落 ``panel_gate.json``
    # 并按既有 abort+release 契约释放设备锁后退出。
    try:
        gate_document, gate_exit = run_panel_gate(
            slm_number=int(args.slm_number),
            wait_until_idle_s=float(args.wait_until_idle),
        )
    except Exception as exc:  # pragma: no cover - 面向操作者的保护
        gate_document = {
            "schema": "panel-double-read-gate/1",
            "passed": False,
            "detail": "device unavailable",
            "error": f"{type(exc).__name__}: {exc}",
        }
        gate_exit = EXIT_ERROR

    write_json(out / PANEL_GATE_NAME, gate_document)
    if gate_exit != 0:
        print(
            f"ABORT: 面板双读门未通过（exit={gate_exit}, "
            f"detail={gate_document.get('detail')}）；本次不进入采集",
            file=sys.stderr,
        )
        _journal(journal, "panel_gate", status="failed", exit_code=gate_exit)
        lock_released = False
        try:
            lock.release()
            lock_released = True
        except Exception:
            lock_released = False
        released = {
            "schema": RELEASED_SCHEMA,
            "slm_closed": False,
            "camera_closed": False,
            "lock_released": lock_released,
            "status": "panel_gate_failed",
            "error": f"panel double-read gate failed: {gate_document.get('detail')}",
            "released_at_utc": _utcnow(),
        }
        write_json(out / "released.json", released)
        journal.close()
        print(json.dumps({"overall_status": "panel_gate_failed", "out": str(out)},
                         ensure_ascii=False))
        return gate_exit
    _journal(journal, "panel_gate", status="passed")

    # 硬件纪律（相邻 SLM open/close 间隔 ≥200 s）：门刚 close SLM，采集设备
    # 紧接着 open 会背靠背打到假死。持锁空等（默认 210 s），等待期间仍持有台面锁。
    if args.post_acquire_delay_s > 0:
        print(
            f"持锁空等 {args.post_acquire_delay_s:.1f}s 再开采集设备"
            "（门刚 close SLM：SLM #1 背靠背 open/close 间隔 <200 s 会假死）"
        )
        time.sleep(float(args.post_acquire_delay_s))

    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "out": str(out),
        "slm_number": int(args.slm_number),
        "exposure_ms": float(args.exposure_ms),
        "exposure_ms_actual": None,
        "full_scale": None,
        "bit_depth": int(BIT_DEPTH_REQUIRED),
        "drive_board_guard": None,
        "panel_shape": list(DEFAULT_PANEL_SHAPE),
        "native_ccd_shape": list(NATIVE_CCD_SHAPE),
        "two_pi_gray_scale": _two_pi_gray_scale(),
        "stages": {},
        "blocked_stages": [],
        "overall_status": "error",
        "acquired_at_utc": _utcnow(),
        "finished_at_utc": None,
        "elapsed_s": None,
        "release": None,
    }

    slm = None
    cam = None
    t0 = time.monotonic()
    try:
        slm, cam, exposure_actual, full_scale, drive_board = _open_devices(args)
        summary["exposure_ms_actual"] = exposure_actual
        summary["full_scale"] = full_scale
        summary["drive_board_guard"] = drive_board
        common = {"panel_shape": DEFAULT_PANEL_SHAPE}
        for letter in selected_stages(args):
            if letter == "P":
                record = stage_p_panel_routing(
                    slm, cam, out, journal, float(args.settle_s), full_scale,
                    exposure_actual, int(args.frames), common,
                )
            else:
                record = stage_x_crosstalk(
                    slm, cam, out, journal, float(args.settle_s), full_scale,
                    exposure_actual, int(args.frames),
                )
            summary["stages"][letter] = record["status"]
            _journal(journal, "stage_done", stage=letter, status=record["status"])
        summary["overall_status"] = (
            "ok" if all(s == "ok" for s in summary["stages"].values()) else "error"
        )
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        _journal(journal, "error", message=summary["error"])
    finally:
        cam_closed = False
        if cam is not None:
            try:
                cam.close()
                cam_closed = True
            except Exception:
                cam_closed = False
        slm_closed = False
        if slm is not None:
            try:
                slm.close()
                slm_closed = True
            except Exception:
                slm_closed = False
        lock_released = False
        try:
            lock.release()
            lock_released = True
        except Exception:
            lock_released = False
        released = {
            "schema": RELEASED_SCHEMA,
            "slm_closed": slm_closed,
            "camera_closed": cam_closed,
            "lock_released": lock_released,
            "acquired_at_utc": summary["acquired_at_utc"],
            "finished_at_utc": _utcnow(),
            "released_at_utc": _utcnow(),
            "elapsed_s": time.monotonic() - t0,
            "status": summary["overall_status"],
            "error": summary.get("error"),
        }
        write_json(out / "released.json", released)
        summary["release"] = released
        summary["finished_at_utc"] = _utcnow()
        summary["elapsed_s"] = released["elapsed_s"]
        write_json(out / "summary.json", summary)
        journal.close()

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return EXIT_OK if summary["overall_status"] == "ok" else EXIT_ERROR


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan_record = plan(args)
    if not args.execute:
        print(json.dumps(plan_record, ensure_ascii=False, indent=2))
        return EXIT_OK
    return execute(args, plan_record)


if __name__ == "__main__":
    raise SystemExit(main())
