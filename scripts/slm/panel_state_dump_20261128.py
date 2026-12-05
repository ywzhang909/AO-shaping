#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读 SLM 面板态 dump（issue #247 根因判定用）。

用途
----
按 ``docs/slm-200/dev.md``（SS-19-0719-05, Ver.2.5）的 ``SLM_Disp_*`` / ``SLM_Ctrl_*``
只读函数，一次性 dump 面板身份、显示状态、寻址表（``SLM_Ctrl_ReadMS`` 1..max_table
全量）、触发设置、温度与错误码、Windows 显示拓扑，并给出可跨会话逐位对照的
``fingerprint``（sha256，16 进制）。

只读契约
--------
* 全程**不得**调用任何写类 SDK 符号（只允许 ``SLM_Ctrl_Read*`` / ``SLM_Disp_Info*``
  与生命周期打开 / 关闭）。
* **不**经驱动类 ``Santec.open()``：它末尾会 ``_set_memory_mode(video_mode)``
  （下发 video 模式的写类调用，可能 40 s），那就不是只读了。本脚本直接走 SDK：
  ``SLM_Ctrl_Open(1)`` → 轮询 ``SLM_Ctrl_ReadSU`` 到 ``SLM_OK``(0)（``SLM_BS``(2) 表示忙）
  → 全部读取 → ``SLM_Ctrl_Close(1)``。
* 未给 ``--execute`` 时只打印确定性 plan：**不 import 驱动 / SDK、不开设备、不取台面锁**。

误读纪律（fail-closed）
-----------------------
逐项经 ``_read`` 包装：SDK 状态非 ``SLM_OK``、符号缺失（``AttributeError``）、
出参异常都只记进该项记录与 ``failed_reads``，``value`` 写 ``null``，绝不伪造读数。
``overall_status`` 为 ``ok`` 需同时满足：identity 核心（PN / VR / PS 至少一项）、
state 核心（VI / GS / DS 全部）、寻址表 1..max_table 全表成功。

退出码：0 = 全部核心读成功；1 = 核心读失败；2 = 等不到台面锁；
3 = 设备忙超时（``SLM_Ctrl_ReadSU`` 在 ``--wait-until-idle`` 内未回 ``SLM_OK``）。
"""

from __future__ import annotations

import argparse
import ctypes
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
for _entry in (_SRC, _REPO):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from scripts._common.display_topology import probe_display_topology

PLAN_SCHEMA = "panel-state-dump-plan/v1"
DUMP_SCHEMA = "panel-state-dump/v1"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NO_LOCK = 2
EXIT_BUSY = 3

#: SDK 状态码（与 ``_slm_win.SLM_OK`` / ``SLM_BS`` 同值，避免 import SDK）。
SLM_OK = 0
SLM_BS = 2

MAX_TABLE_LIMIT = 128
DISPLAY_NUMBER_LIMIT = 4
BUSY_POLL_S = 0.5

#: 只读守卫：允许调用的 SDK 符号前缀（其余仅生命周期 open/close）。
READONLY_PREFIXES: tuple[str, ...] = ("SLM_Ctrl_Read", "SLM_Disp_Info")
LIFECYCLE_SYMBOLS: tuple[str, ...] = ("SLM_Ctrl_Open", "SLM_Ctrl_Close")

IDENTITY_LABELS: tuple[str, ...] = (
    "display_info",
    "product_name",
    "version",
    "product_serial_drive",
    "product_serial_option",
    "lcos_serial_drive",
    "lcos_serial_option",
    "serial_drive_option",
    "serial_drive",
    "serial_option",
)
STATE_LABELS: tuple[str, ...] = (
    "video_mode",
    "current_grayscale",
    "displayed_memory_number",
    "wavelength_info",
)
ADDRESSING_LABELS: tuple[str, ...] = (
    "table_range",
    "memory_write_frames",
    "table_order",
    "table_memory_map",
)
TRIGGER_LABELS: tuple[str, ...] = ("trigger_in", "trigger_mode")
THERMAL_LABELS: tuple[str, ...] = (
    "temperature",
    "temperature_drive",
    "temperature_option",
    "error_drive_option",
    "error_drive",
    "error_option",
)

#: ``SLM_Ctrl_ReadEDO`` 位解码（文档 §3.2.40）。
DRIVE_ERROR_BITS: dict[int, str] = {
    1: "Startup error1",
    2: "Startup error2",
    3: "Video signal error (No signal)",
    4: "Temperature error >=70C",
}
OPTION_ERROR_BITS: dict[int, str] = {
    1: "Startup error",
    2: "Startup error",
    3: "Voltage level error (5.0V)",
    4: "Temperature error >=70C",
}

_LPDWORD = ctypes.POINTER(ctypes.c_uint32)
_UNIFIED: Any | None = None


# --------------------------------------------------------------------------- #
# 通用只读调用与包装
# --------------------------------------------------------------------------- #


def _load_module(name: str, path: Path) -> Any:
    """按文件路径加载模块；先登记 ``sys.modules``（dataclass 模块需要）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name!r} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _call(sdk: Any, name: str, *args: Any) -> int:
    """调用一个 SDK 符号并返回 ``SLM_STATUS``；符号缺失抛 ``AttributeError``。"""
    return int(getattr(sdk, name)(*args))


def _decode_text(buf: Any) -> str:
    return buf.value.decode("ascii", "replace").strip("\x00 ")


def _as_lpdword(holder: Any) -> Any:
    """把 ``c_int32`` 出参按 ``LPDWORD`` 指针传入。

    文档 §3.2.36-3.2.38 的温度出参是 ``INT32*``，而 binding ``argtypes`` 声明
    ``LPDWORD``（``POINTER(c_uint32)``）；ctypes 严格检查指针类型，直接传
    ``c_int32`` / ``c_float`` 都会抛 ``ArgumentError``，故按同地址 cast。
    """
    return ctypes.cast(ctypes.byref(holder), _LPDWORD)


def _read(label: str, fn: Callable[[], tuple[int, Any]]) -> dict[str, Any]:
    """逐项只读包装：SDK 失败 / 符号缺失 / 异常都记 error，不抛、不伪造值。"""
    try:
        status, value = fn()
    except AttributeError as exc:
        return {
            "ok": False,
            "status": None,
            "value": None,
            "error": f"{label}: AttributeError: {exc}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": None,
            "value": None,
            "error": f"{label}: {type(exc).__name__}: {exc}",
        }
    try:
        code = int(status)
    except (TypeError, ValueError):
        return {
            "ok": False,
            "status": None,
            "value": None,
            "error": f"{label}: non-integer SLM_STATUS {status!r}",
        }
    if code != SLM_OK:
        return {
            "ok": False,
            "status": code,
            "value": None,
            "error": f"{label}: SLM_STATUS={code}",
        }
    return {"ok": True, "status": code, "value": value, "error": None}


def _value(record: dict[str, Any] | None) -> Any:
    """成功读的 ``value``；失败项一律 ``None``。"""
    if not record or not record.get("ok"):
        return None
    return record.get("value")


# --------------------------------------------------------------------------- #
# 单项读取原语
# --------------------------------------------------------------------------- #


def _display_info(sdk: Any, display_number: int | None) -> tuple[int, Any]:
    if display_number is None:
        raise ValueError("display number not resolved")
    width = ctypes.c_ushort(0)
    height = ctypes.c_ushort(0)
    buf = ctypes.create_string_buffer(64)
    status = _call(
        sdk,
        "SLM_Disp_Info2",
        int(display_number),
        ctypes.byref(width),
        ctypes.byref(height),
        buf,
    )
    return status, {
        "display_number": int(display_number),
        "width": int(width.value),
        "height": int(height.value),
        "display_name": _decode_text(buf),
    }


def _text_read(sdk: Any, name: str, *args: Any, size: int = 16) -> tuple[int, Any]:
    buf = ctypes.create_string_buffer(size)
    status = _call(sdk, name, *args, buf)
    return status, _decode_text(buf)


def _text_pair_read(
    sdk: Any, name: str, *args: Any, size: int = 16
) -> tuple[int, Any]:
    first = ctypes.create_string_buffer(size)
    second = ctypes.create_string_buffer(size)
    status = _call(sdk, name, *args, first, second)
    return status, [_decode_text(first), _decode_text(second)]


def _u32_read(sdk: Any, name: str, *args: Any) -> tuple[int, Any]:
    out = ctypes.c_uint32(0)
    status = _call(sdk, name, *args, ctypes.byref(out))
    return status, int(out.value)


def _u32_pair_read(sdk: Any, name: str, *args: Any) -> tuple[int, Any]:
    first = ctypes.c_uint32(0)
    second = ctypes.c_uint32(0)
    status = _call(sdk, name, *args, ctypes.byref(first), ctypes.byref(second))
    return status, [int(first.value), int(second.value)]


def _ushort_read(sdk: Any, name: str, *args: Any) -> tuple[int, Any]:
    out = ctypes.c_ushort(0)
    status = _call(sdk, name, *args, ctypes.byref(out))
    return status, int(out.value)


def _temp_entry(raw_x10: int) -> dict[str, Any]:
    return {"raw_x10": int(raw_x10), "celsius": round(int(raw_x10) / 10.0, 3)}


def _temperature_pair(sdk: Any, name: str, *args: Any) -> tuple[int, Any]:
    drive = ctypes.c_int32(0)
    option = ctypes.c_int32(0)
    status = _call(sdk, name, *args, _as_lpdword(drive), _as_lpdword(option))
    return status, {
        "drive": _temp_entry(drive.value),
        "option": _temp_entry(option.value),
    }


def _temperature_one(sdk: Any, name: str, *args: Any) -> tuple[int, Any]:
    value = ctypes.c_int32(0)
    status = _call(sdk, name, *args, _as_lpdword(value))
    return status, _temp_entry(value.value)


def _decode_bits(code: int, table: dict[int, str]) -> list[str]:
    return [label for bit, label in sorted(table.items()) if int(code) & (1 << bit)]


def _error_pair(sdk: Any, name: str, *args: Any) -> tuple[int, Any]:
    drive = ctypes.c_uint32(0)
    option = ctypes.c_uint32(0)
    status = _call(sdk, name, *args, ctypes.byref(drive), ctypes.byref(option))
    return status, {
        "drive_error": int(drive.value),
        "drive_error_hex": hex(int(drive.value)),
        "drive_flags": _decode_bits(drive.value, DRIVE_ERROR_BITS),
        "option_error": int(option.value),
        "option_error_hex": hex(int(option.value)),
        "option_flags": _decode_bits(option.value, OPTION_ERROR_BITS),
    }


# --------------------------------------------------------------------------- #
# 分组读取
# --------------------------------------------------------------------------- #


def resolve_display_number(
    sdk: Any, requested: int | None
) -> tuple[int | None, dict[str, Any]]:
    """确定 ``SLM_Disp_Info2`` 的 DisplayNumber；找不到记 ``None``（不判失败）。"""
    if requested is not None:
        return int(requested), {
            "requested": int(requested),
            "resolved": int(requested),
            "candidates": [],
        }
    candidates: list[dict[str, Any]] = []
    for display in range(DISPLAY_NUMBER_LIMIT):
        record = _read(
            f"display_{display}", lambda display=display: _display_info(sdk, display)
        )
        value = record.get("value") or {}
        name = value.get("display_name")
        candidates.append(
            {"display_number": display, "ok": record["ok"], "display_name": name}
        )
        if record["ok"] and isinstance(name, str) and "LCOS-SLM" in name:
            return display, {
                "requested": None,
                "resolved": display,
                "candidates": candidates,
            }
    return None, {"requested": None, "resolved": None, "candidates": candidates}


def read_identity(
    sdk: Any, slm_number: int, display_number: int | None
) -> dict[str, Any]:
    """身份组：面板名 / 固件版本 / 产品序列号 / LCOS 序列号 / 板 ID。"""
    n = int(slm_number)
    reads: dict[str, Any] = {}
    reads["display_info"] = _read(
        "display_info", lambda: _display_info(sdk, display_number)
    )
    reads["product_name"] = _read(
        "product_name", lambda: _text_read(sdk, "SLM_Ctrl_ReadPN", n, size=16)
    )
    # §3.2.46: version 缓冲区为 64 字节（非 16），截断会丢版本号尾段。
    reads["version"] = _read(
        "version", lambda: _text_read(sdk, "SLM_Ctrl_ReadVR", n, size=64)
    )
    reads["product_serial_drive"] = _read(
        "product_serial_drive",
        lambda: _text_read(sdk, "SLM_Ctrl_ReadPS", n, 0, size=16),
    )
    reads["product_serial_option"] = _read(
        "product_serial_option",
        lambda: _text_read(sdk, "SLM_Ctrl_ReadPS", n, 1, size=16),
    )
    reads["lcos_serial_drive"] = _read(
        "lcos_serial_drive", lambda: _text_read(sdk, "SLM_Ctrl_ReadLS", n, 0, size=32)
    )
    reads["lcos_serial_option"] = _read(
        "lcos_serial_option", lambda: _text_read(sdk, "SLM_Ctrl_ReadLS", n, 1, size=32)
    )
    reads["serial_drive_option"] = _read(
        "serial_drive_option",
        lambda: _text_pair_read(sdk, "SLM_Ctrl_ReadSDO", n, size=16),
    )
    reads["serial_drive"] = _read(
        "serial_drive", lambda: _text_read(sdk, "SLM_Ctrl_ReadSD", n, size=16)
    )
    reads["serial_option"] = _read(
        "serial_option", lambda: _text_read(sdk, "SLM_Ctrl_ReadSO", n, size=16)
    )
    return reads


def read_state(sdk: Any, slm_number: int) -> dict[str, Any]:
    """显示状态组：video 模式 / 灰度 / 显示内存槽 / 波长与相位表。"""
    n = int(slm_number)
    reads: dict[str, Any] = {}
    reads["video_mode"] = _read(
        "video_mode", lambda: _u32_read(sdk, "SLM_Ctrl_ReadVI", n)
    )
    reads["current_grayscale"] = _read(
        "current_grayscale", lambda: _ushort_read(sdk, "SLM_Ctrl_ReadGS", n)
    )
    reads["displayed_memory_number"] = _read(
        "displayed_memory_number", lambda: _u32_read(sdk, "SLM_Ctrl_ReadDS", n)
    )

    def _wavelength() -> tuple[int, Any]:
        status, pair = _u32_pair_read(sdk, "SLM_Ctrl_ReadWL", n)
        if status != SLM_OK:
            return status, None
        return status, {
            "wavelength_nm": pair[0],
            "phase_x100": pair[1],
            "phase_deg": round(pair[1] / 100.0, 3),
        }

    reads["wavelength_info"] = _read("wavelength_info", _wavelength)
    return reads


def read_addressing(sdk: Any, slm_number: int, max_table: int) -> dict[str, Any]:
    """寻址组（本任务核心）：表区间 / 帧间隔 / 表顺序 / 1..max_table 全量表映射。"""
    n = int(slm_number)
    reads: dict[str, Any] = {}

    def _table_range() -> tuple[int, Any]:
        status, pair = _u32_pair_read(sdk, "SLM_Ctrl_ReadMR", n)
        if status != SLM_OK:
            return status, None
        return status, {"start": pair[0], "stop": pair[1]}

    reads["table_range"] = _read("table_range", _table_range)
    reads["memory_write_frames"] = _read(
        "memory_write_frames", lambda: _u32_read(sdk, "SLM_Ctrl_ReadMW", n)
    )
    reads["table_order"] = _read(
        "table_order", lambda: _u32_read(sdk, "SLM_Ctrl_ReadTC", n)
    )

    table_records: list[dict[str, Any]] = []
    failures: list[int] = []
    for table in range(1, int(max_table) + 1):
        record = _read(
            f"table_{table}",
            lambda table=table: _u32_read(sdk, "SLM_Ctrl_ReadMS", n, table),
        )
        table_records.append(
            {
                "table": table,
                "ok": bool(record.get("ok")),
                "status": record.get("status"),
                "value": record.get("value"),
                "error": record.get("error"),
            }
        )
        if not record.get("ok"):
            failures.append(table)
    table_map = {
        str(record["table"]): record["value"] for record in table_records
    }
    reads["table_memory_map"] = {
        "ok": not failures,
        "status": None if failures else SLM_OK,
        "value": table_map if not failures else None,
        "tables": table_records,
        "failures": failures,
        "range": [1, int(max_table)],
        "error": None if not failures else f"failed tables: {failures}",
    }
    return reads


def read_trigger(sdk: Any, slm_number: int) -> dict[str, Any]:
    """触发组：TRIG IN / 触发模式。"""
    n = int(slm_number)
    return {
        "trigger_in": _read(
            "trigger_in", lambda: _u32_read(sdk, "SLM_Ctrl_ReadTI", n)
        ),
        "trigger_mode": _read(
            "trigger_mode", lambda: _u32_read(sdk, "SLM_Ctrl_ReadTM", n)
        ),
    }


def read_thermal_health(sdk: Any, slm_number: int) -> dict[str, Any]:
    """温度与错误码组；温度出参按 ``INT32*`` 解释，值 ×10（478 → 47.8 °C）。"""
    n = int(slm_number)
    return {
        "temperature": _read(
            "temperature", lambda: _temperature_pair(sdk, "SLM_Ctrl_ReadT", n)
        ),
        "temperature_drive": _read(
            "temperature_drive", lambda: _temperature_one(sdk, "SLM_Ctrl_ReadTD", n)
        ),
        "temperature_option": _read(
            "temperature_option", lambda: _temperature_one(sdk, "SLM_Ctrl_ReadTO", n)
        ),
        "error_drive_option": _read(
            "error_drive_option", lambda: _error_pair(sdk, "SLM_Ctrl_ReadEDO", n)
        ),
        "error_drive": _read(
            "error_drive", lambda: _u32_read(sdk, "SLM_Ctrl_ReadED", n)
        ),
        "error_option": _read(
            "error_option", lambda: _u32_read(sdk, "SLM_Ctrl_ReadEO", n)
        ),
    }


# --------------------------------------------------------------------------- #
# fingerprint / overall_status / failed_reads
# --------------------------------------------------------------------------- #


def _table_map(dump: dict[str, Any]) -> dict[str, Any]:
    tables = dump["addressing"]["table_memory_map"].get("tables") or []
    return {str(record["table"]): record["value"] for record in tables}


def fingerprint_fields(dump: dict[str, Any]) -> dict[str, Any]:
    """fingerprint 的输入字段（键名固定，便于跨会话逐位对照）。"""
    identity = dump.get("identity") or {}
    state = dump.get("state") or {}
    addressing = dump.get("addressing") or {}
    topology = dump.get("os") or {}
    displays = topology.get("displays") or []
    return {
        "video_mode": _value(state.get("video_mode")),
        "grayscale": _value(state.get("current_grayscale")),
        "displayed_memory": _value(state.get("displayed_memory_number")),
        "table_range": _value(addressing.get("table_range")),
        "frame_interval": _value(addressing.get("memory_write_frames")),
        "order": _value(addressing.get("table_order")),
        "tables": _table_map(dump),
        "os_orientation": {
            "status": topology.get("status"),
            "codes": [display.get("orientation_code") for display in displays],
        },
        "version": _value(identity.get("version")),
        "product_serial_drive": _value(identity.get("product_serial_drive")),
        "product_serial_option": _value(identity.get("product_serial_option")),
    }


def addressing_fingerprint_fields(dump: dict[str, Any]) -> dict[str, Any]:
    """跨会话可比的寻址语义指纹输入。

    与 :func:`fingerprint_fields` 的差别：**剔除会随实验必然波动的字段**
    （当前显示槽 ``displayed_memory``）。该槽是「此刻显示哪块内存」，与轴路由
    语义无关，实测两次窗口 16→92 变化即会让全量 ``fingerprint`` 失真，使寻址态
    相同的两个会话被判为不同。去除后，寻址态逐位一致 ⇒ 指纹一致。
    """
    fields = dict(fingerprint_fields(dump))
    fields.pop("displayed_memory", None)
    return fields


def compute_fingerprint(fields: dict[str, Any]) -> str:
    """规范化 JSON（``sort_keys`` + 紧凑分隔符）后取 sha256 十六进制。"""
    canonical = json.dumps(
        fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def core_status(dump: dict[str, Any]) -> dict[str, Any]:
    """三项核心判据（identity / state / addressing 全表）。"""
    identity = dump.get("identity") or {}
    state = dump.get("state") or {}
    identity_core = [
        key
        for key in ("product_name", "version", "product_serial_drive", "product_serial_option")
        if (identity.get(key) or {}).get("ok")
    ]
    state_core = {
        key: bool((state.get(key) or {}).get("ok"))
        for key in ("video_mode", "current_grayscale", "displayed_memory_number")
    }
    addressing_ok = bool(
        ((dump.get("addressing") or {}).get("table_memory_map") or {}).get("ok")
    )
    ok = bool(identity_core) and all(state_core.values()) and addressing_ok
    return {
        "ok": ok,
        "identity_core_read": identity_core,
        "state_core_read": state_core,
        "addressing_complete": addressing_ok,
    }


def collect_failed_reads(dump: dict[str, Any]) -> list[str]:
    """列出所有未成功的读取项（含逐表失败），供 summary 与 exit code 判读。"""
    failed: list[str] = []
    for group in ("identity", "state", "trigger", "thermal_health"):
        for key, record in (dump.get(group) or {}).items():
            if isinstance(record, dict) and record.get("ok") is False:
                failed.append(f"{group}.{key}")
    addressing = dump.get("addressing") or {}
    for key in ("table_range", "memory_write_frames", "table_order"):
        record = addressing.get(key)
        if isinstance(record, dict) and record.get("ok") is False:
            failed.append(f"addressing.{key}")
    table_map = addressing.get("table_memory_map") or {}
    if table_map and table_map.get("ok") is False:
        failed.append("addressing.table_memory_map")
        for table in table_map.get("failures") or []:
            failed.append(f"addressing.table_memory_map.table_{table}")
    return failed


def stage_a_view(dump: dict[str, Any]) -> dict[str, Any]:
    """与上轮 ``stage_a_panel_state`` 同名键的镜像视图（跨窗口对照用）。"""
    identity = dump.get("identity") or {}
    state = dump.get("state") or {}
    thermal = dump.get("thermal_health") or {}
    temperature = _value(thermal.get("temperature")) or {}
    display_info = _value(identity.get("display_info")) or {}
    drive_serial = _value(identity.get("serial_drive"))
    option_serial = _value(identity.get("serial_option"))
    serial_source = "drive" if drive_serial else ("option" if option_serial else None)
    return {
        "wavelength_info": _value(state.get("wavelength_info")),
        "displayed_memory_number": _value(state.get("displayed_memory_number")),
        "current_grayscale": _value(state.get("current_grayscale")),
        "serial_number": drive_serial or option_serial,
        "serial_number_source": serial_source,
        "display_name": display_info.get("display_name"),
        "version": _value(identity.get("version")),
        "temperature": {
            "drive_celsius": (temperature.get("drive") or {}).get("celsius"),
            "option_celsius": (temperature.get("option") or {}).get("celsius"),
        },
        "video_mode": _value(state.get("video_mode")),
    }


# --------------------------------------------------------------------------- #
# 主 dump
# --------------------------------------------------------------------------- #


def dump_panel_state(
    sdk: Any,
    *,
    slm_number: int = 1,
    max_table: int = MAX_TABLE_LIMIT,
    display_number: int | None = None,
    topology: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """执行全部只读读取并返回 dump 记录（不打开 / 关闭设备、不取台面锁）。"""
    if not 1 <= int(max_table) <= MAX_TABLE_LIMIT:
        raise ValueError(f"max_table 需在 1..{MAX_TABLE_LIMIT}，收到 {max_table!r}")
    resolved, display_resolution = resolve_display_number(sdk, display_number)
    dump: dict[str, Any] = {
        "schema": DUMP_SCHEMA,
        "slm_number": int(slm_number),
        "max_table": int(max_table),
        "display_resolution": display_resolution,
        "identity": read_identity(sdk, slm_number, resolved),
        "state": read_state(sdk, slm_number),
        "addressing": read_addressing(sdk, slm_number, max_table),
        "trigger": read_trigger(sdk, slm_number),
        "thermal_health": read_thermal_health(sdk, slm_number),
        "os": dict(topology) if topology is not None else probe_display_topology(),
    }
    return finalize_panel_state(dump)


def finalize_panel_state(dump: dict[str, Any]) -> dict[str, Any]:
    """给已读好的 dump 补上指纹 / 核心判据 / ``overall_status``（纯计算）。

    与 :func:`dump_panel_state` 分开是为了让「同一次 open 会话内连续读两次」
    这类用法复用同一套口径：读取与判读解耦，判读不碰设备。
    """
    fields = fingerprint_fields(dump)
    dump["fingerprint_fields"] = fields
    dump["fingerprint"] = compute_fingerprint(fields)
    addressing_fields = addressing_fingerprint_fields(dump)
    dump["addressing_fingerprint_fields"] = addressing_fields
    dump["addressing_fingerprint"] = compute_fingerprint(addressing_fields)
    dump["stage_a_view"] = stage_a_view(dump)
    core = core_status(dump)
    dump["core"] = core
    dump["overall_status"] = "ok" if core["ok"] else "error"
    dump["failed_reads"] = collect_failed_reads(dump)
    return dump


# --------------------------------------------------------------------------- #
# 产物
# --------------------------------------------------------------------------- #


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def summary_markdown(dump: dict[str, Any]) -> str:
    """产物 summary.md（中文）：fingerprint 首行 + 判据 + 寻址表 + 设备释放。"""
    core = dump.get("core") or {}
    release = dump.get("release") or {}
    identity = dump.get("identity") or {}
    state = dump.get("state") or {}
    addressing = dump.get("addressing") or {}
    table_map = addressing.get("table_memory_map") or {}
    tables = table_map.get("tables") or []
    failures = table_map.get("failures") or []
    failed_reads = dump.get("failed_reads") or []
    displays = (dump.get("os") or {}).get("displays") or []
    fields = dump.get("fingerprint_fields") or {}

    lines: list[str] = []
    lines.append(f"fingerprint: {dump.get('fingerprint')}")
    lines.append(f"addressing_fingerprint: {dump.get('addressing_fingerprint')}")
    lines.append("")
    lines.append(f"# SLM 面板态只读 dump（SLM #{dump.get('slm_number')}）")
    lines.append("")
    lines.append(f"- 生成时间（UTC）: {dump.get('generated_at_utc')}")
    lines.append(f"- 记录 schema: {dump.get('schema')}")
    lines.append(f"- overall_status: {dump.get('overall_status')}")
    lines.append(f"- failed_reads: {len(failed_reads)}")
    lines.append("")
    lines.append("## 核心判据")
    lines.append("")
    lines.append(f"- 判定 ok: {core.get('ok')}")
    lines.append(f"- identity 核心成功项: {core.get('identity_core_read')}")
    lines.append(f"- state 核心: {core.get('state_core_read')}")
    lines.append(f"- 寻址全表成功: {core.get('addressing_complete')}")
    lines.append("")
    lines.append("## 面板身份 / 显示状态")
    lines.append("")
    lines.append("| 键 | ok | status | value |")
    lines.append("| --- | --- | --- | --- |")
    for group, keys in (
        ("identity", identity),
        ("state", state),
    ):
        for key, record in keys.items():
            lines.append(
                f"| {group}.{key} | {record.get('ok')} | {record.get('status')} | "
                f"{_format_scalar(record.get('value'))} |"
            )
    lines.append("")
    lines.append("## 寻址表")
    lines.append("")
    lines.append(
        f"- 表区间读取: {_format_scalar(addressing.get('table_range', {}).get('value'))}"
    )
    lines.append(
        f"- 帧间隔（ReadMW）: {_format_scalar(addressing.get('memory_write_frames', {}).get('value'))}"
    )
    lines.append(
        f"- 表顺序（ReadTC，0=desc / 1=asc）: "
        f"{_format_scalar(addressing.get('table_order', {}).get('value'))}"
    )
    lines.append(
        f"- 表映射 1..{dump.get('max_table')}: 成功 {len(tables) - len(failures)}/{len(tables)}，"
        f"失败表 {failures}"
    )
    lines.append("")
    lines.append("| table | ok | status | memory |")
    lines.append("| --- | --- | --- | --- |")
    for record in tables:
        lines.append(
            f"| {record.get('table')} | {record.get('ok')} | {record.get('status')} | "
            f"{_format_scalar(record.get('value'))} |"
        )
    lines.append("")
    lines.append("## 指纹组成")
    lines.append("")
    lines.append("| 字段 | 值 |")
    lines.append("| --- | --- |")
    for key, value in fields.items():
        lines.append(f"| {key} | {_format_scalar(value)} |")
    lines.append("")
    lines.append("## 显示拓扑（Windows）")
    lines.append("")
    if displays:
        lines.append("| device_name | width_px | height_px | orientation_code |")
        lines.append("| --- | --- | --- | --- |")
        for display in displays:
            lines.append(
                f"| {display.get('device_name')} | {display.get('width_px')} | "
                f"{display.get('height_px')} | {display.get('orientation_code')} |"
            )
    else:
        lines.append(
            f"- status={_format_scalar((dump.get('os') or {}).get('status'))}，"
            f"reason={_format_scalar((dump.get('os') or {}).get('reason'))}"
        )
    lines.append("")
    lines.append("## 失败项")
    lines.append("")
    if failed_reads:
        for name in failed_reads:
            lines.append(f"- {name}")
    else:
        lines.append("- 无")
    lines.append("")
    lines.append("## 设备占用与释放")
    lines.append("")
    lines.append(f"- SLM_Ctrl_Open status: {release.get('slm_open_status')}")
    lines.append(f"- SLM_Ctrl_ReadSU 就绪轮询次数: {release.get('ready_polls')}")
    lines.append(f"- SLM_Ctrl_Close status: {release.get('slm_close_status')}")
    lines.append(f"- slm_released: {release.get('slm_released')}")
    lines.append(f"- bench_lock: {release.get('bench_lock')}")
    residual = release.get("residual_processes") or {}
    lines.append(
        f"- residual_processes: {residual.get('count')} "
        f"(module={residual.get('module')}, 明细={residual.get('processes')})"
    )
    lines.append(f"- 全程只读: {release.get('read_only')}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 执行（唯一接触设备的路径）
# --------------------------------------------------------------------------- #


def load_sdk() -> Any:
    """惰性装载 Santec SDK binding（仅 ``--execute`` 内调用）。

    直接按文件路径加载 ``_slm_win``：不经 ``santec`` 包 ``__init__``，因此不会
    import 驱动类，也不会触发任何设备写入。
    """
    win_path = _SRC / "ao_shaping" / "drivers" / "slm" / "santec" / "_slm_win.py"
    return _load_module("_panel_dump_slm_binding", win_path)


def unified_module() -> Any:
    """加载统一采集脚本以复用同一 ``acquire_device_lock`` 实现（含 dataclass 注册）。"""
    global _UNIFIED
    if _UNIFIED is None:
        _UNIFIED = _load_module(
            "_panel_dump_unified_lock_source",
            _REPO / "scripts" / "slm" / "capture_missing_data_unified_20261127.py",
        )
    return _UNIFIED


def wait_until_ready(
    sdk: Any, slm_number: int, wait_s: float
) -> tuple[bool, list[dict[str, Any]]]:
    """轮询 ``SLM_Ctrl_ReadSU`` 到 ``SLM_OK``；``SLM_BS``(2) 表示忙。"""
    deadline = time.monotonic() + max(0.0, float(wait_s))
    polls: list[dict[str, Any]] = []
    started = time.monotonic()
    while True:
        try:
            status = _call(sdk, "SLM_Ctrl_ReadSU", int(slm_number))
        except Exception as exc:
            polls.append(
                {
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "status": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            status = None
        else:
            polls.append(
                {
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "status": status,
                    "error": None,
                }
            )
        if status == SLM_OK:
            return True, polls
        if time.monotonic() >= deadline:
            return False, polls
        time.sleep(BUSY_POLL_S)


def check_residual_processes(module_name: str = "SLMFunc.dll") -> dict[str, Any]:
    """实际检查是否仍有进程装载 SLMFunc.dll（排除本进程）。"""
    try:
        completed = subprocess.run(
            ["tasklist", "/m", module_name, "/fo", "csv", "/nh"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception as exc:
        return {
            "count": None,
            "processes": [],
            "error": f"{type(exc).__name__}: {exc}",
            "module": module_name,
        }
    if completed.returncode != 0:
        return {
            "count": None,
            "processes": [],
            "error": f"tasklist exit {completed.returncode}: {completed.stderr.strip()}",
            "module": module_name,
        }
    processes: list[dict[str, Any]] = []
    for row in csv.reader(completed.stdout.splitlines()):
        if len(row) < 2:
            continue
        try:
            pid = int(row[1])
        except ValueError:
            continue
        if pid != os.getpid():
            processes.append({"image": row[0], "pid": pid})
    return {"count": len(processes), "processes": processes, "error": None,
            "module": module_name}


def execute(args: argparse.Namespace, plan_record: dict[str, Any]) -> int:
    """--execute 路径：台面锁 → 只读打开 → 全量读取 → 释放 → 写产物。"""
    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    dump: dict[str, Any] = {
        "schema": DUMP_SCHEMA,
        "generated_at_utc": stamp,
        "slm_number": int(args.slm_number),
        "max_table": int(args.max_table),
        "display_number_requested": args.display_number,
        "fingerprint": None,
        "addressing_fingerprint": None,
        "overall_status": "error",
        "error": None,
        "plan": plan_record,
        "identity": {},
        "state": {},
        "addressing": {},
        "trigger": {},
        "thermal_health": {},
        "os": {},
        "stage_a_view": {},
        "failed_reads": [],
        "release": {},
    }

    unified = unified_module()
    lock = unified.acquire_device_lock(float(args.wait_until_idle))
    if lock is None:
        print(
            f"[panel-dump] 未取得台面锁（等待 {args.wait_until_idle} s）；"
            "本次未接触设备",
            file=sys.stderr,
        )
        return EXIT_NO_LOCK
    print(
        f"[panel-dump] slm_number={args.slm_number} bench_lock=acquired "
        f"wait_until_idle={args.wait_until_idle}"
    )

    sdk: Any | None = None
    open_status: int | None = None
    close_status: int | None = None
    ready_polls: list[dict[str, Any]] = []
    exit_code = EXIT_ERROR
    release: dict[str, Any] = {"bench_lock": "acquired", "read_only": True}

    try:
        sdk = load_sdk()
        open_status = _call(sdk, "SLM_Ctrl_Open", int(args.slm_number))
        release["slm_open_status"] = open_status
        print(f"[panel-dump] SLM_Ctrl_Open({args.slm_number}) -> {open_status}")
        if open_status != SLM_OK:
            dump["error"] = f"SLM_Ctrl_Open status={open_status}"
            dump["overall_status"] = "open_failed"
            return exit_code
        ready, ready_polls = wait_until_ready(
            sdk, int(args.slm_number), float(args.wait_until_idle)
        )
        release["ready_polls"] = len(ready_polls)
        if not ready:
            dump["error"] = "SLM_Ctrl_ReadSU 未在等待窗口内返回 SLM_OK（设备忙）"
            dump["overall_status"] = "busy_timeout"
            exit_code = EXIT_BUSY
            return exit_code
        result = dump_panel_state(
            sdk,
            slm_number=int(args.slm_number),
            max_table=int(args.max_table),
            display_number=args.display_number,
        )
        dump.update(result)
        dump["generated_at_utc"] = stamp
        dump["display_number_requested"] = args.display_number
        dump["plan"] = plan_record
        exit_code = EXIT_OK if dump["overall_status"] == "ok" else EXIT_ERROR
        return exit_code
    except Exception as exc:
        dump["error"] = f"{type(exc).__name__}: {exc}"
        dump["overall_status"] = "error"
        return EXIT_ERROR
    finally:
        try:
            if sdk is not None and open_status == SLM_OK:
                close_status = _call(sdk, "SLM_Ctrl_Close", int(args.slm_number))
        except Exception as exc:
            release["slm_close_error"] = f"{type(exc).__name__}: {exc}"
        release["slm_close_status"] = close_status
        release["slm_released"] = bool(
            sdk is not None and open_status == SLM_OK and close_status == SLM_OK
        )
        print(
            f"[panel-dump] SLM_Ctrl_Close -> {close_status}; "
            f"slm_released={release['slm_released']}"
        )
        try:
            lock.release()
            release["bench_lock"] = "released"
        except Exception as exc:
            release["bench_lock"] = f"release_failed: {type(exc).__name__}: {exc}"
        release["residual_processes"] = check_residual_processes()
        release["elapsed_s"] = round(time.monotonic() - started, 3)
        print(
            f"[panel-dump] residual_processes="
            f"{(release['residual_processes'] or {}).get('count')}"
        )
        dump["release"] = release
        dump["failed_reads"] = collect_failed_reads(dump)
        write_json(out_dir / "panel_state_dump.json", dump)
        (out_dir / "summary.md").write_text(
            summary_markdown(dump), encoding="utf-8"
        )
        print(f"[panel-dump] 产物: {out_dir}")


# --------------------------------------------------------------------------- #
# plan / CLI
# --------------------------------------------------------------------------- #


def _max_table(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--max-table 需为整数，收到 {value!r}"
        ) from exc
    if not 1 <= parsed <= MAX_TABLE_LIMIT:
        raise argparse.ArgumentTypeError(
            f"--max-table 需在 1..{MAX_TABLE_LIMIT}，收到 {parsed}"
        )
    return parsed


def _display_number(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--display-number 需为整数，收到 {value!r}"
        ) from exc
    if not 0 <= parsed < DISPLAY_NUMBER_LIMIT:
        raise argparse.ArgumentTypeError(
            f"--display-number 需在 0..{DISPLAY_NUMBER_LIMIT - 1}，收到 {parsed}"
        )
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="data/debug/panel_state_dump_20261128",
        help="产物根目录；实际写入 <out>/<UTC 戳>/",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="默认 dry-run（只打印 plan，不 import SDK、不开设备）；加此开关才开设备",
    )
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--wait-until-idle", type=float, default=120.0)
    parser.add_argument("--max-table", type=_max_table, default=MAX_TABLE_LIMIT)
    parser.add_argument(
        "--display-number",
        type=_display_number,
        default=None,
        help="默认 None：对 0..3 逐个调 Disp_Info2，取 DisplayName 含 LCOS-SLM 的项",
    )
    return parser


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """确定性 dry-run plan；不含时间戳 / PID / 随机量。"""
    return {
        "schema": PLAN_SCHEMA,
        "mode": "execute" if args.execute else "dry-run",
        "hardware_contacted": False,
        "slm_number": int(args.slm_number),
        "out_root": str(args.out),
        "max_table": int(args.max_table),
        "display_number": args.display_number,
        "wait_until_idle_s": float(args.wait_until_idle),
        "read_groups": {
            "identity": list(IDENTITY_LABELS),
            "state": list(STATE_LABELS),
            "addressing": list(ADDRESSING_LABELS),
            "trigger": list(TRIGGER_LABELS),
            "thermal_health": list(THERMAL_LABELS),
            "os": ["probe_display_topology"],
        },
        "addressing_tables": [1, int(args.max_table)],
        "device_sequence": [
            "SLM_Ctrl_Open",
            "SLM_Ctrl_ReadSU（轮询到 SLM_OK；SLM_BS=2 表示忙）",
            "全部 SLM_Ctrl_Read* / SLM_Disp_Info2 读取",
            "SLM_Ctrl_Close",
        ],
        "read_only_guard": {
            "allowed_prefixes": list(READONLY_PREFIXES),
            "lifecycle_allowed": list(LIFECYCLE_SYMBOLS),
            "write_symbols_allowed": [],
        },
        "exit_codes": {
            "ok": EXIT_OK,
            "error": EXIT_ERROR,
            "no_lock": EXIT_NO_LOCK,
            "busy_timeout": EXIT_BUSY,
        },
        "artifacts": ["panel_state_dump.json", "summary.md"],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan_record = build_plan(args)
    if not args.execute:
        print(json.dumps(plan_record, ensure_ascii=False, indent=2))
        return EXIT_OK
    return execute(args, plan_record)


if __name__ == "__main__":
    raise SystemExit(main())
