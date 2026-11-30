# -*- coding: utf-8 -*-
"""Windows 显示拓扑枚举（纯 Win32；不 import SDK、不打开任何设备）。

来源
----
``probe_display_topology`` 原样移植自
``scripts/slm/s1e_same_bytes_probe_capture_postfix_20261126.py`` 第 412-504 行
（同一实现另见 ``scripts/slm/capture_missing_data_unified_20261127.py``），
使用 ``EnumDisplayDevicesW`` + ``EnumDisplaySettingsW`` + ``DEVMODEW``，返回结构
（``status`` / ``reason`` / ``displays[device_name, device_string, width_px,
height_px, orientation_code, log_pixels]``）保持不变。

契约
----
* 只用 stdlib（``ctypes`` / ``sys``）；模块顶部不 import numpy / torch，也不 import
  任何驱动或 SDK。
* 永不抛异常：非 Windows、无 user32、非交互会话等一律返回
  ``{"status": "unavailable", "reason": ...}``。
* 读到的状态只按原值写入：无法读取时不推断、不填默认方向。

``orientation_degrees`` 是唯一的解码点：``dmDisplayOrientation`` 0/1/2/3 →
0/90/180/270 度；未知码返回 ``None``。移植函数本身的键不做改动。
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

#: dmDisplayOrientation → 面板旋转角（度）。
_ORIENTATION_DEGREES: dict[int, int] = {0: 0, 1: 90, 2: 180, 3: 270}


def orientation_degrees(code: Any) -> int | None:
    """dmDisplayOrientation 码解码为旋转角（度）；未知 / 非整数返回 ``None``。"""
    try:
        return _ORIENTATION_DEGREES.get(int(code))
    except (TypeError, ValueError):
        return None


def probe_display_topology() -> dict[str, Any]:
    """Best-effort Windows display enumeration; never claims unreadable state.

    移植自 ``scripts/slm/s1e_same_bytes_probe_capture_postfix_20261126.py``
    第 412-504 行 ``probe_display_topology``（行为与返回结构一致）。
    """
    if sys.platform != "win32":
        return {"status": "unavailable", "reason": f"platform {sys.platform!r}"}
    try:
        from ctypes import wintypes

        class _DisplayPosition(ctypes.Structure):
            # DEVMODEW dmPosition/dmDisplayOrientation/dmDisplayFixedOutput.
            _fields_ = (
                ("x", wintypes.LONG),
                ("y", wintypes.LONG),
                ("orientation", wintypes.DWORD),
                ("fixed_output", wintypes.DWORD),
            )

        class _DisplayUnion(ctypes.Union):
            _fields_ = (
                ("printer", ctypes.c_short * 8),
                ("display", _DisplayPosition),
            )

        class _DevMode(ctypes.Structure):
            _fields_ = (
                ("dm_device_name", wintypes.WCHAR * 32),
                ("dm_spec_version", wintypes.WORD),
                ("dm_driver_version", wintypes.WORD),
                ("dm_size", wintypes.WORD),
                ("dm_driver_extra", wintypes.WORD),
                ("dm_fields", wintypes.DWORD),
                ("dm_union", _DisplayUnion),
                ("dm_color", ctypes.c_short),
                ("dm_duplex", ctypes.c_short),
                ("dm_y_resolution", ctypes.c_short),
                ("dm_tt_option", ctypes.c_short),
                ("dm_collate", ctypes.c_short),
                ("dm_form_name", wintypes.WCHAR * 32),
                ("dm_log_pixels", wintypes.WORD),
                ("dm_bits_per_pel", wintypes.DWORD),
                ("dm_pels_width", wintypes.DWORD),
                ("dm_pels_height", wintypes.DWORD),
                ("dm_display_flags", wintypes.DWORD),
                ("dm_display_frequency", wintypes.DWORD),
                ("dm_icm_method", wintypes.DWORD),
                ("dm_icm_intent", wintypes.DWORD),
                ("dm_media_type", wintypes.DWORD),
                ("dm_dither_type", wintypes.DWORD),
                ("dm_reserved1", wintypes.DWORD),
                ("dm_reserved2", wintypes.DWORD),
                ("dm_panning_width", wintypes.DWORD),
                ("dm_panning_height", wintypes.DWORD),
            )

        class _DisplayDevice(ctypes.Structure):
            _fields_ = (
                ("cb", wintypes.DWORD),
                ("device_name", wintypes.WCHAR * 32),
                ("device_string", wintypes.WCHAR * 128),
                ("state_flags", wintypes.DWORD),
            )

        user32 = ctypes.windll.user32
        displays: list[dict[str, Any]] = []
        device = _DisplayDevice()
        device.cb = ctypes.sizeof(device)
        index = 0
        while user32.EnumDisplayDevicesW(None, index, ctypes.byref(device), 0):
            name = str(device.device_name)
            mode = _DevMode()
            mode.dm_size = ctypes.sizeof(mode)
            if user32.EnumDisplaySettingsW(name, -1, ctypes.byref(mode)):
                displays.append(
                    {
                        "device_name": name,
                        "device_string": str(device.device_string),
                        "width_px": int(mode.dm_pels_width),
                        "height_px": int(mode.dm_pels_height),
                        "orientation_code": int(mode.dm_union.display.orientation),
                        "log_pixels": int(mode.dm_log_pixels),
                    }
                )
            index += 1
        if not displays:
            return {
                "status": "unavailable",
                "reason": "EnumDisplaySettingsW returned no readable display mode",
            }
        return {"status": "ok", "displays": displays}
    except Exception as exc:  # non-interactive session / missing user32
        return {
            "status": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
        }
