# -*- coding: utf-8 -*-
"""离线守卫：``scripts/slm/panel_state_dump_20261128.py``（不打开任何设备）。

用纯 Python 假 SDK 覆盖：全表成功 / 单表失败 fail-closed / 符号缺失 /
温度 ``INT32*`` 出参 / ``ReadTM`` 指针签名 / 只读源码扫描 / fingerprint 敏感性 /
显示方向解码 / dry-run 不碰 SDK / ``--max-table`` 越界拒绝。
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import json
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "slm" / "panel_state_dump_20261128.py"
WIN_BINDING = (
    REPO / "src" / "ao_shaping" / "drivers" / "slm" / "santec" / "_slm_win.py"
)

TOPOLOGY_STUB: dict[str, Any] = {"status": "unavailable", "reason": "test stub"}


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "panel_state_dump_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


M = _load_script()


# --------------------------------------------------------------------------- #
# 假 SDK
# --------------------------------------------------------------------------- #


def _holder(ptr: Any) -> Any:
    """``byref(x)`` 的 CArgObject 或 POINTER 都取到可写目标。"""
    return getattr(ptr, "_obj", None)


def _set_u32(ptr: Any, value: int) -> None:
    holder = _holder(ptr)
    if holder is not None:
        holder.value = value & 0xFFFFFFFF
        return
    ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value = value & 0xFFFFFFFF


def _set_i32(ptr: Any, value: int) -> None:
    holder = _holder(ptr)
    if holder is not None:
        holder.value = value
        return
    ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int32)).contents.value = value


def _set_ushort(ptr: Any, value: int) -> None:
    holder = _holder(ptr)
    assert holder is not None, "expected a byref(c_ushort) out parameter"
    holder.value = value


def _set_text(buf: Any, text: str) -> None:
    buf.value = text.encode("ascii")


def make_sdk(
    *,
    table_count: int = 128,
    memory_offset: int = 0,
    fail_tables: tuple[int, ...] = (),
    omit: tuple[str, ...] = (),
    video_mode: int = 0,
    grayscale: int = 512,
    displayed_memory: int = 3,
    table_order: int = 1,
    frames: int = 1,
    wavelength_nm: int = 532,
    drive_temp: int = 478,
    option_temp: int = -5,
    trigger_mode: int = 1,
    read_tm_sink: list[Any] | None = None,
) -> Any:
    """纯 Python 假 SDK：只实现被读符号，``omit`` 用于模拟 binding 缺符号。"""
    sdk = types.SimpleNamespace()
    sdk.calls = []
    failed = set(fail_tables)

    def info2(display: int, width: Any, height: Any, name: Any) -> int:
        sdk.calls.append(("SLM_Disp_Info2", display))
        if display > 1:
            return 1
        _set_ushort(width, 1920)
        _set_ushort(height, 1200)
        _set_text(name, "LCOS-SLM" if display == 1 else "Generic PnP Monitor")
        return 0

    def read_pn(slm_number: int, buf: Any) -> int:
        _set_text(buf, "LCOS-SLM")
        return 0

    def read_vr(slm_number: int, buf: Any) -> int:
        _set_text(buf, "Ver.2.5.0")
        return 0

    def read_ps(slm_number: int, board: int, buf: Any) -> int:
        _set_text(buf, "22030102" if board == 0 else "53200112")
        return 0

    def read_ls(slm_number: int, board: int, buf: Any) -> int:
        _set_text(buf, "LCOS22030102" if board == 0 else "LCOS53200112")
        return 0

    def read_sdo(slm_number: int, drive: Any, option: Any) -> int:
        _set_text(drive, "22030102")
        _set_text(option, "53200112")
        return 0

    def read_sd(slm_number: int, buf: Any) -> int:
        _set_text(buf, "22030102")
        return 0

    def read_so(slm_number: int, buf: Any) -> int:
        _set_text(buf, "53200112")
        return 0

    def read_vi(slm_number: int, mode: Any) -> int:
        _set_u32(mode, video_mode)
        return 0

    def read_gs(slm_number: int, gray: Any) -> int:
        _set_ushort(gray, grayscale)
        return 0

    def read_ds(slm_number: int, memory: Any) -> int:
        _set_u32(memory, displayed_memory)
        return 0

    def read_wl(slm_number: int, wavelength: Any, phase: Any) -> int:
        _set_u32(wavelength, wavelength_nm)
        _set_u32(phase, 99800)
        return 0

    def read_mr(slm_number: int, first: Any, second: Any) -> int:
        _set_u32(first, 1)
        _set_u32(second, table_count)
        return 0

    def read_mw(slm_number: int, frames_out: Any) -> int:
        _set_u32(frames_out, frames)
        return 0

    def read_tc(slm_number: int, order: Any) -> int:
        _set_u32(order, table_order)
        return 0

    def read_ms(slm_number: int, table: int, memory: Any) -> int:
        sdk.calls.append(("SLM_Ctrl_ReadMS", table))
        if table in failed:
            return 1
        _set_u32(memory, table + memory_offset)
        return 0

    def read_ti(slm_number: int, onoff: Any) -> int:
        _set_u32(onoff, 0)
        return 0

    def read_tm(slm_number: int, onoff: Any) -> int:
        if read_tm_sink is not None:
            read_tm_sink.append(onoff)
        _set_u32(onoff, trigger_mode)
        return 0

    def read_t(slm_number: int, drive: Any, option: Any) -> int:
        _set_i32(drive, drive_temp)
        _set_i32(option, option_temp)
        return 0

    def read_td(slm_number: int, drive: Any) -> int:
        _set_i32(drive, drive_temp)
        return 0

    def read_to(slm_number: int, option: Any) -> int:
        _set_i32(option, option_temp)
        return 0

    def read_edo(slm_number: int, drive: Any, option: Any) -> int:
        _set_u32(drive, 0)
        _set_u32(option, 0)
        return 0

    def read_ed(slm_number: int, drive: Any) -> int:
        _set_u32(drive, 0)
        return 0

    def read_eo(slm_number: int, option: Any) -> int:
        _set_u32(option, 0)
        return 0

    sdk.SLM_Disp_Info2 = info2
    sdk.SLM_Ctrl_ReadPN = read_pn
    sdk.SLM_Ctrl_ReadVR = read_vr
    sdk.SLM_Ctrl_ReadPS = read_ps
    sdk.SLM_Ctrl_ReadLS = read_ls
    sdk.SLM_Ctrl_ReadSDO = read_sdo
    sdk.SLM_Ctrl_ReadSD = read_sd
    sdk.SLM_Ctrl_ReadSO = read_so
    sdk.SLM_Ctrl_ReadVI = read_vi
    sdk.SLM_Ctrl_ReadGS = read_gs
    sdk.SLM_Ctrl_ReadDS = read_ds
    sdk.SLM_Ctrl_ReadWL = read_wl
    sdk.SLM_Ctrl_ReadMR = read_mr
    sdk.SLM_Ctrl_ReadMW = read_mw
    sdk.SLM_Ctrl_ReadTC = read_tc
    sdk.SLM_Ctrl_ReadMS = read_ms
    sdk.SLM_Ctrl_ReadTI = read_ti
    sdk.SLM_Ctrl_ReadTM = read_tm
    sdk.SLM_Ctrl_ReadT = read_t
    sdk.SLM_Ctrl_ReadTD = read_td
    sdk.SLM_Ctrl_ReadTO = read_to
    sdk.SLM_Ctrl_ReadEDO = read_edo
    sdk.SLM_Ctrl_ReadED = read_ed
    sdk.SLM_Ctrl_ReadEO = read_eo

    for name in omit:
        delattr(sdk, name)
    return sdk


def _dump(**options: Any) -> dict[str, Any]:
    topology = options.pop("topology", TOPOLOGY_STUB)
    max_table = int(options.pop("max_table", 128))
    sdk = make_sdk(**options)
    return M.dump_panel_state(
        sdk, slm_number=1, max_table=max_table, topology=topology
    )


# --------------------------------------------------------------------------- #
# 1. 全表成功
# --------------------------------------------------------------------------- #


def test_full_table_scan_ok() -> None:
    dump = _dump()
    table_map = dump["addressing"]["table_memory_map"]
    assert dump["overall_status"] == "ok"
    assert dump["failed_reads"] == []
    assert dump["core"]["ok"] is True
    assert len(table_map["tables"]) == 128
    assert table_map["failures"] == []
    assert table_map["value"]["128"] == 128
    assert dump["display_resolution"]["resolved"] == 1
    assert dump["identity"]["display_info"]["value"]["display_name"] == "LCOS-SLM"
    assert re.fullmatch(r"[0-9a-f]{64}", dump["fingerprint"])


def test_readms_scan_covers_every_table() -> None:
    sdk = make_sdk()
    M.dump_panel_state(sdk, max_table=128, topology=TOPOLOGY_STUB)
    tables = [call[1] for call in sdk.calls if call[0] == "SLM_Ctrl_ReadMS"]
    assert tables == list(range(1, 129))


def test_stage_a_view_keeps_previous_window_keys() -> None:
    dump = _dump()
    expected = {
        "wavelength_info",
        "displayed_memory_number",
        "current_grayscale",
        "serial_number",
        "display_name",
        "version",
        "temperature",
        "video_mode",
    }
    assert expected <= set(dump["stage_a_view"])
    assert dump["stage_a_view"]["wavelength_info"]["wavelength_nm"] == 532
    assert dump["stage_a_view"]["video_mode"] == 0


# --------------------------------------------------------------------------- #
# 2. 单表失败 → fail-closed
# --------------------------------------------------------------------------- #


def test_failed_table_is_fail_closed() -> None:
    dump = _dump(fail_tables=(7,))
    record = dump["addressing"]["table_memory_map"]["tables"][6]
    assert record["table"] == 7
    assert record["ok"] is False
    assert record["status"] == 1
    assert record["value"] is None
    assert dump["addressing"]["table_memory_map"]["failures"] == [7]
    assert dump["addressing"]["table_memory_map"]["value"] is None
    assert dump["overall_status"] != "ok"
    assert dump["core"]["addressing_complete"] is False
    assert "addressing.table_memory_map.table_7" in dump["failed_reads"]


# --------------------------------------------------------------------------- #
# 3. 缺符号 → 记 error、不抛
# --------------------------------------------------------------------------- #


def test_missing_symbol_records_error_without_raising() -> None:
    dump = _dump(omit=("SLM_Ctrl_ReadPN",))
    record = dump["identity"]["product_name"]
    assert record["ok"] is False
    assert record["value"] is None
    assert record["status"] is None
    assert "AttributeError" in record["error"]
    assert "identity.product_name" in dump["failed_reads"]
    # VR / PS 仍可读 → identity 核心成立，整体不必失败
    assert dump["overall_status"] == "ok"


# --------------------------------------------------------------------------- #
# 4. 温度 INT32* 出参
# --------------------------------------------------------------------------- #


def test_temperature_out_params_are_int32() -> None:
    dump = _dump(drive_temp=478, option_temp=-5)
    temperature = dump["thermal_health"]["temperature"]
    assert temperature["ok"] is True
    assert temperature["value"]["drive"]["raw_x10"] == 478
    assert temperature["value"]["drive"]["celsius"] == 47.8
    assert temperature["value"]["option"]["raw_x10"] == -5
    assert temperature["value"]["option"]["celsius"] == -0.5
    assert dump["thermal_health"]["temperature_drive"]["value"]["celsius"] == 47.8


# --------------------------------------------------------------------------- #
# 5. ReadTM 指针签名（回归 argtypes bug）
# --------------------------------------------------------------------------- #


def test_readtm_uses_writable_pointer() -> None:
    seen: list[Any] = []
    dump = _dump(read_tm_sink=seen)
    assert len(seen) == 1
    pointer = seen[0]
    holder = _holder(pointer)
    assert holder is not None, "ReadTM 第二参数必须指向可写内存"
    # DWORD 是 4 字节无符号：Windows 上 ctypes.c_uint32 即 c_ulong（_type_="L"），
    # 其它平台为 c_uint（_type_="I"）；只钉字节宽与无符号语义。
    assert getattr(holder, "_type_", None) in {"L", "I"}, holder._type_
    assert ctypes.sizeof(holder) == 4
    assert isinstance(holder, ctypes.c_ulong) or isinstance(holder, ctypes.c_uint)
    # 假函数写进指针的值被脚本读回 → 证明是真指针而非标量
    assert dump["trigger"]["trigger_mode"]["ok"] is True
    assert dump["trigger"]["trigger_mode"]["value"] == 1


def test_readtm_binding_signature_in_source() -> None:
    lines = WIN_BINDING.read_text(encoding="utf-8").splitlines()
    head = "SLM_Ctrl_ReadTM = _libraries[_libname].SLM_Ctrl_ReadTM"
    assert lines.count(head) == 1
    index = lines.index(head)
    block = lines[index : index + 4]
    assert block[1] == "SLM_Ctrl_ReadTM.restype = SLM_STATUS"
    assert block[2] == "SLM_Ctrl_ReadTM.argtypes = [DWORD, LPDWORD]"
    assert "SLM_Ctrl_ReadTM(DWORD SLMNumber, DWORD *onoff)" in block[3]

    write_head = "SLM_Ctrl_WriteTC = _libraries[_libname].SLM_Ctrl_WriteTC"
    write_index = lines.index(write_head)
    write_block = lines[write_index : write_index + 4]
    assert write_block[1] == "SLM_Ctrl_WriteTC.restype = SLM_STATUS"
    assert write_block[2] == "SLM_Ctrl_WriteTC.argtypes = [DWORD, DWORD]"
    assert "SLM_Ctrl_WriteTC(DWORD SLMNumber, DWORD order)" in write_block[3]


def test_readtm_live_binding_argtypes() -> None:
    """有 DLL 时直接断言真实 argtypes；缺 DLL 的机器跳过。"""
    win_path = WIN_BINDING
    spec = importlib.util.spec_from_file_location("_win_binding_under_test", win_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # DLL 缺失 / 非 Windows
        pytest.skip(f"SDK binding unavailable: {exc}")
    assert module.SLM_Ctrl_ReadTM.argtypes == [module.DWORD, module.LPDWORD]
    assert module.SLM_Ctrl_WriteTC.argtypes == [module.DWORD, module.DWORD]
    assert module.SLM_Ctrl_WriteTC.restype is module.SLM_STATUS


# --------------------------------------------------------------------------- #
# 6. 只读守卫（源码扫描）
# --------------------------------------------------------------------------- #


def test_readonly_guard_source_only_read_symbols() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for token in ("SLM_Ctrl_Write", "SLM_Ctrl_Reboot", "SLM_Disp_Data"):
        assert token not in source, token
    assert "Disp_GrayScale" not in source

    tree = ast.parse(source)
    strings = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    symbols = sorted(s for s in strings if re.fullmatch(r"SLM_(Ctrl|Disp)_\w+", s))
    assert symbols, "只读守卫不得退化为空扫描"
    for symbol in symbols:
        assert (
            symbol.startswith(M.READONLY_PREFIXES) or symbol in M.LIFECYCLE_SYMBOLS
        ), symbol


# --------------------------------------------------------------------------- #
# 7. fingerprint 敏感性
# --------------------------------------------------------------------------- #


def test_fingerprint_hex_length() -> None:
    dump = _dump()
    assert len(dump["fingerprint"]) == 64
    assert all(ch in "0123456789abcdef" for ch in dump["fingerprint"])


def test_fingerprint_sensitive_to_each_field() -> None:
    base = _dump()
    base_hex = base["fingerprint"]
    assert M.compute_fingerprint(M.fingerprint_fields(base)) == base_hex

    variants = {
        "video_mode": _dump(video_mode=1),
        "order": _dump(table_order=0),
        "tables": _dump(memory_offset=1),
        "os_orientation": _dump(
            topology={"status": "ok", "displays": [{"orientation_code": 1}]}
        ),
    }
    seen = {base_hex}
    for name, dump in variants.items():
        assert dump["fingerprint"] != base_hex, name
        assert dump["fingerprint"] not in seen, name
        seen.add(dump["fingerprint"])
    assert len(seen) == 5


def test_addressing_fingerprint_ignores_displayed_memory() -> None:
    """寻址语义指纹必须对当前显示槽不敏感（该槽随实验必然波动）。"""
    a = _dump(displayed_memory=16)
    b = _dump(displayed_memory=92)
    assert a["addressing_fingerprint"] == b["addressing_fingerprint"]
    assert a["fingerprint"] != b["fingerprint"]  # 全量指纹仍记录该变化
    assert re.fullmatch(r"[0-9a-f]{64}", a["addressing_fingerprint"])


def test_addressing_fingerprint_sensitive_to_addressing_changes() -> None:
    """寻址语义指纹仍须对真实寻址改变敏感。"""
    base = _dump()["addressing_fingerprint"]
    variants = {
        "video_mode": _dump(video_mode=1),
        "order": _dump(table_order=0),
        "tables": _dump(memory_offset=1),
        "os_orientation": _dump(
            topology={"status": "ok", "displays": [{"orientation_code": 1}]}
        ),
    }
    seen = {base}
    for name, dump in variants.items():
        assert dump["addressing_fingerprint"] != base, name
        assert dump["addressing_fingerprint"] not in seen, name
        seen.add(dump["addressing_fingerprint"])
    assert len(seen) == 5


# --------------------------------------------------------------------------- #
# 8. 显示方向解码
# --------------------------------------------------------------------------- #


def test_orientation_codes_decode_to_degrees() -> None:
    from scripts._common.display_topology import orientation_degrees

    assert [orientation_degrees(code) for code in range(4)] == [0, 90, 180, 270]
    assert orientation_degrees(9) is None
    assert orientation_degrees(None) is None


# --------------------------------------------------------------------------- #
# 9. dry-run 不碰 SDK
# --------------------------------------------------------------------------- #


class _TrapSDK:
    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"dry-run 访问了 SDK 符号 {name}")


def test_dry_run_never_touches_sdk(monkeypatch: Any, capsys: Any) -> None:
    def trap_sdk() -> Any:
        return _TrapSDK()

    def trap_lock() -> Any:
        raise AssertionError("dry-run 不得加载台面锁实现")

    monkeypatch.setattr(M, "load_sdk", trap_sdk)
    monkeypatch.setattr(M, "unified_module", trap_lock)
    assert M.main([]) == M.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == M.PLAN_SCHEMA
    assert payload["mode"] == "dry-run"
    assert payload["hardware_contacted"] is False
    assert payload["read_only_guard"]["write_symbols_allowed"] == []
    assert "_panel_dump_slm_binding" not in sys.modules


def test_dry_run_plan_is_deterministic(capsys: Any) -> None:
    assert M.main([]) == M.EXIT_OK
    first = capsys.readouterr().out
    assert M.main([]) == M.EXIT_OK
    second = capsys.readouterr().out
    assert first == second


# --------------------------------------------------------------------------- #
# 10. 参数越界拒绝
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", ["0", "129", "-1", "not-a-number"])
def test_max_table_out_of_range_rejected(value: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        M.main(["--max-table", value])
    assert excinfo.value.code != 0


@pytest.mark.parametrize("value", ["4", "-1"])
def test_display_number_out_of_range_rejected(value: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        M.main(["--display-number", value])
    assert excinfo.value.code != 0


def test_dump_rejects_out_of_range_max_table() -> None:
    with pytest.raises(ValueError):
        M.dump_panel_state(make_sdk(), max_table=0)
    with pytest.raises(ValueError):
        M.dump_panel_state(make_sdk(), max_table=129)
