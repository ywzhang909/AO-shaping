# -*- coding: utf-8 -*-
"""离线守卫：``scripts/slm/panel_double_read_gate_20261204.py``（不打开任何设备）。

门的存在理由：2026-12-02 的两次面板态 dump **彼此完全一致**却都是坏的
（``overall_status:"ok"`` 但指纹不是冻结基线），所以「两次读数一致」这种判据会
放行坏面板。本文件锁死的是**逐位等于冻结基线**的判据：

* 通过：两次读都 ok 且两次指纹都等于基线；
* 读 1 非 ok / 读 1 指纹不符 / 读 2 非 ok / 读 2 指纹不符 ⇒ 退出 1；
* 设备不可用（open 失败）⇒ 退出 2；
* plan-only 不 import SDK、不开设备；
* 采集脚本里门**常开**（没有关闭开关）。

假 SDK 复用 ``test_panel_state_dump_20261128.py`` 的 ``make_sdk``，因此这里的
门测试与 dump 测试用的是同一套读原语。
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
GATE_SCRIPT = REPO / "scripts" / "slm" / "panel_double_read_gate_20261204.py"
DUMP_SCRIPT = REPO / "scripts" / "slm" / "panel_state_dump_20261128.py"
ABBA_SCRIPT = (
    REPO / "scripts" / "slm" / "direction_amplitude_abba_capture_20261201.py"
)
PROBES_SCRIPT = REPO / "scripts" / "slm" / "capture_issue247_238_probes_20261128.py"

#: 冻结基线（2026-11-28 基线；见 ``docs/dev/hw_window_20261130_direction_freeze_prereg.md``）。
BASELINE = "c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GATE = _load("panel_double_read_gate_under_test", GATE_SCRIPT)
DUMP = _load("panel_state_dump_for_gate_under_test", DUMP_SCRIPT)
DUMP_TEST = _load(
    "panel_state_dump_test_helpers_under_test",
    REPO / "tests" / "ao_shaping" / "scripts" / "test_panel_state_dump_20261128.py",
)

TOPOLOGY_STUB: dict[str, Any] = {
    "status": "unavailable",
    "reason": "test stub",
}


# --------------------------------------------------------------------------- #
# 假 SDK
# --------------------------------------------------------------------------- #


def _holder(ptr: Any) -> Any:
    """``byref(x)`` 的 CArgObject 取到可写目标。"""
    return getattr(ptr, "_obj", None)


def _set_u32(ptr: Any, value: int) -> None:
    holder = _holder(ptr)
    if holder is not None:
        holder.value = value & 0xFFFFFFFF
        return
    ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value = value & 0xFFFFFFFF


def _fake_sdk(*, open_status: int = 0, **sdk_options: Any) -> Any:
    """假 SDK：默认全表可读；``open_status`` 非 0 模拟 open 失败。"""
    sdk = DUMP_TEST.make_sdk(**sdk_options)
    sdk.SLM_Ctrl_Open = lambda slm_number: open_status
    sdk.SLM_Ctrl_Close = lambda slm_number: 0
    sdk.SLM_Ctrl_ReadSU = lambda slm_number: 0
    return sdk


def _measured_fingerprint(**sdk_options: Any) -> str:
    """假 SDK 在给定参数下算出的寻址指纹（门拿它当「基线」）。"""
    dump = DUMP.dump_panel_state(
        _fake_sdk(**sdk_options),
        slm_number=1,
        max_table=128,
        topology=TOPOLOGY_STUB,
    )
    assert dump["overall_status"] == "ok"
    return str(dump["addressing_fingerprint"])


def _run(
    *,
    sdk: Any | None = None,
    baseline: str = BASELINE,
    gap_s: float = 0.0,
    **sdk_options: Any,
) -> tuple[dict[str, Any], int]:
    """跑一次门（假 SDK；``sleep`` 换成 no-op，不真的等）。"""
    if sdk is None:
        sdk = _fake_sdk(**sdk_options)
    GATE._PANEL_DUMP = DUMP
    original_load_sdk = DUMP.load_sdk
    original_topology = DUMP.probe_display_topology
    DUMP.load_sdk = lambda: sdk
    DUMP.probe_display_topology = lambda: dict(TOPOLOGY_STUB)
    try:
        return GATE.run_gate(
            slm_number=1,
            max_table=128,
            wait_until_idle_s=1.0,
            gap_s=gap_s,
            baseline=baseline,
            sleep=lambda _seconds: None,
        )
    finally:
        DUMP.load_sdk = original_load_sdk
        DUMP.probe_display_topology = original_topology


# --------------------------------------------------------------------------- #
# 1. 通过：两次读都 ok 且都逐位等于基线
# --------------------------------------------------------------------------- #


def test_gate_passes_when_both_readouts_match_baseline() -> None:
    baseline = _measured_fingerprint()
    document, exit_code = _run(baseline=baseline)

    assert exit_code == GATE.EXIT_OK
    assert document["passed"] is True
    assert document["detail"] is None
    assert document["schema"] == GATE.GATE_SCHEMA
    assert document["baseline_addressing_fingerprint"] == baseline
    assert document["readout_1"]["overall_status"] == "ok"
    assert document["readout_2"]["overall_status"] == "ok"
    assert document["readout_1"]["addressing_fingerprint"] == baseline
    assert document["readout_2"]["addressing_fingerprint"] == baseline
    assert document["readout_1"]["failed_reads"] == []
    assert document["readout_2"]["failed_reads"] == []
    assert document["gap_s"] == 0.0
    assert document["exit_codes"] == {
        "ok": GATE.EXIT_OK,
        "error": GATE.EXIT_ERROR,
        "device_unavailable": GATE.EXIT_DEVICE_UNAVAILABLE,
    }


def test_gate_reads_twice_in_one_open_session() -> None:
    """两次读必须落在**同一次** open 会话内（不背对背 open/close）。"""
    baseline = _measured_fingerprint()
    sdk = _fake_sdk()
    opened: list[int] = []
    closed: list[int] = []
    sdk.SLM_Ctrl_Open = lambda slm_number: opened.append(slm_number) or 0
    sdk.SLM_Ctrl_Close = lambda slm_number: closed.append(slm_number) or 0

    document, exit_code = _run(sdk=sdk, baseline=baseline)

    assert exit_code == GATE.EXIT_OK
    assert opened == [1]
    assert closed == [1]
    assert document["readout_1"]["elapsed_s"] >= 0.0
    assert document["readout_2"]["elapsed_s"] >= 0.0


# --------------------------------------------------------------------------- #
# 2. 读 1 非 ok ⇒ 退出 1
# --------------------------------------------------------------------------- #


def test_gate_fails_when_readout_1_not_ok() -> None:
    """读 1 有一张表读失败 ⇒ ``overall_status`` 非 ok ⇒ 门不通过（退出 1）。"""
    baseline = _measured_fingerprint()
    document, exit_code = _run(baseline=baseline, fail_tables=(7,))

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    assert document["detail"] == GATE.DETAIL_READOUT_1_NOT_OK
    assert document["readout_1"]["overall_status"] != "ok"
    assert document["readout_1"]["failed_reads"]


def test_gate_fails_when_readout_1_fingerprint_mismatch() -> None:
    """读 1 指纹不等于基线 ⇒ 退出 1（哪怕读 2 也等于基线）。"""
    baseline = _measured_fingerprint()
    other = _measured_fingerprint(memory_offset=1)
    assert other != baseline

    document, exit_code = _run(baseline=other)

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    assert document["detail"] == GATE.DETAIL_READOUT_1_MISMATCH
    assert document["readout_1"]["overall_status"] == "ok"
    assert document["readout_1"]["addressing_fingerprint"] != other


# --------------------------------------------------------------------------- #
# 3. 读 2 判据
# --------------------------------------------------------------------------- #


def test_gate_fails_when_readout_2_fingerprint_mismatch() -> None:
    """读 1 通过、读 2 指纹漂了 ⇒ 退出 1（两次读**各自**都要等于基线）。"""
    baseline = _measured_fingerprint()
    other = _measured_fingerprint(memory_offset=1)
    assert other != baseline

    sdk = _fake_sdk()
    calls = {"n": 0}
    original_ms = sdk.SLM_Ctrl_ReadMS

    def read_ms(slm_number: int, table: int, memory: Any) -> int:
        calls["n"] += 1
        # 第二遍扫描（calls > 128）时改内存映射 ⇒ 读 2 的指纹与读 1 不同。
        offset = 1 if calls["n"] > 128 else 0
        status = original_ms(slm_number, table, memory)
        if status == 0 and offset:
            _set_u32(memory, table + offset)
        return status

    sdk.SLM_Ctrl_ReadMS = read_ms
    document, exit_code = _run(sdk=sdk, baseline=baseline)

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    assert document["detail"] == GATE.DETAIL_READOUT_2_MISMATCH
    assert document["readout_1"]["overall_status"] == "ok"
    assert document["readout_2"]["overall_status"] == "ok"
    assert document["readout_1"]["addressing_fingerprint"] == baseline
    assert document["readout_2"]["addressing_fingerprint"] != baseline


def test_gate_fails_when_readout_2_not_ok() -> None:
    """读 2 非 ok ⇒ 退出 1。"""
    baseline = _measured_fingerprint()
    sdk = _fake_sdk()
    calls = {"n": 0}
    original_ms = sdk.SLM_Ctrl_ReadMS

    def read_ms(slm_number: int, table: int, memory: Any) -> int:
        calls["n"] += 1
        # 第二遍扫描时让一张表读失败 ⇒ 读 2 的 addressing 不完整。
        if calls["n"] > 128 and table == 9:
            return 1
        return original_ms(slm_number, table, memory)

    sdk.SLM_Ctrl_ReadMS = read_ms
    document, exit_code = _run(sdk=sdk, baseline=baseline)

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    assert document["detail"] == GATE.DETAIL_READOUT_2_NOT_OK


def test_gate_does_not_accept_two_consistent_but_wrong_readouts() -> None:
    """核心判据：两次读**彼此一致**但都不等于基线 ⇒ 门仍然不通过。

    这正是 2026-12-02 那两次坏 dump 的形态（彼此完全一致、却都不是基线）。
    """
    wrong = _measured_fingerprint(memory_offset=1)

    document, exit_code = _run(baseline=BASELINE, memory_offset=1)

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    assert document["readout_1"]["addressing_fingerprint"] == wrong
    assert document["readout_2"]["addressing_fingerprint"] == wrong
    assert wrong != BASELINE
    assert document["detail"] == GATE.DETAIL_READOUT_1_MISMATCH


# --------------------------------------------------------------------------- #
# 3.5 ReadDS 模式感知（2026-12-05 判据校正）
# --------------------------------------------------------------------------- #


def test_gate_passes_when_readds_ng_under_video_mode_0() -> None:
    """``video_mode=0`` 且 ``current_grayscale`` 可读时，ReadDS 的 NG 不计核心失败。

    这是 2026-12-04 失败门禁的真实形态：设备未写相位、无内存槽显示，
    ``SLM_Ctrl_ReadDS`` 返回 1（``SLM_NG``），但身份 / 寻址 / 就绪都健康。
    """
    baseline = _measured_fingerprint()
    sdk = _fake_sdk()
    sdk.SLM_Ctrl_ReadDS = lambda slm_number, memory: 1

    document, exit_code = _run(sdk=sdk, baseline=baseline)

    assert exit_code == GATE.EXIT_OK
    assert document["passed"] is True
    r1 = document["readout_1"]
    assert r1["overall_status"] != "ok"  # dump 层仍记 error，原始值不伪造
    assert r1["core_ok"] is True  # 但门的核心判据通过
    assert "state.displayed_memory_number" in r1["failed_reads"]
    assert r1["readds_mode"] == GATE.READDS_MODE_VIDEO_MODE_0
    assert r1["readds_semantics"] == GATE.READDS_SEM_NON_INFORMATIVE
    assert r1["readds_tolerance_scope"] is True
    assert r1["readds_evidence"]


def test_gate_fails_when_readds_ng_under_dvi() -> None:
    """``video_mode!=0``（DVI）时 ReadDS NG ⇒ 判核心失败（fail-closed）。"""
    baseline = _measured_fingerprint()
    sdk = _fake_sdk(video_mode=1)
    sdk.SLM_Ctrl_ReadDS = lambda slm_number, memory: 1

    document, exit_code = _run(sdk=sdk, baseline=baseline)

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    r1 = document["readout_1"]
    assert r1["core_ok"] is False
    assert r1["readds_mode"] == GATE.READDS_MODE_DVI
    assert r1["readds_semantics"] == GATE.READDS_SEM_FATAL


def test_gate_fails_when_readds_ng_and_video_mode_unreadable() -> None:
    """``video_mode`` 读不到 ⇒ ReadDS NG 无法归因，判核心失败（fail-closed）。"""
    baseline = _measured_fingerprint()
    sdk = _fake_sdk()
    sdk.SLM_Ctrl_ReadVI = lambda slm_number, mode: 1
    sdk.SLM_Ctrl_ReadDS = lambda slm_number, memory: 1

    document, exit_code = _run(sdk=sdk, baseline=baseline)

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    r1 = document["readout_1"]
    assert r1["core_ok"] is False
    assert r1["readds_mode"] == GATE.READDS_MODE_UNKNOWN
    assert r1["readds_semantics"] == GATE.READDS_SEM_FATAL


def test_gate_fails_when_readds_ng_and_grayscale_unreadable() -> None:
    """``current_grayscale`` 读不到 ⇒ ReadDS NG 不属可容忍范围，判核心失败。"""
    baseline = _measured_fingerprint()
    sdk = _fake_sdk()
    sdk.SLM_Ctrl_ReadGS = lambda slm_number, gray: 1
    sdk.SLM_Ctrl_ReadDS = lambda slm_number, memory: 1

    document, exit_code = _run(sdk=sdk, baseline=baseline)

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    r1 = document["readout_1"]
    assert r1["core_ok"] is False
    assert r1["readds_mode"] == GATE.READDS_MODE_VIDEO_MODE_0
    assert r1["readds_semantics"] == GATE.READDS_SEM_FATAL


def test_gate_fails_when_identity_core_missing() -> None:
    """身份核心读不到 ⇒ 判核心失败（即使 ReadDS 容忍条件满足）。"""
    baseline = _measured_fingerprint()
    document, exit_code = _run(
        baseline=baseline,
        omit=(
            "SLM_Ctrl_ReadPN",
            "SLM_Ctrl_ReadVR",
            "SLM_Ctrl_ReadPS",
        ),
    )

    assert exit_code == GATE.EXIT_ERROR
    assert document["passed"] is False
    assert document["readout_1"]["core_ok"] is False
    assert document["detail"] == GATE.DETAIL_READOUT_1_NOT_OK


# --------------------------------------------------------------------------- #
# 4. 设备不可用 ⇒ 退出 2
# --------------------------------------------------------------------------- #


def test_gate_reports_device_unavailable_on_open_failure() -> None:
    """``SLM_Ctrl_Open`` 失败 ⇒ 退出 2（不是「面板态异常」的退出 1）。"""
    document, exit_code = _run(open_status=-10002)

    assert exit_code == GATE.EXIT_DEVICE_UNAVAILABLE
    assert document["passed"] is False
    assert document["detail"] == GATE.DETAIL_DEVICE_UNAVAILABLE
    assert document["release"]["slm_open_status"] == -10002
    assert document["release"]["device_unreachable"] is True


def test_gate_reports_device_unavailable_when_sdk_missing() -> None:
    """SDK binding 缺失 ⇒ 退出 2。"""
    GATE._PANEL_DUMP = DUMP
    original_load_sdk = DUMP.load_sdk

    def _boom() -> Any:
        raise ImportError("no SDK binding")

    DUMP.load_sdk = _boom
    try:
        document, exit_code = GATE.run_gate(slm_number=1, sleep=lambda _s: None)
    finally:
        DUMP.load_sdk = original_load_sdk

    assert exit_code == GATE.EXIT_DEVICE_UNAVAILABLE
    assert document["detail"] == GATE.DETAIL_DEVICE_UNAVAILABLE
    assert "no SDK binding" in document["release"]["sdk_load_error"]


# --------------------------------------------------------------------------- #
# 5. plan-only：不 import SDK、不开设备
# --------------------------------------------------------------------------- #


def test_plan_only_does_not_import_sdk_or_touch_device(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """plan-only：退出 0、打印确定性 plan、**不** import SDK、**不**写产物。"""
    out = tmp_path / "run"
    code = GATE.main(["--out", str(out)])
    printed = capsys.readouterr().out

    assert code == GATE.EXIT_OK
    payload = json.loads(printed)
    assert payload["schema"] == GATE.PLAN_SCHEMA
    assert payload["mode"] == "dry-run"
    assert payload["hardware_contacted"] is False
    assert payload["slm_number"] == GATE.FROZEN_SLM_NUMBER
    assert payload["max_table"] == GATE.FROZEN_MAX_TABLE
    assert payload["gap_s"] == GATE.DEFAULT_GAP_S
    assert payload["baseline_addressing_fingerprint"] == BASELINE
    assert payload["readouts"] == 2
    assert not out.exists()


def test_plan_only_cli_does_not_load_sdk_binding(tmp_path: Path) -> None:
    """跑真 CLI（子进程）确认 plan-only 路径**不** import SDK binding。"""
    out = tmp_path / "run"
    completed = subprocess.run(
        [
            sys.executable,
            str(GATE_SCRIPT),
            "--out",
            str(out),
        ],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["mode"] == "dry-run"
    assert payload["hardware_contacted"] is False
    assert not out.exists()


def test_gate_source_has_no_write_class_sdk_symbols() -> None:
    """只读守卫：门源码不得出现写类 SDK 符号（按 AST 取字符串常量）。"""
    source = GATE_SCRIPT.read_text(encoding="utf-8")
    for token in ("SLM_Ctrl_Write", "SLM_Ctrl_Reboot", "SLM_Disp_Data"):
        assert token not in source, token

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
            symbol.startswith(DUMP.READONLY_PREFIXES)
            or symbol in DUMP.LIFECYCLE_SYMBOLS
        ), symbol


def test_gate_never_calls_the_driver_class_open() -> None:
    """门不得走驱动类 ``Santec.open()``（它末尾会下发 video 模式写类调用）。"""
    tree = ast.parse(GATE_SCRIPT.read_text(encoding="utf-8"))
    imported = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for node in node.names
    }
    assert "Santec" not in imported
    assert not any(
        isinstance(node, ast.Attribute) and node.attr == "open"
        for node in ast.walk(tree)
    )


# --------------------------------------------------------------------------- #
# 6. 采集脚本里门常开
# --------------------------------------------------------------------------- #


def test_abba_capture_script_has_gate_wired_on_by_default() -> None:
    """主采集脚本：门常开（无 ``--no-panel-gate`` 开关），且基线是冻结值。"""
    abba = _load("abba_capture_for_gate_under_test", ABBA_SCRIPT)

    assert abba.PANEL_GATE_BASELINE == BASELINE
    assert abba.PANEL_GATE_NAME == "panel_gate.json"
    assert callable(abba.run_panel_gate)
    # 门不可关闭：CLI 里不存在任何关闭开关。
    parser_actions = [
        action
        for action in abba.build_parser()._actions
        if isinstance(action.dest, str)
    ]
    assert not any("panel_gate" in action.dest for action in parser_actions)
    assert "no-panel-gate" not in ABBA_SCRIPT.read_text(encoding="utf-8")


def test_probes_capture_script_has_gate_wired_on_by_default() -> None:
    """次采集脚本：门常开（无关闭开关）。"""
    probes = _load("issue247_238_probes_for_gate_under_test", PROBES_SCRIPT)

    assert probes.PANEL_GATE_BASELINE == BASELINE
    assert probes.PANEL_GATE_NAME == "panel_gate.json"
    assert callable(probes.run_panel_gate)
    assert "no-panel-gate" not in PROBES_SCRIPT.read_text(encoding="utf-8")


def test_abba_plan_records_gate_enabled() -> None:
    """plan 记录里写明门是开着的（含基线），便于事后审计。"""
    abba = _load("abba_capture_plan_gate_under_test", ABBA_SCRIPT)
    source = ABBA_SCRIPT.read_text(encoding="utf-8")
    assert '"panel_gate"' in source
    assert '"enabled": True' in source
    assert abba.PANEL_GATE_BASELINE == BASELINE


def test_probes_plan_records_gate_enabled() -> None:
    probes = _load("issue247_238_probes_plan_gate_under_test", PROBES_SCRIPT)
    source = PROBES_SCRIPT.read_text(encoding="utf-8")
    assert '"panel_gate"' in source
    assert '"enabled": True' in source
    assert probes.PANEL_GATE_BASELINE == BASELINE


# --------------------------------------------------------------------------- #
# 7. 硬件纪律：门会 open/close 一次，门前后各要一个 >=200 s 边界
# --------------------------------------------------------------------------- #


def test_abba_capture_cools_down_before_and_after_the_gate() -> None:
    """主采集：探针→门、门→采集 两处相邻 open 都由持锁空等隔开。

    顺序断言（源码顺序即执行顺序）：``wait_until_idle`` 的内置探针先
    open/close 一次，所以门前要空等；门自己也 open/close 一次，所以门后到
    ``capture.capture`` 之前还要空等一次。
    """
    source = ABBA_SCRIPT.read_text(encoding="utf-8")
    pre_gate_wait = source.index("再跑面板双读门")
    gate_call = source.index("gate_document, gate_exit = run_panel_gate(")
    post_gate_wait = source.index("再开采集设备")
    capture_open = source.index("namespace = SimpleNamespace(")
    assert pre_gate_wait < gate_call < post_gate_wait < capture_open


def test_abba_post_acquire_delay_help_declares_two_waits() -> None:
    """``--post-acquire-delay-s`` 在门前后各空等一次（帮助文本须写明）。"""
    abba = _load("abba_capture_delay_help_under_test", ABBA_SCRIPT)
    actions = {a.dest: a for a in abba.build_parser()._actions}
    action = actions["post_acquire_delay_s"]
    assert action.default == 0.0
    assert "各空等一次" in action.help


def test_probes_post_gate_delay_defaults_to_210s() -> None:
    """次采集：门后默认持锁空等 210 s（门→采集 >=200 s），并写进 plan 审计。"""
    probes = _load("issue247_238_probes_delay_under_test", PROBES_SCRIPT)
    args = probes.build_parser().parse_args(["--out", "x"])
    assert args.post_acquire_delay_s == 210.0

    record = probes.plan(args)
    assert record["panel_gate"]["post_gate_delay_s"] == 210.0


def test_probes_sleeps_after_gate_before_opening_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """功能守卫：门通过后先空等、再开采集设备（顺序不得反）。"""
    probes = _load("issue247_238_probes_delay_order_under_test", PROBES_SCRIPT)
    events: list[str] = []
    real_time = probes.time

    class _Lock:
        def release(self) -> None:
            events.append("lock_release")

    def _open_devices(_args: Any) -> Any:
        events.append("open_devices")
        raise RuntimeError("sentinel: test stops before touching hardware")

    monkeypatch.setattr(probes, "acquire_device_lock", lambda _wait: _Lock())
    monkeypatch.setattr(
        probes,
        "run_panel_gate",
        lambda **_kwargs: ({"passed": True, "detail": None}, 0),
    )
    monkeypatch.setattr(probes, "_open_devices", _open_devices)
    monkeypatch.setattr(
        probes,
        "time",
        SimpleNamespace(
            monotonic=real_time.monotonic,
            sleep=lambda seconds: events.append(f"sleep:{seconds}"),
        ),
    )

    args = probes.build_parser().parse_args(["--out", str(tmp_path / "run")])
    code = probes.execute(args, probes.plan(args))

    assert code == probes.EXIT_ERROR  # 哨兵异常被既有 abort 契约吞成 error
    assert "sleep:210.0" in events
    assert events.index("sleep:210.0") < events.index("open_devices")
    assert (tmp_path / "run" / "panel_gate.json").exists()


# --------------------------------------------------------------------------- #
# 8. 独立 CLI：--execute 也要守台面锁（取不到 = 不接触设备）
# --------------------------------------------------------------------------- #


def test_gate_execute_without_bench_lock_writes_evidence_and_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """取不到台面锁 ⇒ 退出 2、落 fail-closed 证据、**不**跑门（不开设备）。"""
    out = tmp_path / "run"
    ran: list[str] = []
    monkeypatch.setattr(GATE, "_acquire_bench_lock", lambda _wait: None)
    monkeypatch.setattr(GATE, "run_gate", lambda **_kwargs: ran.append("run_gate"))

    code = GATE.main(["--out", str(out), "--execute"])
    document = json.loads((out / "panel_gate.json").read_text(encoding="utf-8"))

    assert code == GATE.EXIT_DEVICE_UNAVAILABLE
    assert ran == []
    assert document["passed"] is False
    assert document["detail"] == GATE.DETAIL_DEVICE_UNAVAILABLE
    assert document["bench_lock"] == {"acquired": False, "wait_s": 120.0}


def test_gate_execute_releases_bench_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--execute`` 取到锁后必须释放，并把锁记录写进 panel_gate.json。"""
    events: list[str] = []

    class _Lock:
        def release(self) -> None:
            events.append("release")

    def _fake_run_gate(**_kwargs: Any) -> tuple[dict[str, Any], int]:
        return (
            GATE.build_gate_document(
                {
                    "passed": True,
                    "detail": None,
                    "baseline_addressing_fingerprint": BASELINE,
                    "gap_s": 5.0,
                    "readout_1": {"overall_status": "ok"},
                    "readout_2": {"overall_status": "ok"},
                },
                exit_code=GATE.EXIT_OK,
            ),
            GATE.EXIT_OK,
        )

    out = tmp_path / "run"
    monkeypatch.setattr(GATE, "_acquire_bench_lock", lambda _wait: _Lock())
    monkeypatch.setattr(GATE, "run_gate", _fake_run_gate)

    code = GATE.main(["--out", str(out), "--execute"])
    document = json.loads((out / "panel_gate.json").read_text(encoding="utf-8"))

    assert code == GATE.EXIT_OK
    assert events == ["release"]
    assert document["bench_lock"]["acquired"] is True
    assert document["bench_lock"]["released"] is True
