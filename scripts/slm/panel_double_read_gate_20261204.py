#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""面板双读门（2026-12-04）：采集前只读复核面板寻址态，判据 = 双读**逐位等于冻结基线**。

为什么要有这道门
----------------
T1 排查发现 2026-12-02 的两次面板态 dump（``data/debug/panel_state_dump_20261128/
20261202T110634Z``、``20261202T112010Z``）**都是** ``overall_status:"ok"``、
``core.ok:true``，但 ``addressing_fingerprint`` 是伪造值 ``51a082…5cf``（不是冻结
基线 ``c1a9af…152``），且 Drive 固件版本为空、序列号是 ``00000001 0322`` —— 驱动板
处于异常状态。这两次 dump **彼此完全一致**，因此「连续两次读数一致」这种判据会
**放行**一个坏掉的面板态。

所以本门的判据不是「两次读数相同」，而是**两次读数都逐位等于冻结基线**：

* 冻结基线 = ``c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152``
  （2026-11-28 基线；2026-12-03 断电重启后复核仍是该值。见
  ``report/shape_trials/direction_amplitude_abba_20261201/panel_dump/20261203T112002Z/
  panel_state_dump.json`` 与 ``docs/dev/hw_window_20261130_direction_freeze_prereg.md`` §P0-a）。
* 每次读都要求核心判据通过（见下方「ReadDS 模式感知」）**且** ``addressing_fingerprint``
  逐位等于基线；
* 两次读都在**同一次** open 会话内完成（不背对背 open/close），中间间隔
  ``--gap-s``（默认 5 s）。

ReadDS 模式感知（2026-12-05 判据校正）
---------------------------------------
``SLM_Ctrl_ReadDS`` 的返回值只说明「当前是否存在内存槽显示」：
``set_grayscale`` 模式无内存槽显示、``ReadDS=1`` 可正常（见
``src/ao_shaping/drivers/slm/santec/driver.py:176-181`` 与
``src/ao_shaping/drivers/slm/AGENTS.md:104``），但 **``video_mode=0`` 并不能唯一
标识 ``set_grayscale`` 模式**——失败门禁与冻结基线都是 ``video_mode=0``，前者因未写
相位而 ``ReadDS`` 读不到槽，后者因 dump 前有采集会话写过相位而读到 ``26``。因此：

* ``video_mode`` 可读且为 0、且 ``current_grayscale`` 可读时，``ReadDS`` 的
  ok/NG 对面板健康**不具诊断力**：其原始 ok/status/value 一律记录进
  ``readds_*`` 审计字段，NG **不计核心失败**；
* ``video_mode`` 读取失败、``video_mode!=0``、或 ReadDS 之外任一核心项
  （身份核心 / 寻址完整性 / 就绪）失败 ⇒ 该次读判失败（fail-closed），
  ReadDS 的 NG 按 ``fatal`` 语义记录；
* 设备健康证据仍由 **寻址指纹逐位等于冻结基线 + 身份核心 + 寻址全表 + 就绪**
  承载，本修订**不新增**设备健康证据，只是承认 ReadDS 在该模式下不具诊断力；
* 所有数字阈值与冻结基线**不变**。

只读契约
--------
复用 ``panel_state_dump_20261128.py`` 的只读原语：只允许 ``SLM_Ctrl_Read*`` /
``SLM_Disp_Info*`` 与生命周期 open/close；**不**经驱动类 ``Santec.open()``
（它末尾会下发 video 模式写类调用）。未给 ``--execute`` 时只打印确定性 plan：
**不 import SDK、不开设备、不取台面锁**。

硬件纪律：``--execute`` 会 open/close 一次 SLM。``--wait-until-idle`` 只保证
先拿到台面锁，**不保证**与上一次会话 close 的间隔 ≥200 s（SLM #1 背靠背 open/close
<200 s 会假死），单独排队跑本脚本时仍须由调用方持锁空等；接在采集脚本里时，
间隔由采集脚本的 ``--post-acquire-delay-s`` 在门前后各空等一次来保证。

退出码：0 = 门通过；1 = 门不通过（读数非 ok / 指纹与基线不一致）；2 = 设备不可用
（``SLM_Ctrl_Open`` 失败 / ``-10002`` / 陈旧句柄）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
for _entry in (_SRC, _REPO):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

PLAN_SCHEMA = "panel-double-read-gate-plan/v1"
GATE_SCHEMA = "panel-double-read-gate/1"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_DEVICE_UNAVAILABLE = 2

#: 冻结基线（sha256 of the canonical addressing fingerprint fields）。
DEFAULT_BASELINE_ADDRESSING_FINGERPRINT = (
    "c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152"
)

#: 预注册的 dump 参数（``docs/dev/hw_window_20261128_panel_state_dump_prereg.md`` §2）。
FROZEN_SLM_NUMBER = 1
FROZEN_MAX_TABLE = 128
FROZEN_WAIT_UNTIL_IDLE_S = 120.0

#: 两次读之间的间隔（默认 5 s）。
DEFAULT_GAP_S = 5.0

#: 失败原因文案（``detail`` 字段）。
DETAIL_READOUT_1_NOT_OK = "readout 1 not ok"
DETAIL_READOUT_1_MISMATCH = "readout 1 fingerprint mismatch"
DETAIL_READOUT_2_NOT_OK = "readout 2 not ok"
DETAIL_READOUT_2_MISMATCH = "readout 2 fingerprint mismatch"
DETAIL_DEVICE_UNAVAILABLE = "device unavailable"

#: 设备不可用的判据（``hardware_discipline.md``：``-10002`` = 未找到 USB 设备）。
DEVICE_UNAVAILABLE_CODES = (-10002, -1000)

#: ReadDS 模式感知：``readds_mode`` 的取值（``video_mode`` 来自 ``SLM_Ctrl_ReadVI``）。
READDS_MODE_VIDEO_MODE_0 = "video_mode_0"
READDS_MODE_DVI = "dvi"
READDS_MODE_UNKNOWN = "unknown"

#: ReadDS 模式感知：``readds_semantics`` 的取值。
READDS_SEM_OK = "ok"
READDS_SEM_NON_INFORMATIVE = "non_informative_video_mode_0"
READDS_SEM_FATAL = "fatal"

#: 门禁判据策略（2026-12-05 判据校正；记录进 ``panel_gate.json`` 的 ``policy`` 块）。
GATE_POLICY: dict[str, Any] = {
    "schema": "panel-double-read-gate-policy/v1",
    "readds_non_informative_scope": {
        "video_mode_read_ok": True,
        "video_mode_value": 0,
        "current_grayscale_read_ok": True,
    },
    "readds_core_failure_when": [
        "video_mode_read_failed",
        "video_mode_not_zero",
        "other_core_read_failed",
    ],
    "device_health_evidence": [
        "addressing_fingerprint_bitwise_equal_baseline",
        "identity_core_read",
        "addressing_table_complete",
        "ready_polls",
    ],
    "numeric_thresholds_changed": False,
    "baseline_addressing_fingerprint_unchanged": True,
}


# --------------------------------------------------------------------------- #
# 只读原语复用
# --------------------------------------------------------------------------- #


def _load_module(name: str, path: Path) -> ModuleType:
    """按文件路径加载模块（登记 ``sys.modules``，dataclass 模块需要）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name!r} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_PANEL_DUMP: ModuleType | None = None


def panel_dump_module() -> ModuleType:
    """加载 ``panel_state_dump_20261128``（只读原语的唯一来源）。

    进程内缓存：同一次调用链（采集脚本 → 门 → dump）只加载一份，
    便于离线测试替换 ``load_sdk`` 等入口。
    """
    global _PANEL_DUMP
    if _PANEL_DUMP is None:
        _PANEL_DUMP = _load_module(
            "_panel_double_read_gate_dump_source",
            Path(__file__).resolve().with_name("panel_state_dump_20261128.py"),
        )
    return _PANEL_DUMP


# --------------------------------------------------------------------------- #
# 门逻辑（纯计算，可离线测试）
# --------------------------------------------------------------------------- #


def _readout_record(dump: dict[str, Any], elapsed_s: float) -> dict[str, Any]:
    """把一次 dump 压成门用的读数记录（含 ReadDS 模式感知语义）。"""
    failed = dump.get("failed_reads")
    state = dump.get("state") or {}
    video_mode = state.get("video_mode") or {}
    grayscale = state.get("current_grayscale") or {}
    displayed = state.get("displayed_memory_number") or {}

    if video_mode.get("ok") is True:
        if video_mode.get("value") == 0:
            mode = READDS_MODE_VIDEO_MODE_0
        else:
            mode = READDS_MODE_DVI
    else:
        mode = READDS_MODE_UNKNOWN

    # 仅当 video_mode 可读且为 0、且 current_grayscale 可读时，ReadDS 的 NG
    # 才不具诊断力；其它任何情况（video_mode 读不到 / !=0 / 其它核心项失败）
    # 都不能把 ReadDS 的 NG 当作可容忍，保持 fail-closed。
    tolerance_scope = mode == READDS_MODE_VIDEO_MODE_0 and grayscale.get("ok") is True
    if displayed.get("ok") is True:
        semantics = READDS_SEM_OK
    elif tolerance_scope:
        semantics = READDS_SEM_NON_INFORMATIVE
    else:
        semantics = READDS_SEM_FATAL

    core = dump.get("core") or {}
    identity_core = core.get("identity_core_read") or []
    state_core = core.get("state_core_read") or {}
    addressing_complete = bool(core.get("addressing_complete"))
    ds_ignored = semantics == READDS_SEM_NON_INFORMATIVE
    core_ok = (
        bool(identity_core)
        and addressing_complete
        and state_core.get("video_mode") is True
        and state_core.get("current_grayscale") is True
        and (state_core.get("displayed_memory_number") is True or ds_ignored)
    )

    evidence = (
        "ReadDS 只说明当前是否存在内存槽显示；"
        "src/ao_shaping/drivers/slm/santec/driver.py:176-181 与 "
        "src/ao_shaping/drivers/slm/AGENTS.md:104 记载 set_grayscale 模式无内存槽显示、"
        "ReadDS=1 可正常，但 video_mode=0 不能唯一标识该模式；"
        "失败门禁 video_mode=0 且未写相位 → ReadDS NG，冻结基线 video_mode=0 且此前有"
        "采集会话写过相位 → ReadDS=26；故 video_mode=0 且 current_grayscale 可读时 "
        "ReadDS 的 ok/NG 不具诊断力。"
    )

    return {
        "overall_status": dump.get("overall_status"),
        "core_ok": core_ok,
        "addressing_fingerprint": dump.get("addressing_fingerprint"),
        "failed_reads": list(failed) if isinstance(failed, list) else [],
        "elapsed_s": round(float(elapsed_s), 3),
        "state": {
            "video_mode": video_mode,
            "current_grayscale": grayscale,
            "displayed_memory_number": displayed,
        },
        "readds_mode": mode,
        "readds_semantics": semantics,
        "readds_tolerance_scope": tolerance_scope,
        "readds_evidence": evidence,
    }


def _readout_ok(record: dict[str, Any]) -> bool:
    """一次读数是否「核心判据通过」（模式感知后的 ``core_ok``）。

    缺 ``core_ok`` 字段一律 fail-closed（缺字段不得当作通过，与
    ``hw_window_20261130_axis_route_assert`` 的 ``not_assessable`` 口径一致）。
    """
    return record.get("core_ok") is True


def _readout_matches_baseline(
    record: dict[str, Any], baseline: str
) -> bool:
    """一次读数的寻址指纹是否逐位等于冻结基线。"""
    measured = record.get("addressing_fingerprint")
    if not isinstance(measured, str) or not measured.strip():
        return False
    return measured.strip().lower() == baseline.strip().lower()


def evaluate_gate(
    readout_1: dict[str, Any],
    readout_2: dict[str, Any],
    *,
    baseline: str = DEFAULT_BASELINE_ADDRESSING_FINGERPRINT,
    gap_s: float = DEFAULT_GAP_S,
) -> dict[str, Any]:
    """双读判据（纯函数）：两次读都 ok 且都逐位等于基线才通过。

    ``readout_1`` / ``readout_2`` 缺字段一律 fail-closed：字段缺失 ⇒ 该读数不
    通过，**不重算指纹、不猜测**（与 ``hw_window_20261130_axis_route_assert`` 的
    ``not_assessable`` 口径一致：缺字段不得当作通过）。
    """
    detail: str | None = None
    if not _readout_ok(readout_1):
        detail = DETAIL_READOUT_1_NOT_OK
    elif not _readout_matches_baseline(readout_1, baseline):
        detail = DETAIL_READOUT_1_MISMATCH
    elif not _readout_ok(readout_2):
        detail = DETAIL_READOUT_2_NOT_OK
    elif not _readout_matches_baseline(readout_2, baseline):
        detail = DETAIL_READOUT_2_MISMATCH
    return {
        "passed": detail is None,
        "detail": detail,
        "baseline_addressing_fingerprint": baseline,
        "gap_s": float(gap_s),
        "readout_1": readout_1,
        "readout_2": readout_2,
        "policy": GATE_POLICY,
    }


def build_gate_document(
    evaluation: dict[str, Any],
    *,
    exit_code: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """拼装 ``panel_gate.json`` 文档（schema ``panel-double-read-gate/1``）。"""
    document: dict[str, Any] = {
        "schema": GATE_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(
            timespec="microseconds"
        ),
        "baseline_addressing_fingerprint": evaluation["baseline_addressing_fingerprint"],
        "readout_1": evaluation["readout_1"],
        "readout_2": evaluation["readout_2"],
        "gap_s": evaluation["gap_s"],
        "policy": evaluation.get("policy", GATE_POLICY),
        "passed": evaluation["passed"],
        "detail": evaluation["detail"],
        "exit_codes": {
            "ok": EXIT_OK,
            "error": EXIT_ERROR,
            "device_unavailable": EXIT_DEVICE_UNAVAILABLE,
        },
        "exit_code": int(exit_code),
    }
    if extra:
        document.update(extra)
    return document


def write_gate_json(path: Path, document: dict[str, Any]) -> None:
    """写 ``panel_gate.json``。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# 执行（唯一接触设备的路径）
# --------------------------------------------------------------------------- #


def _is_device_unavailable(status: Any) -> bool:
    """``-10002`` / ``-1000`` 判为设备不可达（不是锁冲突，不重试）。"""
    try:
        code = int(status)
    except (TypeError, ValueError):
        return False
    return code in DEVICE_UNAVAILABLE_CODES


def _message_is_device_unavailable(message: str) -> bool:
    """异常文本里带 ``-10002`` / ``-1000`` ⇒ 设备不可达（陈旧句柄 / 未枚举）。"""
    return any(str(code) in message for code in DEVICE_UNAVAILABLE_CODES)


def run_gate(
    *,
    slm_number: int = FROZEN_SLM_NUMBER,
    max_table: int = FROZEN_MAX_TABLE,
    wait_until_idle_s: float = FROZEN_WAIT_UNTIL_IDLE_S,
    gap_s: float = DEFAULT_GAP_S,
    baseline: str = DEFAULT_BASELINE_ADDRESSING_FINGERPRINT,
    display_number: int | None = None,
    topology: dict[str, Any] | None = None,
    sleep: Any = time.sleep,
) -> tuple[dict[str, Any], int]:
    """同一次 open 会话内连续读两次，返回 ``(门文档, 退出码)``。

    这是**唯一**接触设备的路径；调用方负责取台面锁与写产物。
    """
    dump_module = panel_dump_module()
    slm_ok = dump_module.SLM_OK

    sdk: Any | None = None
    open_status: int | None = None
    close_status: int | None = None
    release: dict[str, Any] = {"read_only": True}

    dumps: list[dict[str, Any]] = []
    elapsed: list[float] = []
    evaluation: dict[str, Any] | None = None
    exit_code = EXIT_DEVICE_UNAVAILABLE

    try:
        sdk = dump_module.load_sdk()
    except Exception as exc:
        release["sdk_load_error"] = f"{type(exc).__name__}: {exc}"
        sdk = None

    if sdk is not None:
        try:
            open_status = dump_module._call(sdk, "SLM_Ctrl_Open", int(slm_number))
            release["slm_open_status"] = open_status
            release["device_unreachable"] = _is_device_unavailable(open_status)
            if open_status == slm_ok:
                ready, ready_polls = dump_module.wait_until_ready(
                    sdk, int(slm_number), float(wait_until_idle_s)
                )
                release["ready_polls"] = len(ready_polls)
                if not ready:
                    release["ready_error"] = (
                        "SLM_Ctrl_ReadSU 未在等待窗口内返回 SLM_OK（设备忙）"
                    )
                else:
                    # 显示拓扑探一次、两次读共用：否则两次读之间拓扑抖动会让两个
                    # 指纹天然不同（``os_orientation`` 是指纹输入），门就永远过不了。
                    resolved_topology = (
                        dict(topology)
                        if topology is not None
                        else dump_module.probe_display_topology()
                    )
                    for index in range(2):
                        started = time.monotonic()
                        dumps.append(
                            dump_module.dump_panel_state(
                                sdk,
                                slm_number=int(slm_number),
                                max_table=int(max_table),
                                display_number=display_number,
                                topology=resolved_topology,
                            )
                        )
                        elapsed.append(time.monotonic() - started)
                        if index == 0:
                            sleep(float(gap_s))
                    evaluation = evaluate_gate(
                        _readout_record(dumps[0], elapsed[0]),
                        _readout_record(dumps[1], elapsed[1]),
                        baseline=baseline,
                        gap_s=gap_s,
                    )
                    exit_code = EXIT_OK if evaluation["passed"] else EXIT_ERROR
        except Exception as exc:
            release["error"] = f"{type(exc).__name__}: {exc}"
            # 陈旧句柄 / USB 未枚举的报错里带 -10002（见 hardware_discipline.md）：
            # 那属「设备不可用」而不是「面板态异常」。
            release["device_unreachable"] = _message_is_device_unavailable(str(exc))
        finally:
            if sdk is not None and open_status == slm_ok:
                try:
                    close_status = dump_module._call(
                        sdk, "SLM_Ctrl_Close", int(slm_number)
                    )
                except Exception as exc:  # pragma: no cover - 面向操作者的保护
                    release["slm_close_error"] = f"{type(exc).__name__}: {exc}"
            release["slm_close_status"] = close_status
            release["slm_released"] = bool(
                sdk is not None and open_status == slm_ok and close_status == slm_ok
            )

    if evaluation is None:
        # 设备不可用（open 失败 / -10002 / 陈旧句柄 / 忙超时）：读数不存在，
        # 不能记成「读数非 ok」，否则与真正的面板态异常混为一谈。
        evaluation = evaluate_gate(
            _readout_record({}, 0.0),
            _readout_record({}, 0.0),
            baseline=baseline,
            gap_s=gap_s,
        )
        evaluation["passed"] = False
        evaluation["detail"] = DETAIL_DEVICE_UNAVAILABLE
        exit_code = EXIT_DEVICE_UNAVAILABLE

    return (
        build_gate_document(
            evaluation,
            exit_code=exit_code,
            extra={"release": release},
        ),
        exit_code,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    """CLI 定义；默认 plan-only。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="产物目录（写 panel_gate.json）",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="默认 dry-run（只打印 plan，不 import SDK、不开设备）；加此开关才开设备",
    )
    parser.add_argument("--slm-number", type=int, default=FROZEN_SLM_NUMBER)
    parser.add_argument("--max-table", type=int, default=FROZEN_MAX_TABLE)
    parser.add_argument(
        "--wait-until-idle", type=float, default=FROZEN_WAIT_UNTIL_IDLE_S, metavar="S"
    )
    parser.add_argument("--gap-s", type=float, default=DEFAULT_GAP_S, metavar="S")
    parser.add_argument(
        "--baseline-addressing-fingerprint",
        default=DEFAULT_BASELINE_ADDRESSING_FINGERPRINT,
        help="冻结基线的 addressing_fingerprint（sha256 字符串）",
    )
    return parser


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """确定性 dry-run plan；不含时间戳 / PID / 随机量。"""
    return {
        "schema": PLAN_SCHEMA,
        "mode": "execute" if args.execute else "dry-run",
        "hardware_contacted": False,
        "slm_number": int(args.slm_number),
        "max_table": int(args.max_table),
        "wait_until_idle_s": float(args.wait_until_idle),
        "gap_s": float(args.gap_s),
        "baseline_addressing_fingerprint": str(args.baseline_addressing_fingerprint),
        "out": str(args.out),
        "readouts": 2,
        "bench_lock": "acquired on --execute (poll bench.lock only; no SDK)",
        "exit_codes": {
            "ok": EXIT_OK,
            "error": EXIT_ERROR,
            "device_unavailable": EXIT_DEVICE_UNAVAILABLE,
        },
    }


def _acquire_bench_lock(wait_s: float) -> Any | None:
    """按仓库约定取台面锁（只轮询 ``bench.lock``，不碰设备）。"""
    unified = panel_dump_module().unified_module()
    return unified.acquire_device_lock(float(wait_s))


def _device_unavailable_document(
    args: argparse.Namespace, *, error: str | None = None
) -> dict[str, Any]:
    """取锁失败 / 未预期异常时的 fail-closed 文档（读数空缺，不得当作通过）。"""
    evaluation: dict[str, Any] = {
        "passed": False,
        "detail": DETAIL_DEVICE_UNAVAILABLE,
        "baseline_addressing_fingerprint":
            str(args.baseline_addressing_fingerprint),
        "gap_s": float(args.gap_s),
        "readout_1": {},
        "readout_2": {},
    }
    extra: dict[str, Any] = {}
    if error is not None:
        extra["error"] = error
    return build_gate_document(
        evaluation, exit_code=EXIT_DEVICE_UNAVAILABLE, extra=extra
    )


def main(argv: list[str] | None = None) -> int:
    """CLI 入口：默认 plan-only；``--execute`` 才开设备。

    ``--execute`` 与仓库其它硬件脚本一致：先取台面锁（``bench.lock``，只轮询
    锁文件、不碰设备），取不到 → 不接触设备，退出码 2；取到后开一次 SLM 只读
    会话读两次、关设备、放锁，落 ``panel_gate.json``。
    """
    args = build_parser().parse_args(argv)
    plan_record = build_plan(args)
    if not args.execute:
        print(json.dumps(plan_record, ensure_ascii=False, indent=2))
        return EXIT_OK

    bench_lock = _acquire_bench_lock(float(args.wait_until_idle))
    if bench_lock is None:
        document = _device_unavailable_document(args)
        document["bench_lock"] = {
            "acquired": False,
            "wait_s": float(args.wait_until_idle),
        }
        print(
            f"[panel-gate] 未取得台面锁（等待 {args.wait_until_idle} s）；"
            "本次未接触设备",
            file=sys.stderr,
        )
        write_gate_json(Path(args.out) / "panel_gate.json", document)
        print(json.dumps(document, ensure_ascii=False, indent=2, default=str))
        return EXIT_DEVICE_UNAVAILABLE

    document: dict[str, Any] = _device_unavailable_document(args)
    exit_code = EXIT_DEVICE_UNAVAILABLE
    lock_record: dict[str, Any] = {
        "acquired": True,
        "wait_s": float(args.wait_until_idle),
        "released": None,
    }
    try:
        document, exit_code = run_gate(
            slm_number=int(args.slm_number),
            max_table=int(args.max_table),
            wait_until_idle_s=float(args.wait_until_idle),
            gap_s=float(args.gap_s),
            baseline=str(args.baseline_addressing_fingerprint),
        )
    except Exception as exc:  # pragma: no cover - 面向操作者的保护
        document = _device_unavailable_document(
            args, error=f"{type(exc).__name__}: {exc}"
        )
        exit_code = EXIT_DEVICE_UNAVAILABLE
    finally:
        try:
            bench_lock.release()
            lock_record["released"] = True
        except Exception as exc:  # pragma: no cover - 面向操作者的保护
            lock_record["release_error"] = f"{type(exc).__name__}: {exc}"
            print(f"WARNING: bench lock release failed: {exc!r}", file=sys.stderr)

    document["bench_lock"] = lock_record
    write_gate_json(Path(args.out) / "panel_gate.json", document)
    print(json.dumps(document, ensure_ascii=False, indent=2, default=str))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
