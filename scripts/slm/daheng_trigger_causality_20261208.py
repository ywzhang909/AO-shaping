"""大恒相机「触发态因果」上机实验（S0 → A → B → C → D → R，2026-12-08）。

目的
----
**主动制造零帧现场**，用来证明「连续模式下 ``TriggerMode=On`` 且不发显式触发
⇒ 取流完全零帧」这一机制**是否存在**，而不是复现 2026-12-04 09:45 那次首帧
5 s 超时事件。12-04 现场没有任何触发寄存器 / 缓冲数 / 逐帧回读，H1–H5 对那次
现场仍无法判别；本实验的结论只能落在「机制成立 / 不成立」，**不得**写成
「12-04 就是这个原因」。

边界（用户已授权写 CCD 寄存器，但范围严格限定）
----------------------------------------------
* 只写相机 A（SN sha256 前 8 位 ``915a2a0e``，169.254.32.101）的
  ``TriggerSelector`` / ``TriggerMode`` / ``TriggerSource`` 与窗口（``Width`` /
  ``Height`` / ``OffsetX`` / ``OffsetY``）；
* 相机 B 只枚举、不打开、不写任何特征；
* **不动** SDK 缓冲数（``StreamAnnouncedBufferCount`` 只记录、不回写；本实验
  不覆盖 H3 的「1 缓冲 + NewestOnly」组合，也不改 ``StreamBufferHandlingMode``）；
* 原始 gxipy + ``DeviceManager`` 单例，``open_device_by_sn(sn, access_mode=CONTROL)``；
  **禁止**调用 ``DahengCamera.initialize()``（它写 ``TriggerMode=False`` 与缓冲数 2）；
* 不开 SLM、不开激光。

XOR 顺序（先快照、再基线、再制造、再恢复、最后核对恢复）
------------------------------------------------------
S0  写前快照（含各自 min/max/inc），就是恢复目标；
A   基线：窗口 1296×972、``TriggerMode=Off``，5 s 连续取帧（期望有帧）；
B   制造：``TriggerMode=On`` + ``TriggerSource=Software``，5 s **不发触发**
    （期望 delivered 增量 0、逐帧全 TIMEOUT）；
C   恢复后复测：``TriggerMode=Off``，5 s 连续取帧（期望恢复有帧 ⇒ 因果确认）；
D   机制细化：``TriggerMode=On`` 下先开流、再发 1 次 ``TriggerSoftware``，
    4 s 内取帧（期望恰好 1 帧）；做完立即 ``TriggerMode=Off``；
R   按快照逐字段写回（某字段写不进只记账并继续）、逐字段回读核对、最小健康
    检查、close 设备、释放 bench 锁。

任何一步异常（读写抛异常 / 计数器不可读 / 某字段恢复失败）⇒ 停止后续步骤、
按快照逐字段尽力写回、报停；**绝不允许把 ``TriggerMode`` 留在 ``On``**。

用法（项目 venv；PYTHONPATH 由脚本自行补齐）::

    .\\.venv\\Scripts\\python.exe -X utf8 scripts/slm/daheng_trigger_causality_20261208.py
    .\\.venv\\Scripts\\python.exe -X utf8 scripts/slm/daheng_trigger_causality_20261208.py --out <dir>

退出码：``0`` 全流程干净完成；``2`` 触发停止条件（已尽力恢复，需人判）；``1`` 运行错误。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "libs", ROOT / "libs" / "OOPAO"):
    _text = str(_candidate)
    if _text not in sys.path:
        sys.path.insert(0, _text)

from ao_shaping.tools.kernels.device_mutex import DeviceLock, default_lock_path

try:
    import gxipy as gx
except Exception as _sdk_exc:  # pragma: no cover - 无 SDK 环境只做参数检查
    gx = None
    _SDK_IMPORT_ERROR = f"{type(_sdk_exc).__name__}: {_sdk_exc}"
else:
    _SDK_IMPORT_ERROR = ""

#: 相机 A / B 的 SN sha256 前 8 位（与冻结报告台账同一口径）。
CAMERA_A_HASH = "915a2a0e"
CAMERA_B_HASH = "d52cbca7"

#: A/B/C 阶段的目标窗口（Width inc=4 / Height inc=2 时都在网格上）。
TARGET_WINDOW = {"width": 1296, "height": 972}
TARGET_PAYLOAD = 1296 * 972  # Mono8，仅用于回读比对，不作判据

#: 逐帧 ``get_status()`` 取值 → 名字（gxidef.GxFrameStatusList）。
FRAME_STATUS_NAMES: dict[int, str] = {0: "SUCCESS", -1: "INCOMPLETE", -2: "INVALID_IMAGE_INFO"}

COUNTER_FEATURES: tuple[str, ...] = (
    "StreamDeliveredFrameCount",
    "StreamIncompleteFrameCount",
    "StreamLostFrameCount",
    "StreamDeliveredPacketCount",
    "StreamAnnouncedBufferCount",
)

EXTRA_COUNTER_FEATURES: tuple[str, ...] = (
    "StreamResendPacketCount",
    "StreamRescuedPacketCount",
    "StreamUnexpectedPacketCount",
    "StreamMissingBlockIDCount",
)

#: 快照字段（恢复目标）：(名字, 所属对象 "cam"|"stream", 类型 "int"|"enum"|"float")。
SNAPSHOT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("TriggerMode", "cam", "enum"),
    ("TriggerSource", "cam", "enum"),
    ("TriggerSelector", "cam", "enum"),
    ("TriggerActivation", "cam", "enum"),
    ("ExposureTime", "cam", "float"),
    ("ExposureAuto", "cam", "enum"),
    ("GainAuto", "cam", "enum"),
    ("Gain", "cam", "float"),
    ("Width", "cam", "int"),
    ("Height", "cam", "int"),
    ("OffsetX", "cam", "int"),
    ("OffsetY", "cam", "int"),
    ("WidthMax", "cam", "int"),
    ("HeightMax", "cam", "int"),
    ("BinningHorizontal", "cam", "int"),
    ("BinningVertical", "cam", "int"),
    ("PixelFormat", "cam", "enum"),
    ("PayloadSize", "cam", "int"),
    ("StreamBufferHandlingMode", "stream", "enum"),
    ("StreamAnnouncedBufferCount", "stream", "int"),
)

#: 恢复时依次写回的字段（只写与当前不同者；先 TriggerMode=Off 这个保险，再几何）。
RESTORE_ORDER: tuple[str, ...] = (
    "TriggerMode",
    "TriggerSource",
    "TriggerSelector",
    "OffsetX",
    "OffsetY",
    "Width",
    "Height",
    "BinningHorizontal",
    "BinningVertical",
    "StreamBufferHandlingMode",
)


class _StopExperiment(Exception):
    """内部控制流：停止后续阶段，走 finally 的恢复与释放。"""


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _owner(cam: Any, owner_name: str) -> Any:
    return cam.data_stream[0] if owner_name == "stream" else cam


def _feature(cam: Any, owner_name: str, name: str) -> Any:
    return getattr(_owner(cam, owner_name), name, None)


def _field_spec(name: str) -> tuple[str, str]:
    for field_name, owner_name, kind in SNAPSHOT_FIELDS:
        if field_name == name:
            return owner_name, kind
    raise KeyError(name)


class Runbook:
    """每一步一条即时记录，随写随落盘（异常中断也留痕）。"""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self.stop_reason: str | None = None

    def add(
        self, step: str, *, status: str, detail: str, facts: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        record = {
            "step": step,
            "at": _utc_now(),
            "status": status,
            "detail": detail,
            "facts": facts or {},
        }
        self.records.append(record)
        self.save()
        logger.info(f"[{step}] {status}: {detail}")
        return record

    def save(self) -> None:
        _write_json(
            self.out_dir / "runbook.json",
            {
                "generated_at": _utc_now(),
                "script": "scripts/slm/daheng_trigger_causality_20261208.py",
                "stop_reason": self.stop_reason,
                "steps": self.records,
            },
        )

    def write_markdown(self) -> None:
        lines = [
            "# 触发态因果实验 runbook",
            "",
            f"- 生成时间：{_utc_now()}",
            "- 脚本：`scripts/slm/daheng_trigger_causality_20261208.py`",
            f"- 停止原因：{self.stop_reason or '（未触发停止条件）'}",
            "",
            "| 步 | 状态 | 说明 |",
            "| --- | --- | --- |",
        ]
        for rec in self.records:
            detail = str(rec["detail"]).replace("|", "\\|")
            lines.append(f"| {rec['step']} | {rec['status']} | {detail} |")
        (self.out_dir / "runbook.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 只读
# --------------------------------------------------------------------------- #
def _read_int(feature: Any, *, with_range: bool = False) -> dict[str, Any]:
    if feature is None:
        return {"status": "absent"}
    try:
        if not feature.is_implemented():
            return {"status": "not_implemented"}
        if not feature.is_readable():
            return {"status": "not_readable"}
        item: dict[str, Any] = {
            "status": "ok",
            "value": int(feature.get()),
            "writable": bool(feature.is_writable()),
        }
        if with_range:
            try:
                item["range"] = feature.get_range()
            except Exception as exc:
                item["range"] = {"error": f"{type(exc).__name__}: {exc}"}
        return item
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _read_float(feature: Any) -> dict[str, Any]:
    if feature is None:
        return {"status": "absent"}
    try:
        if not feature.is_implemented():
            return {"status": "not_implemented"}
        if not feature.is_readable():
            return {"status": "not_readable"}
        return {"status": "ok", "value": float(feature.get()), "writable": bool(feature.is_writable())}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _read_enum(feature: Any) -> dict[str, Any]:
    if feature is None:
        return {"status": "absent"}
    try:
        if not feature.is_implemented():
            return {"status": "not_implemented"}
        if not feature.is_readable():
            return {"status": "not_readable"}
        value, label = feature.get()
        try:
            enum_range = feature.get_range()
        except Exception as exc:
            enum_range = {"error": f"{type(exc).__name__}: {exc}"}
        return {
            "status": "ok",
            "value": None if value is None else int(value),
            "label": label,
            "writable": bool(feature.is_writable()),
            "enum_range": enum_range,
        }
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _read_field(cam: Any, owner_name: str, name: str, kind: str) -> dict[str, Any]:
    feature = _feature(cam, owner_name, name)
    if kind == "enum":
        return _read_enum(feature)
    if kind == "float":
        return _read_float(feature)
    return _read_int(feature, with_range=True)


def _read_counters(cam: Any) -> dict[str, Any]:
    stream = cam.data_stream[0]
    return {name: _read_int(getattr(stream, name, None)) for name in COUNTER_FEATURES + EXTRA_COUNTER_FEATURES}


def _counter_values(counters: dict[str, Any]) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for name in COUNTER_FEATURES:
        item = counters.get(name) or {}
        out[name] = item.get("value") if item.get("status") == "ok" else None
    return out


def _counter_delta(
    before: dict[str, int | None], after: dict[str, int | None]
) -> dict[str, int | None]:
    return {
        name: (
            None
            if before.get(name) is None or after.get(name) is None
            else int(after[name]) - int(before[name])  # type: ignore[arg-type]
        )
        for name in COUNTER_FEATURES
    }


def _frame_status_name(status: Any) -> str:
    if status is None:
        return "TIMEOUT_NONE"
    try:
        return FRAME_STATUS_NAMES.get(int(status), f"UNKNOWN_{status}")
    except (TypeError, ValueError):
        return "UNPARSEABLE"


# --------------------------------------------------------------------------- #
# 写（带回读校验：gxipy 的 set 失败会静默 print，只有回读可信）
# --------------------------------------------------------------------------- #
def _write_enum(
    cam: Any, owner_name: str, name: str, value: int, expect_label: str | None = None
) -> dict[str, Any]:
    feature = _feature(cam, owner_name, name)
    record: dict[str, Any] = {
        "field": name,
        "owner": owner_name,
        "target_value": value,
        "expect_label": expect_label,
    }
    if feature is None:
        return record | {"ok": False, "error": "feature absent"}
    record["before"] = _read_enum(feature)
    try:
        if not feature.is_writable():
            return record | {"ok": False, "error": "not writable"}
        feature.set(int(value))
    except Exception as exc:
        record["after"] = _read_enum(feature)
        return record | {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    record["after"] = _read_enum(feature)
    ok = record["after"].get("status") == "ok" and record["after"].get("value") == int(value)
    if expect_label is not None and record["after"].get("label") != expect_label:
        ok = False
        record["label_mismatch"] = f"期望 {expect_label}，回读 {record['after'].get('label')}"
    return record | {"ok": ok}


def _enum_value_by_label(feature: Any, label: str) -> int | None:
    """按设备自报的 enum 表把 label 翻成数值（不靠猜 0/1 的编码）。"""
    if feature is None:
        return None
    try:
        enum_range = feature.get_range() or {}
    except Exception:
        return None
    value = enum_range.get(label)
    return None if value is None else int(value)


def _write_enum_label(
    cam: Any, owner_name: str, name: str, label: str
) -> dict[str, Any]:
    """按 label 写 enum（数值取自设备 enum 表），并回读校验 label。"""
    feature = _feature(cam, owner_name, name)
    value = _enum_value_by_label(feature, label)
    if value is None:
        return {
            "field": name,
            "owner": owner_name,
            "target_label": label,
            "ok": False,
            "error": f"设备 enum 表中没有 {label}",
            "needs_decision": True,
        }
    return _write_enum(cam, owner_name, name, value, expect_label=label) | {"target_label": label}


def _write_int(
    cam: Any, owner_name: str, name: str, value: int, *, require_inc: bool = True
) -> dict[str, Any]:
    """写 int 特征：先按设备报告的 min/max/inc 校验，**绝不静默截断**。"""
    feature = _feature(cam, owner_name, name)
    record: dict[str, Any] = {"field": name, "owner": owner_name, "target_value": value}
    if feature is None:
        return record | {"ok": False, "error": "feature absent"}
    record["before"] = _read_int(feature, with_range=True)
    if record["before"].get("status") != "ok":
        return record | {"ok": False, "error": f"unreadable before: {record['before'].get('status')}"}
    rng = record["before"].get("range") or {}
    lo, hi, inc = rng.get("min"), rng.get("max"), rng.get("inc")
    record["range"] = rng
    if not isinstance(lo, int) or not isinstance(hi, int):
        return record | {"ok": False, "error": "range 不可读，拒绝写入", "needs_decision": True}
    if not (int(lo) <= int(value) <= int(hi)):
        return record | {
            "ok": False,
            "error": f"越界：{value} 不在 [{lo}, {hi}]（不截断）",
            "needs_decision": True,
        }
    if require_inc and isinstance(inc, int) and inc > 1 and (int(value) - int(lo)) % int(inc) != 0:
        return record | {
            "ok": False,
            "error": f"不在 inc 网格上：{value}（base {lo} inc {inc}，不截断）",
            "needs_decision": True,
        }
    try:
        if not feature.is_writable():
            return record | {"ok": False, "error": "not writable"}
        feature.set(int(value))
    except Exception as exc:
        record["after"] = _read_int(feature, with_range=True)
        return record | {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    record["after"] = _read_int(feature, with_range=True)
    return record | {"ok": record["after"].get("status") == "ok" and record["after"].get("value") == int(value)}


# --------------------------------------------------------------------------- #
# 取帧
# --------------------------------------------------------------------------- #
def _grab(cam: Any, timeout_ms: int) -> dict[str, Any]:
    started = time.monotonic()
    try:
        raw = cam.data_stream[0].get_image(timeout=int(timeout_ms))
    except Exception as exc:
        return {
            "result": "EXCEPTION",
            "status": None,
            "status_name": "EXCEPTION",
            "exception": f"{type(exc).__name__}: {exc}",
            "dt_s": round(time.monotonic() - started, 6),
        }
    elapsed = round(time.monotonic() - started, 6)
    if raw is None:
        return {"result": "TIMEOUT", "status": None, "status_name": "TIMEOUT_NONE", "dt_s": elapsed}
    status = raw.get_status()
    return {
        "result": "FRAME",
        "status": int(status),
        "status_name": _frame_status_name(status),
        "frame_id": int(raw.get_frame_id()),
        "width": int(raw.get_width()),
        "height": int(raw.get_height()),
        "dt_s": elapsed,
    }


def _stream_window(
    cam: Any,
    window_s: float,
    *,
    on_streaming: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    max_call_timeout_ms: int = 1000,
) -> dict[str, Any]:
    """``stream_on`` → (可选 on_streaming 动作) → 在 ``window_s`` 内反复取帧 → ``stream_off``。

    counters 在窗口结束后、stream_off 之前读一次（probe），off 之后再读一次
    （SDK 会在 off 时把增量刷进来，两者差分是判定依据）。
    """
    result: dict[str, Any] = {"stream_on_error": None, "flush_queue_error": None, "frames": []}
    started = time.monotonic()
    try:
        cam.stream_on()
    except Exception as exc:
        result["stream_on_error"] = f"{type(exc).__name__}: {exc}"
        result["elapsed_s"] = round(time.monotonic() - started, 3)
        return result
    try:
        cam.data_stream[0].flush_queue()
    except Exception as exc:
        result["flush_queue_error"] = f"{type(exc).__name__}: {exc}"

    t0 = time.monotonic()
    if on_streaming is not None:
        result["on_streaming"] = on_streaming(result)
        result["on_streaming"].setdefault("t_rel_s", round(time.monotonic() - t0, 6))

    frames: list[dict[str, Any]] = []
    first_frame_s: float | None = None
    first_success_s: float | None = None
    while True:
        remaining = window_s - (time.monotonic() - t0)
        if remaining <= 0:
            break
        timeout_ms = int(min(max_call_timeout_ms, max(1, remaining * 1000)))
        item = _grab(cam, timeout_ms)
        item["t_rel_s"] = round(time.monotonic() - t0, 6)
        item["index"] = len(frames)
        frames.append(item)
        if item["result"] == "FRAME" and first_frame_s is None:
            first_frame_s = item["t_rel_s"]
        if item["status_name"] == "SUCCESS" and first_success_s is None:
            first_success_s = item["t_rel_s"]
    result["frames"] = frames
    result["first_frame_s"] = first_frame_s
    result["first_success_s"] = first_success_s
    result["window_s"] = window_s
    result["elapsed_s"] = round(time.monotonic() - t0, 3)

    result["counters_after_probe"] = _read_counters(cam)
    result["stream_off_error"] = None
    try:
        cam.stream_off()
    except Exception as exc:
        result["stream_off_error"] = f"{type(exc).__name__}: {exc}"
    result["counters_after_stream_off"] = _read_counters(cam)
    result["total_elapsed_s"] = round(time.monotonic() - started, 3)
    return result


def _frame_summary(frames: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "frames_total": len(frames),
        "success_frames": sum(1 for f in frames if f.get("status_name") == "SUCCESS"),
        "incomplete_frames": sum(1 for f in frames if f.get("status_name") == "INCOMPLETE"),
        "timeout_calls": sum(1 for f in frames if f.get("result") == "TIMEOUT"),
        "exception_calls": sum(1 for f in frames if f.get("result") == "EXCEPTION"),
        "frame_ids": [f.get("frame_id") for f in frames if f.get("result") == "FRAME"],
        "durations_s": [f.get("dt_s") for f in frames],
    }


# --------------------------------------------------------------------------- #
# 各阶段
# --------------------------------------------------------------------------- #
def _s0_snapshot(cam: Any, runbook: Runbook, out_dir: Path) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "at": _utc_now(),
        "note": "写前快照；这些值就是恢复目标，必须逐项记录（含各自 min/max/inc）",
        "fields": {},
    }
    for name, owner_name, kind in SNAPSHOT_FIELDS:
        snapshot["fields"][name] = _read_field(cam, owner_name, name, kind) | {
            "owner": owner_name,
            "kind": kind,
        }
    fields = snapshot["fields"]
    problems = [
        n for n, v in fields.items() if v.get("status") in {"absent", "error", "not_readable"}
    ]
    _write_json(out_dir / "s0_snapshot.json", snapshot)
    runbook.add(
        "S0",
        status="ok" if not problems else "issue",
        detail="写前快照已落盘：" + "、".join(
            f"{n}={fields[n].get('value')}({fields[n].get('label')})"
            if fields[n].get("kind") == "enum"
            else f"{n}={fields[n].get('value')}"
            for n in (
                "TriggerMode",
                "TriggerSource",
                "TriggerSelector",
                "ExposureTime",
                "Width",
                "Height",
                "OffsetX",
                "OffsetY",
                "StreamBufferHandlingMode",
                "StreamAnnouncedBufferCount",
            )
        ) + (f"；不可读/缺失字段：{problems}" if problems else ""),
        facts={"snapshot_file": str(out_dir / "s0_snapshot.json"), "problems": problems},
    )
    return snapshot


def _s0_values(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {name: item.get("value") for name, item in snapshot["fields"].items()}


def _phase(
    cam: Any,
    runbook: Runbook,
    out_dir: Path,
    label: str,
    window_s: float,
    *,
    trigger_writes: dict[str, Any] | None = None,
    send_one_trigger: bool = False,
) -> dict[str, Any]:
    """一个阶段：counters 前 → 窗口取帧（D 另外先发 1 次 TriggerSoftware）→ counters 后。"""
    payload: dict[str, Any] = {
        "phase": label,
        "at": _utc_now(),
        "window_s": window_s,
        "trigger_writes": trigger_writes or {},
    }
    payload["counters_before_stream_on"] = _read_counters(cam)

    on_streaming: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    if send_one_trigger:

        def on_streaming(_ctx: dict[str, Any]) -> dict[str, Any]:
            feature = getattr(cam, "TriggerSoftware", None)
            send: dict[str, Any] = {"at": _utc_now()}
            try:
                send["writable"] = bool(feature.is_writable()) if feature is not None else None
                feature.send_command()
                send["sent"] = True
            except Exception as exc:
                send["sent"] = False
                send["error"] = f"{type(exc).__name__}: {exc}"
            return send

    stream = _stream_window(cam, window_s, on_streaming=on_streaming)
    payload.update(stream)
    if send_one_trigger:
        payload["trigger_send"] = stream.get("on_streaming")
    payload["delta_stream_on_to_probe"] = _counter_delta(
        _counter_values(payload["counters_before_stream_on"]),
        _counter_values(payload["counters_after_probe"]),
    )
    payload["delta_before_to_after_stream_off"] = _counter_delta(
        _counter_values(payload["counters_before_stream_on"]),
        _counter_values(payload["counters_after_stream_off"]),
    )
    payload["frames_summary"] = _frame_summary(payload["frames"])

    log_lines = [
        f"# {label} {payload['at']} window_s={window_s}",
        f"# counters_before {json.dumps(_counter_values(payload['counters_before_stream_on']))}",
        f"# stream_on_error {payload['stream_on_error']} flush_queue_error {payload['flush_queue_error']}",
    ]
    if send_one_trigger:
        log_lines.append(f"# trigger_send {json.dumps(payload['trigger_send'], ensure_ascii=False)}")
    log_lines += [
        f"{frame.get('index'):04d} {json.dumps(frame, ensure_ascii=False, sort_keys=True)}" for frame in payload["frames"]
    ]
    log_lines += [
        f"# delta {json.dumps(payload['delta_before_to_after_stream_off'])}",
        f"# counters_after_stream_off {json.dumps(_counter_values(payload['counters_after_stream_off']), ensure_ascii=False)}",
        f"# summary {json.dumps(payload['frames_summary'], ensure_ascii=False)}",
    ]
    (out_dir / f"frames_{label}.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    _write_json(out_dir / f"counts_{label}.json", payload)
    runbook.add(
        label,
        status="ok" if payload["stream_on_error"] is None else "issue",
        detail=(
            f"窗口 {stream['elapsed_s']}s，帧 {payload['frames_summary']['frames_total']}"
            f"（SUCCESS {payload['frames_summary']['success_frames']} / "
            f"INCOMPLETE {payload['frames_summary']['incomplete_frames']} / "
            f"TIMEOUT 调用 {payload['frames_summary']['timeout_calls']}），"
            f"首帧 {stream['first_frame_s']}s、首 SUCCESS {stream['first_success_s']}s；"
            f"counters 增量 {json.dumps(payload['delta_before_to_after_stream_off'])}；"
            f"StreamAnnouncedBufferCount off 后={_counter_values(payload['counters_after_stream_off']).get('StreamAnnouncedBufferCount')}"
        ),
        facts={
            "counters_file": str(out_dir / f"counts_{label}.json"),
            "delta_before_to_after_stream_off": payload["delta_before_to_after_stream_off"],
            "frames_summary": payload["frames_summary"],
            "first_frame_s": stream["first_frame_s"],
            "first_success_s": stream["first_success_s"],
        },
    )
    return payload


def _set_window(
    cam: Any, runbook: Runbook, *, width: int, height: int, offset_x: int, offset_y: int
) -> dict[str, Any]:
    """Offset 先归零、再写尺寸（设备随尺寸重算 Offset 上限），逐项回读。"""
    writes: dict[str, Any] = {
        "OffsetX": _write_int(cam, "cam", "OffsetX", offset_x),
        "OffsetY": _write_int(cam, "cam", "OffsetY", offset_y),
        "Width": _write_int(cam, "cam", "Width", width),
        "Height": _write_int(cam, "cam", "Height", height),
    }
    ok = all(w.get("ok") for w in writes.values())
    runbook.add(
        "WINDOW",
        status="ok" if ok else "issue",
        detail=f"窗口写 {width}×{height} off=({offset_x},{offset_y})：" + "、".join(
            f"{n}: {w.get('before', {}).get('value')}→{w.get('after', {}).get('value')}"
            + ("" if w.get("ok") else f"（{w.get('error')}）")
            for n, w in writes.items()
        ),
        facts={"writes": writes, "payload_after": _read_int(cam.PayloadSize).get("value")},
    )
    return {"ok": ok, "writes": writes}


def _restore(cam: Any, snapshot: dict[str, Any], runbook: Runbook, *, stage: str) -> dict[str, Any]:
    """按快照逐字段写回（只写白名单内、且与当前不同者），某字段失败只记账并继续。"""
    target = _s0_values(snapshot)
    writes: dict[str, Any] = {}
    before_now: dict[str, Any] = {
        name: _read_field(cam, owner_name, name, kind) for name, owner_name, kind in SNAPSHOT_FIELDS
    }
    for name in RESTORE_ORDER:
        owner_name, kind = _field_spec(name)
        want = target.get(name)
        cur = before_now[name].get("value")
        if want is None:
            writes[name] = {"field": name, "ok": False, "error": "快照无值，未写"}
            continue
        if cur == want:
            writes[name] = {"field": name, "ok": True, "skipped": "already_equal", "value": cur}
            continue
        write = (
            _write_enum(cam, owner_name, name, int(want))
            if kind == "enum"
            else _write_int(cam, owner_name, name, int(want))
        )
        write["experiment_value"] = cur
        writes[name] = write

    verify: dict[str, Any] = {
        "at": _utc_now(),
        "stage": stage,
        "target_s0": target,
        "fields": {},
        "all_equal": True,
        "write_failures": [n for n, w in writes.items() if not w.get("ok")],
    }
    for name, owner_name, kind in SNAPSHOT_FIELDS:
        after = _read_field(cam, owner_name, name, kind)
        want = target.get(name)
        equal = after.get("status") == "ok" and after.get("value") == want
        verify["fields"][name] = {
            "owner": owner_name,
            "kind": kind,
            "s0": want,
            "experiment_value": writes.get(name, {}).get("experiment_value"),
            "write_skipped": writes.get(name, {}).get("skipped"),
            "restored": after.get("value"),
            "restored_label": after.get("label"),
            "equal": equal,
        }
        if not equal:
            verify["all_equal"] = False
    verify["writes"] = writes
    runbook.add(
        "RESTORE",
        status="ok" if verify["all_equal"] else "issue",
        detail=f"{stage}：逐字段回读核对 all_equal={verify['all_equal']}、写失败 {verify['write_failures'] or '无'}"
        f"；不等字段 {[n for n, v in verify['fields'].items() if not v['equal']] or '无'}",
        facts={
            "all_equal": verify["all_equal"],
            "write_failures": verify["write_failures"],
            "unequal": [n for n, v in verify["fields"].items() if not v["equal"]],
        },
    )
    return verify


def _release(cam: Any, lock: DeviceLock | None, runbook: Runbook) -> dict[str, Any]:
    device_closed = False
    close_error = None
    if cam is not None:
        try:
            cam.close_device()
            device_closed = True
        except Exception as exc:
            close_error = f"{type(exc).__name__}: {exc}"
    lock_released = False
    if lock is not None:
        try:
            lock.release()
            lock_released = not lock.path.exists()
        except Exception as exc:  # pragma: no cover
            close_error = close_error or f"lock release: {type(exc).__name__}: {exc}"
    repo_lock = ROOT / "bench.lock"
    tmp_lock = default_lock_path("bench")
    evidence = {
        "at": _utc_now(),
        "device_closed": device_closed,
        "close_error": close_error,
        "lock_released": lock_released,
        "device_lock_path": None if lock is None else str(lock.path),
        "device_lock_path_exists": None if lock is None else lock.path.exists(),
        "default_lock_path": str(tmp_lock),
        "default_lock_path_exists": tmp_lock.exists(),
        "repo_root_bench_lock_path": str(repo_lock),
        "repo_root_bench_lock_exists": repo_lock.exists(),
        "self_pid": os.getpid(),
    }
    runbook.add(
        "RELEASE",
        status="ok" if device_closed and lock_released and not tmp_lock.exists() else "issue",
        detail=(
            f"device_closed={device_closed}、lock_released={lock_released}、"
            f"temp bench.lock 存在={tmp_lock.exists()}、repo bench.lock 存在={repo_lock.exists()}"
        ),
        facts=evidence,
    )
    return evidence


def _enumerate(manager: Any, runbook: Runbook) -> dict[str, Any] | None:
    dev_num, info_list = manager.update_device_list(timeout=500)
    cameras = [
        {
            "index": item.get("index"),
            "model_name": item.get("model_name"),
            "sn": item.get("sn"),
            "sn_sha256_prefix8": _sha8(str(item.get("sn", ""))),
            "ip": item.get("ip"),
            "mac": item.get("mac"),
            "nic_description": item.get("nic_description"),
            "display_name": item.get("display_name"),
            "access_status": item.get("access_status"),
        }
        for item in info_list
    ]
    hashes = {c["sn_sha256_prefix8"] for c in cameras}
    runbook.add(
        "ENUM",
        status="ok" if hashes == {CAMERA_A_HASH, CAMERA_B_HASH} else "issue",
        detail=f"枚举到 {dev_num} 台：" + "、".join(f"{c['sn_sha256_prefix8']}@{c['ip']}" for c in cameras),
        facts={"cameras": cameras},
    )
    if hashes != {CAMERA_A_HASH, CAMERA_B_HASH}:
        return None
    return {"cameras": cameras, "camera_a": next(c for c in cameras if c["sn_sha256_prefix8"] == CAMERA_A_HASH)}


# --------------------------------------------------------------------------- #
# 判定
# --------------------------------------------------------------------------- #
def _judge(
    phase_a: dict[str, Any],
    phase_b: dict[str, Any],
    phase_c: dict[str, Any],
    phase_d: dict[str, Any] | None,
) -> dict[str, Any]:
    """按协议判据逐阶段判定，并给出「机制是否成立」的结论（只谈机制）。

    计数器口径说明（重要，2026-12-08 实测发现）：
    每个阶段的 ``stream_on()`` 会把 SDK 的 ``StreamDeliveredFrameCount`` /
    ``StreamIncompleteFrameCount`` / ``StreamDeliveredPacketCount`` 全部**归零**。
    因此跨阶段的前后差分（``delta_before_to_after_stream_off``）不可用作
    「本阶段到达帧数」——它会把上一阶段遗留的绝对计数当作负增量。
    正确的主指标是**本阶段结束后 ``counters_after_stream_off`` 的绝对值**，
    因为它在本次 ``stream_on`` 时已归零，等于本阶段实际到达数。
    ``delta_before_to_after_stream_off`` 仍保留在 counts_*.json 里用于透明记录，
    但判定一律用 ``counters_after_stream_off`` 绝对值。
    """
    a_after = _counter_values(phase_a["counters_after_stream_off"])
    b_after = _counter_values(phase_b["counters_after_stream_off"])
    c_after = _counter_values(phase_c["counters_after_stream_off"])
    a_sum, b_sum, c_sum = (phase_a["frames_summary"], phase_b["frames_summary"], phase_c["frames_summary"])

    verdicts: dict[str, Any] = {}
    verdicts["A"] = {
        "criterion": "本阶段 delivered 计数>0 且至少 1 帧 SUCCESS（计数器在 stream_on 归零）",
        "delivered": a_after.get("StreamDeliveredFrameCount"),
        "incomplete": a_after.get("StreamIncompleteFrameCount"),
        "packets": a_after.get("StreamDeliveredPacketCount"),
        "success_frames": a_sum["success_frames"],
        "ok": (a_after.get("StreamDeliveredFrameCount") or 0) > 0 and a_sum["success_frames"] > 0,
    }
    verdicts["B"] = {
        "criterion": "本阶段 delivered/incomplete/packet 计数=0，逐帧全 TIMEOUT，窗口≈5 s",
        "delivered": b_after.get("StreamDeliveredFrameCount"),
        "incomplete": b_after.get("StreamIncompleteFrameCount"),
        "packets": b_after.get("StreamDeliveredPacketCount"),
        "lost": b_after.get("StreamLostFrameCount"),
        "frames_total": b_sum["frames_total"],
        "success_frames": b_sum["success_frames"],
        "incomplete_frames": b_sum["incomplete_frames"],
        "timeout_calls": b_sum["timeout_calls"],
        "all_timeout": b_sum["timeout_calls"] == b_sum["frames_total"] and b_sum["frames_total"] > 0,
        "window_elapsed_s": phase_b.get("elapsed_s"),
        "window_full": (phase_b.get("elapsed_s") or 0) >= 4.5,
        "zero_frames": (b_after.get("StreamDeliveredFrameCount") or 0) == 0
        and (b_after.get("StreamIncompleteFrameCount") or 0) == 0
        and (b_after.get("StreamDeliveredPacketCount") or 0) == 0
        and b_sum["success_frames"] == 0
        and b_sum["incomplete_frames"] == 0,
    }
    verdicts["B"]["ok"] = bool(verdicts["B"]["zero_frames"] and verdicts["B"]["all_timeout"] and verdicts["B"]["window_full"])
    verdicts["C"] = {
        "criterion": "本阶段 delivered 计数>0 且 SUCCESS 帧数>0",
        "delivered": c_after.get("StreamDeliveredFrameCount"),
        "success_frames": c_sum["success_frames"],
        "ok": (c_after.get("StreamDeliveredFrameCount") or 0) > 0 and c_sum["success_frames"] > 0,
    }
    if phase_d is not None:
        d_after = _counter_values(phase_d["counters_after_stream_off"])
        d_sum = phase_d["frames_summary"]
        send = phase_d.get("trigger_send") or {}
        verdicts["D"] = {
            "criterion": "1 次 TriggerSoftware ⇒ 本阶段 delivered 计数=1 且 1 帧 SUCCESS",
            "trigger_acknowledged": bool(send.get("writable")) and bool(send.get("sent")),
            "trigger_error": send.get("error"),
            "delivered": d_after.get("StreamDeliveredFrameCount"),
            "incomplete": d_after.get("StreamIncompleteFrameCount"),
            "success_frames": d_sum["success_frames"],
            "frames_total": d_sum["frames_total"],
            "frame_ids": d_sum["frame_ids"],
            "single_frame": (d_after.get("StreamDeliveredFrameCount") or 0) == 1 and d_sum["success_frames"] == 1,
            "ok": bool(send.get("sent")) and (d_after.get("StreamDeliveredFrameCount") or 0) == 1,
        }

    if verdicts["B"]["ok"] and verdicts["C"]["ok"]:
        mechanism = (
            "成立：TriggerMode=On 且不发显式触发 ⇒ 连续模式本阶段 delivered/incomplete/packet 计数全 0、逐帧 TIMEOUT；"
            "切回 Off 后同一窗口立即恢复取帧（因果链：On 为零帧的充分条件）"
        )
    elif verdicts["A"]["ok"] and not verdicts["B"]["ok"] and (verdicts["B"]["delivered"] or 0) > 0:
        mechanism = "不成立：TriggerMode=On 下仍有帧到达（On 并不禁止自由运行）"
    else:
        mechanism = "无法结论：B 或 C 未按判据完成（见各阶段 verdict）"

    return {
        "verdicts": verdicts,
        "mechanism_conclusion": mechanism,
        "counter_reset_note": (
            "实测确认：每个阶段的 stream_on() 会把 StreamDeliveredFrameCount/"
            "StreamIncompleteFrameCount/StreamDeliveredPacketCount 归零，故判定用"
            "counters_after_stream_off 绝对值（本阶段实际到达数），不用跨阶段差分。"
        ),
        "cannot_prove_1204": (
            "本实验只证明『当前固件/驱动/链路下 TriggerMode=On 且无显式触发 ⇒ 连续模式零帧』这一机制是否存在；"
            "12-04 09:45 现场没有触发寄存器 / 缓冲数 / 逐帧回读记录，故不能证明该事件由本机制造成。"
        ),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="大恒相机触发态因果实验 S0/A/B/C/D/R")
    parser.add_argument("--out", type=Path, default=None, help="证据目录（相对仓库根或绝对）")
    parser.add_argument("--window-seconds", type=float, default=5.0, help="A/B/C 取帧窗口 (s)")
    parser.add_argument("--trigger-window-seconds", type=float, default=4.0, help="D 单触发等待窗口 (s)")
    parser.add_argument("--health-seconds", type=float, default=3.0, help="R 最小健康检查窗口 (s)")
    parser.add_argument("--skip-d", action="store_true", help="跳过 D（机制细化）")
    args = parser.parse_args(argv)

    out_dir = args.out if args.out is not None else ROOT / "data" / "debug" / f"daheng_trigger_causality_{_utc_stamp()}"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    runbook = Runbook(out_dir)
    runbook.add("START", status="ok", detail=f"证据目录 {out_dir}", facts={"argv": sys.argv})

    if _SDK_IMPORT_ERROR:
        runbook.stop_reason = f"gxipy 不可用：{_SDK_IMPORT_ERROR}"
        runbook.add("START", status="stopped", detail=runbook.stop_reason)
        runbook.write_markdown()
        return 2

    repo_lock = ROOT / "bench.lock"
    tmp_lock = default_lock_path("bench")
    runbook.add(
        "P0",
        status="ok" if not repo_lock.exists() and not tmp_lock.exists() else "issue",
        detail=f"repo bench.lock 存在={repo_lock.exists()}、temp bench.lock 存在={tmp_lock.exists()}",
        facts={"repo_lock": str(repo_lock), "tmp_lock": str(tmp_lock)},
    )
    lock = DeviceLock.get_or_acquire(label="bench", timeout=0.0)
    if not getattr(lock, "_held", False):
        runbook.stop_reason = "P0：bench 锁被其他车道占用"
        runbook.add("P0", status="stopped", detail=lock.holder().describe())
        runbook.write_markdown()
        return 2
    runbook.add("P0", status="ok", detail=f"bench 锁已取得：{lock.path}", facts={"lock_path": str(lock.path)})

    manager = gx.DeviceManager()
    enumeration = _enumerate(manager, runbook)
    if enumeration is None:
        runbook.stop_reason = "ENUM：相机身份不满足（要求 A+B 各一台、无第三台）"
        lock.release()
        runbook.write_markdown()
        return 2

    camera_a = enumeration["camera_a"]
    cam = None
    try:
        cam = manager.open_device_by_sn(str(camera_a["sn"]), access_mode=gx.GxAccessMode.CONTROL)
    except Exception as exc:
        runbook.stop_reason = f"P0：相机 A 无法打开（{type(exc).__name__}: {exc}）"
        runbook.add("P0", status="stopped", detail=runbook.stop_reason)
        _release(cam, lock, runbook)
        runbook.write_markdown()
        return 2
    runbook.add(
        "P0",
        status="ok",
        detail=f"相机 A 打开（CONTROL）：sn sha256={CAMERA_A_HASH}、ip={camera_a['ip']}；相机 B 未打开、未写",
        facts={"sn_sha256_prefix8": CAMERA_A_HASH, "access_mode": "CONTROL"},
    )

    snapshot: dict[str, Any] | None = None
    phases: dict[str, Any] = {}
    restore_verify: dict[str, Any] | None = None
    judgement: dict[str, Any] | None = None
    health: dict[str, Any] | None = None
    exit_code = 1
    try:
        # ---------------- S0 ----------------
        snapshot = _s0_snapshot(cam, runbook, out_dir)
        s0 = _s0_values(snapshot)

        values = _counter_values(_read_counters(cam))
        counters_ok = all(v is not None for v in values.values())
        runbook.add(
            "S0",
            status="ok" if counters_ok else "stopped",
            detail=f"计数器可读性：{json.dumps(values)}",
            facts={"counters": values},
        )
        if not counters_ok:
            runbook.stop_reason = "S0：流计数器不可读，无法判定增量"
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_s0")
            raise _StopExperiment

        # ---------------- 窗口 ----------------
        window = _set_window(
            cam,
            runbook,
            width=TARGET_WINDOW["width"],
            height=TARGET_WINDOW["height"],
            offset_x=int(s0.get("OffsetX") or 0),
            offset_y=int(s0.get("OffsetY") or 0),
        )
        if not window["ok"]:
            runbook.stop_reason = "WINDOW：1296×972 不在设备 min/max/inc 约束内（已拒绝截断）"
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_window")
            raise _StopExperiment
        payload_after = _read_int(cam.PayloadSize).get("value")
        runbook.add(
            "WINDOW",
            status="ok" if payload_after == TARGET_PAYLOAD else "issue",
            detail=f"PayloadSize 回读 {payload_after}（期望 {TARGET_PAYLOAD}）",
            facts={"payload": payload_after},
        )

        # ---------------- A 基线 ----------------
        phases["A"] = _phase(cam, runbook, out_dir, "A", args.window_seconds)
        if phases["A"]["stream_on_error"] or phases["A"]["frames_summary"]["success_frames"] <= 0:
            runbook.stop_reason = (
                "A：基线未取到 SUCCESS 帧/开流被拒，不进入制造阶段"
                f"（stream_on_error={phases['A']['stream_on_error']}、"
                f"success={phases['A']['frames_summary']['success_frames']}）"
            )
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_after_A")
            raise _StopExperiment

        # ---------------- B 制造 ----------------
        selector = _write_enum_label(cam, "cam", "TriggerSelector", "FrameStart")
        if not selector["ok"]:
            runbook.stop_reason = "B：TriggerSelector 无法置 FrameStart"
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_before_B")
            raise _StopExperiment
        mode_on = _write_enum_label(cam, "cam", "TriggerMode", "On")
        if not mode_on["ok"]:
            _write_enum_label(cam, "cam", "TriggerMode", "Off")
            runbook.stop_reason = f"B：TriggerMode=On 写失败/回读不符（{mode_on.get('error')}）"
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_mode_on")
            raise _StopExperiment
        source = _write_enum_label(cam, "cam", "TriggerSource", "Software")
        if not source["ok"]:
            _write_enum_label(cam, "cam", "TriggerMode", "Off")
            runbook.stop_reason = "B：TriggerSource 无法置 Software"
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_source")
            raise _StopExperiment

        phases["B"] = _phase(
            cam,
            runbook,
            out_dir,
            "B",
            args.window_seconds,
            trigger_writes={"TriggerSelector": selector, "TriggerMode": mode_on, "TriggerSource": source},
        )
        mode_check = _read_enum(cam.TriggerMode)
        runbook.add(
            "B",
            status="ok" if mode_check.get("label") == "On" else "issue",
            detail=f"B 窗口结束后 TriggerMode 回读={mode_check.get('value')}({mode_check.get('label')})",
            facts={"trigger_mode": mode_check},
        )
        if phases["B"]["stream_on_error"]:
            _write_enum_label(cam, "cam", "TriggerMode", "Off")
            runbook.stop_reason = f"B：stream_on 被拒（{phases['B']['stream_on_error']}）"
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_after_B")
            raise _StopExperiment

        # ---------------- C 恢复后复测 ----------------
        mode_off = _write_enum_label(cam, "cam", "TriggerMode", "Off")
        if not mode_off["ok"]:
            runbook.stop_reason = "C：TriggerMode=Off 写失败/回读不符"
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_before_C")
            raise _StopExperiment
        phases["C"] = _phase(cam, runbook, out_dir, "C", args.window_seconds)
        if phases["C"]["stream_on_error"]:
            runbook.stop_reason = f"C：stream_on 被拒（{phases['C']['stream_on_error']}）"
            restore_verify = _restore(cam, snapshot, runbook, stage="abort_after_C")
            raise _StopExperiment

        # ---------------- D 单次软件触发 ----------------
        d_clean = all(
            phases[k]["frames_summary"]["exception_calls"] == 0
            and phases[k]["stream_on_error"] is None
            and phases[k]["stream_off_error"] is None
            and all(v is not None for v in _counter_values(phases[k]["counters_after_stream_off"]).values())
            for k in ("A", "B", "C")
        )
        if args.skip_d:
            runbook.add("D", status="skipped", detail="--skip-d")
        elif not d_clean:
            runbook.add("D", status="skipped", detail="A/B/C 有异常帧或计数器不可读，按协议跳过 D")
        else:
            mode_d = _write_enum_label(cam, "cam", "TriggerMode", "On")
            source_d = (
                _write_enum_label(cam, "cam", "TriggerSource", "Software") if mode_d["ok"] else {}
            )
            if not mode_d["ok"]:
                _write_enum_label(cam, "cam", "TriggerMode", "Off")
                runbook.add("D", status="skipped", detail=f"TriggerMode=On 写失败（{mode_d.get('error')}），跳过 D")
            elif not source_d.get("ok"):
                _write_enum_label(cam, "cam", "TriggerMode", "Off")
                runbook.add("D", status="skipped", detail=f"TriggerSource 写失败（{source_d.get('error')}），跳过 D")
            else:
                phases["D"] = _phase(
                    cam,
                    runbook,
                    out_dir,
                    "D",
                    args.trigger_window_seconds,
                    trigger_writes={"TriggerMode": mode_d, "TriggerSource": source_d},
                    send_one_trigger=True,
                )
                back_off = _write_enum_label(cam, "cam", "TriggerMode", "Off")
                phases["D"]["trigger_restore_write"] = back_off
                runbook.add(
                    "D",
                    status="ok" if back_off["ok"] else "issue",
                    detail=(
                        f"D：delivered={phases['D']['delta_before_to_after_stream_off'].get('StreamDeliveredFrameCount')}、"
                        f"SUCCESS={phases['D']['frames_summary']['success_frames']}、"
                        f"帧 {phases['D']['frames_summary']['frames_total']}、"
                        f"trigger_sent={phases['D'].get('trigger_send', {}).get('sent')}、"
                        f"回 Off 回读={back_off.get('after', {}).get('label')}"
                    ),
                    facts={
                        "trigger_send": phases["D"].get("trigger_send"),
                        "trigger_restore_write": back_off,
                    },
                )

        # ---------------- R 恢复与核对 ----------------
        restore_verify = _restore(cam, snapshot, runbook, stage="final")
        _write_json(out_dir / "restore_verify.json", restore_verify)
        if not restore_verify["all_equal"]:
            runbook.stop_reason = (
                "R：恢复后回读未逐字段等于 S0 快照；"
                f"写失败字段={restore_verify['write_failures']}、"
                f"不等字段={[n for n, v in restore_verify['fields'].items() if not v['equal']]}"
            )
            raise _StopExperiment

        # 最小健康检查
        health = _stream_window(cam, args.health_seconds)
        _write_json(out_dir / "health_check.json", health)
        health_ok = health.get("first_success_s") is not None and health.get("stream_on_error") is None
        runbook.add(
            "HEALTH",
            status="ok" if health_ok else "issue",
            detail=(
                f"stream_on→取帧→stream_off：首 SUCCESS 帧 {health.get('first_success_s')}s、"
                f"帧 {_frame_summary(health['frames'])['frames_total']}、"
                f"stream_off_error={health['stream_off_error']}"
            ),
            facts={"health": _frame_summary(health["frames"]), "first_success_s": health.get("first_success_s")},
        )

        judgement = _judge(phases["A"], phases["B"], phases["C"], phases.get("D"))
        _write_json(out_dir / "judgement.json", judgement)
        runbook.add(
            "JUDGE",
            status="ok" if all(v.get("ok") for v in judgement["verdicts"].values()) else "issue",
            detail=judgement["mechanism_conclusion"],
            facts={"verdicts": judgement["verdicts"]},
        )
        exit_code = 0 if health_ok else 1

    except _StopExperiment:
        exit_code = 2
    except Exception as exc:
        runbook.add("ERROR", status="failed", detail=f"{type(exc).__name__}: {exc}")
        runbook.stop_reason = runbook.stop_reason or f"未捕获异常：{type(exc).__name__}: {exc}"
        exit_code = 1
    finally:
        if cam is not None and snapshot is not None:
            try:
                cur = _read_enum(cam.TriggerMode)
                if cur.get("label") == "On":
                    fix = _write_enum_label(cam, "cam", "TriggerMode", "Off")
                    runbook.add(
                        "SAFETY",
                        status="ok" if fix.get("ok") else "issue",
                        detail=f"finally 保险：TriggerMode 曾为 On，已写回 Off（回读 {fix.get('after', {}).get('label')}）",
                        facts={"write": fix},
                    )
            except Exception as exc:  # pragma: no cover
                runbook.add("SAFETY", status="failed", detail=f"保险回读失败：{type(exc).__name__}: {exc}")
            if restore_verify is None:
                try:
                    restore_verify = _restore(cam, snapshot, runbook, stage="finally")
                except Exception as exc:  # pragma: no cover
                    runbook.add("RESTORE", status="failed", detail=f"finally 恢复失败：{type(exc).__name__}: {exc}")
        if restore_verify is not None:
            _write_json(out_dir / "restore_verify.json", restore_verify)
        release_evidence = _release(cam, lock, runbook)
        _write_json(out_dir / "release.json", release_evidence)
        runbook.write_markdown()

        summary = {
            "generated_at": _utc_now(),
            "evidence_dir": str(out_dir),
            "stop_reason": runbook.stop_reason,
            "exit_code": exit_code,
            "phases": sorted(phases),
            "restore_all_equal": None if restore_verify is None else restore_verify.get("all_equal"),
            "mechanism_conclusion": None if judgement is None else judgement["mechanism_conclusion"],
            "health_ok": None
            if health is None
            else (health.get("first_success_s") is not None and health.get("stream_on_error") is None),
        }
        _write_json(out_dir / "summary.json", summary)
        logger.info("summary: {}", json.dumps(summary, ensure_ascii=False))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
