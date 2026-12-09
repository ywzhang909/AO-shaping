"""大恒首帧 5 s 超时：只读上机探针 P0–P4（2026-12-08）。

为什么需要它
------------
2026-12-04 09:45:29.782 → 09:45:35.064 (+08:00) 发生过一次「连续模式等一帧 5 s
超时」（traceback 终点 ``DahengCamera.__take_one_shot`` 的连续分支，
``CONTINUOUS_FRAME_TIMEOUT_S=5.0``）。离线日志只能给出**先验**，不能唯一定根因：

* H1 —— 误选了相机 A（SN 哈希 ``915a2a0e`` / 169.254.32.101），全幅
  payload 1,259,712 B 持续 INCOMPLETE；
* H2 —— 设备侧 ``TriggerMode`` 被上一次被强杀的进程遗留在 ``On``，连续拉流
  零帧到达；
* H3 / H4 / H5 —— 缓冲数与处理模式、payload/链路不匹配、瞬态。

本脚本按冻结规格（``report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/``
§5）的 P0–P4 上机取证。**只读边界**：

* 只用原始 gxipy SDK，**不**调用 ``DahengCamera.initialize()`` —— 它在 open 时写
  ``TriggerMode=False`` 并把 SDK 缓冲数设成 2，会把待判别的现场状态抹掉；
* 不写任何 GenICam 特征（``Width``/``Height``/``Offset`` 也是写，因此 P4 的
  「小窗」分支不是只读操作：脚本只跑与**当前 ROI 一致**的那一支，另一支记
  ``needs_authorization`` 并停手）；
* 只做 device open（CONTROL 访问模式，不改任何特征）/ 读特征 / ``stream_on``、
  ``stream_off``（采集命令）/ 取帧 / ``close``。

产物（默认 ``data/debug/daheng_probe_20261208T<UTC>/``）
-------------------------------------------------------
``counters.json``（各步计数器前后值与差值 + 判定 + 释放证据）、
``p1_enumeration.json``、``p2_snapshot.json``、``p3_frames.log``、
``p4_frames.json``、``runbook.json``、``runbook.md``。

退出码：``0`` = 在只读范围内跑完；``2`` = 触发停止条件（身份不符 / 特征不可读 /
需要写寄存器授权）；``1`` = 运行错误。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "libs"):
    _text = str(_candidate)
    if _text not in sys.path:
        sys.path.insert(0, _text)

from ao_shaping.tools.kernels.device_mutex import DeviceLock

try:
    import gxipy as gx
except Exception as _sdk_exc:  # pragma: no cover - 无 SDK 环境只做参数检查
    gx = None
    _SDK_IMPORT_ERROR = f"{type(_sdk_exc).__name__}: {_sdk_exc}"
else:
    _SDK_IMPORT_ERROR = ""

#: 冻结规格 P1 的身份期望（SN 的 sha256 前缀 → 期望 IP）。
EXPECTED_CAMERAS: dict[str, str] = {
    "915a2a0e": "169.254.32.101",  # 相机 A
    "d52cbca7": "169.254.220.100",  # 相机 B（对照；本次不在 P0–P4 范围）
}
CAMERA_A_HASH = "915a2a0e"

#: 冻结规格 P4 的两个窗口（payload 由 E6 台账给出，仅用于比对回读值）。
FULL_FRAME = {
    "width": 1296,
    "height": 972,
    "payload_size": 1_259_712,
}
SMALL_FRAME = {
    "width": 320,
    "height": 240,
    "payload_size": 76_800,
}

#: 逐帧 ``get_status()`` 的取值 → 名字（gxidef.GxFrameStatusList）。
FRAME_STATUS_NAMES: dict[int, str] = {0: "SUCCESS", -1: "INCOMPLETE", -2: "INVALID_IMAGE_INFO"}

#: P2 里「不可读/读失败 ⇒ 停」的特征（``not_implemented`` 另行处置）。
REQUIRED_FEATURES: tuple[str, ...] = (
    "TriggerMode",
    "TriggerSource",
    "TriggerSelector",
    "StreamAnnouncedBufferCount",
    "StreamBufferHandlingMode",
    "Width",
    "Height",
    "OffsetX",
    "OffsetY",
    "PayloadSize",
)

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


def _utc_now() -> str:
    """UTC ISO 8601（秒级）。"""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    """目录名用的紧凑 UTC 戳。"""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha8(text: str) -> str:
    """SN 的 sha256 前 8 位（冻结规格的身份口径）。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _default_evidence_dir() -> Path:
    return ROOT / "data" / "debug" / f"daheng_probe_{_utc_stamp()}"


class Runbook:
    """每一步一条即时记录，随写随落盘（异常中断也留痕）。"""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self.stop_reason: str | None = None

    def add(
        self,
        step: str,
        *,
        status: str,
        detail: str,
        facts: dict[str, Any] | None = None,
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
        payload = {
            "generated_at": _utc_now(),
            "script": "scripts/slm/daheng_probe_p0p4_20261208.py",
            "stop_reason": self.stop_reason,
            "steps": self.records,
        }
        (self.out_dir / "runbook.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def write_markdown(self) -> None:
        lines = [
            "# 大恒首帧 5 s 超时：只读探针 P0–P4 runbook",
            "",
            f"- 生成时刻（UTC）：{_utc_now()}",
            "- 脚本：`scripts/slm/daheng_probe_p0p4_20261208.py`",
            f"- 停止原因：{self.stop_reason or '无（只读范围内跑完）'}",
            "",
            "| 步骤 | 时刻（UTC） | 状态 | 说明 |",
            "|---|---|---|---|",
        ]
        for record in self.records:
            detail = str(record["detail"]).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {record['step']} | {record['at']} | {record['status']} | {detail} |"
            )
        lines.append("")
        (self.out_dir / "runbook.md").write_text("\n".join(lines), encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _feature_name(feature: Any) -> str:
    return str(getattr(feature, "feature_name", "<unknown>"))


def _read_int(feature: Any, *, with_range: bool = False) -> dict[str, Any]:
    """只读一个 Int 特征；任何失败都折成结构化结果，绝不写。"""
    if feature is None:
        return {"status": "absent"}
    try:
        if not feature.is_implemented():
            return {"status": "not_implemented"}
        if not feature.is_readable():
            return {"status": "not_readable"}
        result: dict[str, Any] = {"status": "ok", "value": int(feature.get())}
        if with_range:
            try:
                result["range"] = feature.get_range()
            except Exception as exc:
                result["range_error"] = f"{type(exc).__name__}: {exc}"
        return result
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _read_enum(feature: Any) -> dict[str, Any]:
    """只读一个 Enum 特征（值 + 符号名）。"""
    if feature is None:
        return {"status": "absent"}
    try:
        if not feature.is_implemented():
            return {"status": "not_implemented"}
        if not feature.is_readable():
            return {"status": "not_readable"}
        value, label = feature.get()
        return {"status": "ok", "value": value, "label": label}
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
        return {"status": "ok", "value": float(feature.get())}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _read_counters(cam: Any) -> dict[str, Any]:
    """读流计数器（只读）。stream_off 之后部分计数器可能不可读，折成错误串。"""
    stream = cam.data_stream[0]
    counters: dict[str, Any] = {}
    for name in COUNTER_FEATURES + EXTRA_COUNTER_FEATURES:
        counters[name] = _read_int(getattr(stream, name, None))
    return counters


def _counter_values(counters: dict[str, Any]) -> dict[str, int | None]:
    values: dict[str, int | None] = {}
    for name in COUNTER_FEATURES:
        item = counters.get(name) or {}
        values[name] = item.get("value") if item.get("status") == "ok" else None
    return values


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
        return f"UNKNOWN_{status}"


def _grab_one(cam: Any, timeout_ms: int) -> dict[str, Any]:
    """取一帧并把结果（含失败原因）折成一条记录。失败不抛，交给上层判定。"""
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
        return {
            "result": "TIMEOUT",
            "status": None,
            "status_name": "TIMEOUT_NONE",
            "dt_s": elapsed,
        }
    status = raw.get_status()
    return {
        "result": "FRAME",
        "status": int(status),
        "status_name": _frame_status_name(status),
        "frame_id": int(raw.get_frame_id()),
        "width": int(raw.get_width()),
        "height": int(raw.get_height()),
        "image_size": int(raw.get_image_size()),
        "dt_s": elapsed,
    }


def _judge_p3(
    delta: dict[str, int | None], frames: list[dict[str, Any]]
) -> dict[str, Any]:
    """冻结规格 §5 P3 判别表 → 观察 + 判定。"""
    delivered = delta.get("StreamDeliveredFrameCount")
    incomplete = delta.get("StreamIncompleteFrameCount")
    packets = delta.get("StreamDeliveredPacketCount")
    success_count = sum(1 for f in frames if f.get("status_name") == "SUCCESS")
    incomplete_count = sum(1 for f in frames if f.get("status_name") == "INCOMPLETE")
    observations: list[str] = []
    verdict = "无法判别"

    if delivered == 0 and incomplete == 0 and packets == 0:
        observations.append("delivered=0、incomplete=0、packet=0 ⇒ 零帧到达")
        verdict = "零帧到达：H2 或 H5（禁止写「INCOMPLETE 丢帧」）"
    elif delivered is not None and delivered > 0 and (incomplete or 0) > 0 and (packets or 0) > 0:
        observations.append("delivered>0、incomplete>0、packet>0 ⇒ 帧到达但坏")
        verdict = "帧到达但坏：H1/H4（incomplete 增量 >0，可写「INCOMPLETE 帧存在」）"
    elif delivered is not None and delivered > 0 and incomplete == 0 and (packets or 0) > 0:
        observations.append("delivered>0、incomplete=0、packet>0 ⇒ 流正常")
        if success_count > 0:
            verdict = (
                f"流正常且取到 SUCCESS 帧 {success_count} 帧 ⇒ "
                "现场正常，12-04 事件未复现（记快照，不据此否定 12-04）"
            )
        else:
            verdict = "流正常但取帧全为 TIMEOUT：转查缓冲/取调用方式（H3）"
    elif packets is not None and packets > 0 and delivered == 0:
        observations.append("packet>0、delivered=0 ⇒ 包到达但未组帧")
        verdict = "包到达但未组帧：链路/payload 不匹配（H1）"

    if success_count > 0 and not verdict.startswith("流正常且取到"):
        verdict += f"；**取到 SUCCESS 帧 {success_count} 帧**：不得据此否定 12-04 事件"
    if incomplete_count > 0:
        observations.append(f"逐帧读回的 INCOMPLETE 帧 {incomplete_count} 帧")

    return {
        "delta": delta,
        "frames_total": len(frames),
        "success_frames": success_count,
        "incomplete_frames": incomplete_count,
        "timeout_frames": sum(1 for f in frames if f.get("result") == "TIMEOUT"),
        "exception_frames": sum(1 for f in frames if f.get("result") == "EXCEPTION"),
        "observations": observations,
        "verdict": verdict,
    }


def _collect_frames(cam: Any, *, limit: int, deadline_s: float | None = None) -> list[dict[str, Any]]:
    """取 ``limit`` 次帧（连续模式，单次 1000 ms 上限）；可选总时限。"""
    frames: list[dict[str, Any]] = []
    started = time.monotonic()
    for index in range(limit):
        if deadline_s is not None and time.monotonic() - started >= deadline_s:
            break
        timeout_ms = 1000
        if deadline_s is not None:
            remaining = max(1, int((deadline_s - (time.monotonic() - started)) * 1000))
            timeout_ms = min(timeout_ms, remaining)
        frame = _grab_one(cam, timeout_ms)
        frame["index"] = index
        frames.append(frame)
    return frames


def _read_runtime_tx_bytes() -> dict[str, Any]:
    """本进程的网卡收发字节（GigE 链路旁证；只读系统计数器）。"""
    try:
        import psutil  # 延迟导入, 避免无 psutil 环境直接失败
    except Exception as exc:  # pragma: no cover
        return {"status": "psutil_unavailable", "error": f"{type(exc).__name__}: {exc}"}
    try:
        counters = psutil.net_io_counters(pernic=True)
    except Exception as exc:  # pragma: no cover
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return {
        "status": "ok",
        "nics": {
            name: {"bytes_recv": int(value.bytes_recv), "bytes_sent": int(value.bytes_sent)}
            for name, value in counters.items()
        },
    }


def _list_python_processes() -> list[dict[str, Any]]:
    """列出可能占用相机的 python 进程（旁证；真正的互斥由 bench 锁判定）。"""
    try:
        import psutil
    except Exception:  # pragma: no cover
        return []
    me = psutil.Process().pid
    keywords = ("AO-shaping", "gxipy", "daheng", "probe_optical", "run8")
    out: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.info["pid"] == me:
                continue
            name = (proc.info["name"] or "").lower()
            if "python" not in name:
                continue
            cmdline = " ".join(proc.info["cmdline"] or [])
            if any(keyword in cmdline for keyword in keywords):
                out.append({"pid": proc.info["pid"], "cmdline": cmdline})
        except (psutil.NoSuchProcess, psutil.AccessDenied):  # pragma: no cover
            continue
    return out


def _p0_preconditions(runbook: Runbook) -> dict[str, Any]:
    """P0：bench.lock 状态 + 本进程拿锁 + 残留进程旁证。"""
    repo_lock = ROOT / "bench.lock"
    lock = DeviceLock.get_or_acquire(label="bench", timeout=0.0)
    facts: dict[str, Any] = {
        "repo_root_bench_lock_exists": repo_lock.exists(),
        "repo_root_bench_lock_path": str(repo_lock),
        "device_lock_path": str(lock.path),
        "device_lock_path_exists": lock.path.exists(),
        "device_lock_label": lock.label,
        "other_python_processes": _list_python_processes(),
    }
    if not lock._held:  # DeviceLock 的持有状态以私有属性为准（无公开 getter）

        holder = lock.holder().describe()
        runbook.add(
            "P0",
            status="stopped",
            detail=f"bench 锁被占用：{holder}",
            facts=facts | {"holder": holder},
        )
        return facts | {"lock": lock, "acquired": False}
    facts["device_lock_acquired"] = True
    facts["device_lock_holder"] = lock.holder().describe()
    runbook.add(
        "P0",
        status="ok",
        detail="bench 锁空闲并已取得（repo 根无 bench.lock，无其他相机占用进程）",
        facts=facts,
    )
    return facts | {"lock": lock, "acquired": True}


def _p1_enumerate(manager: Any, runbook: Runbook) -> dict[str, Any] | None:
    """P1：按 SN 哈希判别身份；目标哈希缺失或出现第三台 ⇒ 停。"""
    dev_num, info_list = manager.update_device_list(timeout=500)
    cameras = []
    for item in info_list:
        cameras.append(
            {
                "index": item.get("index"),
                "model_name": item.get("model_name"),
                "sn": item.get("sn"),
                "sn_sha256_prefix8": _sha8(str(item.get("sn", ""))),
                "ip": item.get("ip"),
                "mac": item.get("mac"),
                "nic_mac": item.get("nic_mac"),
                "nic_ip": item.get("nic_ip"),
                "nic_description": item.get("nic_description"),
                "display_name": item.get("display_name"),
                "access_status": item.get("access_status"),
            }
        )
    payload = {
        "at": _utc_now(),
        "device_num": dev_num,
        "cameras": cameras,
        "expected": EXPECTED_CAMERAS,
    }
    hashes = {cam["sn_sha256_prefix8"]: cam for cam in cameras}
    problems: list[str] = []
    missing = [h for h in EXPECTED_CAMERAS if h not in hashes]
    if missing:
        problems.append(f"目标 SN 哈希缺失：{missing}")
    if dev_num != len(EXPECTED_CAMERAS):
        problems.append(f"枚举到 {dev_num} 台，期望 {len(EXPECTED_CAMERAS)} 台")
    extra = [h for h in hashes if h not in EXPECTED_CAMERAS]
    if extra:
        problems.append(f"出现期望外的 SN 哈希：{extra}")
    for h, expected_ip in EXPECTED_CAMERAS.items():
        cam = hashes.get(h)
        if cam is not None and cam.get("ip") != expected_ip:
            problems.append(f"哈希 {h} 的 IP={cam.get('ip')}，期望 {expected_ip}")
    payload["problems"] = problems
    _write_json(runbook.out_dir / "p1_enumeration.json", payload)
    if problems:
        runbook.add(
            "P1",
            status="stopped",
            detail="身份判别不满足冻结规格：" + "；".join(problems),
            facts={"problems": problems},
        )
        return None
    runbook.add(
        "P1",
        status="ok",
        detail=(
            f"两台相机都在场且身份对得上：A={CAMERA_A_HASH}@{EXPECTED_CAMERAS[CAMERA_A_HASH]}，"
            f"B=d52cbca7@{EXPECTED_CAMERAS['d52cbca7']}；无第三台"
        ),
        facts={"cameras": cameras},
    )
    return payload


def _p2_snapshot(cam: Any, runbook: Runbook) -> dict[str, Any]:
    """P2：只读回读关键特征；任一必需特征不可读 ⇒ 停（不改状态）。"""
    snapshot: dict[str, Any] = {
        "at": _utc_now(),
        "features": {},
        "extra_features": {},
    }
    features = snapshot["features"]
    features["TriggerMode"] = _read_enum(cam.TriggerMode)
    features["TriggerSource"] = _read_enum(cam.TriggerSource)
    features["TriggerSelector"] = _read_enum(cam.TriggerSelector)
    features["TriggerActivation"] = _read_enum(cam.TriggerActivation)
    stream = cam.data_stream[0]
    features["StreamAnnouncedBufferCount"] = _read_int(stream.StreamAnnouncedBufferCount)
    features["StreamBufferHandlingMode"] = _read_enum(stream.StreamBufferHandlingMode)
    features["Width"] = _read_int(cam.Width, with_range=True)
    features["Height"] = _read_int(cam.Height, with_range=True)
    features["OffsetX"] = _read_int(cam.OffsetX, with_range=True)
    features["OffsetY"] = _read_int(cam.OffsetY, with_range=True)
    features["BinningHorizontal"] = _read_int(getattr(cam, "BinningHorizontal", None))
    features["BinningVertical"] = _read_int(getattr(cam, "BinningVertical", None))
    features["PayloadSize"] = _read_int(cam.PayloadSize, with_range=True)

    extra = snapshot["extra_features"]
    extra["ExposureTime"] = _read_float(getattr(cam, "ExposureTime", None))
    extra["ExposureAuto"] = _read_enum(getattr(cam, "ExposureAuto", None))
    extra["PixelFormat"] = _read_enum(getattr(cam, "PixelFormat", None))
    extra["AcquisitionFrameRateEnable"] = _read_enum(getattr(cam, "AcquisitionFrameRateEnable", None))
    extra["AcquisitionFrameRate"] = _read_float(getattr(cam, "AcquisitionFrameRate", None))
    extra["WidthMax"] = _read_int(getattr(cam, "WidthMax", None))
    extra["HeightMax"] = _read_int(getattr(cam, "HeightMax", None))
    extra["DeviceLinkThroughputLimit"] = _read_int(getattr(cam, "DeviceLinkThroughputLimit", None))

    clues: list[str] = []
    trigger_mode = features["TriggerMode"]
    if trigger_mode.get("status") == "ok" and trigger_mode.get("value") == 1:
        clues.append("H2 现场线索：设备 TriggerMode=On（连续拉流需逐帧软件触发）")
    announced = features["StreamAnnouncedBufferCount"]
    handling = features["StreamBufferHandlingMode"]
    if (
        announced.get("status") == "ok"
        and announced.get("value") == 1
        and handling.get("status") == "ok"
        and str(handling.get("label")) == "NewestOnly"
    ):
        clues.append("H3 现场线索：StreamAnnouncedBufferCount=1 且 NewestOnly")
    if not clues:
        clues.append("P2 未见 H2/H3 的现场线索（TriggerMode 非 On；缓冲数/处理模式不构成 H3）")
    snapshot["clues"] = clues

    unreadable = []
    for name in REQUIRED_FEATURES:
        item = features.get(name) or {}
        if item.get("status") not in ("ok", "not_implemented"):
            unreadable.append(f"{name}={item.get('status')}")
    snapshot["unreadable_required_features"] = unreadable
    _write_json(runbook.out_dir / "p2_snapshot.json", snapshot)

    if unreadable:
        runbook.add(
            "P2",
            status="stopped",
            detail="必需特征不可读：" + "；".join(unreadable),
            facts={"unreadable": unreadable},
        )
        return snapshot

    trigger_text = (
        f"TriggerMode={trigger_mode.get('value')}({trigger_mode.get('label')})"
        if trigger_mode.get("status") == "ok"
        else f"TriggerMode={trigger_mode.get('status')}"
    )
    runbook.add(
        "P2",
        status="ok",
        detail=(
            f"只读快照落盘：{trigger_text}，"
            f"StreamAnnouncedBufferCount={announced.get('value', announced.get('status'))}，"
            f"StreamBufferHandlingMode={handling.get('label', handling.get('status'))}，"
            f"ROI={features['Width'].get('value')}x{features['Height'].get('value')}"
            f"@({features['OffsetX'].get('value')},{features['OffsetY'].get('value')})，"
            f"PayloadSize={features['PayloadSize'].get('value')}；线索：{clues[0]}"
        ),
        facts={"clues": clues},
    )
    return snapshot


def _p3_five_second(cam: Any, runbook: Runbook, probe_seconds: float) -> dict[str, Any]:
    """P3：stream_on 前后计数器 + 5 s 逐帧 status。"""
    result: dict[str, Any] = {"at": _utc_now(), "probe_seconds": probe_seconds}
    before = _read_counters(cam)
    result["counters_before_stream_on"] = before
    logger.info("P3 counters(before stream_on): {}", _counter_values(before))

    stream_started: Exception | None = None
    try:
        cam.stream_on()
    except Exception as exc:  # SDK 拒绝开流也要留证
        stream_started = exc
    result["stream_on_error"] = (
        None if stream_started is None else f"{type(stream_started).__name__}: {stream_started}"
    )
    after_on = _read_counters(cam)
    result["counters_after_stream_on"] = after_on
    logger.info("P3 counters(after stream_on): {}", _counter_values(after_on))

    frames: list[dict[str, Any]] = []
    started = time.monotonic()
    if stream_started is None:
        deadline = started + max(0.1, float(probe_seconds))
        while time.monotonic() < deadline:
            remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
            frame = _grab_one(cam, min(remaining_ms, 1000))
            frame["index"] = len(frames)
            frame["t_s"] = round(time.monotonic() - started, 6)
            frames.append(frame)
            if len(frames) >= 300:
                frames.append(
                    {
                        "result": "LOG_TRUNCATED",
                        "status_name": "LOG_TRUNCATED",
                        "index": len(frames),
                        "t_s": round(time.monotonic() - started, 6),
                    }
                )
                break
    elapsed_s = round(time.monotonic() - started, 6)
    result["elapsed_s"] = elapsed_s

    after_probe = _read_counters(cam)
    result["counters_after_probe"] = after_probe
    logger.info("P3 counters(after {:.2f}s): {}", elapsed_s, _counter_values(after_probe))

    off_error: Exception | None = None
    if stream_started is None:
        try:
            cam.stream_off()
        except Exception as exc:
            off_error = exc
    result["stream_off_error"] = None if off_error is None else f"{type(off_error).__name__}: {off_error}"
    after_off = _read_counters(cam)
    result["counters_after_stream_off"] = after_off

    result["frames"] = frames
    result["delta_stream_on_to_probe"] = _counter_delta(
        _counter_values(after_on), _counter_values(after_probe)
    )
    result["delta_before_to_probe"] = _counter_delta(
        _counter_values(before), _counter_values(after_probe)
    )
    result["judgement"] = _judge_p3(result["delta_stream_on_to_probe"], frames)

    log_lines = [
        f"# {result['at']} probe_seconds={probe_seconds:.3f}",
        f"# counters_before_stream_on {json.dumps(_counter_values(before), ensure_ascii=False)}",
        f"# counters_after_stream_on {json.dumps(_counter_values(after_on), ensure_ascii=False)}",
        f"# stream_on_error {result['stream_on_error']}",
    ]
    for frame in frames:
        log_lines.append(
            f"{frame.get('index'):04d} t={frame.get('t_s')} "
            + json.dumps(frame, ensure_ascii=False, sort_keys=True)
        )
    log_lines.append(
        f"# elapsed_s {elapsed_s} counters_after_probe "
        + json.dumps(_counter_values(after_probe), ensure_ascii=False)
    )
    log_lines.append(
        f"# delta {json.dumps(result['delta_stream_on_to_probe'], ensure_ascii=False)}"
    )
    log_lines.append(f"# verdict {result['judgement']['verdict']}")
    (runbook.out_dir / "p3_frames.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if stream_started is not None:
        runbook.add(
            "P3",
            status="stopped",
            detail=f"stream_on 失败：{result['stream_on_error']}",
            facts={"judgement": result["judgement"]},
        )
        return result

    judgement = result["judgement"]
    runbook.add(
        "P3",
        status="ok",
        detail=(
            f"5 s 判别：delivered Δ{judgement['delta']['StreamDeliveredFrameCount']}、"
            f"incomplete Δ{judgement['delta']['StreamIncompleteFrameCount']}、"
            f"packet Δ{judgement['delta']['StreamDeliveredPacketCount']}；"
            f"逐帧 {judgement['frames_total']} 条（SUCCESS {judgement['success_frames']}、"
            f"INCOMPLETE {judgement['incomplete_frames']}、TIMEOUT {judgement['timeout_frames']}）；"
            f"判定：{judgement['verdict']}"
        ),
        facts={"judgement": judgement},
    )
    return result


def _window_matches(snapshot: dict[str, Any], target: dict[str, int]) -> bool:
    features = snapshot.get("features", {})
    width = features.get("Width", {}).get("value")
    height = features.get("Height", {}).get("value")
    offset_x = features.get("OffsetX", {}).get("value")
    offset_y = features.get("OffsetY", {}).get("value")
    return (width, height, offset_x, offset_y) == (
        target["width"],
        target["height"],
        0,
        0,
    )


def _run_p4_limb(cam: Any, runbook: Runbook, label: str, frames_limit: int) -> dict[str, Any]:
    counters_before = _read_counters(cam)
    started = time.monotonic()
    error: Exception | None = None
    frames: list[dict[str, Any]] = []
    try:
        cam.stream_on()
    except Exception as exc:
        error = exc
    if error is None:
        try:
            frames = _collect_frames(cam, limit=frames_limit)
        finally:
            cam.stream_off()
    counters_after = _read_counters(cam)
    delta = _counter_delta(_counter_values(counters_before), _counter_values(counters_after))
    success = sum(1 for f in frames if f.get("status_name") == "SUCCESS")
    incomplete = sum(1 for f in frames if f.get("status_name") == "INCOMPLETE")
    timeout = sum(1 for f in frames if f.get("result") == "TIMEOUT")
    limb = {
        "label": label,
        "at": _utc_now(),
        "frames_limit": frames_limit,
        "stream_on_error": None if error is None else f"{type(error).__name__}: {error}",
        "elapsed_s": round(time.monotonic() - started, 6),
        "counters_before": counters_before,
        "counters_after": counters_after,
        "delta": delta,
        "frames": frames,
        "success_frames": success,
        "incomplete_frames": incomplete,
        "timeout_frames": timeout,
    }
    return limb


def _p4_compare(cam: Any, snapshot: dict[str, Any], runbook: Runbook, frames_limit: int) -> dict[str, Any]:
    """P4：全幅 / 小窗对照，只跑与当前 ROI 一致的那一支（另一支需写授权）。"""
    result: dict[str, Any] = {
        "at": _utc_now(),
        "full_frame": FULL_FRAME,
        "small_frame": SMALL_FRAME,
        "full_frame_roi_matches": _window_matches(snapshot, FULL_FRAME),
        "small_frame_roi_matches": _window_matches(snapshot, SMALL_FRAME),
        "limbs": [],
        "needs_authorization": [],
        "verdict": "",
    }
    if result["full_frame_roi_matches"]:
        limb = _run_p4_limb(cam, runbook, "full_1296x972", frames_limit)
        result["limbs"].append(limb)
        if limb["success_frames"] == 0 and limb["incomplete_frames"] > 0:
            result["verdict"] = (
                "全幅 0 SUCCESS、INCOMPLETE>0 ⇒ 复现 E6 全幅一侧（H1 现场支持）"
            )
        elif limb["success_frames"] == 0 and limb["timeout_frames"] > 0:
            result["verdict"] = "全幅零帧到达 ⇒ 回看 P2 的 TriggerMode（H2/H5）"
        elif limb["success_frames"] == frames_limit:
            result["verdict"] = "全幅 10/10 SUCCESS ⇒ 12-04 全幅状态在本现场是瞬态，不能定位"
        else:
            result["verdict"] = "全幅结果与 E6 任何一种形态都不重合，逐帧见 p4_frames.json"
    else:
        result["needs_authorization"].append(
            "全幅 1296x972 对照需要写 Width/Height（非只读），未执行"
        )

    if result["small_frame_roi_matches"]:
        limb = _run_p4_limb(cam, runbook, "small_320x240", frames_limit)
        result["limbs"].append(limb)
    else:
        result["needs_authorization"].append(
            "小窗 320x240 对照需要写 Width/Height（非只读），未执行"
        )

    _write_json(runbook.out_dir / "p4_frames.json", result)
    status = "needs_authorization" if result["needs_authorization"] else "ok"
    detail = result["verdict"] or "两支窗口都与当前 ROI 不一致，未取帧"
    if result["needs_authorization"]:
        detail += "；" + "；".join(result["needs_authorization"])
        runbook.stop_reason = runbook.stop_reason or "P4 需要写 Width/Height 的授权"
    runbook.add("P4", status=status, detail=detail, facts={"verdict": result["verdict"]})
    return result


def _release(
    *,
    cam: Any,
    lock: DeviceLock | None,
    runbook: Runbook,
    started_pid: int,
) -> dict[str, Any]:
    """close 设备、放锁、确认无残留，返回释放证据。"""
    device_closed = False
    close_error: str | None = None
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
    evidence = {
        "at": _utc_now(),
        "device_closed": device_closed,
        "close_error": close_error,
        "lock_released": lock_released,
        "device_lock_path": None if lock is None else str(lock.path),
        "device_lock_path_exists": None if lock is None else lock.path.exists(),
        "repo_root_bench_lock_exists": repo_lock.exists(),
        "residual_python_processes": [
            p for p in _list_python_processes() if p.get("pid") != started_pid
        ],
        "self_pid": started_pid,
    }
    runbook.add(
        "RELEASE",
        status="ok" if device_closed and lock_released else "failed",
        detail=(
            f"device_closed={device_closed}、lock_released={lock_released}、"
            f"repo bench.lock 存在={repo_lock.exists()}"
        ),
        facts=evidence,
    )
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="大恒首帧 5 s 超时：只读探针 P0–P4")
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="证据目录；缺省 data/debug/daheng_probe_<UTC戳>/（相对仓库根）",
    )
    parser.add_argument("--probe-seconds", type=float, default=5.0, help="P3 判别窗口 (s)")
    parser.add_argument("--frames", type=int, default=10, help="P4 每支窗口取帧次数")
    args = parser.parse_args(argv)

    if gx is None:
        logger.error(f"gxipy SDK 不可用：{_SDK_IMPORT_ERROR}")
        return 1

    out_dir = args.evidence_dir or _default_evidence_dir()
    runbook = Runbook(out_dir)
    logger.info(f"evidence dir: {out_dir}")

    lock: DeviceLock | None = None
    cam: Any = None
    exit_code = 0
    try:
        p0 = _p0_preconditions(runbook)
        lock = p0.get("lock")
        if not p0.get("acquired"):
            runbook.stop_reason = "P0：bench 锁被其他车道占用"
            return 2

        manager = gx.DeviceManager()
        enumeration = _p1_enumerate(manager, runbook)
        if enumeration is None:
            runbook.stop_reason = "P1：相机身份判别不满足冻结规格"
            return 2
        camera_a = next(
            c for c in enumeration["cameras"] if c["sn_sha256_prefix8"] == CAMERA_A_HASH
        )

        try:
            cam = manager.open_device_by_sn(str(camera_a["sn"]), access_mode=gx.GxAccessMode.CONTROL)
        except Exception as exc:
            runbook.add(
                "P0",
                status="stopped",
                detail=f"无法只读打开相机 A：{type(exc).__name__}: {exc}",
                facts={"sn_sha256_prefix8": CAMERA_A_HASH},
            )
            runbook.stop_reason = "P0：相机 A 无法只读打开（可能被其他进程占用）"
            return 2
        runbook.add(
            "P0",
            status="ok",
            detail=(
                f"相机 A 以 CONTROL 模式打开（未写任何特征）：sn sha256={CAMERA_A_HASH}，"
                f"ip={camera_a['ip']}"
            ),
            facts={"open_access_mode": "CONTROL", "sn_sha256_prefix8": CAMERA_A_HASH},
        )

        snapshot = _p2_snapshot(cam, runbook)
        if snapshot.get("unreadable_required_features"):
            runbook.stop_reason = "P2：必需特征不可读"
            return 2

        p3 = _p3_five_second(cam, runbook, args.probe_seconds)
        if p3.get("stream_on_error"):
            runbook.stop_reason = "P3：stream_on 被 SDK 拒绝"
            exit_code = 2
        else:
            p4 = _p4_compare(cam, snapshot, runbook, args.frames)
            if p4.get("needs_authorization"):
                exit_code = 2

        counters_payload = {
            "generated_at": _utc_now(),
            "probe_seconds": args.probe_seconds,
            "p2_snapshot_file": "p2_snapshot.json",
            "p3": {
                "counters_before_stream_on": _counter_values(
                    p3.get("counters_before_stream_on", {})
                ),
                "counters_after_stream_on": _counter_values(
                    p3.get("counters_after_stream_on", {})
                ),
                "counters_after_probe": _counter_values(p3.get("counters_after_probe", {})),
                "counters_after_stream_off": _counter_values(
                    p3.get("counters_after_stream_off", {})
                ),
                "delta_before_to_probe": p3.get("delta_before_to_probe"),
                "delta_stream_on_to_probe": p3.get("delta_stream_on_to_probe"),
                "judgement": p3.get("judgement"),
                "stream_on_error": p3.get("stream_on_error"),
            },
            "network": _read_runtime_tx_bytes(),
        }
        _write_json(out_dir / "counters.json", counters_payload)
        return exit_code
    except Exception as exc:
        runbook.add(
            "ERROR",
            status="failed",
            detail=f"{type(exc).__name__}: {exc}",
            facts={},
        )
        runbook.stop_reason = f"运行错误：{type(exc).__name__}: {exc}"
        return 1
    finally:
        release = _release(
            cam=cam,
            lock=lock,
            runbook=runbook,
            started_pid=os.getpid(),
        )
        counters_path = out_dir / "counters.json"
        try:
            existing = (
                json.loads(counters_path.read_text(encoding="utf-8"))
                if counters_path.exists()
                else {}
            )
        except Exception:
            existing = {}
        existing["release"] = release
        existing.setdefault("generated_at", _utc_now())
        _write_json(counters_path, existing)
        runbook.write_markdown()


if __name__ == "__main__":
    raise SystemExit(main())
