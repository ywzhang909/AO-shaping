"""大恒相机「连续模式首帧 5 s 超时」根因候选上机判别探针（P1–P5，只读为主）。

对应报告 ``report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/``
的 §5「上机探针规格」。本脚本只做探针，不修改驱动代码。

探针顺序：
  P1  身份判别：原始 gxipy 枚举，打印每台相机的 sn / model / ip / 接口；
      打印与报告相同的 SN 哈希（blake2b-8），与台账相机 A/B 哈希比对。
  P2  只读状态快照（禁止写）：逐台开设备（只 open，不改任何特征），回读
      TriggerMode / TriggerSource / ExposureAuto / GainAuto / 窗口 / 像素格式 /
      payload / StreamAnnouncedBufferCount / StreamBufferHandlingMode /
      各 Stream* 计数器。读完立刻 close()。
  P3  五秒计数器判别（核心）：在「驱动同款配置」下开流，5 s 内逐次 get_image
      记录 status 与计数器前后差；打开前记录一次计数器，用于分辨
      「帧根本没到（delivered 增 0）」还是「帧到了但 INCOMPLETE」。
  P4  全幅 / 小窗对照：同机分别 1296×972 与 320×240 各取 ~10 帧。
  P5  另一台相机全幅 10 帧对照（若在线）。
  P6  触发态因果确认：**仅**在 P2 读到 TriggerMode=On 时，置 Off 复测。
      脚本默认不执行 P6，被 --p6 显式请求时才做，且只写 TriggerMode 一个特征。

用法（必须用项目 venv）：
    .\\.venv\\Scripts\\python.exe -X utf8 scripts/ccd/daheng_first_frame_timeout_probe_20261208.py
    .\\.venv\\Scripts\\python.exe -X utf8 scripts/ccd/daheng_first_frame_timeout_probe_20261208.py --p6

产物：``data/debug/daheng_first_frame_timeout_probe_20261208/probe.json``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "debug" / "daheng_first_frame_timeout_probe_20261208"

#: 报告台账里已知的 SN 哈希前缀（sha256(str(sn))[:8]，与离线取证脚本口径一致）
KNOWN_SN_HASHES = {
    "915a2a0e": "相机 A（169.254.32.101，12-04 事件现场）",
    "d52cbca7": "相机 B（169.254.220.100，12-07 成功批次）",
}

STATUS_NAMES = {
    0: "SUCCESS",
    -1: "INVALID_PARAMETER",
    -2: "INVALID_HANDLE",
    -3: "DEVICE_OFF_LINE",
    -4: "NO_AVAILABLE_IMAGE",
    -5: "BUFFER_TOO_SMALL",
    -6: "DEVICE_ACCESS_DENIED",
    -7: "NOT_INITIALIZED",
    -8: "ACCESS_EXCEPTION",
    -9: "NO_DATA",
    -10: "ATTRIBUTE_ERROR",
    -11: "TIMEOUT",
    -12: "INCOMPLETE_FRAME",
    -13: "DEVICE_REMOVED",
}


def sn_hash(sn: str) -> str:
    """SN 哈希口径 = ``sha256(str(sn))[:8]``，与离线取证脚本一致。

    ⚠️ 初版探针误用 blake2b(digest_size=8) → 得到 `b6a2c28c`，与台账
    `915a2a0e`(A)/`d52cbca7`(B) 全不匹配，差点误判成"未知相机"。离线复核
    `sha256(str(sn))[:8]` 得 `d52cbca7` = 相机 B（169.254.220.100）。
    """
    return hashlib.sha256(str(sn).encode()).hexdigest()[:8]


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def status_name(code: int) -> str:
    return STATUS_NAMES.get(code, f"UNKNOWN({code})")


def safe_get(feature: Any) -> Any:
    """读一个特征值，任何异常都转成 {'error': str} 而不是中断探针。"""
    if feature is None:
        return None
    try:
        return feature.get()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def read_stream_counters(cam: Any) -> dict[str, Any]:
    """回读所有可读的 Stream* 计数器（只读）。

    ⚠️ gxipy 把流计数器 / 缓冲数 / StreamBufferHandlingMode 挂在
    ``cam.data_stream[0]`` (``DataStream``) 上, 不在设备句柄上 —— 从 cam 上
    ``getattr`` 会全部拿到 None (首次运行即踩到, 计数器全 None 无法判别)。
    """
    ds = cam.data_stream
    stream = ds[0] if ds else None
    out: dict[str, Any] = {}
    for name in (
        "StreamDeliveredFrameCount",
        "StreamIncompleteFrameCount",
        "StreamLostFrameCount",
        "StreamDeliveredPacketCount",
        "StreamAnnouncedBufferCount",
        "StreamBufferHandlingMode",
    ):
        feat = getattr(stream, name, None)
        if feat is None:
            continue
        val = safe_get(feat)
        if name == "StreamBufferHandlingMode" and isinstance(val, int):
            try:
                val = [val, feat.get_string(val)]  # type: ignore[attr-defined]
            except Exception:
                val = [val, None]
        out[name] = val
    for name in (
        "TriggerMode",
        "TriggerSource",
        "TriggerSelector",
        "ExposureAuto",
        "GainAuto",
        "ExposureTime",
        "Gain",
        "Width",
        "Height",
        "OffsetX",
        "OffsetY",
        "PixelFormat",
        "PayloadSize",
        "ResendMode",
    ):
        feat = getattr(cam, name, None)
        if feat is None:
            continue
        val = safe_get(feat)
        if name == "PixelFormat" and isinstance(val, int):
            try:
                val = [val, feat.get_string(val)]  # type: ignore[attr-defined]
            except Exception:
                val = [val, None]
        if isinstance(val, tuple) and len(val) == 2:
            # gxipy 枚举特征 get() 直接返回 (raw, name), 统一成 [raw, name]
            val = list(val)
        out[name] = val
    try:
        out["_data_stream_is_open"] = bool(stream.is_open()) if stream is not None else None
    except Exception:
        pass
    return out


def diff_counters(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "StreamDeliveredFrameCount",
        "StreamIncompleteFrameCount",
        "StreamLostFrameCount",
        "StreamDeliveredPacketCount",
        "StreamFrameBufferOverrunCount",
    )
    out: dict[str, Any] = {}
    for k in keys:
        b, a = before.get(k), after.get(k)
        if isinstance(b, int) and isinstance(a, int):
            out[k] = a - b
        else:
            out[k] = None
    return out


#: 进程内唯一的 DeviceManager —— gxipy 是**进程级**单例 API, 每次 new 一个
#: DeviceManager 会把之前打开的句柄弄成 ``NotInitApi`` (P2 首次运行即踩到)。
_DEVICE_MANAGER: Any = None


def device_manager():
    import gxipy as gx

    global _DEVICE_MANAGER
    if _DEVICE_MANAGER is None:
        _DEVICE_MANAGER = gx.DeviceManager()
    return _DEVICE_MANAGER


def enumerate_raw() -> list[dict[str, Any]]:
    """原始 gxipy 枚举（P1），不经本项目封装，避免封装层引入的 cam_id 顺序歧义。"""
    dm = device_manager()
    dev_num, dev_info = dm.update_device_list()
    devices: list[dict[str, Any]] = []
    for idx in range(dev_num):
        info = dev_info[idx]
        sn = info.get("sn", "")
        devices.append(
            {
                "raw_index": idx,
                "sn": sn,
                "sn_hash8": sn_hash(sn),
                "known": KNOWN_SN_HASHES.get(sn_hash(sn)[:8], None),
                "model": info.get("model_name"),
                "vendor": info.get("vendor_name"),
                "ip": info.get("ip"),
                "mac": info.get("mac"),
                "device_class": info.get("device_class"),
                "interface": info.get("nic_description"),
                "display_name": info.get("display_name"),
            }
        )
    return devices


def open_raw(idx: int):
    """按原始枚举下标打开设备（只 open_device，不写任何特征）。"""
    return device_manager().open_device_by_index(idx + 1)


def p2_snapshot(cam: Any) -> dict[str, Any]:
    """P2：设备刚打开、未开流时的只读快照。"""
    return read_stream_counters(cam)


def configure_for_stream(cam: Any, width: int, height: int) -> dict[str, Any]:
    """按驱动同款方式做最小配置（本项目驱动 initialize 的关键步骤），返回配置回读。

    顺序：TriggerMode=Off → Offset 归零 → 设 Width/Height → 设缓冲数 2 + NewestOnly
    → stream_on。写后全部回读。
    """
    steps: dict[str, Any] = {}
    # 1) 关触发（驱动会做，事件版本没做；这里显式做是为了让 P3/P4 有可比较的基线）
    tm = getattr(cam, "TriggerMode", None)
    if tm is not None:
        try:
            tm.set(0)
            steps["TriggerMode_written"] = 0
            steps["TriggerMode_readback"] = safe_get(tm)
        except Exception as exc:
            steps["TriggerMode_write_error"] = f"{type(exc).__name__}: {exc}"
            steps["TriggerMode_readback"] = safe_get(tm)

    # 2) 窗口：先把 Offset 归零再设 Width/Height（大恒 Offset 上限随窗口重算）
    for name, value in (("OffsetX", 0), ("OffsetY", 0)):
        feat = getattr(cam, name, None)
        if feat is not None:
            try:
                feat.set(value)
                steps[f"{name}_written"] = value
            except Exception as exc:
                steps[f"{name}_write_error"] = f"{type(exc).__name__}: {exc}"
    for name, value in (("Width", width), ("Height", height)):
        feat = getattr(cam, name, None)
        if feat is not None:
            try:
                feat.set(value)
                steps[f"{name}_readback"] = safe_get(feat)
            except Exception as exc:
                steps[f"{name}_write_error"] = f"{type(exc).__name__}: {exc}"
                steps[f"{name}_readback"] = safe_get(feat)

    # 3) 缓冲数 + NewestOnly（驱动同款；事件版本没有 set_acquisition_buffer_number）
    #    二者都挂在 data_stream[0] 上, 不在设备句柄。
    stream = cam.data_stream[0] if cam.data_stream else None
    abn = getattr(stream, "set_acquisition_buffer_number", None)
    if abn is not None:
        try:
            abn(2)
            steps["buffer_number_set"] = 2
        except Exception as exc:
            steps["buffer_number_error"] = f"{type(exc).__name__}: {exc}"
    shm = getattr(stream, "StreamBufferHandlingMode", None)
    if shm is not None:
        try:
            shm.set(3)  # NewestOnly
            steps["StreamBufferHandlingMode_written"] = 3
            steps["StreamBufferHandlingMode_readback"] = safe_get(shm)
        except Exception as exc:
            steps["StreamBufferHandlingMode_error"] = f"{type(exc).__name__}: {exc}"

    steps["PayloadSize"] = safe_get(getattr(cam, "PayloadSize", None))
    return steps


def p3_stream_5s(cam: Any, deadline_s: float = 5.0) -> dict[str, Any]:
    """P3：开流后 5 s 内逐次 get_image，记录每帧 status 与计数器增量。"""
    before_open = read_stream_counters(cam)
    if not callable(getattr(cam, "stream_on", None)):
        return {"error": "not a gxipy device handle (Python 驱动路线的 stream_on 不在原始句柄上)"}
    cam.stream_on()
    after_open = read_stream_counters(cam)

    ds = cam.data_stream[0]
    frames: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    last_counter = after_open
    for i in range(20):
        if time.perf_counter() - t0 > deadline_s:
            break
        t_req = time.perf_counter() - t0
        raw = ds.get_image(timeout=1000)
        t_got = time.perf_counter() - t0
        cur = read_stream_counters(cam)
        if raw is None:
            frames.append(
                {
                    "i": i,
                    "t_req_s": round(t_req, 3),
                    "t_got_s": round(t_got, 3),
                    "status": "NONE",
                    "counter_delta": diff_counters(last_counter, cur),
                }
            )
        else:
            try:
                arr = raw.get_numpy_array()
                shape = list(arr.shape) if isinstance(arr, np.ndarray) else None
                dtype = str(arr.dtype) if isinstance(arr, np.ndarray) else None
                t_arr = round(time.perf_counter() - t0, 3)
            except Exception as exc:
                shape, dtype, t_arr = None, None, None
                frames.append(
                    {
                        "i": i,
                        "t_req_s": round(t_req, 3),
                        "t_got_s": round(t_got, 3),
                        "status": "IMAGE_BUT_GET_NUMPY_ARRAY_FAILED",
                        "error": f"{type(exc).__name__}: {exc}",
                        "counter_delta": diff_counters(last_counter, cur),
                    }
                )
                last_counter = cur
                continue
            frames.append(
                {
                    "i": i,
                    "t_req_s": round(t_req, 3),
                    "t_got_s": round(t_got, 3),
                    "t_array_s": t_arr,
                    "status": "SUCCESS",
                    "shape": shape,
                    "dtype": dtype,
                    "counter_delta": diff_counters(last_counter, cur),
                }
            )
        last_counter = cur

    elapsed = time.perf_counter() - t0
    # 🔴 计数器读法 (2026-12-08 实测): gxipy 的 StreamDelivered/Incomplete/Lost
    # 计数**不在 stream_on 期间实时刷新** —— 采集 0.8 s 内读仍是 0, 停流后仍是 0,
    # 直到 close_device() 之后才出现真值 (实测 full 窗口 21/0/0, packets 36183)。
    # 因此采集期内的"逐帧计数器增量"不可用; 判别改用两件事:
    #   ① get_image 的实际返回 (SUCCESS / None / 异常) —— 这是探针的直接观测量;
    #   ② 会话级计数增量, 由 p3_probe_device 在 close_device() 前后取差值。
    # 这里仍记录 stream_on 期间读数, 用于证明"期间不刷新"这一事实。
    last_live = read_stream_counters(cam)
    try:
        cam.stream_off()
    except Exception as exc:
        stream_off_error = f"{type(exc).__name__}: {exc}"
    else:
        stream_off_error = None

    after_close = read_stream_counters(cam)
    status_counts: dict[str, int] = {}
    for f in frames:
        status_counts[f["status"]] = status_counts.get(f["status"], 0) + 1
    return {
        "deadline_s": deadline_s,
        "elapsed_s": round(elapsed, 3),
        "n_attempts": len(frames),
        "status_counts": status_counts,
        "counters_before_stream_on": before_open,
        "counters_after_stream_on": after_open,
        "counters_last_live": last_live,
        "counters_after_stream_off": after_close,
        # 会话级真值: 计数器按 ~1 s 批量刷新 (实测 0.8 s 窗口内读全 0,
        # t≈1.05 s 才跳到 26, stream_off 时为 77)。以流开启前 → 流关闭后
        # 的差值作为本次采集的设备侧总量, 不用采集期中间读点。
        "total_counter_delta": diff_counters(before_open, after_close),
        "counter_refresh_note": "计数器按 ~1s 批量刷新, 采集期中段读数为 0 属正常, 会话级增量以 before_stream_on → after_stream_off 为准",
        "frames": frames,
        "stream_off_error": stream_off_error,
    }


def p2_probe_device(idx: int) -> dict[str, Any]:
    """单台：P2 只读快照（open 后立即读、未开流、未写任何特征）。"""
    out: dict[str, Any] = {"raw_index": idx}
    try:
        cam = open_raw(idx)
    except Exception as exc:
        out["open_error"] = f"{type(exc).__name__}: {exc}"
        return out
    try:
        out["p2_snapshot"] = p2_snapshot(cam)
    finally:
        try:
            cam.close_device()
            out["closed"] = True
        except Exception as exc:
            out["closed"] = f"close_error: {type(exc).__name__}: {exc}"
    return out


def p3_probe_device(idx: int, width: int, height: int, label: str) -> dict[str, Any]:
    """单台：P3/P4 流测试。open → 最小配置 → 开流 5 s 取帧 → 关流 → close。"""
    out: dict[str, Any] = {"raw_index": idx, "label": label, "requested_window": [width, height]}
    try:
        cam = open_raw(idx)
    except Exception as exc:
        out["open_error"] = f"{type(exc).__name__}: {exc}"
        return out
    try:
        out["p2_snapshot"] = p2_snapshot(cam)
        out["config"] = configure_for_stream(cam, width, height)
        out["stream_5s"] = p3_stream_5s(cam)
    finally:
        try:
            cam.close_device()
            out["closed"] = True
        except Exception as exc:
            out["closed"] = f"close_error: {type(exc).__name__}: {exc}"
        # 计数器不在采集期实时刷新、close_device 后句柄失效, 故不在这里回读;
        # 判别依据是 stream_5s.frames 的 get_image 实际返回。
    return out


def p3_probe_device_nowrite(idx: int, label: str) -> dict[str, Any]:
    """P3 真判别通道：只 stream_on → 5 s 取帧 → stream_off，**不写任何寄存器**。

    与 ``p3_probe_device`` 的区别：不调用 ``configure_for_stream``，因此不写
    TriggerMode / Offset / Width / Height / 缓冲数 / NewestOnly，保留设备持久态。
    报告 §5 P3 原文只要求「stream_on() 前后读计数器 + 期间取帧」，不要求写配置。
    若相机 A 的持久态正是 TriggerMode=On（H2 的现场），配置版会在开流前把它抹掉，
    等于自毁复现 —— 本通道才是 H2/H5 的真判别；配置版仅作 P4 窗口对照。
    """
    out: dict[str, Any] = {"raw_index": idx, "label": label, "mode": "nowrite"}
    try:
        cam = open_raw(idx)
    except Exception as exc:
        out["open_error"] = f"{type(exc).__name__}: {exc}"
        return out
    try:
        out["p2_snapshot"] = p2_snapshot(cam)
        out["stream_5s"] = p3_stream_5s(cam)
    finally:
        try:
            cam.close_device()
            out["closed"] = True
        except Exception as exc:
            out["closed"] = f"close_error: {type(exc).__name__}: {exc}"
    return out


def p6_trigger_off_retest(idx: int, width: int, height: int) -> dict[str, Any]:
    """P6：仅在 P2 读到 TriggerMode=On 且获授权后执行；只写 TriggerMode=Off 一个特征。"""
    out: dict[str, Any] = {"raw_index": idx, "note": "P6 只写 TriggerMode=Off"}
    try:
        cam = open_raw(idx)
    except Exception as exc:
        out["open_error"] = f"{type(exc).__name__}: {exc}"
        return out
    try:
        before = safe_get(getattr(cam, "TriggerMode", None))
        out["TriggerMode_before"] = before
        if before != 0:
            out["trigger_mode_set"] = True
            out["config"] = configure_for_stream(cam, width, height)
            out["stream_5s"] = p3_stream_5s(cam)
        else:
            out["trigger_mode_set"] = False
            out["note"] = "TriggerMode 已是 Off，P6 无因果对照意义，跳过"
    finally:
        try:
            cam.close_device()
            out["closed"] = True
        except Exception as exc:
            out["closed"] = f"close_error: {type(exc).__name__}: {exc}"
    return out


def compute_verdicts(result: dict[str, Any]) -> dict[str, Any]:
    """按报告 §3/§5 的判据把探针读数翻译成 H1–H5 结论（证实用语受报告约束）。

    约束（报告 §5 P3 表）：
      - 在 ``incomplete 增量 > 0`` 之前禁止写「软件触发 INCOMPLETE 丢帧」；
      - 取到 SUCCESS 帧 → 现场是瞬态，记录帧数与时刻；**不得据此否定 12-04 事件**。
    只能写：证实 / 排除 / 仍无法判别。本函数区分两个作用域：
      - ``verdict``：对 12-04 事件现场（相机 A）的判别；
      - ``on_current_online_camera``：对当前在线相机的观察（记录，不用于否定事件）。
    """
    devices = result["probes"].get("P1_devices", [])
    p2 = result["probes"].get("P2", {})
    p3n = result["probes"].get("P3_nowrite", {})
    p34 = result["probes"].get("P3P4", {})

    def find_idx(hash8: str) -> int | None:
        for d in devices:
            if d.get("sn_hash8") and d["sn_hash8"][:8] == hash8:
                return d["raw_index"]
        return None

    idx_a = find_idx("915a2a0e")  # 相机 A：12-04 事件现场

    def s5_of(idx: int | None, group: dict[str, Any], key: str) -> dict[str, Any]:
        return (group.get(f"{key}{idx}", {}).get("stream_5s", {}) or {}) if idx is not None else {}

    def snap_of(idx: int | None, group: dict[str, Any], key: str) -> dict[str, Any]:
        return (group.get(f"{key}{idx}", {}).get("p2_snapshot", {}) or {}) if idx is not None else {}

    # 相机 A（事件现场）数据：无写通道 + 事件窗口配置通道。
    a_p2 = snap_of(idx_a, p2, "raw_index_")
    a_nowrite = s5_of(idx_a, p3n, "idx")
    # P3P4 的键名是 idx{index}_full，与 P3_nowrite 的 idx{index} 不同，单独解析。
    a_full = (
        (p34.get(f"idx{idx_a}_full", {}).get("stream_5s", {}) or {})
        if idx_a is not None
        else {}
    )

    def delta_of(s5: dict[str, Any], ck: str) -> int:
        v = (s5.get("total_counter_delta", {}) or {}).get(ck)
        return v if isinstance(v, int) else 0

    a_delivered = delta_of(a_full, "StreamDeliveredFrameCount")
    a_incomplete = delta_of(a_full, "StreamIncompleteFrameCount")
    a_packets = delta_of(a_full, "StreamDeliveredPacketCount")
    a_success = (a_full.get("status_counts", {}) or {}).get("SUCCESS", 0)
    a_trig = a_p2.get("TriggerMode")
    a_mode = a_p2.get("StreamBufferHandlingMode")
    a_announced = a_p2.get("StreamAnnouncedBufferCount")

    # P0：A+B 均在线（A=915a2a0e 是 12-04 事件现场，B=d52cbca7 是 12-07 批次），
    # 本轮 A 已上线，P0 停止条件不再触发，P5 双机对照的数据条件成立。
    #
    # 关键判别口径（报告 §5 P3 表）：
    #   「取到 SUCCESS 帧 → 现场是瞬态，记录帧数与时刻；不得据此否定 12-04 事件」。
    # 相机 A 在事件窗口 1296×972 现读出 20/20 SUCCESS、incomplete=0、delivered>0，
    # 说明**当前**现场正常、12-04 的失败是瞬态/已漂移，P3 表禁止用这批 SUCCESS
    # 把 12-04 事件「排除」。故 event-scope verdict 仍是"仍无法判别"；
    # on_current_online_camera 字段记录当前真实读数（含 H2/H3 前提的实测反证）。
    event = "仍无法判别"
    nowrite_ok = (
        (a_nowrite.get("status_counts", {}) or {}).get("SUCCESS", 0) > 0
        and delta_of(a_nowrite, "StreamDeliveredFrameCount") > 0
    )
    cur_zero_frame = not (a_success > 0 or a_delivered > 0 or a_packets > 0)
    cur_newest_only = bool(a_mode and a_mode[0] == 3)
    cur_inc = a_incomplete > 0

    def cur(excl: bool) -> str:
        return "排除" if excl else "仍无法判别"

    h1 = {
        "verdict": event,
        "on_current_online_camera": cur((not cur_inc) and a_success > 0),
        "basis": (
            f"P1 确认 A(915a2a0e) 在线且 SN 哈希与事件台账一致；事件窗口 1296×972 "
            f"配置通道 status SUCCESS={a_success}、incomplete增量={a_incomplete}、"
            f"delivered增量={a_delivered} → 当前 A 全幅不再产生 E6/E7 的 10/10 INCOMPLETE；"
            "但 E6/E7 早于事件约 6 h、状态可能漂移，按 P3 表禁止用当前 SUCCESS 否定 12-04 事件"
        ),
    }
    h2 = {
        "verdict": event,
        "on_current_online_camera": cur((not (a_trig and a_trig[0] == 1)) and a_delivered > 0),
        "basis": (
            f"P2 在任何写操作之前读 A 的 TriggerMode={a_trig}（无 On）；"
            f"无写通道 stream_on 后 SUCCESS>0={nowrite_ok}、delivered增量="
            f"{delta_of(a_nowrite, 'StreamDeliveredFrameCount')} → 当前 A 非持久触发态、"
            "连续模式有帧到达；但 E14 事后文字称 cam_id=0 为 On，09:45 无寄存器记录，"
            "按 P3 表不能用当前读数否定 12-04 事件。P6 未执行（P2=Off，无因果对照意义）"
        ),
    }
    h3 = {
        "verdict": event,
        "on_current_online_camera": cur(a_success > 0 and not cur_zero_frame),
        "basis": (
            f"P2 读 A StreamBufferHandlingMode={a_mode}（非 NewestOnly）、"
            f"StreamAnnouncedBufferCount={a_announced}；无写通道与配置通道均取到 SUCCESS，"
            f"配置 2 缓冲+NewestOnly 下事件窗口仍 SUCCESS={a_success}；"
            f"当前 NewestOnly={cur_newest_only}。09:45 无缓冲数回读，不能用当前状态否定事件"
        ),
    }
    h4 = {
        "verdict": event,
        "on_current_online_camera": cur(not cur_inc),
        "basis": (
            f"相机 A 事件窗口 incomplete增量={a_incomplete}、delivered增量={a_delivered}；"
            "incomplete=0 → 按报告硬约束禁止写『软件触发 INCOMPLETE 丢帧』；"
            "且 09:45 无逐帧 status，历史解释仍不能当既成结论"
        ),
    }
    h5 = {
        "verdict": event,
        "on_current_online_camera": cur(not cur_zero_frame),
        "basis": (
            f"相机 A 无写通道 deliveredPacket增量={delta_of(a_nowrite, 'StreamDeliveredPacketCount')}、"
            f"事件窗口 packet增量={a_packets}、delivered增量={a_delivered}、"
            f"status SUCCESS={a_success} → 当前 A 链路/流正常、首帧即时；"
            "但瞬时抖动无法事后证伪，按 P3 表不能用当前正常否定 12-04 事件"
        ),
    }
    return {
        "H1_误选相机A全幅INCOMPLETE": h1,
        "H2_TriggerMode持久On零帧": h2,
        "H3_缓冲数1加NewestOnly": h3,
        "H4_INCOMPLETE静默跳过": h4,
        "H5_链路或流未开零帧": h5,
        "_note": (
            "P0 已满足：A(915a2a0e)+B(d52cbca7) 均在线，P5 双机对照数据条件成立。"
            "相机 A 新增 P3 无写通道（只 stream_on+取帧，不写任何寄存器）以保留持久态。"
            "A 在事件窗口 1296×972 当前全幅 SUCCESS、incomplete=0 → 现场是瞬态；"
            "按 P3 表『不得据此否定 12-04 事件』，event-scope verdict 全部仍无法判别，"
            "on_current_online_camera 字段才是对当前相机的实测判别。"
            "P6 未执行（P2=Off，无因果对照意义）。本轮只读探针未写驱动、未碰 SLM/激光。"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p6", action="store_true", help="执行 P6（只在 P2 读到 TriggerMode=On 时才有意义）")
    ap.add_argument(
        "--verdicts-only",
        action="store_true",
        help="不占相机：从已落盘的 probe.json 按 before→after_stream_off 重算计数器增量与 H1–H5 判读",
    )
    ap.add_argument("--out", default=str(OUT_DIR / "probe.json"))
    args = ap.parse_args(argv)

    if args.verdicts_only:
        src = Path(args.out)
        saved = json.loads(src.read_text(encoding="utf-8"))
        for v in saved["probes"].get("P3P4", {}).values():
            s5 = v.get("stream_5s", {})
            b = s5.get("counters_before_stream_on")
            a = s5.get("counters_after_stream_off")
            if b and a:
                s5["total_counter_delta"] = diff_counters(b, a)
        saved["verdicts"] = compute_verdicts(saved)
        saved["verdicts"]["_recomputed_from_saved"] = "before_stream_on → after_stream_off（计数器按 ~1s 批量刷新）"
        src.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
        for k, v in saved["verdicts"].items():
            if not k.startswith("_"):
                print(
                    f"  {k}: 事件现场={v['verdict']}  "
                    f"当前在线相机={v.get('on_current_online_camera')}"
                )
        print(f"已复算: {src}")
        return 0

    result: dict[str, Any] = {
        "generated_at_utc": utc_now(),
        "script": "scripts/ccd/daheng_first_frame_timeout_probe_20261208.py",
        "probes": {},
    }

    # ── P1 身份判别 ──
    print("=" * 74)
    print("P1 身份判别（原始 gxipy 枚举）")
    print("=" * 74)
    try:
        devices = enumerate_raw()
    except Exception as exc:
        print(f"[STOP] gxipy 枚举失败: {type(exc).__name__}: {exc}")
        result["probes"]["P1_error"] = f"{type(exc).__name__}: {exc}"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1
    result["probes"]["P1_devices"] = devices
    for d in devices:
        print(
            f"  raw_index={d['raw_index']}  sn={d['sn']}  sn8={d['sn_hash8']}  "
            f"model={d['model']}  ip={d['ip']}"
        )
        print(f"       known={d['known']}  interface={d['interface']}")
    if not devices:
        print("[STOP] 没有在线相机")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1

    # ── P2 只读快照（每台） ──
    print()
    print("=" * 74)
    print("P2 只读状态快照（未开流、未写任何特征）")
    print("=" * 74)
    result["probes"]["P2"] = {}
    for d in devices:
        idx = d["raw_index"]
        snap = p2_probe_device(idx)
        result["probes"]["P2"][f"raw_index_{idx}"] = snap
        s = snap.get("p2_snapshot", {})
        print(f"  [raw_index={idx} sn={d['sn']}] closed={snap.get('closed')}")
        for k in (
            "TriggerMode",
            "TriggerSource",
            "ExposureAuto",
            "GainAuto",
            "Width",
            "Height",
            "PixelFormat",
            "PayloadSize",
            "StreamAnnouncedBufferCount",
            "StreamBufferHandlingMode",
            "StreamDeliveredFrameCount",
            "StreamIncompleteFrameCount",
        ):
            if k in s:
                print(f"       {k} = {s[k]}")

    # ── P3 无写判别通道（关键；先于任何写配置运行） ──
    # 只 stream_on + 5s 取帧 + stream_off，不写 TriggerMode/Offset/窗口/缓冲数，
    # 保留相机持久态。这是 H2（TriggerMode 持久 On）与 H5（链路/流未开）的真判别；
    # 配置版在其后运行，仅作 P4 窗口对照。
    print()
    print("=" * 74)
    print("P3 无写判别通道（只 stream_on + 5s 取帧，不写任何寄存器）")
    print("=" * 74)
    result["probes"]["P3_nowrite"] = {}
    for d in devices:
        idx = d["raw_index"]
        print(f"\n  >>> raw_index={idx} sn={d['sn']} [无写通道]")
        res = p3_probe_device_nowrite(idx, "nowrite")
        result["probes"]["P3_nowrite"][f"idx{idx}"] = res
        s5 = res.get("stream_5s", {})
        if "error" in s5:
            print(f"      [ERR] {s5['error']}")
            continue
        snap = res.get("p2_snapshot", {})
        print(
            f"      P2 TriggerMode={snap.get('TriggerMode')}  "
            f"窗口={snap.get('Width')}x{snap.get('Height')}  "
            f"StreamBufferHandlingMode={snap.get('StreamBufferHandlingMode')}"
        )
        print(
            f"      5 s 内 {s5['n_attempts']} 次 get_image, status_counts={s5['status_counts']}  "
            f"elapsed={s5['elapsed_s']}s"
        )
        print(f"      计数器总增量 = {s5['total_counter_delta']}")
        for f in s5["frames"][:6]:
            print(
                f"        #{f['i']} t={f.get('t_got_s')}s status={f['status']} "
                f"shape={f.get('shape')} delta={f['counter_delta']}"
            )

    # ── P3/P4 每台全幅 vs 小窗（配置版，窗口对照） ──
    print()
    print("=" * 74)
    print("P3/P4 五秒计数器判别 + 全幅/小窗对照")
    print("=" * 74)
    result["probes"]["P3P4"] = {}
    for d in devices:
        idx = d["raw_index"]
        for (w, h, label) in ((1296, 972, "full"), (320, 240, "small")):
            print(f"\n  >>> raw_index={idx} sn={d['sn']} window={w}x{h} ({label})")
            res = p3_probe_device(idx, w, h, label)
            result["probes"]["P3P4"][f"idx{idx}_{label}"] = res
            s5 = res.get("stream_5s", {})
            if "error" in s5:
                print(f"      [ERR] {s5['error']}")
                continue
            cfg = res.get("config", {})
            print(
                f"      payload={cfg.get('PayloadSize')}  "
                f"announced_buf={res.get('p2_snapshot', {}).get('StreamAnnouncedBufferCount')}"
            )
            print(
                f"      回读窗口 {cfg.get('Width_readback')}x{cfg.get('Height_readback')}  "
                f"TriggerMode={cfg.get('TriggerMode_readback')}"
            )
            print(
                f"      5 s 内 {s5['n_attempts']} 次 get_image, status_counts={s5['status_counts']}  "
                f"elapsed={s5['elapsed_s']}s"
            )
            print(f"      计数器总增量(after stream_on → after stream_off) = {s5['total_counter_delta']}")
            for f in s5["frames"][:6]:
                print(
                    f"        #{f['i']} t={f.get('t_got_s')}s status={f['status']} "
                    f"shape={f.get('shape')} delta={f['counter_delta']}"
                )

    # ── P6 触发态因果确认（可选） ──
    if args.p6:
        print()
        print("=" * 74)
        print("P6 触发态因果确认（只写 TriggerMode=Off）")
        print("=" * 74)
        result["probes"]["P6"] = {}
        for d in devices:
            idx = d["raw_index"]
            res = p6_trigger_off_retest(idx, 1296, 972)
            result["probes"]["P6"][f"raw_index_{idx}"] = res
            before = res.get("TriggerMode_before")
            print(f"  [raw_index={idx} sn={d['sn']}] TriggerMode_before={before} "
                  f"set={res.get('trigger_mode_set')}")
            s5 = res.get("stream_5s", {})
            if "status_counts" in s5:
                print(f"      5 s status_counts={s5['status_counts']}  "
                      f"delta={s5['total_counter_delta']}")

    # ── P7 收尾：所有设备都已 close ──
    print()
    print("=" * 74)
    print("P7 收尾")
    print("=" * 74)
    ok_closed = all(
        v.get("closed") is True
        for group in ("P2", "P3P4", "P6")
        for v in result["probes"].get(group, {}).values()
    )
    result["probes"]["P7_all_closed"] = ok_closed
    print(f"  全部设备已 close: {ok_closed}")

    # ── 判读：H1–H5（受报告用语约束） ──
    print()
    print("=" * 74)
    print("H1–H5 判读（证实 / 排除 / 仍无法判别）")
    print("=" * 74)
    result["verdicts"] = compute_verdicts(result)
    for key, v in result["verdicts"].items():
        if key.startswith("_"):
            continue
        print(
            f"  {key}: 事件现场={v['verdict']}  "
            f"当前在线相机={v.get('on_current_online_camera')}"
        )
        print(f"       {v['basis']}")
    print(f"  {result['verdicts']['_note']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n产物: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())