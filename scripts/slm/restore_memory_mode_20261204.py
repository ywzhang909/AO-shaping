#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一次性唤醒探针：把 SLM #1 从 set_grayscale 模式切回 memory 模式。

背景：panel_state_dump 只读取原语、刻意不走 ``Santec.open()``（后者会下发
``WriteVI``）。若面板此前被 ``set_grayscale`` 留在直接灰度模式，``ReadDS``
返回 1（灰度模式正常特征），``displayed_memory_number`` 判为失败。本脚本做
**最小写操作**：open 后把一帧全零灰度相位写到轮换内存槽并显示
（``display_data`` 内部 ``WriteMI`` + ``WriteDS``），使面板回到 memory 模式，
随后回读 ``ReadDS`` 取证，close 并释放台面锁。不采 CCD、不碰激光、不跑采集。

设备纪律（docs/dev/hardware_discipline.md）：
- 取 ``DeviceLock`` 后才拿设备句柄，`finally` 中释放；
- 与上一次 SLM open/close 之间持锁空等 ``--settle-s``（默认 210 s，硬下限 200 s）；
- 全程只写 SLM #1 的内存显示，不改驱动/判据/脚本配置。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.drivers.slm.factory import require_drive_board_entry
from ao_shaping.drivers.slm.santec import Santec
from ao_shaping.tools.kernels.device_mutex import DeviceLock

SLM_NUMBER = 1
WAVELENGTH_NM = 1064
FILL_GRAY = 0
DEFAULT_SETTLE_S = 210.0


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="证据 JSON 输出目录")
    parser.add_argument(
        "--settle-s",
        type=float,
        default=DEFAULT_SETTLE_S,
        help="持锁空等秒数（与上次 SLM close 的间隔，>=200）",
    )
    parser.add_argument(
        "--wait-lock-s",
        type=float,
        default=1800.0,
        help="等待台面锁的最长秒数",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _utc_stamp()

    record: dict[str, Any] = {
        "schema": "restore-memory-mode/1",
        "generated_at_utc": stamp,
        "slm_number": SLM_NUMBER,
        "wavelength_nm": WAVELENGTH_NM,
        "fill_gray": FILL_GRAY,
        "settle_s": float(args.settle_s),
        "write_api": "Santec.display_data",
        "open_status": None,
        "drive_board_entry": None,
        "displayed_slot": None,
        "readds_after": None,
        "readds_error": None,
        "close_status": None,
        "lock_released": False,
        "error": None,
    }

    lock = DeviceLock.default()
    if not lock.acquire(timeout=float(args.wait_lock_s)):
        record["error"] = "bench lock acquire timeout"
        _write(out_dir, stamp, record)
        return 2

    try:
        _say(f"lock acquired; settle {float(args.settle_s):.0f}s before open")
        time.sleep(max(0.0, float(args.settle_s)))
        _say("opening SLM #1 (memory mode)...")
        slm = Santec(slm_number=SLM_NUMBER, wavelength=WAVELENGTH_NM, video_mode=0)
        slm.open()
        record["open_status"] = 0
        _say("SLM #1 opened")
        try:
            record["drive_board_entry"] = require_drive_board_entry(slm)
            _say("drive board entry ok")
            flat = np.full(
                (slm.Panel_Res[1], slm.Panel_Res[0]), FILL_GRAY, dtype=np.uint16
            )
            record["flat_shape"] = [int(flat.shape[0]), int(flat.shape[1])]
            record["flat_dtype"] = str(flat.dtype)
            _say(
                f"writing flat gray {FILL_GRAY} {flat.shape} {flat.dtype} via display_data"
            )
            slot = slm.display_data(flat, wait_time_s=0.2)
            record["displayed_slot"] = int(slot)
            _say(f"displayed slot={slot}; reading back ReadDS")
            try:
                record["readds_after"] = slm.get_displayed_memory_number()
            except Exception as exc:  # 原始错误必须完整取证
                record["readds_error"] = f"{type(exc).__name__}: {exc}"
            _say(
                f"readds_after={record['readds_after']!r} error={record['readds_error']!r}"
            )
        finally:
            _say("closing SLM #1")
            slm.close()
            record["close_status"] = 0
            _say("SLM #1 closed")
    except Exception as exc:  # 探针必须落证据后再抛
        record["error"] = f"{type(exc).__name__}: {exc}"
        _write(out_dir, stamp, record)
        return 1
    finally:
        lock.release()
        record["lock_released"] = True

    _write(out_dir, stamp, record)
    return 0


def _say(message: str) -> None:
    print(f"[restore-memory-mode] {message}", flush=True)


def _write(out_dir: Path, stamp: str, record: dict[str, Any]) -> None:
    dest = out_dir / f"restore_memory_mode_{stamp}.json"
    dest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[restore-memory-mode] 证据: {dest}")


if __name__ == "__main__":
    raise SystemExit(main())
