#!/usr/bin/env python
"""大恒 CCD 在线性探针 - deviceverify 车道。

用官方 SDK 子网枚举，不 ping、不按固定 IP 探测。
"""
from __future__ import annotations

import json
import sys
import traceback


def main() -> int:
    from ao_shaping.drivers.ccd.daheng import discovery

    result: dict = {}
    disc = discovery.enumerate_devices()
    result["sdk_ready"] = disc.sdk_ready
    result["online"] = disc.online
    result["count"] = disc.count
    result["error"] = disc.error
    devices_info = []
    for d in disc.devices:
        try:
            devices_info.append(
                {
                    "serial": str(getattr(d, "SerialNumber", None)),
                    "model": str(getattr(d, "ModelName", None)),
                    "vendor": str(getattr(d, "VendorName", None)),
                    "id": str(d),
                }
            )
        except Exception:
            devices_info.append({"id": str(d)})
    result["devices"] = devices_info

    # 尝试用 SDK 打开唯一设备确认可用
    if disc.count == 1:
        try:
            manager = discovery.device_manager()
            if manager is not None:
                d = disc.devices[0]
                dev = manager.open_device(d)
                result["open_device"] = "OK"
                try:
                    dev.close()
                    result["close_device"] = "OK"
                except Exception as e:
                    result["close_device"] = f"FAIL: {e!r}"
        except Exception as e:
            result["open_device"] = f"FAIL: {e!r}"
            result["open_traceback"] = traceback.format_exc()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
