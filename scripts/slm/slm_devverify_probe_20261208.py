#!/usr/bin/env python
"""SLM #1 设备在线性快速探针 - deviceverify 车道。"""
from __future__ import annotations

import json
import sys
import traceback


def main() -> int:
    from ao_shaping.drivers.slm.santec import Santec

    slm = Santec(slm_number=1)
    result: dict = {}
    try:
        slm.open()
        result["open"] = "OK"
        try:
            result["serial_source"] = slm.serial_source()
        except Exception as e:
            result["serial_source"] = f"ERROR: {e!r}"
        try:
            db = slm.drive_board_status()
            result["drive_board_status"] = str(db)
        except Exception as e:
            result["drive_board_status"] = f"ERROR: {e!r}"
        try:
            wl = slm.get_wavelength_info()
            result["wavelength_info"] = list(wl) if wl is not None else None
        except Exception as e:
            result["wavelength_info"] = f"ERROR: {e!r}"
        slm.close()
        result["close"] = "OK"
    except Exception as e:
        result["open"] = f"FAIL: {e!r}"
        result["traceback"] = traceback.format_exc()
        try:
            slm.close()
        except Exception:
            pass
        result["close"] = "attempted"
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("open") == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
