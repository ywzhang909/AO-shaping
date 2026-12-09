#!/usr/bin/env python
from __future__ import annotations
import json
import sys
import traceback

def main() -> int:
    from ao_shaping.drivers.ccd.daheng.driver import DahengCamera
    result: dict = {}
    try:
        cam = DahengCamera(cam_id=0)
        cam.open()
        result["open"] = "OK"
        result["sn"] = cam.sn
        result["model"] = cam.model_name
        result["pixel_size_um"] = cam.pixel_size_um if cam.model_name else None
        result["exposure_range"] = getattr(cam, '__exposure_time_ms', None)
        cam.close()
    except Exception as e:
        result["open"] = f"FAIL: {e!r}"
        result["traceback"] = traceback.format_exc()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0

if __name__ == "__main__":
    sys.exit(main())
