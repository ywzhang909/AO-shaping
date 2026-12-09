#!/usr/bin/env python
"""Daheng CCD 在线性快速探针 - deviceverify 车道。

只做枚举与序列号预校验，不采集、不占用设备。
"""
from __future__ import annotations

import json
import sys
import traceback


def main() -> int:
    from ao_shaping.drivers.ccd.daheng import list_cameras  # type: ignore
    from ao_shaping.drivers.ccd.common import register_camera

    result: dict = {}
    try:
        cams = list_cameras()
        result["list_cameras"] = cams
        result["count"] = len(cams) if cams else 0
    except Exception as e:
        result["list_cameras_error"] = f"{e!r}"
        result["traceback"] = traceback.format_exc()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
