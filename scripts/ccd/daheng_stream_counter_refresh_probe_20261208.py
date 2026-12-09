"""大恒 gxipy 流计数器刷新时机探针（只读，一次性判别）。

背景：P3 探针发现 StreamDelivered/Incomplete/Lost 在采集 0.8 s 内回读恒为 0，
但 close_device() 之后（另一进程的日志）出现 21/0/0。必须确认计数器到底是
「采集期实时刷新，只是本次读点问题」还是「SDK 延迟到关闭流/关闭设备才落值」，
否则"delivered 不增长"会被误读成"帧没到"。

做法（单台、单次、只读）：
  open → TriggerMode=Off → 窗口 1296x972 → 缓冲 2 + NewestOnly → stream_on
  → 每 200 ms 读一次四个计数器并 get_image 一次，共 ~3 s
  → stream_off + 读一次
  → close_device 前再读一次
  → close_device
每一步的计数器原值都打印并写 JSON。

用法：
    .\\.venv\\Scripts\\python.exe -X utf8 scripts/ccd/daheng_stream_counter_refresh_probe_20261208.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "data" / "debug" / "daheng_first_frame_timeout_probe_20261208" / "counter_refresh.json"

COUNTERS = (
    "StreamDeliveredFrameCount",
    "StreamIncompleteFrameCount",
    "StreamLostFrameCount",
    "StreamDeliveredPacketCount",
    "StreamAnnouncedBufferCount",
)


def read_counts(cam) -> dict[str, object]:
    stream = cam.data_stream[0] if cam.data_stream else None
    out: dict[str, object] = {}
    for name in COUNTERS:
        feat = getattr(stream, name, None)
        try:
            out[name] = feat.get() if feat is not None else None
        except Exception as exc:
            out[name] = f"ERR {type(exc).__name__}"
    return out


def main() -> int:
    import gxipy as gx

    dm = gx.DeviceManager()
    _, infos = dm.update_device_list()
    if not infos:
        print("[STOP] 无在线相机")
        return 1
    print(f"sn={infos[0].get('sn')} ip={infos[0].get('ip')}")
    cam = dm.open_device_by_index(1)
    trace: list[dict[str, object]] = []
    try:
        cam.TriggerMode.set(0)
        cam.OffsetX.set(0)
        cam.OffsetY.set(0)
        cam.Width.set(1296)
        cam.Height.set(972)
        cam.data_stream[0].set_acquisition_buffer_number(2)
        cam.data_stream[0].StreamBufferHandlingMode.set(3)
        trace.append({"step": "configured", "counts": read_counts(cam)})

        cam.stream_on()
        trace.append({"step": "stream_on", "counts": read_counts(cam)})

        ds = cam.data_stream[0]
        t0 = time.perf_counter()
        for i in range(15):
            res = ds.get_image(timeout=1000)
            n = read_counts(cam)
            trace.append(
                {
                    "step": f"t={time.perf_counter() - t0:.2f}s",
                    "get_image": "SUCCESS" if res is not None else "NONE",
                    "counts": n,
                }
            )
            time.sleep(0.2)

        cam.stream_off()
        trace.append({"step": "stream_off", "counts": read_counts(cam)})
        cam.close_device()
        trace.append({"step": "closed (handle dead, no read)"})
    finally:
        try:
            cam.close_device()
        except Exception:
            pass
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {"generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "trace": trace},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(trace, ensure_ascii=False, indent=2))
    print(f"\n产物: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())