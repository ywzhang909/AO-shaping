"""MiiCam ROI 是否加速帧率 —— 最终测量 (2026-12-18, 修正驱动后).

驱动 ``reset_window`` 已修好 (put_Size 只认档位 → 开窗交给 put_Roi), 本探针在
**真实生效**的窗口上测帧率, 并按曝光拆分:

- 短曝光 (0.05 ms): 帧周期由读出/限速决定, 看 ROI 面积是否影响;
- 长曝光 (sweep): 看帧周期是否被曝光本身钳住 (period ≈ exposure);
- 两个曝光各自给出全帧 vs 开窗的加速比例。

窗口尺寸/出帧 shape 一并记录 (证明开窗真的生效, 不是回读假象)。
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import ao_shaping.drivers.ccd.miicam.driver as drv

FULL = (2688, 1520)
CENTER = (1344, 760)


def measure(cam, n_discard: int = 10, n_settle: int = 120, window_s: float = 4.0) -> dict:
    stamps: list[float] = []
    shapes: list = []
    seen = 0

    def _rec(image, info=None):
        nonlocal seen
        seen += 1
        if seen <= n_discard:
            return
        if not shapes:
            shapes.append(tuple(getattr(image, "shape", ())))
        t = getattr(info, "timestamp", 0) if info is not None else 0
        stamps.append(float(t) if t else time.perf_counter() * 1e6)

    cam.stop_callback_mode()
    cam.start_callback_mode(_rec)
    time.sleep(window_s)
    cam.stop_callback_mode()

    if len(stamps) < 6:
        return {"ok": False, "frames": len(stamps), "frame_shape": shapes[0] if shapes else None}
    d = sorted(b - a for a, b in zip(stamps, stamps[1:]) if b > a)
    med = statistics.median(d)
    return {
        "ok": True,
        "frames": len(stamps),
        "frame_shape": shapes[0] if shapes else None,
        "median_dt_us": med,
        "fps": 1e6 / med,
        "dt_min_us": d[0],
        "dt_max_us": d[-1],
    }


def main() -> int:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path("data/debug") / f"miicam_roi_fps3_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"产物目录: {out}")

    cam = drv.MIICamera(cam_id=0, exposure_time_ms=0.05)
    cam.open()
    rows = []

    def one(label: str, size: tuple[int, int], exposure_ms: float) -> dict:
        cam.reset_exposure_time(exposure_ms)
        center = CENTER if size != (0, 0) else (0, 0)
        applied = cam.reset_window(center, size)
        time.sleep(0.4)
        r = measure(cam)
        r.update(
            {
                "label": label,
                "req_size": size,
                "exposure_ms": exposure_ms,
                "applied_window": applied,
                "zero_order_visible": True,
            }
        )
        rows.append(r)
        print(f"  {label:24s} applied={applied[0]} shape={r.get('frame_shape')} "
              f"fps={r.get('fps'):.3f} dt={r.get('median_dt_us')}us")
        return r

    print("\n=== 短曝光 0.05ms ===")
    one("full@0.05ms", (0, 0), 0.05)
    one("full_center_1344x760@0.05ms", full_size := (1344, 760), 0.05)
    one("size_672x380@0.05ms", (672, 380), 0.05)
    one("size_160x120@0.05ms", (160, 120), 0.05)
    one("size_64x64@0.05ms", (64, 64), 0.05)

    print("\n=== 长曝光 sweep (全帧 vs 160x120) ===")
    for exp in (1.0, 5.0, 10.0, 20.0):
        one(f"full@{exp}ms", (0, 0), exp)
        one(f"size160x120@{exp}ms", (160, 120), exp)

    cam.reset_window((0, 0), (0, 0))
    cam.reset_exposure_time(2.0)
    cam.close()

    # 加速比例: 同曝光下 ROI vs 全帧
    by_exp: dict[float, dict[str, float]] = {}
    for r in rows:
        if r.get("ok"):
            key = "roi" if r["req_size"] != (0, 0) else "full"
            by_exp.setdefault(r["exposure_ms"], {})[key] = r["fps"]
    summary = {
        exp: {
            "full_fps": v.get("full"),
            "roi_fps": v.get("roi"),
            "speedup": (v["roi"] / v["full"]) if v.get("full") and v.get("roi") else None,
        }
        for exp, v in sorted(by_exp.items())
    }

    (out / "roi_fps3.json").write_text(
        json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print("\n=== 加速比例 (同曝光 ROI / 全帧) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
