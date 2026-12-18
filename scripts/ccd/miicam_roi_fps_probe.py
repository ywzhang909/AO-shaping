"""MiiCam 硬件 ROI 开窗帧率加速实测 (2026-12-18).

测量「全帧 vs 硬件开窗」的相对帧率, 并单独量一次 2x2 binning 作对照。
口径 (与 skill/report 一致, 必须并列标出):

- 帧间隔一律取 SDK 回调时间戳差 (**设备侧出帧节奏**), 不是主机端处理耗时;
- 每档先丢弃 DISCARD 帧 (改窗口后流水线里还留着旧窗口的帧), 再统计 SETTLE 帧;
- 曝光固定, 远短于帧周期, 不参与帧率限制;
- `MIICAM_OPTION_FRAMERATE` 保持 0 (不限速), 否则比的是人为上限。

产物: data/debug/miicam_roi_fps_<UTC 时间戳>/ 下的 JSON + 日志。
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import ao_shaping.drivers.ccd.miicam.driver as drv

DISCARD = 15
SETTLE = 120
EXPOSURE_MS = 2.0

CASES = [
    ("full", (2688, 1520), "全帧"),
    ("half", (1344, 760), "1/4 面积"),
    ("quarter", (672, 380), "1/16 面积"),
    ("small", (336, 190), "1/64 面积"),
    ("tiny", (128, 128), "极小窗"),
]


def _make_cam() -> drv.MIICamera:
    return drv.MIICamera(
        cam_id=0,
        exposure_time_ms=EXPOSURE_MS,
        capture_mode="callback",
    )


def measure(cam: drv.MIICamera, size: tuple[int, int], n_discard: int, n_settle: int) -> dict:
    """开窗 + 回调拉流, 返回设备侧帧率统计。"""
    full_w, full_h = 2688, 1520
    cam.reset_window((full_w // 2, full_h // 2), size)
    applied = cam.get_window()
    time.sleep(0.3)

    stamps: list[float] = []
    gen = 0

    def _rec(image, info=None):
        nonlocal gen
        gen += 1
        if gen <= n_discard:
            return
        t = getattr(info, "timestamp", 0) if info is not None else 0
        stamps.append(float(t) if t else time.perf_counter() * 1e6)

    cam.stop_callback_mode()
    cam.start_callback_mode(_rec)

    deadline = time.perf_counter() + 30.0
    while len(stamps) < n_settle + 5 and time.perf_counter() < deadline:
        time.sleep(0.02)
    cam.stop_callback_mode()

    if len(stamps) < 5:
        return {"ok": False, "frames": len(stamps)}

    d = [b - a for a, b in zip(stamps, stamps[1:]) if b > a]
    d.sort()
    med = statistics.median(d)
    return {
        "ok": True,
        "frames": len(stamps),
        "applied_wh": applied[0],
        "median_dt_us": med,
        "fps_median": 1e6 / med,
        "fps_mean": 1e6 / statistics.fmean(d),
        "dt_p10_us": d[int(0.1 * (len(d) - 1))],
        "dt_p90_us": d[int(0.9 * (len(d) - 1))],
        "n_intervals": len(d),
    }


def main() -> int:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path("data/debug") / f"miicam_roi_fps_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"产物目录: {out}")

    cam = _make_cam()
    cam.open()
    flags = getattr(cam.cam, "_model_flag", None)
    print("相机已打开")

    results = []
    try:
        for key, size, note in CASES:
            r = measure(cam, size, DISCARD, SETTLE)
            r.update({"key": key, "req_wh": size, "note": note})
            results.append(r)
            print(f"{key:8s} req={size} -> {r}")

        print("\n=== 2x2 binning 对照 (全帧) ===")
        cam.close()
        cam.close()
        cam = drv.MIICamera(cam_id=0, exposure_time_ms=EXPOSURE_MS, skip_sampling=True, capture_mode="callback")
        cam.open()
        r = measure(cam, (2688, 1520), DISCARD, SETTLE)
        r.update({"key": "bin2x2_full", "note": "2x2 binning, 全帧"})
        results.append(r)
        print(r)
    finally:
        try:
            cam.close()
        except Exception:
            pass

    base = next((r for r in results if r.get("key") == "full" and r.get("ok")), None)
    if base:
        for r in results:
            if r.get("ok"):
                r["speedup_vs_full"] = r["fps_median"] / base["fps_median"]

    (out / "roi_fps.json").write_text(
        json.dumps({"exposure_ms": EXPOSURE_MS, "cases": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== 结果 ===")
    for r in results:
        if r.get("ok"):
            print(
                f"{r['key']:12s} {r.get('applied_wh')}  fps={r['fps_median']:.3f}  "
                f"dt={r['median_dt_us']/1000:.2f}ms  x{r.get('speedup_vs_full', float('nan')):.3f}"
            )
        else:
            print(f"{r['key']:12s} FAILED {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
