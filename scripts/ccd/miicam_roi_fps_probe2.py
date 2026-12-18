"""MiiCam 硬件 ROI 生效性 + 帧率加速 —— 第二轮探针 (2026-12-18).

第一轮发现两件事:

1. ``Miicam_put_Size(w,h)`` 在本机直接抛 ``HRESULTException: 参数错误`` —— 它要求
   (w,h) 是**设备枚举的分辨率档**之一 (put_eSize 的等价入口), 不是任意尺寸;
2. ``Miicam_put_Roi`` 成功且 ``get_Roi/get_FinalSize`` 回读真实生效 (672×380 时
   FinalSize=(672,380)), 但第一轮驱动路径的 ``get_window`` 回读到 2688×1520。

第二轮:

- 经 ``put_Roi`` 开窗, 回读 FinalSize, 并**实测出帧 shape** (出帧尺寸是否真的变小);
- 每档测帧间隔 (SDK 时间戳), 与全帧比较加速比例;
- 单独尝试 ``BINNING=2`` 对照;
- 结束时恢复全帧。
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import ao_shaping.drivers.ccd.miicam.driver as drv

EXPOSURE_MS = 2.0
CASES = [
    ("full", 0, 0, 2688, 1520),
    ("q", 1108, 570, 672, 380),
    ("s", 1280, 668, 128, 128),
    ("t", 1320, 700, 48, 48),
]


def measure(cam, n_discard=12, n_settle=150, timeout_s=25.0) -> dict:
    raw = cam.cam
    raw.Stop()
    raw.put_Option(drv.miicam.MIICAM_OPTION_FLUSH, 3)
    raw.StartPullModeWithCallback(None, None)
    time.sleep(0.5)

    stamps: list[float] = []
    shapes: list = []
    gen = 0

    def _rec(image, info=None):
        nonlocal gen
        gen += 1
        if gen <= n_discard:
            return
        if not shapes:
            shapes.append(getattr(image, "shape", None))
        t = getattr(info, "timestamp", 0) if info is not None else 0
        stamps.append(float(t) if t else time.perf_counter() * 1e6)

    cam.start_callback_mode(_rec)
    t_end = time.perf_counter() + timeout_s
    while len(stamps) < n_settle and time.perf_counter() < t_end:
        time.sleep(0.01)
    time.sleep(0.2)
    cam.stop_callback_mode()

    final = tuple(raw.get_FinalSize())
    roi = tuple(raw.get_Roi())
    if len(stamps) < 10:
        return {"ok": False, "frames": len(stamps), "FinalSize": final, "Roi": roi}
    d = sorted(b - a for a, b in zip(stamps, stamps[1:]) if b > a)
    med = statistics.median(d)
    return {
        "ok": True,
        "frames": len(stamps),
        "FinalSize": final,
        "Roi": roi,
        "frame_shape": shapes[0],
        "median_dt_us": med,
        "fps": 1e6 / med,
        "dt_min_us": d[0],
        "dt_max_us": d[-1],
        "dt_n_distinct": len({round(x) for x in d}),
    }


def set_roi(cam, x, y, w, h) -> None:
    raw = cam.cam
    raw.Stop()
    if not raw.get_FinalSize() == (2688, 1520) or True:
        # 先复位再设, 避免旧 ROI 干扰; 复位也会让 get_Size 恢复
        try:
            raw.put_Roi(0, 0, 2688, 1520)
        except Exception:  # noqa: BLE001
            pass
    raw.put_Roi(x, y, w, h)


def main() -> int:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path("data/debug") / f"miicam_roi_fps2_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"产物目录: {out}")

    cam = drv.MIICamera(cam_id=0, exposure_time_ms=EXPOSURE_MS)
    cam.open()
    raw = cam.cam
    results = []

    for key, x, y, w, h in CASES:
        print(f"\n[{key}] put_Roi({x},{y},{w},{h})")
        set_roi(cam, x, y, w, h)
        r = measure(cam)
        r.update({"case": key, "req_roi": (x, y, w, h), "area_frac": (w * h) / (2688 * 1520)})
        results.append(r)
        print("  ", r)

    print("\n[bin2x2] 复位 ROI 后设 BINNING=2")
    raw.Stop()
    raw.put_Roi(0, 0, 2688, 1520)
    resp = None
    try:
        raw.put_Option(drv.miicam.MIICAM_OPTION_BINNING, 2)
        resp = "ok"
    except Exception as e:  # noqa: BLE001
        resp = f"{type(e).__name__}: {e}"
    print("   binning set:", resp)
    r = measure(cam)
    r.update({"case": "bin2x2", "binning_set": resp, "area_frac": 1.0})
    results.append(r)
    print("  ", r)

    print("\n[restore] 复位全帧 + binning off")
    raw.Stop()
    try:
        raw.put_Option(drv.miicam.MIICAM_OPTION_BINNING, 1)
    except Exception as e:  # noqa: BLE001
        print("   binning reset:", e)
    raw.put_Roi(0, 0, 2688, 1520)
    print("   final:", raw.get_FinalSize(), raw.get_Roi())
    cam.close()

    base = next((r for r in results if r["case"] == "full" and r.get("ok")), None)
    if base:
        for r in results:
            if r.get("ok"):
                r["speedup"] = r["fps"] / base["fps"]

    (out / "roi_fps2.json").write_text(
        json.dumps({"exposure_ms": EXPOSURE_MS, "cases": results}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print("\n=== 汇总 ===")
    for r in results:
        if r.get("ok"):
            print(
                f"{r['case']:8s} FinalSize={r['FinalSize']} shape={r.get('frame_shape')} "
                f"fps={r['fps']:.3f} dt={r['median_dt_us']/1000:.3f}ms x{r.get('speedup', float('nan')):.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
