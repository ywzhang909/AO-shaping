"""MiiCam 硬件 ROI 开窗是否生效 + 是否加速帧率 —— 诊断探针 (2026-12-18).

第一轮实测 (miicam_roi_fps_probe.py) 结论: 无论请求多大窗口, ``get_Roi()`` 都回读
2688×1520, 帧间隔恒 12572us (79.54 fps)。但两件事分不清:

1. **ROI 到底有没有下发成功** (回读是设备真值, 还是封装返回的默认值);
2. **12572us 是不是设备上限** (P10=P90 完全恒定, 更像人为限速/固定周期而非读出时间)。

本探针逐步拆开:

- 直接调 ``cam.cam.put_Size`` / ``put_Roi`` (绕过驱动), 每步回读 ``get_FinalSize``
  与 ``get_Roi`` 的**原始返回**, 并打印 HRESULT 是否抛错;
- 读 ``MIICAM_OPTION_BANDWIDTH`` (带宽百分比, 会实际限速);
- 在同一个极小窗口下分别测 ``FRAMERATE=0`` (不限) 与设备分的帧率;
- 全帧 + 最快曝光下再测一次, 排除曝光成为周期上限。

产物: data/debug/miicam_roi_diag_<时间戳>/。
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import ao_shaping.drivers.ccd.miicam.driver as drv


def rb(cam, label: str) -> dict:
    """回读 Size / FinalSize / Roi / Framerate / Bandwidth, 打印并返回。"""
    raw = cam.cam
    out = {"label": label}
    try:
        out["Size"] = tuple(raw.get_Size())
    except Exception as e:  # noqa: BLE001
        out["Size"] = f"{type(e).__name__}: {e}"
    try:
        out["FinalSize"] = tuple(raw.get_FinalSize())
    except Exception as e:  # noqa: BLE001
        out["FinalSize"] = f"{type(e).__name__}: {e}"
    try:
        out["Roi"] = tuple(raw.get_Roi())
    except Exception as e:  # noqa: BLE001
        out["Roi"] = f"{type(e).__name__}: {e}"
    try:
        out["Framerate"] = raw.get_Option(drv.miicam.MIICAM_OPTION_FRAMERATE)
    except Exception as e:  # noqa: BLE001
        out["Framerate"] = f"{type(e).__name__}: {e}"
    try:
        out["Bandwidth"] = raw.get_Option(drv.miicam.MIICAM_OPTION_BANDWIDTH)
    except Exception as e:  # noqa: BLE001
        out["Bandwidth"] = f"{type(e).__name__}: {e}"
    print("  ", out)
    return out


def set_opt(cam, label: str, fn) -> dict:
    out = {"label": label}
    try:
        r = fn()
        out["ok"] = True
        out["result"] = r
    except Exception as e:  # noqa: BLE001
        out["ok"] = False
        out["err"] = f"{type(e).__name__}: {e}"
    print("  ", out)
    return out


def measure_fps(cam, n_discard: int = 10, n_settle: int = 150, timeout_s: float = 25.0) -> dict:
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
    deadline = time.perf_counter() + timeout_s
    while len(stamps) < n_settle and time.perf_counter() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)
    cam.stop_callback_mode()

    if len(stamps) < 10:
        return {"ok": False, "frames": len(stamps)}
    d = sorted(b - a for a, b in zip(stamps, stamps[1:]) if b > a)
    med = statistics.median(d)
    return {
        "ok": True,
        "frames": len(stamps),
        "median_dt_us": med,
        "fps_median": 1e6 / med,
        "dt_min_us": d[0],
        "dt_max_us": d[-1],
        "dt_distinct": len(set(round(x) for x in d[:200])),
    }


def main() -> int:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data/debug") / f"miicam_roi_diag_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"产物目录: {out_dir}")

    log: dict = {"steps": [], "fps": []}
    cam = drv.MIICamera(cam_id=0, exposure_time_ms=2.0)
    cam.open()
    raw = cam.cam

    print("\n[0] 初始状态")
    log["steps"].append(rb(cam, "init"))

    print("\n[1] 停流后直接 put_Size(672,380)")
    set_opt(cam, "Stop", raw.Stop)
    log["steps"].append(set_opt(cam, "put_Size(672,380)", lambda: raw.put_Size(672, 380)))
    log["steps"].append(rb(cam, "after put_Size"))

    print("\n[2] put_Roi(1888+?->) 以中心对齐的 (1108, 570, 672, 380)")
    log["steps"].append(
        set_opt(cam, "put_Roi(1108,570,672,380)", lambda: raw.put_Roi(1108, 570, 672, 380))
    )
    log["steps"].append(rb(cam, "after put_Roi"))

    print("\n[3] 只 put_Size(672,380) 再看 FinalSize/Roi (确认 Size 是否改 Roi)")
    log["steps"].append(
        set_opt(cam, "put_Roi(0,0,2688,1520) reset", lambda: raw.put_Roi(0, 0, 2688, 1520))
    )
    log["steps"].append(set_opt(cam, "put_Size(672,380)", lambda: raw.put_Size(672, 380)))
    log["steps"].append(rb(cam, "after Size only"))

    print("\n[4] 读带宽上限并尝试 FRAMERATE 设置")
    log["steps"].append(set_opt(cam, "get MAX bandwidth", lambda: raw.get_Option(drv.miicam.MIICAM_OPTION_MAX_BANDWIDTH)))
    log["steps"].append(set_opt(cam, "put FRAMERATE=0", lambda: raw.put_Option(drv.miicam.MIICAM_OPTION_FRAMERATE, 0)))
    log["steps"].append(set_opt(cam, "put BANDWIDTH=100", lambda: raw.put_Option(drv.miicam.MIICAM_OPTION_BANDWIDTH, 100)))
    log["steps"].append(rb(cam, "after framerate/bw"))
    raw.StartPullModeWithCallback(None, None)
    time.sleep(0.3)
    raw.Stop()

    print("\n[5] 帧率: 全帧")
    cam.reset_window((0, 0), (0, 0))
    r = measure_fps(cam)
    r["case"] = "full"
    log["fps"].append(r)
    print("  ", r)

    print("\n[6] 帧率: 极小窗 128x128 (经驱动 reset_window)")
    applied = cam.reset_window((1344, 760), (128, 128))
    r = measure_fps(cam)
    r.update({"case": "tiny128", "applied": applied})
    log["fps"].append(r)
    print("  ", r)

    print("\n[7] 帧率: 极小窗 128x128, 曝光 0.05ms")
    cam.reset_exposure_time(0.05)
    r = measure_fps(cam)
    r["case"] = "tiny128_exp0.05"
    log["fps"].append(r)
    print("  ", r)

    print("\n[8] 帧率: 全帧, 曝光 0.05ms")
    cam.reset_window((0, 0), (0, 0))
    r = measure_fps(cam)
    r["case"] = "full_exp0.05"
    log["fps"].append(r)
    print("  ", r)

    cam.close()
    (out_dir / "roi_diag.json").write_text(json.dumps(log, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n已写 {out_dir/'roi_diag.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
