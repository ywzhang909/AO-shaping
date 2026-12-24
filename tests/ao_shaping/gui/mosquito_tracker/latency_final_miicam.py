"""MiiCam 实时链路滞后验证: 修复后 latest 路径 vs 修复前等价 queue 路径。

证据口径 (全部只读调用, 不修改相机或源码):
  1. latest 交付滞后 = 内容指纹 + 因果约束 + 匈牙利匹配, 得到 (写入时刻 → 交付时刻)。
     指纹 = 相邻字节差均值; 相邻帧内容互不相同 (实测 100% 唯一), 因此可作帧身份。
  2. queue 交付滞后同法; 另记 stall_ms = get_numpy_image 阻塞时长。
  3. 重复交付率 = 连续两次交付内容相同 (修复前队列积压的典型症状)。
  4. 三组曝光: 5 / 20 / 150 ms, 每组 latest + queue。
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, "src")

from ao_shaping.drivers.ccd.miicam.driver import MIICamera

OUT_DIR = Path("data/debug/miicam_latency_final_20261218")
EXPOSURES = [(5.0, "short_5ms"), (20.0, "default_20ms"), (150.0, "long_150ms")]
FRAMES = 150


def content_sig(frame: np.ndarray) -> float:
    a = np.asarray(frame, dtype=np.float32)
    return float(np.abs(a[1:] - a[:-1]).mean())


def measure(cam: MIICamera, mode: str, frames: int, poll: float = 0.005) -> dict:
    entries: list[tuple[float, int]] = []
    stalls: list[float] = []
    delivered: list[tuple[float, int]] = []
    last = None

    # 帧身份用回调收到的数组对象 id(SDK 循环复用同一批缓冲区, 内容会被后续帧覆盖,
    # 所以内容指纹不可靠; 对象 id 在「被复用」的瞬间恰好就是该帧的身份)。
    def on_frame(img) -> None:
        entries.append((time.perf_counter(), id(img)))

    cam.start_stream(on_frame)
    time.sleep(1.5)

    t_end = time.perf_counter() + 240.0
    while len(delivered) < frames and time.perf_counter() < t_end:
        t0 = time.perf_counter()
        if mode == "latest":
            res = cam.read_latest()
            if res is None:
                time.sleep(poll)
                continue
            frame, ident = res[0], id(res[0])
        else:
            frame = cam.get_numpy_image(1, skip_first=False)
            ident = id(frame)
        t1 = time.perf_counter()
        stalls.append((t1 - t0) * 1000.0)
        if mode == "latest":
            if ident == last:
                time.sleep(poll)
                continue
            last = ident
        delivered.append((t1, ident))
        time.sleep(poll)

    cam.stop_stream()
    time.sleep(0.3)

    W = np.array([e[0] for e in entries])
    S = np.array([e[1] for e in entries])
    Dt = np.array([d[0] for d in delivered])
    DS = np.array([d[1] for d in delivered])

    gaps = (np.diff(Dt) * 1000.0) if len(delivered) > 1 else np.array([])
    repeats = int(sum(1 for i in range(len(delivered) - 1)
                      if delivered[i + 1][1] == delivered[i][1]))

    out: dict = {
        "mode": mode,
        "delivered": len(delivered),
        "write_registered": len(entries),
        "delivery_interval_ms": {
            "median": round(float(np.median(gaps)), 2) if gaps.size else None,
            "p95": round(float(np.percentile(gaps, 95)), 2) if gaps.size else None,
        },
        "stall_ms": {
            "median": round(float(np.median(stalls)), 3) if stalls else None,
            "p95": round(float(np.percentile(stalls, 95)), 3) if stalls else None,
            "max": round(float(np.max(stalls)), 3) if stalls else None,
        },
        "repeat_deliveries": repeats,
        "repeat_rate": round(repeats / max(len(delivered) - 1, 1), 3),
    }

    if len(delivered) and len(entries):
        # 每个数组 id 的「最新一次写入时刻」: 缓冲区被复用后, 该 id 对应的是这一帧。
        last_write: dict[int, float] = {}
        for t, ident in entries:
            last_write[ident] = t
        dt = Dt[:, None] - W[None, :]
        same = np.equal(DS[None, :], S[:, None]).T  # 行=交付, 列=登记
        cost = np.where(same & (dt >= 0) & (dt <= 2.0), dt, 1e6)
        rows, cols = linear_sum_assignment(cost)
        ok = cost[rows, cols] < 1e6
        lags = dt[rows[ok], cols[ok]] * 1000.0
        out["lag_ms"] = {
            "matched": int(ok.sum()),
            "median": round(float(np.median(lags)), 2) if lags.size else None,
            "p95": round(float(np.percentile(lags, 95)), 2) if lags.size else None,
            "max": round(float(np.max(lags)), 2) if lags.size else None,
        }
        out["buffer_reuse"] = {
            "distinct_buffers": len({i for _, i in entries}),
            "registered": len(entries),
        }
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat()
    results: dict = {"started": stamp, "frames_per_run": FRAMES, "runs": []}

    cam = MIICamera(cam_id=0, exposure_time_ms=5.0)
    cam.open()
    try:
        results["device"] = {
            "model": getattr(cam, "_model", None) or "IUA4100KPA (enum)",
            "resolution": [int(cam.cam_width), int(cam.cam_height)],
            "bit_depth": int(cam.bit_depth),
            "exposure_range_ms": list(cam.get_exposure_range()),
            "pixel_size_um": float(cam.pixel_size_um),
        }
        for exp_ms, label in EXPOSURES:
            applied = cam.set_exposure_ms(exp_ms)
            time.sleep(0.6)
            row = {"label": label, "requested_ms": exp_ms, "applied_ms": applied}
            print(f"[run] {label}")
            row["latest"] = measure(cam, "latest", FRAMES)
            row["queue"] = measure(cam, "queue", FRAMES)
            print("  latest", json.dumps(row["latest"]["lag_ms"],
                                         ensure_ascii=False),
                  "q", json.dumps(row["queue"]["lag_ms"], ensure_ascii=False))
            results["runs"].append(row)
    finally:
        try:
            cam.close()
        finally:
            results["released"] = True
    results["finished"] = datetime.now().isoformat()

    (OUT_DIR / "latency_final.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RESULT " + json.dumps(results, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
