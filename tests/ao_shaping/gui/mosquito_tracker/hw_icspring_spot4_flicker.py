"""icspring 光斑时域周期性分析（第四阶段，硬件手动脚本，非 pytest）。

占用-动作-释放：open index=1 DSHOW -> 预热 10 -> 读 600 帧，存 per-frame ROI max 与全局 mean
-> FFT 找主周期（排除 DC/极低频）-> finally release 并打印 handle_released。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

INDEX = 1
WARMUP = 10
MAX_FRAMES = 600
ROI_X, ROI_Y, R = 326, 190, 40
OUT = Path(__file__).resolve().parent / "hw_out" / time.strftime("icspring_spot4_flicker_%Y%m%d_%H%M%S")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rec: dict = {}
    cap = None
    t0 = time.perf_counter()
    try:
        print(f"[占用] open index={INDEX} backend=DSHOW", flush=True)
        cap = cv2.VideoCapture(INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            rec["error"] = "open failed"
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        rec["actual_wh"] = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        frames = []
        t1 = time.perf_counter()
        for _ in range(WARMUP + MAX_FRAMES):
            ok, f = cap.read()
            if not ok or f is None:
                break
            frames.append(f)
        dt = time.perf_counter() - t1
        print(f"[动作] read {len(frames)} fr in {dt:.1f}s", flush=True)
        gs = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames[WARMUP:]]).astype(np.float32)
        roi_max = gs[:, ROI_Y - R : ROI_Y + R, ROI_X - R : ROI_X + R].max(axis=(1, 2))
        gmean = gs.mean(axis=(1, 2))
        n = len(roi_max)
        rec["n"] = n
        rec["fps"] = round(n / dt, 3) if dt else None
        # 光斑判据：ROI max 显著高于全局分布（可分离）
        base = float(np.median(roi_max))
        thr = base + 3.0 * float(np.std(roi_max))
        present = roi_max > thr
        rec["spot_thr"] = round(thr, 2)
        rec["spot_present_n"] = int(present.sum())
        rec["spot_present_frac"] = round(float(present.mean()), 4)
        # FFT 谱
        x = roi_max - roi_max.mean()
        x *= np.hanning(n)
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(n, d=1.0 / rec["fps"]) if rec["fps"] else np.zeros(len(spec))
        spec[0] = 0.0
        keep = freqs > 1e-6
        top = int(np.argmax(spec[keep]))
        f_top = float(freqs[keep][top])
        # 谐波邻域峰值占比（周期性信号会在主频处集中能量）
        sig = spec[keep]
        energy_focus = float(sig[top] / max(sig.sum(), 1e-9))
        rec["fft"] = {
            "top_freq_hz": round(f_top, 4),
            "top_period_frames": round(1.0 / f_top, 2) if f_top > 0 else None,
            "energy_focus_top": round(energy_focus, 4),
            "top5": [[round(float(freqs[keep][i]), 4), round(float(sig[i]), 1)] for i in np.argsort(sig)[::-1][:5]],
        }
        # 峰值帧与典型帧存图
        bi = int(np.argmax(roi_max))
        cv2.imwrite(str(OUT / f"peak_frame_{WARMUP + bi}.png"), frames[WARMUP + bi])
        cv2.imwrite(str(OUT / "roi_zoom_peak.png"), frames[WARMUP + bi][ROI_Y - R - 10 : ROI_Y + R + 10, ROI_X - R - 10 : ROI_X + R + 10])
        np.save(str(OUT / "roi_max.npy"), roi_max)
        np.save(str(OUT / "gmean.npy"), gmean)
        rec["peak_frame_idx"] = WARMUP + bi
    except Exception as exc:
        rec["error"] = repr(exc)
    finally:
        if cap is not None:
            cap.release()
        rec["handle_released"] = cap is None or not cap.isOpened()
        rec["elapsed_s"] = round(time.perf_counter() - t0, 2)
        print(f"[释放] handle_released={rec['handle_released']}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("OUT", OUT)
    print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())