"""icspring 光斑时域特征刻画（第三阶段，硬件手动脚本，非 pytest）。

占用-动作-释放：open index=1 DSHOW -> 预热 10 帧 -> 读最多 ~600 帧逐帧记录：
  固定 ROI (326,190,±30) 的 max/mean、全局 max/mean、5 帧均值积分后的 ROI max。
尝试设置曝光/增益（若支持），对比自动 vs 手动下的光斑存在性。
finally release 并打印 handle_released。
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
ROI = (326, 190)  # run1 实测光斑质心(329,193)附近
R = 30
OUT = Path(__file__).resolve().parent / "hw_out" / time.strftime("icspring_spot3_%Y%m%d_%H%M%S")


def run_exposure_mode(name: str, set_expo: bool) -> dict:
    rec: dict = {"mode": name}
    cap = None
    t0 = time.perf_counter()
    try:
        print(f"[占用] open index={INDEX} backend=DSHOW mode={name}", flush=True)
        cap = cv2.VideoCapture(INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            rec["error"] = "open failed"
            return rec
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        rec["actual_wh"] = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        exp0 = cap.get(cv2.CAP_PROP_EXPOSURE)
        gain0 = cap.get(cv2.CAP_PROP_GAIN)
        if set_expo:
            # 尝试固定曝光（DSHOW 下 UVC 常返回 -1=自动；能设则设）
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
            ok = cap.set(cv2.CAP_PROP_EXPOSURE, -6.0)  # UVC: log2 秒, -6 = 1/64s
            exp1, gain1 = cap.get(cv2.CAP_PROP_EXPOSURE), cap.get(cv2.CAP_PROP_GAIN)
            rec["expo_set_ok"] = ok
            rec["expo_after"] = exp1
            rec["gain_after"] = gain1
        rec["expo_before"] = exp0
        rec["gain_before"] = gain0

        frames = []
        t1 = time.perf_counter()
        for _ in range(MAX_FRAMES):
            ok, f = cap.read()
            if not ok or f is None:
                break
            frames.append(f)
        dt = time.perf_counter() - t1
        rec["n_frames"] = len(frames)
        rec["fps"] = round(len(frames) / dt, 2) if dt else None
        print(f"[动作] {name}: read {len(frames)} fr in {dt:.1f}s", flush=True)

        grays = []
        for f in frames[WARMUP:]:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            grays.append(g)
        gs = np.stack(grays).astype(np.float32)  # (N,H,W)
        roi = gs[:, 190 - R : 190 + R, 326 - R : 326 + R]
        roi_max = roi.max(axis=(1, 2))
        roi_mean = roi.mean(axis=(1, 2))
        gmean = gs.mean(axis=(1, 2))
        gmax = gs.max(axis=(1, 2))
        spot_thr = float(np.median(gmean)) + 18.0  # run1 光斑残差峰值 ~23-25 (40px 区域内)
        present = roi_max > spot_thr
        rec.update({
            "spot_thr": spot_thr,
            "roi_max": {"mean": float(roi_max.mean()), "p50": float(np.percentile(roi_max, 50)), "p90": float(np.percentile(roi_max, 90)), "p99": float(np.percentile(roi_max, 99)), "max": float(roi_max.max())},
            "roi_mean": {"mean": float(roi_mean.mean()), "p50": float(np.percentile(roi_mean, 50)), "p90": float(np.percentile(roi_mean, 90))},
            "global_mean": {"p10": float(np.percentile(gmean, 10)), "p50": float(np.percentile(gmean, 50)), "p90": float(np.percentile(gmean, 90))},
            "global_max": {"p10": float(np.percentile(gmax, 10)), "p50": float(np.percentile(gmax, 50)), "p90": float(np.percentile(gmax, 90))},
            "spot_present_frac": round(float(present.mean()), 4),
            "spot_present_n": int(present.sum()),
            # 5 帧均值积分（捕捉闪烁光斑）
            "int5_roi_max": float(np.median(roi_max[: len(roi_max) // 5 * 5].reshape(-1, 5).max(axis=1))),
        })
        # 峰值帧存图
        bi = int(np.argmax(roi_max))
        if present.any():
            f0 = frames[WARMUP + int(np.argmax(present))]
            cv2.imwrite(str(OUT / f"{name}_spot_frame_{WARMUP + int(np.argmax(present))}.png"), f0)
            cv2.imwrite(str(OUT / f"{name}_roi_zoom.png"), f0[190 - R - 10 : 190 + R + 10, 326 - R - 10 : 326 + R + 10])
        rec["peak_frame_idx"] = WARMUP + bi if frames else None
    except Exception as exc:
        rec["error"] = repr(exc)
    finally:
        if cap is not None:
            cap.release()
        rec["handle_released"] = cap is None or not cap.isOpened()
        rec["elapsed_s"] = round(time.perf_counter() - t0, 2)
        print(f"[释放] {name} handle_released={rec['handle_released']}", flush=True)
    return rec


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = [run_exposure_mode("auto", False), run_exposure_mode("fixed_expo", True)]
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("OUT", OUT)
    for r in results:
        print(r["mode"], "| err=", r.get("error"), "| fps=", r.get("fps"), "| expo_before=", r.get("expo_before"), "| n_fr=", r.get("n_frames"), "| spot_present=", r.get("spot_present_n"), "/", r.get("spot_present_frac"), "| roi_max_p50=", (r.get("roi_max") or {}).get("p50"), "p99=", (r.get("roi_max") or {}).get("p99"), "| gmean_p50=", (r.get("global_mean") or {}).get("p50"))
    return 0


if __name__ == "__main__":
    sys.exit(main())