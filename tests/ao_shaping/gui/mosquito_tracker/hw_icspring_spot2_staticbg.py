"""icspring 静态背景差值 + 对比度增强光斑检测（第二阶段，硬件手动脚本，非 pytest）。

占用-动作-释放：open index=1 DSHOW -> 预热 40 帧建时间中值静态背景 -> 读 30 帧逐帧检测
-> finally release 并打印 handle_released。
检测：per-frame |frame - static_bg| -> CLAHE(clip=4,tile=8) -> 高斯 1.5 -> 阈值 med+k*MAD(k=8)
-> open(3x3) -> 拒绝贴边连通域（<=8px）-> area>=9 为候选光斑。
输出：bg / raw / 增强差值 / 检测叠加图，逐帧存在性与 bbox，handle 释放状态。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

INDEX = 1
WARMUP = 40
BG_FRAMES = 30
MEASURE = 30
OUT = Path(__file__).resolve().parent / "hw_out" / time.strftime("icspring_spot2_%Y%m%d_%H%M%S")
EDGE = 8
K = 8.0
MIN_AREA = 9


def detect_on_diff(diff: np.ndarray) -> tuple[list[dict], float]:
    d = cv2.GaussianBlur(diff, (0, 0), 1.5)
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med))) * 1.4826
    thr = med + K * max(mad, 0.5)
    mask = (d > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
    h, w = d.shape
    objs = []
    for i in range(1, n):
        x, y, ww, hh, a = (int(v) for v in st[i])
        if a < MIN_AREA or x < EDGE or y < EDGE or x + ww > w - EDGE or y + hh > h - EDGE:
            continue
        peak = float(d[y : y + hh, x : x + ww].max())
        objs.append({
            "bbox": [x, y, ww, hh],
            "area": a,
            "centroid": [round(float(cen[i][0]), 1), round(float(cen[i][1]), 1)],
            "peak_resid": round(peak, 1),
            "snr": round((peak - med) / max(mad, 0.5), 1),
        })
    objs.sort(key=lambda o: -o["peak_resid"])
    return objs, thr


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rec: dict = {"tag": "DSHOW_640x480_staticbg"}
    cap = None
    t0 = time.perf_counter()
    try:
        print(f"[占用] open index={INDEX} backend=DSHOW", flush=True)
        cap = cv2.VideoCapture(INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            rec["error"] = "open failed"
            return 1
        frames: list[np.ndarray] = []
        t1 = time.perf_counter()
        for _ in range(WARMUP + BG_FRAMES + MEASURE):
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(f)
        dt = time.perf_counter() - t1
        rec["actual_wh"] = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        rec["fps_measured"] = round(len(frames) / dt, 2) if dt > 0 else None
        print(f"[动作] read {len(frames)} frames in {dt:.2f}s ({rec['fps_measured']} fps)", flush=True)
        if len(frames) < BG_FRAMES + MEASURE:
            rec["error"] = f"too few frames: {len(frames)}"
        else:
            bg_frames = frames[WARMUP : WARMUP + BG_FRAMES]
            meas = frames[WARMUP + BG_FRAMES :]
            grays_bg = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in bg_frames]).astype(np.float32)
            static_bg = np.median(grays_bg, 0)
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            detections = []
            for i, f in enumerate(meas):
                g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
                diff = np.abs(g - static_bg)
                enhanced = clahe.apply(diff.astype(np.uint8))
                objs, thr = detect_on_diff(enhanced)
                detections.append({"frame": i, "n": len(objs), "thr": round(float(thr), 2), "objs": objs[:3]})
            npres = sum(1 for d in detections if d["n"] > 0)
            rec.update({
                "bg_frames": BG_FRAMES,
                "measure_frames": len(meas),
                "spot_present_frames": npres,
                "spot_present_frac": round(npres / len(meas), 3),
            })
            if npres:
                all_objs = [o for d in detections for o in d["objs"]]
                xs = [o["centroid"][0] for o in all_objs]
                ys = [o["centroid"][1] for o in all_objs]
                rec["centroid_mean"] = [round(sum(xs) / len(xs), 1), round(sum(ys) / len(ys), 1)]
                rec["centroid_std"] = [round(float(np.std(xs)), 1), round(float(np.std(ys)), 1)]
                rec["max_snr"] = max(o["snr"] for o in all_objs)
                rec["detections"] = detections
            # 证据图
            last = meas[-1]
            lastg = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
            bg8 = np.clip(static_bg, 0, 255).astype(np.uint8)
            diff8 = np.abs(lastg.astype(np.float32) - static_bg).astype(np.uint8)
            enh = clahe.apply(diff8)
            lo, hi = np.percentile(enh, [0.5, 99.9])
            stretch = np.clip((enh.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
            vis = cv2.cvtColor(stretch, cv2.COLOR_GRAY2BGR)
            if detections[-1]["objs"]:
                for o in detections[-1]["objs"]:
                    x, y, w, h = o["bbox"]
                    cv2.rectangle(vis, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 0, 255), 2)
                    cv2.circle(vis, (int(o["centroid"][0]), int(o["centroid"][1])), 3, (0, 255, 0), -1)
            cv2.imwrite(str(OUT / "static_bg.png"), bg8)
            cv2.imwrite(str(OUT / "last_raw.png"), last)
            cv2.imwrite(str(OUT / "diff_raw.png"), diff8)
            cv2.imwrite(str(OUT / "diff_enhanced_clahe.png"), enh)
            cv2.imwrite(str(OUT / "diff_stretch.png"), stretch)
            cv2.imwrite(str(OUT / "detect_overlay.png"), vis)
    except Exception as exc:
        rec["error"] = repr(exc)
    finally:
        if cap is not None:
            cap.release()
        rec["handle_released"] = cap is None or not cap.isOpened()
        rec["elapsed_s"] = round(time.perf_counter() - t0, 2)
        print(f"[释放] handle_released={rec['handle_released']} elapsed={rec['elapsed_s']}s", flush=True)
    (OUT / "summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("OUT", OUT)
    print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())