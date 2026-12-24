"""icspring 短采集 + 静态背景/对比度增强光斑检测（硬件手动脚本，非 pytest）。

占用-动作-释放：每个后端单独 open -> 读 N 帧 -> finally release，并打印 handle_released。
两种"静态背景"：
  A. 时间中值背景（多帧中值）：对静止光斑会自减为零，仅用于检出运动/闪烁目标；
  B. 空间大尺度背景（高斯模糊 sigma=40 估计照明底）：frame - bg 保留静态小光斑。
对比度增强：CLAHE(clip=4, tile=8) 与 0.5%-99.9% 百分位拉伸。
阈值：残差 median + k*1.4826*MAD（k=6），连通域面积 >= 9 px。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

INDEX = 1
N_FRAMES = 30
OUT = Path(__file__).resolve().parent / "hw_out" / time.strftime("icspring_spot_%Y%m%d_%H%M%S")
BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}
MODES = [None, (1920, 1080), (640, 480)]


def stats(img: np.ndarray) -> dict:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {
        "mean": round(float(g.mean()), 2),
        "max": int(g.max()),
        "p50": float(np.percentile(g, 50)),
        "p99": float(np.percentile(g, 99)),
        "p999": float(np.percentile(g, 99.9)),
        "frac_le10": round(float((g <= 10).mean()), 4),
    }


def stretch(g: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(g, [0.5, 99.9])
    hi = max(hi, lo + 1)
    return np.clip((g.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def detect(resid: np.ndarray, k: float = 6.0, min_area: int = 9) -> tuple[list[dict], float]:
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med))) * 1.4826
    thr = med + k * max(mad, 0.5)
    mask = (resid > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
    objs = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < min_area:
            continue
        peak = float(resid[y : y + h, x : x + w].max())
        objs.append({"bbox": [x, y, w, h], "area": a, "centroid": [round(float(cen[i][0]), 1), round(float(cen[i][1]), 1)], "peak_resid": round(peak, 1), "snr": round((peak - med) / max(mad, 0.5), 1)})
    objs.sort(key=lambda o: -o["peak_resid"])
    return objs[:20], thr


def analyse(tag: str, frames: list[np.ndarray]) -> dict:
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    mean_img = grays.mean(0)
    g8 = np.clip(mean_img, 0, 255).astype(np.uint8)
    # B: 空间背景（静态光斑保留）
    bg = cv2.GaussianBlur(mean_img, (0, 0), 40)
    resid_b = cv2.GaussianBlur(mean_img - bg, (0, 0), 1.5)
    objs_b, thr_b = detect(resid_b)
    # A: 时间中值背景（只保留变化）
    tbg = np.median(grays, 0)
    resid_a = np.abs(grays[-1] - tbg)
    objs_a, thr_a = detect(cv2.GaussianBlur(resid_a, (0, 0), 1.5))
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(g8)
    st_img = stretch(g8)
    vis = cv2.cvtColor(stretch(np.clip(resid_b - resid_b.min(), 0, 255).astype(np.uint8)), cv2.COLOR_GRAY2BGR)
    for o in objs_b:
        x, y, w, h = o["bbox"]
        cv2.rectangle(vis, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 0, 255), 2)
    cv2.imwrite(str(OUT / f"{tag}_raw.png"), frames[-1])
    cv2.imwrite(str(OUT / f"{tag}_stretch.png"), st_img)
    cv2.imwrite(str(OUT / f"{tag}_clahe.png"), clahe)
    cv2.imwrite(str(OUT / f"{tag}_detect_spatialbg.png"), vis)
    hist = np.bincount(g8.ravel(), minlength=256)
    return {
        "raw": stats(frames[-1]),
        "hist_top": [[int(v), int(c)] for v, c in sorted(enumerate(hist), key=lambda t: -t[1])[:8]],
        "temporal_std_mean": round(float(grays.std(0).mean()), 3),
        "spatialbg": {"thr": round(thr_b, 2), "n": len(objs_b), "objs": objs_b[:5]},
        "temporalbg": {"thr": round(thr_a, 2), "n": len(objs_a), "objs": objs_a[:5]},
    }


def run_backend(name: str, api: int, mode) -> dict:
    tag = f"{name}_{'default' if mode is None else f'{mode[0]}x{mode[1]}'}"
    rec: dict = {"tag": tag}
    cap = None
    t0 = time.perf_counter()
    try:
        print(f"[占用] open index={INDEX} backend={name} mode={mode}", flush=True)
        cap = cv2.VideoCapture(INDEX, api)
        if not cap.isOpened():
            rec["error"] = "open failed"
            return rec
        if mode is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, mode[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, mode[1])
        frames = []
        t1 = time.perf_counter()
        for _ in range(N_FRAMES + 5):
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(f)
        frames = frames[5:]
        dt = time.perf_counter() - t1
        print(f"[动作] read {len(frames)} frames in {dt:.2f}s", flush=True)
        rec.update({
            "actual_wh": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))],
            "exposure_prop": cap.get(cv2.CAP_PROP_EXPOSURE),
            "gain_prop": cap.get(cv2.CAP_PROP_GAIN),
            "n_frames": len(frames),
            "fps_measured": round(len(frames) / dt, 2) if dt > 0 else None,
        })
        if len(frames) >= 3:
            if mode is not None and list(frames[0].shape[1::-1]) != list(mode):
                rec["mode_mismatch"] = f"requested {mode}, got {frames[0].shape[1::-1]}"
            rec.update(analyse(tag, frames))
        else:
            rec["error"] = "too few frames"
    except Exception as exc:
        rec["error"] = repr(exc)
    finally:
        if cap is not None:
            cap.release()
        rec["handle_released"] = cap is None or not cap.isOpened()
        rec["elapsed_s"] = round(time.perf_counter() - t0, 2)
        print(f"[释放] {tag} handle_released={rec['handle_released']}", flush=True)
    return rec


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = [run_backend(n, a, m) for n, a in BACKENDS.items() for m in MODES]
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("OUT", OUT)
    print(json.dumps(results, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
