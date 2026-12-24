"""icspring 螺丝钉抖动实测：短开短放 DSHOW index=1，逐帧量测钉头位移。

占用-动作-释放：open -> warmup -> 读 N 帧 -> finally release，并打印 handle_released。
量测方法：钉头区域模板匹配（归一化互相关 + 峰值抛物线亚像素插值）为主，
ROI 亮像素加权质心为辅；输出逐帧位移、幅度、主频、相邻帧位移分布与叠加帧。
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

INDEX = int(os.environ.get("JITTER_CAM", "1"))
BACKEND_NAME = "DSHOW"
BACKEND = cv2.CAP_DSHOW
RES_TEXT = os.environ.get("JITTER_RES", "640x480")
RES = tuple(int(v) for v in RES_TEXT.lower().split("x"))
WARMUP = int(os.environ.get("JITTER_WARMUP", "10"))
N_FRAMES = int(os.environ.get("JITTER_FRAMES", "600"))
# 钉头模板（首帧坐标），搜索窗口给 ±24 px 抖动余量。
TPL = (515, 225, 565, 285)
SEARCH_MARGIN = 24
OUT = Path(os.environ.get("JITTER_OUT", "")) if os.environ.get("JITTER_OUT") else (
    Path(__file__).resolve().parent / "hw_out" / "icspring_screw_20261216"
    / f"jitter_{datetime.now():%Y%m%d_%H%M%S}"
)


def subpixel_peak(response: np.ndarray, y: int, x: int) -> tuple[float, float]:
    """3x3 抛物线插值返回 (dy, dx) 相对整像素峰值的亚像素偏移。"""
    h, w = response.shape
    if not (1 <= y < h - 1 and 1 <= x < w - 1):
        return 0.0, 0.0
    dy = response[y - 1, x] - response[y + 1, x]
    dy_den = 2.0 * (response[y - 1, x] - 2.0 * response[y, x] + response[y + 1, x])
    dx = response[y, x - 1] - response[y, x + 1]
    dx_den = 2.0 * (response[y, x - 1] - 2.0 * response[y, x] + response[y, x + 1])
    return (float(dy / dy_den) if abs(dy_den) > 1e-9 else 0.0,
            float(dx / dx_den) if abs(dx_den) > 1e-9 else 0.0)


def dominant_frequency(values: np.ndarray, fps: float) -> dict:
    """去均值 + Hann 窗后取主频，排除 DC 与 0.2 Hz 以下极低频漂移。"""
    x = np.asarray(values, dtype=np.float64)
    x = x - float(np.mean(x))
    if x.size < 16 or fps <= 0:
        return {"freq_hz": None, "period_s": None, "power_fraction": None}
    window = np.hanning(x.size)
    spectrum = np.abs(np.fft.rfft(x * window))
    freqs = np.fft.rfftfreq(x.size, 1.0 / fps)
    valid = (freqs >= 0.2) & (freqs <= min(fps / 2.0, 30.0))
    if not bool(valid.any()):
        return {"freq_hz": None, "period_s": None, "power_fraction": None}
    idx = int(np.argmax(np.where(valid, spectrum, -np.inf)))
    total = float(np.sum(spectrum[valid] ** 2))
    return {
        "freq_hz": round(float(freqs[idx]), 4),
        "period_s": round(1.0 / float(freqs[idx]), 4) if freqs[idx] > 0 else None,
        "power_fraction": round(float(spectrum[idx] ** 2 / total), 4) if total > 0 else None,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cap = None
    released = False
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    info: dict = {
        "camera": f"icspring index={INDEX} backend={BACKEND_NAME}",
        "requested_resolution": list(RES),
        "warmup": WARMUP,
        "requested_frames": N_FRAMES,
        "template_roi": list(TPL),
        "search_margin_px": SEARCH_MARGIN,
        "handle_released": False,
    }
    t_open = time.perf_counter()
    try:
        print(f"[占用] open index={INDEX} backend={BACKEND_NAME}", flush=True)
        cap = cv2.VideoCapture(INDEX, BACKEND)
        if not cap.isOpened():
            info["error"] = "open failed"
            print(f"[FAIL] icspring 打不开: index={INDEX} backend={BACKEND_NAME}", flush=True)
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, RES[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RES[1])
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        exp_raw = float(cap.get(cv2.CAP_PROP_EXPOSURE))
        info.update({
            "actual_resolution": [actual_w, actual_h],
            "fps_property": float(cap.get(cv2.CAP_PROP_FPS)),
            "exposure_property_raw": exp_raw,
            "exposure_ms_from_log2": round(1000.0 * (2.0 ** exp_raw), 4)
            if -20.0 <= exp_raw <= 1.0 else None,
            "brightness_property": float(cap.get(cv2.CAP_PROP_BRIGHTNESS)),
        })
        for _ in range(WARMUP):
            cap.read()
        for i in range(N_FRAMES):
            ok, frame = cap.read()
            if not ok or frame is None:
                info["read_failed_at"] = i
                break
            frames.append(frame)
            timestamps.append(time.perf_counter())
        info["frames_read"] = len(frames)
        info["capture_seconds"] = round(timestamps[-1] - timestamps[0], 4) if len(timestamps) > 1 else 0.0
        info["fps_measured"] = round(
            (len(timestamps) - 1) / (timestamps[-1] - timestamps[0]),
            4,
        ) if len(timestamps) > 1 else None
        print(f"[动作] 读取 {len(frames)} 帧，实测 {info['fps_measured']} fps", flush=True)
    finally:
        if cap is not None:
            cap.release()
            released = not cap.isOpened()
        info["handle_released"] = released
        info["hold_seconds"] = round(time.perf_counter() - t_open, 4)
        print(f"[释放] handle_released={released} hold_seconds={info['hold_seconds']}", flush=True)

    if len(frames) < 16:
        (OUT / "jitter_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[FAIL] 有效帧不足，无法量测抖动", flush=True)
        return 2

    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f for f in frames]
    x0, y0, x1, y1 = TPL
    template = grays[0][y0:y1, x0:x1]
    tpl_h, tpl_w = template.shape
    sx0, sy0 = max(0, x0 - SEARCH_MARGIN), max(0, y0 - SEARCH_MARGIN)
    sx1, sy1 = min(grays[0].shape[1], x1 + SEARCH_MARGIN), min(
        grays[0].shape[0], y1 + SEARCH_MARGIN
    )

    rows: list[dict] = []
    overlay_path = OUT / "jitter_overlay.mp4"
    writer = cv2.VideoWriter(
        str(overlay_path), cv2.VideoWriter_fourcc(*"MJPG"),
        float(info["fps_measured"] or 30.0), (grays[0].shape[1], grays[0].shape[0]),
    )
    try:
        for i, gray in enumerate(grays):
            search = gray[sy0:sy1, sx0:sx1]
            response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(response)
            sub_y, sub_x = subpixel_peak(response, max_loc[1], max_loc[0])
            tx = sx0 + max_loc[0] + sub_x
            ty = sy0 + max_loc[1] + sub_y
            dx, dy = tx - x0, ty - y0

            # 亮像素加权质心（ROI 内高于 Otsu 门的像素），作为独立复核量。
            roi = gray[y0 - 10:y1 + 10, x0 - 10:x1 + 10]
            thr, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mask = roi > max(float(thr), float(np.percentile(roi, 85)))
            yy, xx = np.nonzero(mask)
            weights = roi[yy, xx].astype(np.float64)
            cx = float(x0 - 10 + (xx * weights).sum() / weights.sum()) if weights.sum() > 0 else float("nan")
            cy = float(y0 - 10 + (yy * weights).sum() / weights.sum()) if weights.sum() > 0 else float("nan")

            rows.append({
                "frame": i,
                "t_rel_s": round(timestamps[i] - timestamps[0], 6),
                "template_dx_px": round(float(dx), 4),
                "template_dy_px": round(float(dy), 4),
                "template_score": round(float(max_val), 4),
                "centroid_x_px": round(cx, 4),
                "centroid_y_px": round(cy, 4),
                "roi_otsu": round(float(thr), 2),
                "frame_mean": round(float(gray.mean()), 3),
                "frame_max": int(gray.max()),
            })
            if i % max(1, len(grays) // 12) == 0 or i == len(grays) - 1:
                canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 0), 1)
                cv2.drawMarker(canvas, (int(round(tx)), int(round(ty))), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
                if writer.isOpened():
                    writer.write(canvas)
                cv2.imwrite(str(OUT / f"jitter_frame_{i:04d}.png"), canvas)
    finally:
        writer.release()

    with (OUT / "jitter_frames.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    dx = np.array([r["template_dx_px"] for r in rows], dtype=np.float64)
    dy = np.array([r["template_dy_px"] for r in rows], dtype=np.float64)
    cx = np.array([r["centroid_x_px"] for r in rows], dtype=np.float64)
    cy = np.array([r["centroid_y_px"] for r in rows], dtype=np.float64)
    fps = float(info["fps_measured"] or 0.0)
    step = np.hypot(np.diff(dx), np.diff(dy))
    disp = np.hypot(dx - dx[0], dy - dy[0])
    stats = {
        "method": "模板匹配 TM_CCOEFF_NORMED + 3x3 抛物线亚像素插值；亮像素加权质心独立复核",
        "template_displacement_px": {
            "x_std": round(float(np.std(dx)), 4),
            "y_std": round(float(np.std(dy)), 4),
            "radial_std": round(float(np.std(disp)), 4),
            "x_pp": round(float(np.ptp(dx)), 4),
            "y_pp": round(float(np.ptp(dy)), 4),
            "radial_max": round(float(np.max(disp)), 4),
            "radial_p95": round(float(np.percentile(disp, 95)), 4),
        },
        "centroid_displacement_px": {
            "x_std": round(float(np.nanstd(cx)), 4),
            "y_std": round(float(np.nanstd(cy)), 4),
            "x_pp": round(float(np.nanmax(cx) - np.nanmin(cx)), 4),
            "y_pp": round(float(np.nanmax(cy) - np.nanmin(cy)), 4),
        },
        "adjacent_frame_step_px": {
            "mean": round(float(np.mean(step)), 4),
            "median": round(float(np.median(step)), 4),
            "p90": round(float(np.percentile(step, 90)), 4),
            "max": round(float(np.max(step)), 4),
            "zero_fraction": round(float(np.mean(step < 0.01)), 4),
        },
        "frequency_x": dominant_frequency(dx, fps),
        "frequency_y": dominant_frequency(dy, fps),
        "template_score": {
            "min": round(float(np.min([r["template_score"] for r in rows])), 4),
            "median": round(float(np.median([r["template_score"] for r in rows])), 4),
            "max": round(float(np.max([r["template_score"] for r in rows])), 4),
        },
        "evidence": {
            "csv": str(OUT / "jitter_frames.csv"),
            "overlay_video": str(overlay_path),
            "selected_frames": sorted(str(p) for p in OUT.glob("jitter_frame_*.png")),
        },
    }
    info["stats"] = stats
    (OUT / "jitter_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "frames": len(frames), "fps": info["fps_measured"],
        "radial_std_px": stats["template_displacement_px"]["radial_std"],
        "radial_pp_px": max(stats["template_displacement_px"]["x_pp"],
                            stats["template_displacement_px"]["y_pp"]),
        "freq_x_hz": stats["frequency_x"]["freq_hz"],
        "freq_y_hz": stats["frequency_y"]["freq_hz"],
        "step_median_px": stats["adjacent_frame_step_px"]["median"],
        "out": str(OUT),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
