"""icspring 彩色通道实测探针：核实像素格式、BGR 通道差异与真实色度。

流程（严格短开短放、串行独占）：
1. 先用 ffmpeg ``-list_options`` 读取 DirectShow 解码前像素格式清单（不录流）；
2. 再用 OpenCV ``CAP_DSHOW`` 打开索引 1，读 600 帧原始 BGR（不做灰度转换）；
3. 逐帧统计通道均值/差值与 HSV 色度，保存原始 uint8 彩色序列（npz）、
   代表性 PNG 与统计 JSON；
4. ``finally`` 释放句柄并核验 ``not cap.isOpened()``。

输出默认在本脚本同目录 ``hw_out/icspring_color_probe_20261216/``。
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

CAM_INDEX = int(os.environ.get("COLOR_CAM", "1"))
OUT = Path(__file__).resolve().parent / "hw_out" / "icspring_color_probe_20261216"
W, H = 640, 480
WARMUP = 10
N_FRAMES = 600


def _fourcc_str(value: float) -> str:
    code = int(value) & 0xFFFFFFFF
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")


def _list_dshow_options() -> str:
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-list_options",
                "true",
                "-f",
                "dshow",
                "-i",
                "video=icspring camera",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception as exc:  # pragma: no cover - 环境探测
        text = f"ffmpeg list_options failed: {exc!r}"
    (OUT / "ffmpeg_dshow_options.txt").write_text(text, encoding="utf-8")
    return text


def _frame_stats(frame: np.ndarray) -> dict[str, float]:
    b = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    r = frame[:, :, 2].astype(np.int16)
    diff_rg = np.abs(r - g)
    diff_gb = np.abs(g - b)
    diff_rb = np.abs(r - b)
    max_diff = np.maximum(np.maximum(diff_rg, diff_gb), diff_rb)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    chroma = frame.max(axis=2).astype(np.int16) - frame.min(axis=2).astype(np.int16)
    return {
        "mean_b": float(b.mean()),
        "mean_g": float(g.mean()),
        "mean_r": float(r.mean()),
        "std_b": float(b.std()),
        "std_g": float(g.std()),
        "std_r": float(r.std()),
        "mean_abs_rg": float(diff_rg.mean()),
        "mean_abs_gb": float(diff_gb.mean()),
        "mean_abs_rb": float(diff_rb.mean()),
        "max_abs_channel_diff": int(max_diff.max()),
        "mean_channel_diff": float(max_diff.mean()),
        "frac_diff_ge2": float((max_diff >= 2).mean()),
        "frac_diff_ge5": float((max_diff >= 5).mean()),
        "frac_diff_ge10": float((max_diff >= 10).mean()),
        "mean_chroma": float(chroma.mean()),
        "max_chroma": int(chroma.max()),
        "mean_saturation": float(s.mean()),
        "mean_value": float(v.mean()),
        "frac_sat_gt30_v_gt10": float(((s > 30) & (v > 10)).mean()),
        "frac_sat_gt60_v_gt20": float(((s > 60) & (v > 20)).mean()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    options_text = _list_dshow_options()
    pixel_lines = [
        line.strip()
        for line in options_text.splitlines()
        if "pixel_format" in line.lower() or "vcodec" in line.lower()
    ]

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    opened = bool(cap.isOpened())
    props = {
        "backend": cap.getBackendName() if opened else None,
        "fourcc": _fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)) if opened else None,
        "fourcc_raw": float(cap.get(cv2.CAP_PROP_FOURCC)) if opened else None,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else None,
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else None,
        "fps": float(cap.get(cv2.CAP_PROP_FPS)) if opened else None,
        "exposure": float(cap.get(cv2.CAP_PROP_EXPOSURE)) if opened else None,
        "format": float(cap.get(cv2.CAP_PROP_FORMAT)) if opened else None,
        "brightness": float(cap.get(cv2.CAP_PROP_BRIGHTNESS)) if opened else None,
        "gain": float(cap.get(cv2.CAP_PROP_GAIN)) if opened else None,
    }
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    release_error: str | None = None
    try:
        if opened:
            for _ in range(WARMUP):
                cap.read()
            for _ in range(N_FRAMES):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.ndim != 3 or frame.shape[2] != 3:
                    raise RuntimeError(f"unexpected raw frame shape {frame.shape}")
                frames.append(np.ascontiguousarray(frame, dtype=np.uint8))
                timestamps.append(time.perf_counter())
    finally:
        try:
            cap.release()
        except Exception as exc:  # pragma: no cover
            release_error = repr(exc)
    released = not cap.isOpened()

    if not frames:
        summary = {
            "opened": opened,
            "handle_released": released,
            "frames": 0,
            "props": props,
            "dshow_pixel_formats": pixel_lines,
        }
        (OUT / "probe_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 1

    stack = np.stack(frames, axis=0)
    dts = np.diff(np.asarray(timestamps))
    fps_measured = float((len(frames) - 1) / max(dts.sum(), 1e-6))
    per_frame = [_frame_stats(f) for f in frames]
    # 多小时序统计（逐帧值的均值最大最小）
    agg = {}
    for key in per_frame[0]:
        values = np.asarray([row[key] for row in per_frame], dtype=np.float64)
        agg[key] = {
            "mean": float(values.mean()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    # 帧间是否有效颜色随帧变化：第一帧与中间/最亮帧的色度
    order = np.argsort([row["mean_value"] for row in per_frame])
    rep_idx = sorted({0, len(frames) // 2, len(frames) - 1, int(order[-1])})
    for i in rep_idx:
        cv2.imwrite(str(OUT / f"raw_bgr_frame_{i:04d}.png"), frames[i])
    # 8 帧拼图（原色彩视图）
    picks = np.linspace(0, len(frames) - 1, 8, dtype=int)
    tiles = [cv2.resize(frames[int(i)], (320, 240), interpolation=cv2.INTER_NEAREST) for i in picks]
    sheet = np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, 8, 4)])
    cv2.imwrite(str(OUT / "raw_bgr_contact_sheet.png"), sheet)

    # 保存原始彩色序列（uint8 BGR，可直接重放）
    np.savez_compressed(OUT / "raw_bgr_frames.npz", frames=stack)

    summary = {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "camera_index": CAM_INDEX,
        "opened": opened,
        "handle_released": released,
        "release_error": release_error,
        "frames_saved": int(len(frames)),
        "raw_shape": list(frames[0].shape),
        "raw_dtype": str(frames[0].dtype),
        "measured_fps": round(fps_measured, 3),
        "duration_s": round(float(timestamps[-1] - timestamps[0]), 3),
        "props": props,
        "dshow_options_pixel_lines": pixel_lines[:30],
        "channel_stats_per_frame_aggregate": agg,
        "gate_checks": {
            "has_three_bgr_channels": bool(frames[0].shape[2] == 3),
            "mean_abs_channel_diff_ge2": bool(agg["mean_abs_rg"]["mean"] >= 2.0),
            "frac_pixels_channel_diff_ge5_mean": float(agg["frac_diff_ge5"]["mean"]),
            "mean_saturation": float(agg["mean_saturation"]["mean"]),
            "frac_sat_gt60_v_gt20_mean": float(agg["frac_sat_gt60_v_gt20"]["mean"]),
        },
        "representative_pngs": [f"raw_bgr_frame_{i:04d}.png" for i in rep_idx],
        "npz": str(OUT / "raw_bgr_frames.npz"),
    }
    (OUT / "probe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 逐帧均值/色度时间序列 csv
    with (OUT / "per_frame_channel_stats.csv").open("w", encoding="utf-8", newline="") as fh:
        import csv

        fields = ["frame", "t_rel_s"] + list(per_frame[0].keys())
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        t0 = timestamps[0]
        for i, row in enumerate(per_frame):
            wr.writerow({"frame": i, "t_rel_s": round(timestamps[i] - t0, 4), **row})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
