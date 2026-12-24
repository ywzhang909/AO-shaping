"""参考视频离线逐帧基准（只读，不占任何相机）。

对 C_zoom8x_slow50.mp4 逐帧提取可辨识亮核作为蚊虫真值参照：
参考视频极暗（mean≈3.7），画面中有两类亮斑——
1) 位置固定的静态亮矩形（中心≈(523,204)、面积≈10670、score≈0.72、出现 118 帧）：
   是场景里的静态亮物（非蚊虫），按位置聚类自动剔除；
2) 沿平滑路径移动的蚊虫亮核（score≈1.0、面积数百至万余 px、f70–f353 可见）：
   剔除静态簇后，取面积最大、score≥0.9 的连通域作为蚊虫真值。
本脚本不编造真值，只把「可辨识亮核」这一与 MiiCam A 类命中一致的口径固化，
输出 reference_groundtruth.json 与 reference_contact_sheet.jpg 供逐帧核对。

用法：uv run python tests/ao_shaping/gui/mosquito_tracker/hw_reference_groundtruth_20261216.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(r"C:\Users\zhangh\Videos\mosquito_sample_20261214\C_zoom8x_slow50.mp4")
HERE = Path(__file__).resolve().parent
OUT = HERE / "hw_out" / "reference_groundtruth_20261216"
OUT.mkdir(parents=True, exist_ok=True)

GAMMA = 0.55
RAW_FLOOR = 4.0
MIN_AREA = 8
MAX_DIM = 200
TRUTH_MIN_AREA = 50
TRUTH_MIN_SCORE = 0.9
STATIC_BIN_PX = 30
STATIC_MIN_BIN_HITS = 50


def _components(gray: np.ndarray, bg: np.ndarray) -> list[dict]:
    diff = np.maximum(gray.astype(np.float32) - bg, 0.0)
    ratio = np.clip(diff / max(float(bg.max()), 1.0), 0.0, 1.0)
    enhanced = np.power(ratio, GAMMA)
    mask = (diff >= RAW_FLOOR) & (enhanced >= 0.30)
    n, _labels, stats, cent = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )
    comps: list[dict] = []
    for label in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < MIN_AREA or w > MAX_DIM or h > MAX_DIM:
            continue
        patch = enhanced[y : y + h, x : x + w]
        comps.append(
            {
                "bbox": [x, y, w, h],
                "area": area,
                "center": [round(float(cent[label][0]), 2),
                           round(float(cent[label][1]), 2)],
                "score": round(float(patch.max()), 4),
            }
        )
    comps.sort(key=lambda c: c["area"], reverse=True)
    return comps


def _bin_key(cx: float, cy: float) -> tuple[int, int]:
    return (
        int(cx // STATIC_BIN_PX) * STATIC_BIN_PX,
        int(cy // STATIC_BIN_PX) * STATIC_BIN_PX,
    )


def main() -> int:
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        print(f"[ERROR] cannot open {VIDEO}", flush=True)
        return 1
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    print(f"[info] video fps={fps:g} frames={len(frames)} {w}x{h}", flush=True)
    if not frames:
        return 1

    stack = np.stack(frames).astype(np.float32)
    bg = np.median(stack, axis=0)
    flat = np.maximum(stack - bg, 0.0).ravel()
    pcts = {f"p{q}": round(float(np.percentile(flat, q)), 3)
            for q in (50, 95, 99, 99.9)}
    print(f"[info] residual percentiles={pcts} raw_floor={RAW_FLOOR}", flush=True)

    per_frame = [_components(frames[i], bg) for i in range(len(frames))]

    # 自动识别静态亮物簇：同位置出现 ≥ STATIC_MIN_BIN_HITS 帧
    bins = Counter()
    for comps in per_frame:
        for c in comps:
            bins[_bin_key(c["center"][0], c["center"][1])] += 1
    static_bins = {k for k, v in bins.items() if v >= STATIC_MIN_BIN_HITS}
    static_samples = [
        c for comps in per_frame for c in comps
        if _bin_key(c["center"][0], c["center"][1]) in static_bins
    ]
    static_summary = None
    if static_samples:
        xs = [c["center"][0] for c in static_samples]
        ys = [c["center"][1] for c in static_samples]
        static_summary = {
            "bins": sorted(static_bins),
            "n_frames": len(static_samples),
            "mean_center": [round(sum(xs) / len(xs), 2), round(sum(ys) / len(ys), 2)],
            "mean_area": round(sum(c["area"] for c in static_samples)
                               / len(static_samples), 1),
            "mean_score": round(sum(c["score"] for c in static_samples)
                                / len(static_samples), 4),
        }
        print(f"[info] static bright cluster: {static_summary}", flush=True)

    records: list[dict] = []
    prev = None
    for i, comps in enumerate(per_frame):
        static_here = any(
            _bin_key(c["center"][0], c["center"][1]) in static_bins
            for c in comps
        )
        cands = [
            c for c in comps
            if _bin_key(c["center"][0], c["center"][1]) not in static_bins
            and c["score"] >= TRUTH_MIN_SCORE
            and c["area"] >= TRUTH_MIN_AREA
        ]
        cands.sort(key=lambda c: c["area"], reverse=True)
        if not cands:
            records.append(
                {
                    "frame": i,
                    "has_mosquito": False,
                    "bbox": None,
                    "center": None,
                    "area": 0,
                    "score": 0.0,
                    "static_bright_present": static_here,
                }
            )
            prev = None
            continue
        c = cands[0]
        rec = {
            "frame": i,
            "has_mosquito": True,
            "bbox": c["bbox"],
            "center": c["center"],
            "area": c["area"],
            "score": c["score"],
            "static_bright_present": static_here,
            "n_candidates": len(cands),
        }
        if prev is not None:
            gap = i - prev["frame"]
            dx = c["center"][0] - prev["center"][0]
            dy = c["center"][1] - prev["center"][1]
            rec["gap_frames"] = gap
            rec["dx"] = round(dx, 2)
            rec["dy"] = round(dy, 2)
            rec["disp"] = round(math.hypot(dx, dy), 2)
            if gap > 0:
                rec["speed_px_per_s"] = round(
                    math.hypot(dx, dy) / gap * fps, 2
                )
        prev = rec
        records.append(rec)

    truth = [r for r in records if r["has_mosquito"]]
    frames_truth = [r["frame"] for r in truth]
    nontruth_frames = [r["frame"] for r in records if not r["has_mosquito"]]
    # 非真值连续段
    runs: list[list[int]] = []
    if nontruth_frames:
        start = prev_f = nontruth_frames[0]
        for f in nontruth_frames[1:]:
            if f == prev_f + 1:
                prev_f = f
            else:
                runs.append([start, prev_f])
                start = prev_f = f
        runs.append([start, prev_f])
    print(
        f"[info] mosquito truth frames: {len(frames_truth)} / {len(records)} "
        f"(first={frames_truth[0] if frames_truth else None}, "
        f"last={frames_truth[-1] if frames_truth else None})",
        flush=True,
    )
    print(f"[info] non-truth runs: {runs}", flush=True)
    if truth:
        disps = [r["disp"] for r in truth if "disp" in r]
        speeds = [r["speed_px_per_s"] for r in truth if "speed_px_per_s" in r]
        if disps:
            sd = sorted(disps)
            ss = sorted(speeds)
            print(
                f"[info] step disp median={sd[len(sd)//2]:.2f} "
                f"p90={sd[int(len(sd)*0.9)]:.2f} max={sd[-1]:.2f} | "
                f"speed median={ss[len(ss)//2]:.2f} max={ss[-1]:.2f} px/s",
                flush=True,
            )
        areas = sorted(r["area"] for r in truth)
        scores = sorted(r["score"] for r in truth)
        print(
            f"[info] truth area min={areas[0]} median={areas[len(areas)//2]} "
            f"max={areas[-1]} | score min={scores[0]} max={scores[-1]}",
            flush=True,
        )
        # 总体位移方向
        x0, y0 = truth[0]["center"]
        x1, y1 = truth[-1]["center"]
        print(
            f"[info] overall path ({x0},{y0}) -> ({x1},{y1}) "
            f"dx={x1-x0:+.1f} dy={y1-y0:+.1f}",
            flush=True,
        )

    meta = {
        "video": str(VIDEO),
        "fps": fps,
        "frame_count_decoded": len(frames),
        "width": w,
        "height": h,
        "baseline_rule": {
            "gamma": GAMMA,
            "raw_floor": RAW_FLOOR,
            "min_area": MIN_AREA,
            "max_dim": MAX_DIM,
            "truth_min_area": TRUTH_MIN_AREA,
            "truth_min_score": TRUTH_MIN_SCORE,
            "static_bin_px": STATIC_BIN_PX,
            "static_min_bin_hits": STATIC_MIN_BIN_HITS,
            "note": "剔除自动聚类的静态亮物簇后，取面积最大且 score≥0.9 的连通域为蚊虫真值",
        },
        "residual_percentiles": pcts,
        "static_bright_cluster": static_summary,
        "n_mosquito_frames": len(frames_truth),
        "nontruth_runs": runs,
        "frames": records,
    }
    (OUT / "reference_groundtruth.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 抽样接触图（每 15 帧；标出蚊虫真值框与静态亮物簇）
    step = 15
    tiles: list[tuple[str, np.ndarray]] = []
    for i in range(0, len(frames), step):
        vis = cv2.cvtColor(frames[i], cv2.COLOR_GRAY2BGR)
        rec = records[i]
        if rec["has_mosquito"]:
            x, y, ww, hh = rec["bbox"]
            cv2.rectangle(vis, (x, y), (x + ww, y + hh), (0, 255, 0), 2)
        if rec["static_bright_present"]:
            cv2.putText(
                vis, "static-bright", (500, 130), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 165, 255), 2,
            )
        label = f"f{i} " + ("mosquito" if rec["has_mosquito"] else "none")
        cv2.putText(
            vis, label, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
            (0, 255, 0) if rec["has_mosquito"] else (180, 180, 180), 2,
        )
        small = cv2.resize(vis, None, fx=0.25, fy=0.25,
                           interpolation=cv2.INTER_AREA)
        tiles.append((f"f{i}", small))
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0][1].shape[1], tiles[0][1].shape[0]
    sheet = np.zeros((th * rows, tw * cols, 3), dtype=np.uint8)
    for idx, (label, tile) in enumerate(tiles):
        r, c = divmod(idx, cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(OUT / "reference_contact_sheet.jpg"), sheet)
    print(f"[info] wrote {OUT / 'reference_groundtruth.json'} and contact sheet",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
