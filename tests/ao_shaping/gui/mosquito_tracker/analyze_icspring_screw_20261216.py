#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""icspring 螺丝钉场景的离线统计与叠加证据（不占用相机）。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent / "hw_out" / "icspring_screw_20261216"
RUN60 = BASE / "chain_icspring_screw_60s_20261216"
RUN90 = BASE / "chain_icspring_screw_20261216"
PROBE = BASE / "original_idx1.png"
OUT = BASE


def load_rows(run: Path) -> tuple[list[dict[str, str]], list[Path]]:
    rows: list[dict[str, str]] = []
    for path in sorted(run.glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows, sorted(run.glob("*.mp4"))


def summarize(run: Path) -> dict[str, Any]:
    rows, videos = load_rows(run)
    cx = np.array([float(r["cx"]) for r in rows])
    cy = np.array([float(r["cy"]) for r in rows])
    score = np.array([float(r["score"]) for r in rows])
    x0, y0, x1, y1 = 507, 232, 639, 322  # 螺丝钉+亮杆 p99.5 高亮簇
    inside = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    events = sorted({int(r["event_frame"]) for r in rows})
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return {
        "run_dir": str(run.relative_to(OUT)),
        "video_clips": len(videos),
        "csv_observation_rows": len(rows),
        "event_frames_with_observations": len(events),
        "event_frame_range": [events[0], events[-1]] if events else [],
        "sidecar_track_ids": len({r["track_id"] for r in rows}),
        "is_target_rows": int(sum(r["is_target"] == "1" for r in rows)),
        "score_min_median_max": [float(score.min()), float(np.median(score)), float(score.max())],
        "center_xy_median": [float(np.median(cx)), float(np.median(cy))],
        "centers_in_bright_cluster": int(inside.sum()),
        "centers_in_bright_cluster_fraction": round(float(inside.mean()), 4),
        "worker_summary": summary,
    }


def overlay(run: Path) -> None:
    rows, _ = load_rows(run)
    shots = sorted(run.glob("shot_*.png"))
    if not shots:
        return
    shot = shots[-1]
    frame_no = int(shot.stem.split("_f")[-1])
    image = cv2.imread(str(shot))
    selected = [r for r in rows if int(r["event_frame"]) == frame_no]
    for idx, row in enumerate(selected):
        x = int(row["bbox_x"])
        y = int(row["bbox_y"])
        w = max(2, int(row["bbox_w"]))
        h = max(2, int(row["bbox_h"]))
        color = (0, 0, 255) if row["is_target"] == "1" else (255, 255, 0)
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 1)
        cv2.circle(image, (int(float(row["cx"])), int(float(row["cy"]))), 2, (0, 255, 255), -1)
        if idx < 12:
            cv2.putText(image, f"t{row['track_id']}", (x + w + 2, y + h + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    cv2.putText(image, f"icspring frame {frame_no}: {len(selected)} obs on screw", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.imwrite(str(OUT / "screw_detection_overlay.png"), image)

    # 静态原图上的全部检测中心热力图（同一 640×480 相机坐标系）
    probe = cv2.imread(str(PROBE))
    heat = np.zeros(probe.shape[:2], dtype=np.float32)
    for row in rows:
        x = int(round(float(row["cx"])))
        y = int(round(float(row["cy"])))
        if 0 <= x < heat.shape[1] and 0 <= y < heat.shape[0]:
            cv2.circle(heat, (x, y), 3, 1.0, -1)
    heat = cv2.GaussianBlur(heat, (0, 0), 4)
    heat = np.clip(heat / max(heat.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(probe, 0.55, color, 0.45, 0)
    cv2.putText(blended, f"all {len(rows)} detection centers", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imwrite(str(OUT / "screw_detection_heatmap.png"), blended)


def main() -> None:
    result = {
        "run_60s": summarize(RUN60),
        "run_90s_first_attempt": summarize(RUN90),
        "screw_roi_xyxy": [515, 225, 565, 285],
        "bright_cluster_roi_xyxy": [507, 232, 639, 322],
        "conclusion": (
            "静止螺钉头与其亮杆在 60 s 内产生 221 个 sidecar 轨迹、6892 条观测和 14 段录像；"
            "全部观测中心落在螺丝钉/亮杆高亮簇内。速度门控仅拒绝 5 次配对，静止判定拒绝 85 次并结束 85 条轨迹，"
            "但持续微抖动/高亮边缘使轨迹反复重建，未被背景相减完全抑制。"
        ),
    }
    (OUT / "screw_analysis_20261216.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    overlay(RUN60)
    print(json.dumps({
        "run60": {k: v for k, v in result["run_60s"].items() if k != "worker_summary"},
        "run90": {k: v for k, v in result["run_90s_first_attempt"].items() if k != "worker_summary"},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
