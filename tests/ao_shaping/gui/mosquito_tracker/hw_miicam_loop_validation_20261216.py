#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MiiCam 拍屏正例复测：覆盖参考视频至少两个循环并逐帧记录检测结果。

与既有 16 s 长采不同，本脚本：
  1. 从播放器状态文件读取每帧对应的参考视频帧号与单调时钟，建立可复核的时间映射；
  2. 记录**每一帧**分析结果（含无检测帧），从而能列出命中 / 漏检 / 误检帧号；
  3. 每次只打开 MiiCam 一次，finally 中关闭并回读 ``handle_released``；
  4. 通过 CLI 指定检测配置，便于同一播放循环下做参数对照。

不占用 SLM / 激光 / 大恒相机。输出目录：
  ``tests/ao_shaping/gui/mosquito_tracker/hw_out/<output>/``

用法示例：
  uv run python tests/ao_shaping/gui/mosquito_tracker/hw_miicam_loop_validation_20261216.py \
      --seconds 30 --output miicam_loopval_thr030_20261216
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectionConfig,
    DetectorPipeline,
    build_background,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.sources import RealCameraSource, enumerate_cameras

HERE = Path(__file__).resolve().parent
DEFAULT_STATE = Path(
    r"C:\Users\zhangh\AppData\Local\Temp\opencode\reference_player_state.json"
)
WARMUP_FRAMES = 10
BACKGROUND_FRAMES = 20
THUMB_EVERY = 20
MAX_SHEET_TILES = 36
CROP_HALF = 80


def _process_snapshot() -> list[dict[str, Any]]:
    own_pid = os.getpid()
    query = (
        "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' } | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-Command", query],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        raw = json.loads(done.stdout) if done.stdout.strip() else []
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return [{"error": str(exc)}]
    if isinstance(raw, dict):
        raw = [raw]
    return [
        {
            "ProcessId": item.get("ProcessId"),
            "Name": item.get("Name"),
            "CommandLine": (item.get("CommandLine") or "")[:200],
        }
        for item in raw
        if item.get("ProcessId") != own_pid
        and "qmlls" not in str(item.get("CommandLine") or "").lower()
        and "mcp-server" not in str(item.get("CommandLine") or "").lower()
    ]


STATE_MAX_AGE_S = 0.5


def _read_state(path: Path) -> dict[str, Any] | None:
    """读取本机播放器状态；仅当状态新鲜（≤0.5 s）时采用。

    视频改为由其他设备播放后，本机状态文件保持陈旧，必须忽略，
    否则会得到错误的视频帧号映射。
    """
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    age = time.perf_counter() - float(state.get("t_perf", 0.0))
    if not 0.0 <= age <= STATE_MAX_AGE_S:
        return None
    return state


def _video_frame_at(state: dict[str, Any] | None, t_perf: float) -> int | None:
    if not state:
        return None
    try:
        v = float(state["frame"]) + (t_perf - float(state["t_perf"])) * float(
            state["fps"]
        )
        return int(round(v)) % 420
    except (KeyError, TypeError, ValueError):
        return None


def _det_dict(det: Any) -> dict[str, Any]:
    return {
        "bbox": [det.bbox_x, det.bbox_y, det.bbox_w, det.bbox_h],
        "center": [round(float(det.cx), 2), round(float(det.cy), 2)],
        "area": int(det.area),
        "score": round(float(det.score), 4),
    }


def _save_tile(frame: np.ndarray, infos: list[dict[str, Any]]) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, min(w - 1, int(infos[0]["center"][0]) - CROP_HALF))
    y0 = max(0, min(h - 1, int(infos[0]["center"][1]) - CROP_HALF))
    crop = frame[y0 : y0 + 2 * CROP_HALF, x0 : x0 + 2 * CROP_HALF]
    tile = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    offset = (x0, y0)
    for info in infos:
        bx, by, bw, bh = info["bbox"]
        cv2.rectangle(
            tile,
            (int(bx) - offset[0], int(by) - offset[1]),
            (int(bx + bw) - offset[0], int(by + bh) - offset[1]),
            (0, 220, 255),
            1,
        )
    return tile


def _write_sheet(tiles: list[tuple[int, np.ndarray]], out: Path) -> None:
    if not tiles:
        return
    cols = min(6, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw, th = 160, 160
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, (frame_index, tile) in enumerate(tiles[:MAX_SHEET_TILES]):
        resized = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(
            resized,
            f"f{frame_index}",
            (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
        r, c = divmod(idx, cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = resized
    cv2.imwrite(str(out), sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--exposure-ms", type=float, default=5.0)
    parser.add_argument("--thr", type=float, default=DEFAULT_CONFIG.thr)
    parser.add_argument(
        "--noise-floor-k", type=float, default=DEFAULT_CONFIG.noise_floor_k
    )
    parser.add_argument(
        "--noise-area-k", type=float, default=DEFAULT_CONFIG.noise_area_k
    )
    parser.add_argument(
        "--seed-gate-px", type=float, default=DEFAULT_CONFIG.seed_gate_px
    )
    parser.add_argument("--gate-px", type=float, default=DEFAULT_CONFIG.gate_px)
    parser.add_argument("--max-misses", type=int, default=DEFAULT_CONFIG.max_misses)
    parser.add_argument(
        "--output", default="miicam_loopval_thr030_20261216"
    )
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--full-every", type=int, default=40)
    args = parser.parse_args()

    out_dir = HERE / "hw_out" / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir = out_dir / "thumbs"
    thumb_dir.mkdir(exist_ok=True)
    full_dir = out_dir / "frames"
    full_dir.mkdir(exist_ok=True)

    cfg: DetectionConfig = replace(
        DEFAULT_CONFIG,
        thr=args.thr,
        noise_floor_k=args.noise_floor_k,
        noise_area_k=args.noise_area_k,
        seed_gate_px=args.seed_gate_px,
        gate_px=args.gate_px,
        max_misses=args.max_misses,
    )
    cfg = with_bg_frames(cfg, BACKGROUND_FRAMES)

    entries = list(enumerate_cameras())
    miicam = next((c for c in entries if c.kind.strip().lower() == "miicam"), None)
    if miicam is None:
        raise SystemExit("未枚举到 MiiCam，停止（不尝试打开其它相机）")
    summary: dict[str, Any] = {
        "output_dir": str(out_dir.relative_to(HERE.parents[2])),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "camera": asdict(miicam),
        "seconds_target": args.seconds,
        "config": {
            "thr": cfg.thr,
            "noise_floor_k": cfg.noise_floor_k,
            "noise_area_k": cfg.noise_area_k,
            "seed_gate_px": cfg.seed_gate_px,
            "gate_px": cfg.gate_px,
            "max_misses": cfg.max_misses,
            "bg_frames": cfg.bg_frames,
        },
        "player_state_path": str(args.state),
        "process_check_before": _process_snapshot(),
    }

    src = RealCameraSource(miicam.spec(), exposure_time_ms=args.exposure_ms)
    source_opened = False
    records: list[dict[str, Any]] = []
    det_tiles: list[tuple[int, np.ndarray]] = []
    handle_released: bool | None = None
    try:
        src.open()
        source_opened = True
        summary["exposure_readback_ms"] = src.exposure_ms()
        for _ in range(WARMUP_FRAMES):
            src.read()
        bg_frames: list[np.ndarray] = []
        bg_started = time.perf_counter()
        while (
            len(bg_frames) < BACKGROUND_FRAMES
            and time.perf_counter() - bg_started < 20.0
        ):
            frame = src.read()
            if frame is None:
                time.sleep(0.002)
                continue
            bg_frames.append(frame.copy())
        if len(bg_frames) < BACKGROUND_FRAMES:
            raise RuntimeError(f"背景帧不足：{len(bg_frames)}")
        summary["background_shape"] = list(bg_frames[0].shape)
        pipeline = DetectorPipeline(cfg)
        bg = build_background(bg_frames, cfg)
        pipeline.adopt_background(bg)
        summary["background_sigma"] = round(float(bg.noise_sigma), 3)

        frame_index = 0
        started = time.perf_counter()
        empty_reads = 0
        while time.perf_counter() - started < args.seconds:
            t_perf = time.perf_counter()
            frame = src.read()
            if frame is None:
                empty_reads += 1
                time.sleep(0.002)
                continue
            state = _read_state(args.state)
            analysis = pipeline.analyze(frame, frame_index, fps=None)
            record: dict[str, Any] = {
                "frame_index": frame_index,
                "t_perf": round(t_perf, 6),
                "player_frame": int(state["frame"]) if state else None,
                "player_t_perf": (
                    round(float(state["t_perf"]), 6) if state else None
                ),
                "video_frame_est": _video_frame_at(state, t_perf),
                "valid": bool(analysis.valid),
                "brightness_mean": round(float(frame.mean()), 3),
                "n_det": len(analysis.detections),
                "detections": [_det_dict(d) for d in analysis.detections],
                "n_conf": len(analysis.current_confirmations),
                "confirmed": [
                    {
                        "track_id": obs.track_id,
                        "frame_index": obs.frame_index,
                        **_det_dict(obs),
                    }
                    for obs in analysis.current_confirmations
                ],
            }
            records.append(record)
            if analysis.detections:
                det_tiles.append((frame_index, _save_tile(frame, record["detections"])))
            if frame_index % THUMB_EVERY == 0:
                thumb = cv2.resize(frame, (448, 252), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(thumb_dir / f"f{frame_index:04d}.jpg"), thumb)
            if args.full_every > 0 and frame_index % args.full_every == 0:
                cv2.imwrite(
                    str(full_dir / f"f{frame_index:04d}.jpg"),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
            frame_index += 1

        summary.update(
            {
                "capture_seconds_actual": round(time.perf_counter() - started, 3),
                "empty_reads": empty_reads,
                "frames_analyzed": len(records),
                "det_frames": sum(1 for r in records if r["n_det"] > 0),
                "conf_frames": sum(1 for r in records if r["n_conf"] > 0),
                "observations": sum(r["n_conf"] for r in records),
                "detections_total": sum(r["n_det"] for r in records),
                "invalid_frames": sum(1 for r in records if not r["valid"]),
                "gate_rejections": pipeline.gate_rejections,
                "static_rejections": pipeline.static_rejections,
                "static_track_ends": pipeline.static_track_ends,
            }
        )
        _write_sheet(det_tiles, out_dir / "detections_contact.jpg")
    finally:
        if source_opened:
            src.close()
            handle_released = getattr(src, "_camera", None) is None
        summary["handle_released"] = handle_released
        summary["process_check_after_close"] = _process_snapshot()
        (out_dir / "frame_records.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
