"""MiiCam 曝光对比长采：每档曝光采集约覆盖一次 14 s 视频循环，区分真实命中与噪声。

流式采集分析（内存只保留背景 20 帧与当前帧），口径与 hw_miicam_exposure_sweep_20261215.py 相同：
前 20 帧冻结背景，后续帧用 DEFAULT_CONFIG 判定（bg_min_frames=20）。每档曝光短开短放，
记录曝光回读、句柄释放与进程复查。输出 hits_long/。
"""
from __future__ import annotations

import argparse
import importlib.util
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
    DetectorPipeline,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.recorder import _draw_overlay
from ao_shaping.gui.mosquito_tracker.sources import enumerate_cameras

HERE = Path(__file__).resolve().parent
SWEEP_PATH = HERE / "hw_miicam_exposure_sweep_20261215.py"
_spec = importlib.util.spec_from_file_location("hw_exposure_sweep_mod", SWEEP_PATH)
assert _spec is not None and _spec.loader is not None
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)

OUT = HERE / "hw_out" / "miicam_exposure_sweep_20261215" / "hits_long"
EXPOSURES_MS = [30.0, 20.0, 15.0, 10.0, 5.0, 2.0]
CAPTURE_SECONDS = 16.0
MIN_BACKGROUND = sweep.BACKGROUND_FRAMES
WARMUP_FRAMES = sweep.WARMUP_FRAMES
EDGE_MARGIN = 4
CROP_HALF = 80
UPSCALE = 3
MAX_SHEET_TILES = 48


def _check_processes() -> list[dict[str, Any]]:
    own_pid = os.getpid()
    self_name = Path(__file__).name
    query = (
        "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' } | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", query],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception as exc:
        return [{"error": f"process_check_failed: {exc}"}]
    text = completed.stdout.strip()
    if not text:
        return []
    data = json.loads(text)
    if isinstance(data, dict):
        data = [data]
    hits = []
    for item in data:
        pid = int(item.get("ProcessId", 0))
        cmd = str(item.get("CommandLine") or "")
        if pid == own_pid or self_name in cmd:
            continue
        if any(k in cmd.lower() for k in ("hw_miicam", "hw_icspring", "miicam")):
            hits.append({"pid": pid, "name": item.get("Name"), "cmd": cmd[:180]})
    return hits


def _crop(frame: np.ndarray, cx: float, cy: float, half: int) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, int(round(cx)) - half)
    y0 = max(0, int(round(cy)) - half)
    x1 = min(w, x0 + 2 * half)
    y1 = min(h, y0 + 2 * half)
    x0 = max(0, x1 - 2 * half)
    y0 = max(0, y1 - 2 * half)
    return frame[y0:y1, x0:x1].copy()


def _tile_from_crop(
    crop: np.ndarray,
    offset: tuple[int, int],
    detections: list[dict[str, Any]],
    label: str,
) -> np.ndarray:
    vis = cv2.cvtColor(
        cv2.resize(
            crop, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_NEAREST
        ),
        cv2.COLOR_GRAY2BGR,
    )
    x0, y0 = offset
    ch, cw = crop.shape[:2]
    for det in detections:
        bx, by, bw, bh = det["bbox"]
        if bx + bw < x0 or by + bh < y0 or bx > x0 + cw or by > y0 + ch:
            continue
        rx, ry = (bx - x0) * UPSCALE, (by - y0) * UPSCALE
        color = (0, 200, 255) if det.get("confirmed_here") else (0, 255, 0)
        cv2.rectangle(vis, (rx, ry), (rx + bw * UPSCALE, ry + bh * UPSCALE), color, 2)
    cv2.putText(
        vis, label, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
    )
    return vis


def _write_sheet(tiles: list[tuple[int, np.ndarray]], path: Path) -> None:
    if not tiles:
        return
    cols = 6
    tile = 240
    chosen = sorted(tiles, key=lambda t: t[0])
    if len(chosen) > MAX_SHEET_TILES:
        step = len(chosen) / MAX_SHEET_TILES
        chosen = [chosen[int(i * step)] for i in range(MAX_SHEET_TILES)]
    rows = (len(chosen) + cols - 1) // cols
    sheet = np.zeros((rows * tile, cols * tile, 3), dtype=np.uint8)
    for idx, (_key, img) in enumerate(chosen):
        r, c = divmod(idx, cols)
        sheet[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile] = cv2.resize(
            img, (tile, tile), interpolation=cv2.INTER_AREA
        )
    cv2.imwrite(str(path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def _run_exposure(spec: Any, requested_ms: float, out: Path | None = None) -> dict[str, Any]:
    tag = f"{requested_ms:g}ms".replace(".", "p")
    exp_dir = (out if out is not None else OUT) / tag
    exp_dir.mkdir(parents=True, exist_ok=True)
    entry: dict[str, Any] = {
        "requested_ms": requested_ms,
        "requested_us": int(round(requested_ms * 1000)),
        "capture_seconds_target": CAPTURE_SECONDS,
    }
    src = sweep.SweepSource(spec, exposure_time_ms=requested_ms)
    src.open()
    conf_samples: list[tuple[int, np.ndarray]] = []
    detonly_samples: list[tuple[int, np.ndarray]] = []
    pending_conf_crops: list[tuple[int, np.ndarray, tuple[int, int], list[dict[str, Any]], str]] = []
    pending_det_crops: list[tuple[int, np.ndarray, tuple[int, int], list[dict[str, Any]], str]] = []
    try:
        entry["readback_ms"] = src.exposure_ms()
        camera = getattr(src, "_camera", None)
        if camera is not None and hasattr(camera, "get_exposure_range"):
            try:
                entry["range_ms"] = list(camera.get_exposure_range())
            except Exception as exc:
                entry["range_ms_error"] = str(exc)
        readback = entry["readback_ms"]
        entry["accepted"] = bool(
            readback is not None and abs(float(readback) - requested_ms) <= 0.002
        )

        # 预热丢弃
        for _ in range(WARMUP_FRAMES):
            src.read()

        bg_frames: list[np.ndarray] = []
        bg_times: list[float] = []
        empty_reads = 0
        wait_started = time.perf_counter()
        while (
            len(bg_frames) < MIN_BACKGROUND
            and time.perf_counter() - wait_started < 20.0
        ):
            frame = src.read()
            if frame is None:
                empty_reads += 1
                time.sleep(0.002)
                continue
            bg_frames.append(frame.copy())
            bg_times.append(time.perf_counter())
        if len(bg_frames) < MIN_BACKGROUND:
            entry["error"] = f"背景帧不足：{len(bg_frames)}"
            return entry
        fps_est = (
            (len(bg_times) - 1) / (bg_times[-1] - bg_times[0])
            if len(bg_times) > 1 and bg_times[-1] > bg_times[0]
            else None
        )
        entry["fps_estimate_from_background"] = (
            None if fps_est is None else round(fps_est, 3)
        )
        cfg = with_bg_frames(DEFAULT_CONFIG, MIN_BACKGROUND)
        pipeline = DetectorPipeline(cfg)
        bg = pipeline.set_background(bg_frames)
        entry["background"] = bg.info()
        bg_means = [float(f.mean()) for f in bg_frames]
        bg_stds = [float(f.std()) for f in bg_frames]
        entry["background_brightness"] = {
            "mean_avg": round(sum(bg_means) / len(bg_means), 3),
            "std_avg": round(sum(bg_stds) / len(bg_stds), 3),
        }

        frame_means: list[float] = []
        frame_stds: list[float] = []
        diffs: list[float] = []
        prev_frame = bg_frames[-1]
        det_frames = 0
        conf_frames = 0
        observations = 0
        invalid_frames = 0
        invalid_reasons: dict[str, int] = {}
        det_count = 0
        det_only_frames = 0
        conf_entries: list[dict[str, Any]] = []
        detonly_entries: list[dict[str, Any]] = []
        track_ids: set[int] = set()
        conf_counter = 0
        detonly_counter = 0
        first_ts = bg_times[-1]
        analyzed = 0
        frame_index = MIN_BACKGROUND
        max_frames = 4000
        last_print = time.perf_counter()
        while (
            analyzed < max_frames
            and time.perf_counter() - first_ts < CAPTURE_SECONDS
        ):
            frame = src.read()
            if frame is None:
                empty_reads += 1
                if empty_reads % 200 == 0:
                    time.sleep(0.002)
                continue
            frame = frame.copy()
            mean = float(frame.mean())
            std = float(frame.std())
            frame_means.append(mean)
            frame_stds.append(std)
            diffs.append(float(np.abs(frame.astype(np.int16) - prev_frame).mean()))
            prev_frame = frame
            analysis = pipeline.analyze(frame, frame_index, fps=fps_est)
            analyzed += 1
            frame_index += 1
            if not analysis.valid:
                invalid_frames += 1
                invalid_reasons[analysis.invalid_reason] = (
                    invalid_reasons.get(analysis.invalid_reason, 0) + 1
                )
                continue
            dets = list(analysis.detections)
            confs = list(analysis.current_confirmations)
            if not dets:
                continue
            det_frames += 1
            det_count += len(dets)
            det_infos = []
            for di, det in enumerate(dets):
                confirmed_here = any(
                    abs(obs.cx - det.cx) <= 3.0 and abs(obs.cy - det.cy) <= 3.0
                    for obs in confs
                )
                touches_edge = bool(
                    det.bbox_x <= EDGE_MARGIN
                    or det.bbox_y <= EDGE_MARGIN
                    or det.bbox_x + det.bbox_w >= frame.shape[1] - EDGE_MARGIN
                    or det.bbox_y + det.bbox_h >= frame.shape[0] - EDGE_MARGIN
                )
                det_infos.append(
                    {
                        "det_index": di,
                        "bbox": [det.bbox_x, det.bbox_y, det.bbox_w, det.bbox_h],
                        "center": [round(det.cx, 2), round(det.cy, 2)],
                        "area": det.area,
                        "score": round(det.score, 4),
                        "confirmed_here": confirmed_here,
                        "touches_edge": touches_edge,
                    }
                )
            conf_infos = [
                {
                    "track_id": obs.track_id,
                    "bbox": [obs.bbox_x, obs.bbox_y, obs.bbox_w, obs.bbox_h],
                    "center": [round(obs.cx, 2), round(obs.cy, 2)],
                    "area": obs.area,
                    "score": round(obs.score, 4),
                }
                for obs in confs
            ]
            if confs:
                conf_frames += 1
                observations += len(confs)
                track_ids.update(obs.track_id for obs in confs)
                conf_entries.append(
                    {
                        "frame_index": frame_index - 1,
                        "n_det": len(dets),
                        "n_conf": len(confs),
                        "detections": det_infos,
                        "confirmations": conf_infos,
                    }
                )
                if conf_counter % 5 == 0:
                    for det in det_infos:
                        if det["confirmed_here"]:
                            cx, cy = det["center"]
                            crop = _crop(frame, cx, cy, CROP_HALF)
                            ox = max(0, int(round(cx)) - CROP_HALF)
                            oy = max(0, int(round(cy)) - CROP_HALF)
                            label = f"f{frame_index - 1}"
                            pending_conf_crops.append(
                                (conf_counter, crop, (ox, oy), det_infos, label)
                            )
                            break
                conf_counter += 1
            else:
                det_only_frames += 1
                detonly_entries.append(
                    {
                        "frame_index": frame_index - 1,
                        "n_det": len(dets),
                        "detections": det_infos,
                    }
                )
                if detonly_counter % 10 == 0:
                    det = det_infos[0]
                    cx, cy = det["center"]
                    crop = _crop(frame, cx, cy, CROP_HALF)
                    ox = max(0, int(round(cx)) - CROP_HALF)
                    oy = max(0, int(round(cy)) - CROP_HALF)
                    pending_det_crops.append(
                        (detonly_counter, crop, (ox, oy), det_infos, f"f{frame_index - 1}")
                    )
                detonly_counter += 1
            if time.perf_counter() - last_print > 10.0:
                last_print = time.perf_counter()
                print(
                    f"  [{tag}] analyzed={analyzed} detF={det_frames} confF={conf_frames}",
                    flush=True,
                )

        entry.update(
            {
                "analyzed_frames": analyzed,
                "capture_seconds_actual": round(time.perf_counter() - first_ts, 3),
                "empty_reads": empty_reads,
                "invalid_frames": invalid_frames,
                "invalid_reasons": invalid_reasons,
                "det_frames": det_frames,
                "conf_frames": conf_frames,
                "observations": observations,
                "unique_track_ids": len(track_ids),
                "track_ids": sorted(track_ids),
                "detections_total": det_count,
                "det_only_frames": det_only_frames,
                "brightness": {
                    "mean_avg": round(sum(frame_means) / len(frame_means), 3),
                    "mean_range": [round(min(frame_means), 3), round(max(frame_means), 3)],
                    "std_avg": round(sum(frame_stds) / len(frame_stds), 3),
                },
                "frame_diff_mean_abs": round(sum(diffs) / len(diffs), 4) if diffs else None,
                "gate_rejections": pipeline.gate_rejections,
                "static_rejections": pipeline.static_rejections,
                "static_track_ends": pipeline.static_track_ends,
            }
        )

        # 生成联系表与代表裁剪图（确认帧、仅检出未确认帧）
        conf_tiles = [
            (idx, _tile_from_crop(crop, offset, infos, label))
            for idx, crop, offset, infos, label in pending_conf_crops
        ]
        det_tiles = [
            (idx, _tile_from_crop(crop, offset, infos, label))
            for idx, crop, offset, infos, label in pending_det_crops
        ]
        sheet_conf = exp_dir / f"contact_confirmed_{tag}.jpg"
        sheet_det = exp_dir / f"contact_detonly_{tag}.jpg"
        _write_sheet(conf_tiles, sheet_conf)
        _write_sheet(det_tiles, sheet_det)
        saved_conf_paths = []
        for idx, crop, offset, infos, label in pending_conf_crops[:6]:
            p = exp_dir / f"crop_conf_{tag}_{label}_n{idx:04d}.png"
            cv2.imwrite(str(p), _tile_from_crop(crop, offset, infos, label))
            saved_conf_paths.append(str(p))
        saved_det_paths = []
        for idx, crop, offset, infos, label in pending_det_crops[:4]:
            p = exp_dir / f"crop_detonly_{tag}_{label}_n{idx:04d}.png"
            cv2.imwrite(str(p), _tile_from_crop(crop, offset, infos, label))
            saved_det_paths.append(str(p))
        entry.update(
            {
                "confirmed_contact_sheet": str(sheet_conf) if conf_tiles else None,
                "detonly_contact_sheet": str(sheet_det) if det_tiles else None,
                "saved_conf_crops": saved_conf_paths,
                "saved_detonly_crops": saved_det_paths,
                "conf_entries_saved": len(conf_entries),
                "conf_entries": conf_entries[:400],
                "detonly_entries": detonly_entries[:400],
            }
        )
    finally:
        src.close()
        entry["handle_released"] = bool(
            src.close_ok and src.camera_reference_cleared
        )
        entry["camera_close_error"] = src.close_error
        entry["process_check_after_close"] = _check_processes()
        time.sleep(0.4)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUT, help="证据输出目录（默认 hits_long）"
    )
    parser.add_argument(
        "--exposures-ms",
        type=float,
        nargs="+",
        default=EXPOSURES_MS,
        help="本次采集的曝光档位（默认全部 6 档）",
    )
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = with_bg_frames(DEFAULT_CONFIG, MIN_BACKGROUND)
    report: dict[str, Any] = {
        "output_dir": str(out),
        "exposures_ms": args.exposures_ms,
        "capture_seconds": CAPTURE_SECONDS,
        "background_frames": MIN_BACKGROUND,
        "config": {
            "thr": cfg.thr,
            "noise_floor_k": cfg.noise_floor_k,
            "noise_area_k": cfg.noise_area_k,
        },
        "process_check_before": _check_processes(),
    }
    entries = enumerate_cameras()
    miicam = next((e for e in entries if e.kind == "miicam"), None)
    if miicam is None:
        raise RuntimeError("未枚举到 MiiCam")
    report["miicam_entry"] = miicam.__dict__
    results = []
    for requested in args.exposures_ms:
        print(f"=== longrun {requested} ms ===", flush=True)
        res = _run_exposure(miicam.spec(), requested, out=out)
        results.append(res)
        print(
            json.dumps(
                {
                    "req": requested,
                    "readback": res.get("readback_ms"),
                    "fps_est": res.get("fps_estimate_from_background"),
                    "analyzed": res.get("analyzed_frames"),
                    "detF": res.get("det_frames"),
                    "confF": res.get("conf_frames"),
                    "detonlyF": res.get("det_only_frames"),
                    "handle": res.get("handle_released"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    report["exposures"] = results
    report["process_check_after"] = _check_processes()
    path = out / "longrun_summary.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"longrun summary written: {path}", flush=True)


if __name__ == "__main__":
    main()
