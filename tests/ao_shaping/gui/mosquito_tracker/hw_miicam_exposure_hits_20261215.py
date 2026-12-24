"""MiiCam 曝光对比补充采集：保存每档曝光所有“检出帧”的叠加图与目标裁剪图。

沿用 hw_miicam_exposure_sweep_20261215.py 的采集/检测口径（60 帧，前 20 帧冻结背景，
后 40 帧检测；DEFAULT_CONFIG 判定参数不变）。只占用 MiiCam，短开短放；不碰 SLM/激光。
输出到 hw_out/miicam_exposure_sweep_20261215/hits/。
"""
from __future__ import annotations

import importlib.util
import json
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

OUT = HERE / "hw_out" / "miicam_exposure_sweep_20261215" / "hits"
EXPOSURES_MS = [30.0, 20.0, 15.0, 10.0, 5.0, 2.0]
FRAMES_PER_EXPOSURE = sweep.FRAMES_PER_EXPOSURE
BACKGROUND_FRAMES = sweep.BACKGROUND_FRAMES
EDGE_MARGIN = 4
CROP_HALF = 80  # 裁剪半边长（源像素），得到至少 160x160 的局部图
UPSCALE = 3


def _clip_box(x: int, y: int, w: int, h: int, width: int, height: int) -> tuple[int, int, int, int]:
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(width, int(x + w))
    y1 = min(height, int(y + h))
    return x0, y0, x1, y1


def _crop(
    frame: np.ndarray, cx: float, cy: float, half: int
) -> tuple[np.ndarray, int, int]:
    h, w = frame.shape[:2]
    x0 = max(0, int(round(cx)) - half)
    y0 = max(0, int(round(cy)) - half)
    x1 = min(w, x0 + 2 * half)
    y1 = min(h, y0 + 2 * half)
    x0 = max(0, x1 - 2 * half)
    y0 = max(0, y1 - 2 * half)
    return frame[y0:y1, x0:x1], x0, y0


def _upscale_nearest(img: np.ndarray, factor: int) -> np.ndarray:
    return cv2.resize(
        img, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST
    )


def _local_stretch(crop: np.ndarray) -> np.ndarray:
    lo = float(np.percentile(crop, 5))
    hi = float(np.percentile(crop, 99.9))
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((crop.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
    return scaled.astype(np.uint8)


def _annotate_crop(
    crop_raw: np.ndarray,
    x0: int,
    y0: int,
    detections: list[Any],
    confirmed_boxes: list[tuple[int, int, int, int, int]],
) -> np.ndarray:
    """在放大后的局部图上画出落在裁剪范围内的检测框/确认框。"""
    vis = cv2.cvtColor(_upscale_nearest(crop_raw, UPSCALE), cv2.COLOR_GRAY2BGR)
    ch, cw = crop_raw.shape[:2]
    for det in detections:
        bx, by, bw, bh = det.bbox_x, det.bbox_y, det.bbox_w, det.bbox_h
        if bx + bw < x0 or by + bh < y0 or bx > x0 + cw or by > y0 + ch:
            continue
        rx = (bx - x0) * UPSCALE
        ry = (by - y0) * UPSCALE
        cv2.rectangle(
            vis, (rx, ry), (rx + bw * UPSCALE, ry + bh * UPSCALE), (0, 255, 0), 2
        )
    for bx, by, bw, bh, _tid in confirmed_boxes:
        if bx + bw < x0 or by + bh < y0 or bx > x0 + cw or by > y0 + ch:
            continue
        rx = (bx - x0) * UPSCALE
        ry = (by - y0) * UPSCALE
        cv2.rectangle(
            vis, (rx, ry), (rx + bw * UPSCALE, ry + bh * UPSCALE), (0, 200, 255), 2
        )
    return vis


def _exposure_hits(spec: Any, requested_ms: float) -> dict[str, Any]:
    tag = f"{requested_ms:g}ms".replace(".", "p")
    captured = sweep._capture_exposure(spec, requested_ms)
    entry = captured["entry"]
    frames = captured["frames"]
    out: dict[str, Any] = {
        "requested_ms": requested_ms,
        "readback_ms": entry.get("readback_ms"),
        "accepted": entry.get("accepted"),
        "fps": entry.get("fps"),
        "frames_kept": entry.get("frames_kept"),
        "handle_released": entry.get("handle_released"),
        "camera_close_error": entry.get("camera_close_error"),
        "process_check_after_close": entry.get("process_check_after_close"),
        "brightness": entry.get("brightness"),
    }
    if len(frames) < BACKGROUND_FRAMES + 2:
        out["error"] = "帧数不足"
        return out
    cfg = with_bg_frames(DEFAULT_CONFIG, BACKGROUND_FRAMES)
    pipeline = DetectorPipeline(cfg)
    bg = pipeline.set_background(frames[:BACKGROUND_FRAMES])
    out["background"] = bg.info()

    exp_dir = OUT / tag
    exp_dir.mkdir(parents=True, exist_ok=True)
    hit_frames: list[dict[str, Any]] = []
    det_frames = 0
    conf_frames = 0
    crop_tiles: list[tuple[int, np.ndarray]] = []
    for offset, frame in enumerate(frames[BACKGROUND_FRAMES:]):
        frame_index = BACKGROUND_FRAMES + offset
        analysis = pipeline.analyze(frame, frame_index, fps=entry.get("fps"))
        if not analysis.valid:
            continue
        dets = list(analysis.detections)
        confs = list(analysis.current_confirmations)
        if not dets:
            continue
        det_frames += 1
        if confs:
            conf_frames += 1
        h, w = frame.shape[:2]
        enhanced, lo, hi = sweep._enhance(frame)
        overlay = _draw_overlay(enhanced, analysis)
        overlay_path = exp_dir / f"overlay_{tag}_f{frame_index:04d}.jpg"
        cv2.imwrite(str(overlay_path), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        frame_boxes: list[dict[str, Any]] = []
        for di, det in enumerate(dets):
            bx0, by0, bx1, by1 = _clip_box(
                det.bbox_x, det.bbox_y, det.bbox_w, det.bbox_h, w, h
            )
            touches_edge = bool(
                det.bbox_x <= EDGE_MARGIN
                or det.bbox_y <= EDGE_MARGIN
                or det.bbox_x + det.bbox_w >= w - EDGE_MARGIN
                or det.bbox_y + det.bbox_h >= h - EDGE_MARGIN
            )
            crop_raw, cx0, cy0 = _crop(frame, det.cx, det.cy, CROP_HALF)
            crop_up = _upscale_nearest(crop_raw, UPSCALE)
            crop_enh = _local_stretch(crop_raw)
            confirmed_here = any(
                abs(obs.cx - det.cx) <= 3 and abs(obs.cy - det.cy) <= 3 for obs in confs
            )
            conf_boxes = [
                (obs.bbox_x, obs.bbox_y, obs.bbox_w, obs.bbox_h, obs.track_id)
                for obs in confs
            ]
            crop_ann = _annotate_crop(crop_raw, cx0, cy0, dets, conf_boxes)
            crop_path = exp_dir / f"crop_{tag}_f{frame_index:04d}_d{di}.png"
            enh_path = exp_dir / f"crop_enh_{tag}_f{frame_index:04d}_d{di}.png"
            ann_path = exp_dir / f"crop_ann_{tag}_f{frame_index:04d}_d{di}.png"
            cv2.imwrite(str(crop_path), crop_up)
            cv2.imwrite(str(enh_path), _upscale_nearest(crop_enh, UPSCALE))
            cv2.imwrite(str(ann_path), crop_ann)
            if confirmed_here:
                tile = cv2.cvtColor(crop_ann, cv2.COLOR_BGR2RGB)
                cv2.putText(
                    tile,
                    f"f{frame_index} d{di}",
                    (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                )
                crop_tiles.append((frame_index * 10 + di, cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)))
            frame_boxes.append(
                {
                    "det_index": di,
                    "confirmed_here": confirmed_here,
                    "bbox": [det.bbox_x, det.bbox_y, det.bbox_w, det.bbox_h],
                    "clipped_bbox": [bx0, by0, bx1, by1],
                    "center": [round(det.cx, 2), round(det.cy, 2)],
                    "area": det.area,
                    "score": round(det.score, 4),
                    "touches_edge": touches_edge,
                    "crop_offsets": [cx0, cy0],
                    "crop": str(crop_path),
                    "crop_enhanced": str(enh_path),
                    "crop_annotated": str(ann_path),
                }
            )
        hit_frames.append(
            {
                "frame_index": frame_index,
                "detections": frame_boxes,
                "confirmations": [
                    {
                        "track_id": obs.track_id,
                        "bbox": [obs.bbox_x, obs.bbox_y, obs.bbox_w, obs.bbox_h],
                        "center": [round(obs.cx, 2), round(obs.cy, 2)],
                        "area": obs.area,
                        "score": round(obs.score, 4),
                        "touches_edge": bool(
                            obs.bbox_x <= EDGE_MARGIN
                            or obs.bbox_y <= EDGE_MARGIN
                            or obs.bbox_x + obs.bbox_w >= w - EDGE_MARGIN
                            or obs.bbox_y + obs.bbox_h >= h - EDGE_MARGIN
                        ),
                    }
                    for obs in confs
                ],
                "overlay": str(overlay_path),
                "enhancement_p1": lo,
                "enhancement_p99_5": hi,
            }
        )

    # 每个会触发确认的裁剪图拼成一张联系表，供整体目检
    contact_path = None
    if crop_tiles:
        tile_h, tile_w = 480, 480
        cols = 4
        rows = (len(crop_tiles) + cols - 1) // cols
        sheet = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
        for idx, (_key, tile) in enumerate(sorted(crop_tiles, key=lambda t: t[0])):
            r, c = divmod(idx, cols)
            resized = cv2.resize(tile, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            sheet[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
        contact_path = exp_dir / f"contact_confirmed_{tag}.jpg"
        cv2.imwrite(str(contact_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    out.update(
        {
            "det_frames": det_frames,
            "conf_frames": conf_frames,
            "hit_frames": hit_frames,
            "confirmed_contact_sheet": None if contact_path is None else str(contact_path),
            "n_tiles": len(crop_tiles),
        }
    )
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "output_dir": str(OUT),
        "exposures_ms": EXPOSURES_MS,
        "frames_per_exposure": FRAMES_PER_EXPOSURE,
        "background_frames": BACKGROUND_FRAMES,
        "edge_margin_px": EDGE_MARGIN,
        "crop_half_px": CROP_HALF,
        "upscale": UPSCALE,
        "process_check_before": sweep._check_processes(),
    }
    entries = enumerate_cameras()
    miicam = next((e for e in entries if e.kind == "miicam"), None)
    if miicam is None:
        raise RuntimeError("未枚举到 MiiCam")
    report["miicam_entry"] = miicam.__dict__
    results = []
    for requested in EXPOSURES_MS:
        print(f"--- hits capture {requested} ms ---", flush=True)
        res = _exposure_hits(miicam.spec(), requested)
        results.append(res)
        print(
            json.dumps(
                {
                    "req": res["requested_ms"],
                    "readback": res.get("readback_ms"),
                    "fps": res.get("fps"),
                    "det_frames": res.get("det_frames"),
                    "conf_frames": res.get("conf_frames"),
                    "n_tiles": res.get("n_tiles"),
                    "handle_released": res.get("handle_released"),
                    "contact": res.get("confirmed_contact_sheet"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    report["exposures"] = results
    report["process_check_after"] = sweep._check_processes()
    path = OUT / "hits_summary.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"hits summary written: {path}", flush=True)


if __name__ == "__main__":
    main()
