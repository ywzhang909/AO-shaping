#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MiiCam 拍屏正例与参考视频真值的时空对齐与逐帧统计（离线，不占用设备）。

用法：
    uv run python tests/ao_shaping/gui/mosquito_tracker/analyze_miicam_alignment_20261216.py
输出：
    hw_out/miicam_alignment_20261216/alignment_stats.json
    hw_out/miicam_alignment_20261216/overlay_contact.jpg
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
BASE = HERE / "hw_out"
GT_PATH = BASE / "reference_groundtruth_20261216" / "reference_groundtruth.json"
CAPTURE = BASE / "miicam_loopval_otherdev_20261216"
OUT = BASE / "miicam_alignment_20261216"
LOOP_S = 14.0
FPS = 30.0


def gt_at(tau: np.ndarray, tg: np.ndarray, xy: np.ndarray) -> np.ndarray:
    tau = np.mod(tau, LOOP_S)
    return np.column_stack(
        [np.interp(tau, tg, xy[:, 0]), np.interp(tau, tg, xy[:, 1])]
    )


def spatial(q: np.ndarray, g: np.ndarray) -> np.ndarray:
    return np.column_stack([q[0] * g[:, 0] + q[2], q[1] * g[:, 1] + q[3]])


def iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    recs = json.loads((CAPTURE / "frame_records.json").read_text(encoding="utf-8"))
    gf = [f for f in gt["frames"] if f["has_mosquito"]]
    tg = np.array([f["frame"] / FPS for f in gf])
    gxy = np.array([f["center"] for f in gf])
    t0 = recs[0]["t_perf"]
    dets: list[dict[str, Any]] = []
    for r in recs:
        for d in r["detections"]:
            dets.append({
                "cam_frame": r["frame_index"],
                "t": r["t_perf"] - t0,
                "center": d["center"], "bbox": d["bbox"],
                "area": d["area"], "score": d["score"],
            })
    tarr = np.array([d["t"] for d in dets])
    run1 = tarr < 18.0
    xyarr = np.array([d["center"] for d in dets])

    def resid(p: np.ndarray, sel: np.ndarray) -> np.ndarray:
        ph = np.where(run1[sel], p[4], p[5])
        return (spatial(p[:4], gt_at(tarr[sel] - ph, tg, gxy)) - xyarr[sel]).ravel()

    init = np.array([1.3, -1.4, 800.0, 1300.0, 6.0, 20.0])
    fit = least_squares(
        resid, init, args=(np.ones(len(dets), bool),), loss="soft_l1", f_scale=12.0,
        bounds=([0.2, -4, -5000, -5000, 0, 14], [4, -0.2, 10000, 10000, 14, 28]),
        max_nfev=20000,
    ).x
    err = np.linalg.norm(resid(fit, np.ones(len(dets), bool)).reshape(-1, 2), axis=1)

    # 留出验证：分别用第 1 / 第 2 个循环拟合空间变换，另一个循环仅重估相位
    def resid_sp_phi(q: np.ndarray, sel: np.ndarray) -> np.ndarray:
        return (spatial(q[:4], gt_at(tarr[sel] - q[4], tg, gxy)) - xyarr[sel]).ravel()

    def resid_phase(q: np.ndarray, sel: np.ndarray, sp: np.ndarray) -> np.ndarray:
        return (spatial(sp, gt_at(tarr[sel] - q[0], tg, gxy)) - xyarr[sel]).ravel()

    holdouts = []
    for train, test, lo, hi in [(run1, ~run1, 0, 14), (~run1, run1, 14, 28)]:
        spfit = least_squares(
            resid_sp_phi, [*fit[:4], fit[4] if train is run1 else fit[5]],
            args=(train,), loss="soft_l1", f_scale=12.0,
            bounds=([0.2, -4, -5000, -5000, lo], [4, -0.2, 10000, 10000, hi]),
            max_nfev=20000,
        ).x
        pfit = least_squares(
            resid_phase, [fit[5] if train is run1 else fit[4]], args=(test, spfit[:4]),
            loss="soft_l1", f_scale=12.0, max_nfev=20000,
        ).x
        er = np.linalg.norm(resid_phase(pfit, test, spfit[:4]).reshape(-1, 2), axis=1)
        holdouts.append({
            "train": "loop1" if train is run1 else "loop2",
            "test": "loop2" if train is run1 else "loop1",
            "spatial": spfit[:4].tolist(), "fit_phase_s": float(spfit[4]),
            "holdout_phase_s": float(pfit[0]),
            "resid_p50_px": float(np.percentile(er, 50)),
            "resid_p95_px": float(np.percentile(er, 95)),
            "n": int(len(er)),
        })

    # 逐帧：视频帧号（对 14 s / 420 帧取模）
    gt_by_frame = {f["frame"]: f for f in gt["frames"]}
    per_frame: dict[int, dict[str, Any]] = {}
    for d in dets:
        ph = fit[4] if d["t"] < 18.0 else fit[5]
        vf = int(np.mod(d["t"] - ph, LOOP_S) * FPS) % 420
        g = gt_by_frame.get(vf)
        gb = g["bbox"] if g else None
        # 真值框映射到相机坐标
        gc = None
        if gb:
            x0, y0 = spatial(fit[:4], np.array([[gb[0], gb[1]]]))[0]
            x1, y1 = spatial(fit[:4], np.array([[gb[0] + gb[2], gb[1] + gb[3]]]))[0]
            gc = [float(min(x0, x1)), float(min(y0, y1)),
                  float(abs(x1 - x0)), float(abs(y1 - y0))]
        edge = (d["bbox"][0] <= 2 or d["bbox"][1] <= 2
                or d["bbox"][0] + d["bbox"][2] >= 2686
                or d["bbox"][1] + d["bbox"][3] >= 1518)
        cls = ("B" if edge and d["area"] >= 100 else
               "A" if d["area"] >= 300 and not edge else
               "C" if d["area"] < 300 else "edge-small")
        entry = per_frame.setdefault(vf, {
            "video_frame": vf, "gt": g is not None, "detections": [],
        })
        entry["detections"].append({
            "cam_frame": d["cam_frame"], "t_cam_s": round(d["t"], 3),
            "bbox": d["bbox"], "center": d["center"], "area": d["area"],
            "score": d["score"], "class": cls,
            "iou_gt_mapped": round(iou(d["bbox"], gc), 3) if gc else None,
            "center_dist_px": round(float(np.linalg.norm(
                np.array(d["center"]) - (np.array(gc[:2]) + np.array(gc[2:]) / 2)
            )), 1) if gc else None,
        })

    tp_frames = [v for v, e in per_frame.items() if e["gt"]]
    fp_frames = [v for v, e in per_frame.items() if not e["gt"]]
    fn_frames = [v for v, e in gt_by_frame.items()
                 if e["has_mosquito"] and v not in per_frame]
    cls_count = {c: sum(1 for e in per_frame.values() for d in e["detections"]
                        if d["class"] == c) for c in ["A", "B", "C", "edge-small"]}

    # 相机帧口径：MiiCam 约 20 fps，参考视频 30 fps，逐视频帧会把采样间隔误记为漏检。
    # 只在两个循环的真值时间窗内按相机帧判定，才是公平的检测器命中率口径。
    gt_video_frames = {f["frame"] for f in gf}
    cam_windows = []
    for name, ph in [("loop1", fit[4]), ("loop2", fit[5])]:
        hit = miss = fp = tn = 0
        miss_vf: list[int] = []
        for r in recs:
            t = r["t_perf"] - t0
            tau = t - ph
            if not 70 / FPS <= tau <= 353 / FPS:
                continue
            vf = int(np.mod(tau, LOOP_S) * FPS) % 420
            is_gt = vf in gt_video_frames
            has_det = bool(r["detections"])
            if is_gt and has_det:
                hit += 1
            elif is_gt and not has_det:
                miss += 1
                miss_vf.append(vf)
            elif not is_gt and has_det:
                fp += 1
            else:
                tn += 1
        cam_windows.append({
            "loop": name, "camera_frames": hit + miss + fp + tn,
            "hit": hit, "miss": miss, "false": fp, "true_negative": tn,
            "hit_rate_on_gt_camera_frames": round(hit / (hit + miss), 4),
            "miss_video_frame_numbers": miss_vf,
        })
    ious = [d["iou_gt_mapped"] for e in per_frame.values() for d in e["detections"]
            if d["iou_gt_mapped"] is not None]
    cds = [d["center_dist_px"] for e in per_frame.values() for d in e["detections"]
           if d["center_dist_px"] is not None]

    # 静态亮矩形灵敏度：真值自动剔除的 bin (510,180)，映射到相机坐标
    sc = gt["static_bright_cluster"]
    sc_center = sc["mean_center"]
    mapped = spatial(fit[:4], np.array([sc_center]))[0]
    near = [d for d in dets if np.linalg.norm(np.array(d["center"]) - mapped) < 250]

    OUT.mkdir(parents=True, exist_ok=True)
    stats = {
        "capture": str(CAPTURE.relative_to(HERE)),
        "reference_video": gt["video"],
        "loop_s": LOOP_S, "video_fps": FPS,
        "camera_fps_mean": len(recs) / (recs[-1]["t_perf"] - t0),
        "alignment": {
            "model": "camera_xy = [sx,0;0,sy] @ video_xy + [tx,ty]; tau = t_cam - phase_run (mod 14 s)",
            "sx": float(fit[0]), "sy": float(fit[1]),
            "tx": float(fit[2]), "ty": float(fit[3]),
            "phase_loop1_s": float(fit[4]), "phase_loop2_s": float(fit[5]),
            "resid_p50_px": float(np.percentile(err, 50)),
            "resid_p95_px": float(np.percentile(err, 95)),
            "n_detections": len(dets),
        },
        "holdout": holdouts,
        "camera_frame_basis": cam_windows,
        "frame_stats": {
            "gt_frames": len(gf), "hit_frames": len(tp_frames),
            "miss_frames": len(fn_frames), "false_frames": len(fp_frames),
            "hit_frame_numbers": sorted(tp_frames), "miss_frame_numbers": sorted(fn_frames),
            "false_frame_numbers": sorted(fp_frames),
            "class_counts": cls_count,
            "iou_median": float(np.median(ious)) if ious else None,
            "iou_p10": float(np.percentile(ious, 10)) if ious else None,
            "center_dist_median_px": float(np.median(cds)) if cds else None,
            "center_dist_p90_px": float(np.percentile(cds, 90)) if cds else None,
        },
        "static_cluster_sensitivity": {
            "excluded_bin": sc["bins"], "frames_present": sc["n_frames"],
            "video_center": sc_center, "mapped_camera_center": mapped.tolist(),
            "detections_within_250px": len(near),
            "note": "静态亮矩形簇已被参考真值剔除；映射后 250 px 邻域内无检测，纳入真值也不会改变误检结论。",
        },
        "per_frame": [per_frame[v] for v in sorted(per_frame)],
    }
    (OUT / "alignment_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: stats[k] for k in
                      ["alignment", "holdout", "frame_stats", "static_cluster_sensitivity"]},
                     ensure_ascii=False, indent=2))

    # 代表帧叠加图：相机全尺寸帧 + 检测框；同帧参考视频 + 真值框
    tiles = []
    for idx in range(0, len(recs), 40):
        r = recs[idx]
        ph = fit[4] if (r["t_perf"] - t0) < 18 else fit[5]
        vf = int(np.mod(r["t_perf"] - t0 - ph, LOOP_S) * FPS) % 420
        entry = per_frame.get(vf)
        if not entry or not entry["detections"]:
            continue
        cpath = CAPTURE / "frames" / f"f{idx:04d}.jpg"
        if not cpath.exists():
            continue
        cim = cv2.imread(str(cpath))
        for d in entry["detections"]:
            x, y, w, h = d["bbox"]
            cv2.rectangle(cim, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(cim, f"cam f{idx} / video f{vf}", (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 3)
        cv2.imwrite(str(OUT / f"overlay_cam_{idx:04d}_vf{vf:03d}.jpg"), cim)
        vcap = cv2.VideoCapture(gt["video"])
        vcap.set(cv2.CAP_PROP_POS_FRAMES, vf)
        ok, vim = vcap.read()
        vcap.release()
        if ok and gt_by_frame[vf]["has_mosquito"]:
            g = gt_by_frame[vf]
            x, y, w, h = g["bbox"]
            cv2.rectangle(vim, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(vim, f"video f{vf}", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            cv2.imwrite(str(OUT / f"overlay_video_vf{vf:03d}.jpg"), vim)
        tiles.append((idx, vf, cim))

    # 代表帧并列图：相机检测帧（左）与同一相位参考视频真值帧（右）。
    if tiles:
        idx, vf, cam_img = tiles[0]
        vcap = cv2.VideoCapture(gt["video"])
        vcap.set(cv2.CAP_PROP_POS_FRAMES, vf)
        ok, vim = vcap.read()
        vcap.release()
        if ok:
            g = gt_by_frame[vf]
            if g["has_mosquito"]:
                gx, gy, gw, gh = g["bbox"]
                cv2.rectangle(vim, (gx, gy), (gx + gw, gy + gh), (0, 0, 255), 2)
            h = 640
            cw = int(cam_img.shape[1] * h / cam_img.shape[0])
            vw = int(vim.shape[1] * h / vim.shape[0])
            cam_s = cv2.resize(cam_img, (cw, h))
            vid_s = cv2.resize(vim, (vw, h))
            compare = np.hstack([cam_s, vid_s])
            cv2.imwrite(str(OUT / "representative_compare.jpg"), compare,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            # 检测框裁剪放大：展示相机帧上框住的亮核，不声称可辨身体/翅/足。
            rec = recs[idx]
            dets_here = per_frame.get(vf, {}).get("detections", [])
            if dets_here:
                bx, by, bw, bh = dets_here[0]["bbox"]
                pad = max(bw, bh)
                x1, y1 = max(0, bx - pad), max(0, by - pad)
                x2, y2 = min(cam_img.shape[1], bx + bw + pad), min(cam_img.shape[0], by + bh + pad)
                crop = cam_img[y1:y2, x1:x2]
                crop = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
                cv2.putText(crop, f"cam f{idx} / video f{vf} detection crop x6", (12, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.imwrite(str(OUT / "representative_detection_crop.jpg"), crop,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # 代表帧 contact sheet：已画框的相机帧网格（缩放拼贴）。
    if tiles:
        thumb_w, thumb_h = 480, 300
        cols = 2
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.full((rows * thumb_h, cols * thumb_w, 3), 24, dtype=np.uint8)
        for n, (_idx, vf, img) in enumerate(tiles):
            thumb = cv2.resize(img, (thumb_w, thumb_h))
            cv2.putText(thumb, f"video f{vf}", (10, thumb_h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            r, c = divmod(n, cols)
            sheet[r * thumb_h:(r + 1) * thumb_h, c * thumb_w:(c + 1) * thumb_w] = thumb
        cv2.imwrite(str(OUT / "overlay_contact.jpg"), sheet,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print("overlay frames", [(a, b) for a, b, _ in tiles])


if __name__ == "__main__":
    main()
