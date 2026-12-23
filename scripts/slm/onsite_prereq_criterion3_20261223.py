"""2026-12-23 真实光路判据3：600px 目标实显（DT / 星形）+ 平场 FWHM + 软件窗完整性 + 最小笔画诊断。

设计要点（对齐用户本轮指示与 issue269 §4 第 65 行）：
- gray993.npy 直接下发，不经 _phase_to_gray（np.mod(phase,2pi) 会把 993 变 0）。
- 不加倾斜：目标与零级在 CCD 上分离约 420.8px（冻结几何），靠位置分离即可。
- 平场（零相位）先测零级中心与 FWHM；目标帧在软件窗内找目标区并读出核心位置、FWHM、
  800px 软件窗内完整性；最小笔画只作分列诊断，不改判据文本。
- 阈值在采集前固定；所有原始帧与下发灰度写入 data/debug/ 独立目录。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.slm import target_phase_inversion_bench_capture_20261211 as baseline

PANEL_H, PANEL_W = 1200, 1920
FULL_SCALE = 4095
SATURATION_GUARD = 4015
NOISE_K = 10
REPEATS = 5
FLAT_EXPOSURE_MS = 0.025
SETTLE_S = 0.5
ZERO_ORDER_RADIUS_PX = 40.0
TARGET_EXCLUSION_RADIUS_PX = 60.0
MIN_FEATURE_FWHM_MULTIPLE = 2.0
# 冻结几何（comparison_plan.json，CCD 坐标）
TARGET_CENTRE_XY = (1654.8, 1107.1)
TARGET_SIDE_PX = 600.0
SOFTWARE_WINDOW = {"x_min": 1254.8, "x_max": 2054.8, "y_min": 707.1, "y_max": 1507.1}
TARGET_BOUNDS = {"x_min": 1354.8, "x_max": 1954.8, "y_min": 807.1, "y_max": 1407.1}
EXPOSURE_SWEEP_MS = (0.15, 0.25, 0.4, 0.6, 0.9, 1.2, 1.6, 2.0)
TARGET_WINDOW_PEAK_MIN = 2000
TARGET_WINDOW_PEAK_MAX = 3600

PLATE_ROOT = ROOT / "data/debug/pinn_onsite_adapter_20261220"


def _utc() -> str:
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fwhm_1d(profile: np.ndarray) -> dict[str, Any] | None:
    profile = np.asarray(profile, dtype=np.float64)
    peak = float(profile.max())
    if peak <= 0:
        return None
    half = peak / 2.0
    ipk = int(np.argmax(profile))
    left = None
    for i in range(ipk, 0, -1):
        if profile[i - 1] < half <= profile[i]:
            t = (half - profile[i - 1]) / (profile[i] - profile[i - 1])
            left = (i - 1) + float(t)
            break
    right = None
    for i in range(ipk, len(profile) - 1):
        if profile[i] >= half > profile[i + 1]:
            t = (profile[i] - half) / (profile[i] - profile[i + 1])
            right = i + float(t)
            break
    if left is None or right is None:
        return None
    return {"fwhm_px": right - left, "peak": peak, "half": half, "left": left, "right": right}


def _noise_stats(frame: np.ndarray) -> tuple[float, float]:
    corner = frame[:200, :200].astype(np.float64)
    return float(np.median(corner)), float(corner.std())


def _flat_metrics(frame: np.ndarray) -> dict[str, Any]:
    bg, sigma = _noise_stats(frame)
    peak_xy = np.unravel_index(int(np.argmax(frame)), frame.shape)
    cy, cx = int(peak_xy[0]), int(peak_xy[1])
    r = 90
    y0, y1 = max(0, cy - r), min(frame.shape[0], cy + r)
    x0, x1 = max(0, cx - r), min(frame.shape[1], cx + r)
    crop = frame[y0:y1, x0:x1].astype(np.float64) - bg
    crop = np.clip(crop, 0, None)
    px = crop.sum(axis=0)
    py = crop.sum(axis=1)
    fx = _fwhm_1d(px)
    fy = _fwhm_1d(py)
    return {
        "bg_median": bg,
        "bg_sigma": sigma,
        "zero_order_peak_xy": [cx, cy],
        "zero_order_peak": int(frame[cy, cx]),
        "fwhm_x_px": None if fx is None else fx["fwhm_px"],
        "fwhm_y_px": None if fy is None else fy["fwhm_px"],
        "fwhm_x_detail": fx,
        "fwhm_y_detail": fy,
    }


def _target_metrics(frame: np.ndarray, zero_center: tuple[float, float]) -> dict[str, Any]:
    bg, sigma = _noise_stats(frame)
    thr = bg + max(NOISE_K * sigma, 30.0)
    h, w = frame.shape
    yy, xx = np.mgrid[:h, :w]
    zero_mask = (xx - zero_center[0]) ** 2 + (yy - zero_center[1]) ** 2 <= TARGET_EXCLUSION_RADIUS_PX ** 2
    mask = (frame > thr) & (~zero_mask)
    n = int(mask.sum())
    if n == 0:
        return {
            "bg_median": bg,
            "bg_sigma": sigma,
            "threshold": thr,
            "target_pixels": 0,
            "discernible": False,
        }
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    wts = frame[mask].astype(np.float64) - bg
    wsum = float(wts.sum())
    cx = float((xs * wts).sum() / wsum) if wsum > 0 else float(xs.mean())
    cy = float((ys * wts).sum() / wsum) if wsum > 0 else float(ys.mean())
    # 目标框内剖面 FWHM
    crop = frame[y0 : y1 + 1, x0 : x1 + 1].astype(np.float64) - bg
    crop = np.clip(crop, 0, None)
    # 去掉零级盘影响
    cyy, cxx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    z = (cxx - zero_center[0]) ** 2 + (cyy - zero_center[1]) ** 2 <= TARGET_EXCLUSION_RADIUS_PX ** 2
    crop[z] = 0.0
    px = crop.sum(axis=0)
    py = crop.sum(axis=1)
    fx = _fwhm_1d(px)
    fy = _fwhm_1d(py)
    # 软件窗完整性
    in_window = (xs >= SOFTWARE_WINDOW["x_min"]) & (xs <= SOFTWARE_WINDOW["x_max"]) & (
        ys >= SOFTWARE_WINDOW["y_min"]
    ) & (ys <= SOFTWARE_WINDOW["y_max"])
    outside_px = int((~in_window).sum())
    bbox_in_window = (
        x0 >= SOFTWARE_WINDOW["x_min"]
        and x1 <= SOFTWARE_WINDOW["x_max"]
        and y0 >= SOFTWARE_WINDOW["y_min"]
        and y1 <= SOFTWARE_WINDOW["y_max"]
    )
    return {
        "bg_median": bg,
        "bg_sigma": sigma,
        "threshold": thr,
        "target_pixels": n,
        "target_peak": int(frame[mask].max()),
        "discernible": True,
        "centroid_xy": [cx, cy],
        "bbox_xyxy": [x0, y0, x1, y1],
        "bbox_width_px": x1 - x0 + 1,
        "bbox_height_px": y1 - y0 + 1,
        "fwhm_x_px": None if fx is None else fx["fwhm_px"],
        "fwhm_y_px": None if fy is None else fy["fwhm_px"],
        "fwhm_x_detail": fx,
        "fwhm_y_detail": fy,
        "bbox_in_software_window": bool(bbox_in_window),
        "target_pixels_outside_window": outside_px,
        "margin_to_window_px": {
            "left": x0 - SOFTWARE_WINDOW["x_min"],
            "right": SOFTWARE_WINDOW["x_max"] - x1,
            "top": y0 - SOFTWARE_WINDOW["y_min"],
            "bottom": SOFTWARE_WINDOW["y_max"] - y1,
        },
    }


def _min_stroke_diagnostic(mask_path: Path) -> dict[str, Any]:
    from scipy import ndimage

    m = np.load(mask_path).astype(bool)
    edt = ndimage.distance_transform_edt(m)
    thick = 2.0 * edt[m]
    if thick.size == 0:
        return {"mask": str(mask_path), "foreground_pixels": 0}
    p05 = float(np.percentile(thick, 5))
    p50 = float(np.percentile(thick, 50))
    # 前景连通 run 的最小 x/y 宽度
    def _min_run(mask2d: np.ndarray, axis: int) -> int:
        arr = mask2d if axis == 1 else mask2d.T
        best = 10**9
        for row in arr:
            idx = np.nonzero(row)[0]
            if idx.size == 0:
                continue
            splits = np.where(np.diff(idx) > 1)[0]
            starts = np.r_[0, splits + 1]
            ends = np.r_[splits, idx.size - 1]
            for s, e in zip(starts, ends):
                run = idx[e] - idx[s] + 1
                if run < best:
                    best = run
        return int(best)

    return {
        "mask": str(mask_path),
        "foreground_pixels": int(m.sum()),
        "p05_thick_px": p05,
        "p50_thick_px": p50,
        "min_fg_run_x_px": _min_run(m, 1),
        "min_fg_run_y_px": _min_run(m, 0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.transfer.hardware import opened_device

    plan = json.loads((PLATE_ROOT / "comparison_plan.json").read_text(encoding="utf8"))
    plates = {}
    for key, target_name in (("dt_pinn", "dt"), ("star_pinn", "star")):
        gray_path = Path(plan["plates"][key]["gray_path"])
        sha = _sha256(gray_path)
        if sha != plan["plates"][key]["gray_sha256"]:
            raise RuntimeError(f"{key} gray993 SHA 校验失败")
        gray = np.load(gray_path)
        if gray.shape != (PANEL_H, PANEL_W):
            raise RuntimeError(f"{key} gray993 形状异常: {gray.shape}")
        plates[target_name] = {"key": key, "path": gray_path, "sha256": sha, "gray": gray}
    targets_manifest = json.loads((PLATE_ROOT / "targets/manifest.json").read_text(encoding="utf8"))

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "schema": "onsite_prereq_criterion3/1",
        "direction": "real-optical-path-onsite",
        "started_utc": _utc(),
        "operator": os.environ.get("USERNAME", "unknown"),
        "script_sha256": _sha256(Path(__file__)),
        "prefixed_thresholds": {
            "full_scale": FULL_SCALE,
            "saturation_guard": SATURATION_GUARD,
            "noise_k": NOISE_K,
            "repeats": REPEATS,
            "flat_exposure_ms": FLAT_EXPOSURE_MS,
            "min_feature_fwhm_multiple": MIN_FEATURE_FWHM_MULTIPLE,
            "target_side_px": TARGET_SIDE_PX,
            "software_window": SOFTWARE_WINDOW,
            "target_window_peak_min": TARGET_WINDOW_PEAK_MIN,
            "target_window_peak_max": TARGET_WINDOW_PEAK_MAX,
        },
        "plates": {k: {"path": str(v["path"]), "sha256": v["sha256"]} for k, v in plates.items()},
        "frames": [],
        "status": "dry_run" if args.dry_run else "running",
    }
    if args.dry_run:
        baseline._atomic_json(out / "record.json", record)
        print(json.dumps({"dry_run": True, "lock_free": True, "plates_ok": True}, ensure_ascii=False))
        return 0

    lock = DeviceLock.default("bench")
    if Path("bench.lock").exists() or lock.is_locked():
        raise RuntimeError("仓库哨兵或台架锁已占用，终止")

    try:
        with lock:
            if Path("bench.lock").exists():
                raise RuntimeError("仓库哨兵已占用，终止")
            with (
                opened_device(
                    create_camera("daheng", 0, exposure_time_ms=0.020, bit_depth=12),
                    attempts=3,
                    delay_seconds=1.0,
                ) as cam,
                opened_device(
                    Santec(slm_number=1, wavelength=1064, video_mode=0),
                    attempts=2,
                    delay_seconds=2.0,
                ) as slm,
            ):
                time.sleep(2.0)
                slm.require_drive_board()
                record["devices"] = {
                    "slm_serial": slm.get_serial_number(),
                    "wavelength_nm_and_two_pi_gray": list(map(int, slm.get_wavelength_info())),
                    "ccd_serial": cam.serial_number,
                    "ccd_shape": list(baseline.CCD_SHAPE),
                }
                if record["devices"]["slm_serial"] != "22030108":
                    raise RuntimeError("SLM 驱动板序列号不符")
                if record["devices"]["wavelength_nm_and_two_pi_gray"] != [1064, 993]:
                    raise RuntimeError("SLM 波长或 2π 灰阶不符")

                def set_exposure(ms: float) -> float:
                    actual = baseline._set_exposure(cam, ms)
                    if abs(actual - ms) > max(1e-4, 0.01 * ms):
                        raise RuntimeError(f"曝光读回不符: 请求 {ms} 实读 {actual}")
                    return float(actual)

                def capture(label: str, gray: np.ndarray, exposure_ms: float) -> np.ndarray:
                    np.save(out / f"{label}_gray.npy", gray)
                    slm.display_data(gray)
                    time.sleep(SETTLE_S)
                    set_exposure(exposure_ms)
                    frame = baseline._read_frame(cam).astype(np.float64)
                    np.save(out / f"{label}.npy", frame)
                    return frame

                # 1) 平场（零相位）
                zero_gray = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
                flat = capture("flat_ref", zero_gray, FLAT_EXPOSURE_MS)
                flat_metrics = _flat_metrics(flat)
                record["flat"] = flat_metrics
                zero_center = tuple(flat_metrics["zero_order_peak_xy"])
                record["zero_order_center_xy"] = list(zero_center)

                # 2) 目标曝光档扫描（DT）
                dt_gray = plates["dt"]["gray"].astype(np.uint16)
                sweep = []
                chosen_ms = None
                for ms in EXPOSURE_SWEEP_MS:
                    frame = capture(f"dt_sweep_{ms:.2f}ms", dt_gray, ms)
                    peak = int(frame.max())
                    sat = int((frame >= SATURATION_GUARD).sum())
                    tm = _target_metrics(frame, zero_center)
                    tp = tm.get("target_peak")
                    sweep.append({
                        "exposure_ms": ms,
                        "overall_peak": peak,
                        "saturated_px": sat,
                        "target_peak": tp,
                        "target_pixels": tm.get("target_pixels"),
                        "centroid_xy": tm.get("centroid_xy"),
                        "bbox_xyxy": tm.get("bbox_xyxy"),
                        "discernible": tm.get("discernible"),
                    })
                    if sat == 0 and tp is not None and TARGET_WINDOW_PEAK_MIN <= tp <= TARGET_WINDOW_PEAK_MAX:
                        chosen_ms = ms
                        break
                    if sat == 0 and tp is not None and tp > TARGET_WINDOW_PEAK_MAX:
                        # 越过窗口上限：取扫描中最后一个 <= 上限的无饱和档
                        below = [s for s in sweep if s["saturated_px"] == 0 and s["target_peak"] is not None and s["target_peak"] <= TARGET_WINDOW_PEAK_MAX]
                        chosen_ms = below[-1]["exposure_ms"] if below else ms
                        break
                if chosen_ms is None:
                    ok = [s for s in sweep if s["saturated_px"] == 0]
                    if ok:
                        chosen_ms = ok[-1]["exposure_ms"]
                record["exposure_sweep"] = sweep
                record["chosen_target_exposure_ms"] = chosen_ms
                if chosen_ms is None:
                    raise RuntimeError("未找到无饱和目标曝光档")

                # 3) DT / 星形各 5 次重复
                results: dict[str, Any] = {}
                for shape in ("dt", "star"):
                    gray = plates[shape]["gray"].astype(np.uint16)
                    reps = []
                    for r in range(REPEATS):
                        frame = capture(f"{shape}_r{r}", gray, chosen_ms)
                        peak = int(frame.max())
                        sat = int((frame >= SATURATION_GUARD).sum())
                        tm = _target_metrics(frame, zero_center)
                        tm["peak"] = peak
                        tm["saturated_px"] = sat
                        reps.append(tm)
                    results[shape] = reps
                    record["frames"].append({"shape": shape, "repeats": len(reps)})
                record["target_results"] = results

                # 4) 最小笔画诊断（离线，不改判据文本）
                diag = {}
                for shape in ("dt", "star"):
                    mask_file = targets_manifest["targets"][shape]["file"]
                    diag[shape] = _min_stroke_diagnostic(PLATE_ROOT / "targets" / mask_file)
                record["min_stroke_diagnostic"] = diag

                # 5) 判据3 判定（按 600px 外框口径；最小笔画仅分列）
                flat_fwhm_x = flat_metrics["fwhm_x_px"]
                flat_fwhm_y = flat_metrics["fwhm_y_px"]
                two_fwhm_x = None if flat_fwhm_x is None else MIN_FEATURE_FWHM_MULTIPLE * flat_fwhm_x
                two_fwhm_y = None if flat_fwhm_y is None else MIN_FEATURE_FWHM_MULTIPLE * flat_fwhm_y
                verdicts = {}
                for shape in ("dt", "star"):
                    reps = results[shape]
                    discs = [r for r in reps if r.get("discernible")]
                    complete = [r for r in reps if r.get("bbox_in_software_window")]
                    box_ok = (
                        two_fwhm_x is not None
                        and two_fwhm_y is not None
                        and TARGET_SIDE_PX >= max(two_fwhm_x, two_fwhm_y)
                    )
                    verdicts[shape] = {
                        "discernible_repeats": len(discs),
                        "complete_in_window_repeats": len(complete),
                        "outer_box_ge_2fwhm": bool(box_ok),
                        "outer_box_multiple_of_fwhm_x": (
                            None if flat_fwhm_x is None else TARGET_SIDE_PX / flat_fwhm_x
                        ),
                        "outer_box_multiple_of_fwhm_y": (
                            None if flat_fwhm_y is None else TARGET_SIDE_PX / flat_fwhm_y
                        ),
                        "min_stroke_ge_2fwhm_diagnostic": {
                            "p05_thick_px": diag[shape]["p05_thick_px"],
                            "ge_2fwhm": bool(
                                two_fwhm_x is not None
                                and two_fwhm_y is not None
                                and diag[shape]["p05_thick_px"] >= max(two_fwhm_x, two_fwhm_y)
                            ),
                        },
                        "go_outer_box": bool(
                            len(discs) == REPEATS and len(complete) == REPEATS and box_ok
                        ),
                    }
                record["verdicts"] = verdicts
                record["criterion3_go"] = bool(
                    all(v["go_outer_box"] for v in verdicts.values())
                )
                record["status"] = "complete"
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["finished_utc"] = _utc()
        record["lock_free"] = not lock.is_locked()
        baseline._atomic_json(out / "record.json", record)
        baseline._atomic_json(out / "summary.json", {
            "status": record.get("status"),
            "error": record.get("error"),
            "flat": record.get("flat"),
            "chosen_target_exposure_ms": record.get("chosen_target_exposure_ms"),
            "verdicts": record.get("verdicts"),
            "min_stroke_diagnostic": record.get("min_stroke_diagnostic"),
            "criterion3_go": record.get("criterion3_go"),
            "lock_free": record.get("lock_free"),
        })
    print(json.dumps({
        "status": record.get("status"),
        "chosen_target_exposure_ms": record.get("chosen_target_exposure_ms"),
        "criterion3_go": record.get("criterion3_go"),
        "verdicts": record.get("verdicts"),
        "lock_free": record.get("lock_free"),
    }, ensure_ascii=False, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
