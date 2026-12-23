# -*- coding: utf-8 -*-
"""2026-12-23 光路几何与零级中心低风险诊断采集脚本（仅诊断，不判据、不翻案）。

目的：为三项待解释现象提供可证伪的少量上机判别量：
1. 零级CCD中心位移：两帧平场（0.025ms）给出零级质心/峰值/扣背景能量的重复性；
2. 平场峰值与扣背景能量变化：同曝光双帧与历史基准并列，记录零级盘/全帧能量比与FWHM；
3. 新掩膜实显bbox铺满面板：单帧新掩膜实显，输出零级晕圈阈值bbox、核心位置、
   软件窗坐标映射诊断量（零级中心与软件窗/目标框的相对位置及能量占比）。

纪律（对齐 onsite_retest_20261223.py）：
* **单 bench 锁**：``DeviceLock.default("bench")`` take→全程持有→finally 复核释放；
  仓库根 ``bench.lock`` 哨兵只读不删；dry-run 不取锁、不导入设备栈、不开设备。
* **曝光先读回**：每帧先读当前曝光，再 ``_set_exposure`` 并读回比对（1% 或 1e-4 ms 容差）。
* **饱和即停**：任何帧 ``saturated_px > 0`` 立刻抛出，不继续采集。
* **独立输出**：每次运行独立 ``--out`` 目录；非 dry-run 已存在且非空即拒绝复用。
* **只诊断不判 GO**：不写任何冻结判据结论，不改写冻结资产，不占 DM，不跑冻结三指标整形扫描。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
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
ZERO_DISC_RADIUS_PX = 40.0
ZERO_EXCLUSION_RADIUS_PX = 60.0
FWHM_CROP_HALF = 90
FLAT_EXPOSURE_MS = 0.025
MASK_EXPOSURE_MS = 2.0  # full2 dt_sweep 2.00ms 实测零饱和，仅作诊断单帧
SETTLE_S = 0.5
TARGET_CENTRE_XY = (1654.8, 1107.1)
TARGET_SIDE_PX = 600.0
SOFTWARE_WINDOW = {"x_min": 1254.8, "x_max": 2054.8, "y_min": 707.1, "y_max": 1507.1}
DEFAULT_MASK_PLATE = ROOT / "data/debug/onsite_prereq_20261223_mask_redesign_v1/plates/dt_pinn/gray993.npy"
DEFAULT_OUT = ROOT / "data/debug/onsite_geometry_diag_20261223_dryrun"


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _noise_stats(frame: np.ndarray) -> tuple[float, float]:
    bg = float(np.median(frame))
    sigma = float(1.4826 * np.median(np.abs(frame - bg)))
    return bg, sigma


def _fwhm_axis(profile: np.ndarray) -> float:
    p = np.asarray(profile, dtype=np.float64)
    peak = float(p.max())
    if peak <= 0:
        return float("nan")
    idx = np.flatnonzero(p >= peak / 2.0)
    return float(idx[-1] - idx[0] + 1) if len(idx) else float("nan")


def _frame_diagnostics(frame: np.ndarray, zero_center: tuple[float, float] | None = None) -> dict[str, Any]:
    """零级质心/峰值/扣背景能量/零级盘占比/FWHM；供平场与掩膜帧共用。"""
    a = np.asarray(frame, dtype=np.float64)
    h, w = a.shape
    yy, xx = np.mgrid[:h, :w]
    peak = float(a.max())
    pky, pkx = np.unravel_index(int(a.argmax()), a.shape)
    r2_peak = (xx - pkx) ** 2 + (yy - pky) ** 2
    far = r2_peak > 400.0 ** 2
    bg = float(a[far].mean()) if far.any() else float(a.min())
    bg_med, bg_sigma = _noise_stats(a)
    exc = a - bg
    net_full = float(exc.sum())
    net_disc = float(exc[r2_peak <= ZERO_DISC_RADIUS_PX ** 2].sum())

    if zero_center is None:
        zero_center = (float(pkx), float(pky))
    r2_zero = (xx - zero_center[0]) ** 2 + (yy - zero_center[1]) ** 2
    zm = r2_zero <= ZERO_DISC_RADIUS_PX ** 2
    w_pos = np.clip(exc, 0.0, None)
    w_disc = w_pos * zm
    ws = float(w_disc.sum())
    centroid_xy = (
        [float((w_disc * xx).sum() / ws), float((w_disc * yy).sum() / ws)]
        if ws > 0 else [float("nan"), float("nan")]
    )
    x0, x1 = max(0, pkx - FWHM_CROP_HALF), min(w, pkx + FWHM_CROP_HALF + 1)
    y0, y1 = max(0, pky - FWHM_CROP_HALF), min(h, pky + FWHM_CROP_HALF + 1)
    crop = np.clip(exc[y0:y1, x0:x1], 0.0, None)
    return {
        "peak": peak,
        "peak_xy": [int(pkx), int(pky)],
        "centroid_xy": centroid_xy,
        "bg_mean_far": bg,
        "bg_median": bg_med,
        "bg_sigma": bg_sigma,
        "saturated_px": int(np.count_nonzero(a >= SATURATION_GUARD)),
        "net_energy_full": net_full,
        "net_energy_zero_disc": net_disc,
        "zero_disc_over_full": net_disc / net_full if net_full else float("nan"),
        "fwhm_x": _fwhm_axis(crop.sum(axis=0)),
        "fwhm_y": _fwhm_axis(crop.sum(axis=1)),
    }


def _mask_diagnostics(frame: np.ndarray, zero_center: tuple[float, float]) -> dict[str, Any]:
    """新掩膜实显诊断：阈值bbox、核心位置、软件窗坐标映射与能量占比。"""
    a = np.asarray(frame, dtype=np.float64)
    h, w = a.shape
    yy, xx = np.mgrid[:h, :w]
    bg_med, bg_sigma = _noise_stats(a)
    thr = bg_med + max(NOISE_K * bg_sigma, 30.0)
    r2_zero = (xx - zero_center[0]) ** 2 + (yy - zero_center[1]) ** 2
    zero_mask = r2_zero <= ZERO_EXCLUSION_RADIUS_PX ** 2
    mask = (a > thr) & (~zero_mask)
    n = int(mask.sum())
    bg = float(a[r2_zero > 400.0 ** 2].mean())
    w_pos = np.clip(a - bg, 0.0, None)
    total_offzero = float(w_pos[~zero_mask].sum())

    sw = SOFTWARE_WINDOW
    in_sw = (xx >= sw["x_min"]) & (xx <= sw["x_max"]) & (yy >= sw["y_min"]) & (yy <= sw["y_max"])
    tx0, tx1 = TARGET_CENTRE_XY[0] - TARGET_SIDE_PX / 2, TARGET_CENTRE_XY[0] + TARGET_SIDE_PX / 2
    ty0, ty1 = TARGET_CENTRE_XY[1] - TARGET_SIDE_PX / 2, TARGET_CENTRE_XY[1] + TARGET_SIDE_PX / 2
    in_tb = (xx >= tx0) & (xx <= tx1) & (yy >= ty0) & (yy <= ty1)
    zero_disc = r2_zero <= ZERO_DISC_RADIUS_PX ** 2

    dx = TARGET_CENTRE_XY[0] - zero_center[0]
    dy = TARGET_CENTRE_XY[1] - zero_center[1]
    dist = float(np.hypot(dx, dy))
    win_to_zero_edge = {
        "x_min": float(zero_center[0] - sw["x_min"]),
        "x_max": float(sw["x_max"] - zero_center[0]),
        "y_min": float(zero_center[1] - sw["y_min"]),
        "y_max": float(sw["y_max"] - zero_center[1]),
    }
    zero_overlaps_sw = bool(
        zero_center[0] + ZERO_DISC_RADIUS_PX >= sw["x_min"]
        and zero_center[0] - ZERO_DISC_RADIUS_PX <= sw["x_max"]
        and zero_center[1] + ZERO_DISC_RADIUS_PX >= sw["y_min"]
        and zero_center[1] - ZERO_DISC_RADIUS_PX <= sw["y_max"]
    )
    zero_overlaps_tb = bool(
        zero_center[0] + ZERO_DISC_RADIUS_PX >= tx0
        and zero_center[0] - ZERO_DISC_RADIUS_PX <= tx1
        and zero_center[1] + ZERO_DISC_RADIUS_PX >= ty0
        and zero_center[1] - ZERO_DISC_RADIUS_PX <= ty1
    )

    result: dict[str, Any] = {
        "threshold": thr,
        "target_pixels": n,
        "bg_median": bg_med,
        "bg_sigma": bg_sigma,
        "zero_center_used": [float(zero_center[0]), float(zero_center[1])],
        "zero_disc_net_energy": float(w_pos[zero_disc].sum()),
        "offzero_net_energy": total_offzero,
        "offzero_energy_fraction_in_software_window": float(w_pos[~zero_mask & in_sw].sum() / total_offzero) if total_offzero else None,
        "offzero_energy_fraction_in_target_box": float(w_pos[~zero_mask & in_tb].sum() / total_offzero) if total_offzero else None,
        "mapping": {
            "software_window": sw,
            "target_centre_xy": list(TARGET_CENTRE_XY),
            "target_bounds": {"x_min": tx0, "x_max": tx1, "y_min": ty0, "y_max": ty1},
            "target_centre_minus_zero_xy": [dx, dy],
            "target_centre_to_zero_distance_px": dist,
            "zero_centre_to_window_edges_px": win_to_zero_edge,
            "zero_centre_inside_software_window": bool(
                sw["x_min"] <= zero_center[0] <= sw["x_max"] and sw["y_min"] <= zero_center[1] <= sw["y_max"]
            ),
            "zero_disc_overlaps_software_window": zero_overlaps_sw,
            "zero_disc_overlaps_target_box": zero_overlaps_tb,
            "zero_disc_overlap_with_window_fraction": float(
                (zero_disc & in_sw).sum() / max(1, zero_disc.sum())
            ),
        },
    }
    if n == 0:
        result.update({"bbox_xyxy": None, "centroid_xy": None, "target_peak": None, "discernible": False})
        return result

    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    wts = w_pos[mask]
    wsum = float(wts.sum())
    cx = float((xs * wts).sum() / wsum) if wsum > 0 else float(xs.mean())
    cy = float((ys * wts).sum() / wsum) if wsum > 0 else float(ys.mean())
    crop = np.clip(a[y0:y1 + 1, x0:x1 + 1] - bg, 0.0, None)
    result.update({
        "bbox_xyxy": [x0, y0, x1, y1],
        "bbox_width_px": x1 - x0 + 1,
        "bbox_height_px": y1 - y0 + 1,
        "centroid_xy": [cx, cy],
        "target_peak": float(a[mask].max()),
        "bbox_fwhm_x": _fwhm_axis(crop.sum(axis=0)),
        "bbox_fwhm_y": _fwhm_axis(crop.sum(axis=1)),
        "bbox_in_software_window": bool(
            x0 >= sw["x_min"] and x1 <= sw["x_max"] and y0 >= sw["y_min"] and y1 <= sw["y_max"]
        ),
        "target_pixels_outside_window": int((mask & (~in_sw)).sum()),
        "discernible": n > 500,
    })
    return result


def _validate_out_dir(out: Path, dry_run: bool) -> None:
    if dry_run:
        return
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"输出目录已存在且非空，拒绝复用: {out}")


def _load_mask_plate(path: Path) -> np.ndarray:
    if not path.is_file():
        raise RuntimeError(f"新掩膜灰度盘不存在: {path}")
    gray = np.load(path)
    if gray.shape != (PANEL_H, PANEL_W):
        raise RuntimeError(f"新掩膜灰度盘尺寸不符: {gray.shape}")
    return np.ascontiguousarray(gray.astype(np.uint16))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="2026-12-23 光路几何与零级中心低风险诊断采集")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true", help="仅预演配置与输出路径，不取锁、不开设备")
    parser.add_argument("--flat-exposure-ms", type=float, default=FLAT_EXPOSURE_MS)
    parser.add_argument("--mask-exposure-ms", type=float, default=MASK_EXPOSURE_MS)
    parser.add_argument("--settle-s", type=float, default=SETTLE_S)
    parser.add_argument("--mask-plate", type=Path, default=DEFAULT_MASK_PLATE)
    args = parser.parse_args(argv)

    _validate_out_dir(args.out, args.dry_run)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "schema": "onsite-geometry-diag/20261223-v1",
        "diagnostic_only": True,
        "freeze_criteria_untouched": True,
        "criterion_verdicts_written": False,
        "started_utc": _utc(),
        "git_head": baseline._git_head(),
        "status": "dry_run" if args.dry_run else "running",
        "parameters": {
            "panel_hw": [PANEL_H, PANEL_W],
            "full_scale": FULL_SCALE,
            "saturation_guard": SATURATION_GUARD,
            "noise_k": NOISE_K,
            "zero_disc_radius_px": ZERO_DISC_RADIUS_PX,
            "zero_exclusion_radius_px": ZERO_EXCLUSION_RADIUS_PX,
            "flat_exposure_ms": args.flat_exposure_ms,
            "mask_exposure_ms": args.mask_exposure_ms,
            "settle_s": args.settle_s,
            "mask_plate": str(args.mask_plate),
            "mask_plate_sha256": None,
            "frames": ["flat_ref_0", "flat_ref_1", "mask_frame"],
        },
    }
    if args.dry_run:
        if args.mask_plate.is_file():
            record["parameters"]["mask_plate_sha256"] = _sha256(args.mask_plate)
        baseline._atomic_json(out / "record.json", record)
        print(json.dumps({
            "dry_run": True,
            "lock_free": True,
            "device_opened": False,
            "out": str(out),
            "frames": record["parameters"]["frames"],
            "flat_exposure_ms": args.flat_exposure_ms,
            "mask_exposure_ms": args.mask_exposure_ms,
            "mask_plate_sha256": record["parameters"]["mask_plate_sha256"],
        }, ensure_ascii=False))
        return 0

    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.transfer.hardware import opened_device

    gray_flat = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    gray_mask = _load_mask_plate(args.mask_plate)
    record["parameters"]["mask_plate_sha256"] = _sha256(args.mask_plate)

    lock = DeviceLock.default("bench")
    if Path("bench.lock").exists() or lock.is_locked():
        raise RuntimeError("仓库哨兵或台架锁已占用，终止")
    lock_free: bool | None = None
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
                    "ccd_bit_depth": cam.bit_depth,
                }
                if record["devices"]["slm_serial"] != "22030108":
                    raise RuntimeError("SLM 驱动板序列号不符")
                if record["devices"]["wavelength_nm_and_two_pi_gray"] != [1064, 993]:
                    raise RuntimeError("SLM 波长或 2π 灰阶不符")

                def grab(label: str, gray: np.ndarray, exposure_ms: float) -> dict[str, Any]:
                    """下发灰度→稳定→曝光先读回再设→采帧；饱和即停；逐帧原子写 record。"""
                    np.save(out / f"{label}_gray.npy", gray)
                    slm.display_data(gray)
                    time.sleep(args.settle_s)
                    readback_before = float(cam.get_exposure_time_ms())
                    actual = baseline._set_exposure(cam, exposure_ms)
                    if abs(actual - exposure_ms) > max(1e-4, 0.01 * exposure_ms):
                        raise RuntimeError(f"曝光读回不符: 请求 {exposure_ms} 实读 {actual}")
                    frame = baseline._read_frame(cam).astype(np.float64)
                    np.save(out / f"{label}.npy", frame)
                    diag = _frame_diagnostics(frame)
                    diag.update({
                        "label": label,
                        "exposure_readback_before_ms": readback_before,
                        "exposure_readback_after_ms": actual,
                    })
                    if diag["saturated_px"] > 0:
                        raise RuntimeError(f"{label} 饱和 {diag['saturated_px']}px，立即终止")
                    record.setdefault("frames_data", []).append(diag)
                    baseline._atomic_json(out / "record.json", record)
                    return diag

                flat0 = grab("flat_ref_0", gray_flat, args.flat_exposure_ms)
                flat1 = grab("flat_ref_1", gray_flat, args.flat_exposure_ms)
                zc = (
                    0.5 * (flat0["centroid_xy"][0] + flat1["centroid_xy"][0]),
                    0.5 * (flat0["centroid_xy"][1] + flat1["centroid_xy"][1]),
                )
                record["flat_repeatability"] = {
                    "zero_center_mean_xy": [zc[0], zc[1]],
                    "centroid_displacement_px": float(np.hypot(
                        flat1["centroid_xy"][0] - flat0["centroid_xy"][0],
                        flat1["centroid_xy"][1] - flat0["centroid_xy"][1],
                    )),
                    "peak_delta": flat1["peak"] - flat0["peak"],
                    "net_energy_full_ratio": flat1["net_energy_full"] / flat0["net_energy_full"]
                    if flat0["net_energy_full"] else None,
                }
                mask = grab("mask_frame", gray_mask, args.mask_exposure_ms)
                record["mask_diagnostics"] = _mask_diagnostics(np.load(out / "mask_frame.npy"), zc)
                record["status"] = "complete"
                record["finished_utc"] = _utc()
    except Exception as exc:
        record["status"] = "error"
        record["error"] = str(exc)
        record["finished_utc"] = _utc()
        raise
    finally:
        try:
            lock_free = (not Path("bench.lock").exists()) and (not lock.is_locked())
        except Exception:
            lock_free = None
        record["lock_free"] = lock_free
        baseline._atomic_json(out / "record.json", record)
        baseline._atomic_json(out / "summary.json", {
            "status": record.get("status"),
            "error": record.get("error"),
            "lock_free": lock_free,
            "flat_repeatability": record.get("flat_repeatability"),
            "mask_diagnostics": record.get("mask_diagnostics"),
        })
    print(json.dumps({
        "status": record.get("status"),
        "lock_free": lock_free,
        "zero_center_mean_xy": record.get("flat_repeatability", {}).get("zero_center_mean_xy"),
        "mask_bbox_xyxy": record.get("mask_diagnostics", {}).get("bbox_xyxy"),
        "out": str(out),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
