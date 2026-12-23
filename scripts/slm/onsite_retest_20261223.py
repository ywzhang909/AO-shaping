# -*- coding: utf-8 -*-
"""2026-12-23 判据1重标定 + 判据3/4复测合并脚本（mask_redesign 候选 + 双基准并列）。

复用与纪律（对齐 onsite_prereq_exposure_pupil_20261222 / criterion3/4_20261223）：
* **单 bench 锁**：``DeviceLock.default("bench")`` take→全程持有→finally 复核释放；
  仓库根 ``bench.lock`` 哨兵只读不删；dry-run 不取锁不开设备。
* **曝光读回校验**：每帧 ``_set_exposure`` 后比对请求值（1% 或 1e-4 ms 容差）。
* **饱和即停**：任何帧 ``saturated_px > 0`` 立刻 raise（fail-fast，保护器件）。
* **独立输出**：每次运行一个 ``--out`` 时间戳目录；原始帧、下发灰度、record.json、
  summary.json 全部写入该目录；**禁止复用旧会话目录**（目录存在且非空即拒绝）。
* **候选校验**：候选根（默认 data/debug/pinn_onsite_adapter_20261220）下
  comparison_plan.json 的 plates 各 gray_path/gray_sha256 必须全部校验通过。
* **双基准并列**：刀口半宽同时对比 12-16/12-21 归档剖面（同一 16/84% 口径）与
  **当日新基准**（--pupil-baseline 指向另一当日判据1 record.json，默认
  onsite_prereq_20261223_knifeA_0p025）。两口径分列，旧口径成立不因新基准翻案，
  判据1 仍要求两轴重复性 OK 且至少一个基准命中 10% 带。
* **判据4 门槛**：光瞳门控椭圆取自**当日重标定结果**（本次运行自采），但
  ``criterion4_go`` 仅在新基准成立（刀口判据1通过）时才可判 GO，否则
  ``criterion4_conditional = true``。
* **判据3 不可先裁窗证明完整**：软件窗完整性按冻结 800px 软件窗判定，
  目标 bbox 必须完整落在窗内；不允许用缩小软件窗的方式把不完整判成完整。
  本脚本不设任何“自适应窗”参数。
* 本脚本只产出记录与分列判定，**不自动宣告 GO**：``--declare-go`` 开关必须在
  命令行显式给出才会写 ``operator_declared_go`` 字段，且仅当三判据全为真。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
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
LINEAR_UPPER = int(0.88 * FULL_SCALE)
NOISE_K = 10
LINEAR_R2_MIN = 0.99
RADIUS_REL_DIFF_MAX = 0.10
# --- 判据1（重标定，复用 20261222 口径 + 增加跨会话重复） ---
KNIFE_STEPS = 64
KNIFE_REPEATS = 4  # 双轴 × 4 次重复（旧 2 次 → 4 次提重复性估计精度）
KNIFE_EXPOSURE_MS = 0.025
KNIFE_SETTLE_S = 0.5
# 12-16 与 12-21 归档剖面按 issue270 同一 16/84% 口径重算的半宽（旧基准）
ARCHIVE_R_HALF = {
    "x": {"20261216": 109.00556078418799, "20261221": 174.62605249627023},
    "y": {"20261216": 126.70913695557152, "20261221": 166.13130589887248},
}
# 归档原记录的旧口径 r_half_inward_px（仅分列，不用于 10% 判定）
ARCHIVE_LEGACY_R_HALF = {
    "x": {"20261216": 193.29204924847943, "20261221": 131.56289895287898},
    "y": {"20261216": 109.1684147469033, "20261221": 108.641},
}
# 当日新基准（旧归档判据之外并列的另一基准；--pupil-baseline 可覆盖）
DEFAULT_PUPIL_BASELINE = ROOT / "data/debug/onsite_prereq_20261223_knifeA_0p025/record.json"
# --- 判据3（600px 目标实显；候选来自 comparison_plan.json） ---
REPEATS = 5
FLAT_EXPOSURE_MS = 0.025
SETTLE_S = 0.5
ZERO_ORDER_RADIUS_PX = 40.0
TARGET_EXCLUSION_RADIUS_PX = 60.0
MIN_FEATURE_FWHM_MULTIPLE = 2.0
TARGET_CENTRE_XY = (1654.8, 1107.1)
TARGET_SIDE_PX = 600.0
SOFTWARE_WINDOW = {"x_min": 1254.8, "x_max": 2054.8, "y_min": 707.1, "y_max": 1507.1}
EXPOSURE_SWEEP_MS = (0.15, 0.25, 0.4, 0.6, 0.9, 1.2, 1.6, 2.0)
TARGET_WINDOW_PEAK_MIN = 2000
TARGET_WINDOW_PEAK_MAX = 3600
# --- 判据4（光瞳门控 vs 全面板） ---
GATE_K_SIGMA = 2.5
ZERO_RESIDUAL_VS_FLAT_GO = 0.5
GATED_FULL_RATIO_GO = 1.2

CANDIDATE_ROOT_DEFAULT = ROOT / "data/debug/pinn_onsite_adapter_20261220"


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _r2(y: np.ndarray, x: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _crossing(values: np.ndarray, positions: np.ndarray, level: float,
              anchor: float | None = None) -> float | None:
    """从高于 level 降到低于 level 的线性插值位置；多交点时取离 anchor 最近者。"""
    candidates: list[float] = []
    for i in range(1, len(values)):
        if values[i - 1] >= level > values[i]:
            t = (values[i - 1] - level) / (values[i - 1] - values[i])
            candidates.append(float(positions[i - 1] + t * (positions[i] - positions[i - 1])))
    if not candidates:
        return None
    if anchor is None:
        return candidates[0]
    return min(candidates, key=lambda x: abs(x - anchor))


def _profile(values: list[float], span: int) -> dict[str, Any]:
    """issue270 口径：50% 交点定中心，16%/84% 交点间距之半定半宽。"""
    arr = np.asarray(values, dtype=np.float64)
    positions = np.linspace(0, span, len(arr))
    plateau, floor = float(arr.max()), float(arr.min())
    decay = plateau - floor
    if decay <= 0.1 * plateau:
        raise RuntimeError(f"刀口衰减不足: plateau={plateau}, floor={floor}")
    rel = (arr - floor) / decay
    c50 = _crossing(rel, positions, 0.50, float(positions[int(np.argmin(np.abs(rel - 0.5)))]))
    c84 = _crossing(rel, positions, 0.84, c50)
    c16 = _crossing(rel, positions, 0.16, c50)
    if c50 is None or c84 is None or c16 is None:
        raise RuntimeError("刀口交点缺失")
    return {
        "center_px": c50,
        "half_width_px": (c16 - c84) / 2.0,
        "cross_84_px": c84,
        "cross_16_px": c16,
        "plateau": plateau,
        "floor": floor,
        "decay_ratio": decay / plateau,
    }


def _noise_stats(frame: np.ndarray) -> tuple[float, float]:
    corner = frame[:200, :200].astype(np.float64)
    return float(np.median(corner)), float(corner.std())


def _fwhm_1d(profile: np.ndarray) -> dict[str, Any] | None:
    """与 criterion3_20261223 完全同口径：峰值向两侧找半高交点线性插值。"""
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
    crop = frame[y0: y1 + 1, x0: x1 + 1].astype(np.float64) - bg
    crop = np.clip(crop, 0, None)
    cyy, cxx = np.mgrid[y0: y1 + 1, x0: x1 + 1]
    z = (cxx - zero_center[0]) ** 2 + (cyy - zero_center[1]) ** 2 <= TARGET_EXCLUSION_RADIUS_PX ** 2
    crop[z] = 0.0
    fx = _fwhm_1d(crop.sum(axis=0))
    fy = _fwhm_1d(crop.sum(axis=1))
    bbox_in_window = bool(
        x0 >= SOFTWARE_WINDOW["x_min"] and x1 <= SOFTWARE_WINDOW["x_max"]
        and y0 >= SOFTWARE_WINDOW["y_min"] and y1 <= SOFTWARE_WINDOW["y_max"]
    )
    in_win = (
        (xx >= SOFTWARE_WINDOW["x_min"]) & (xx <= SOFTWARE_WINDOW["x_max"])
        & (yy >= SOFTWARE_WINDOW["y_min"]) & (yy <= SOFTWARE_WINDOW["y_max"])
    )
    outside_px = int((mask & (~in_win)).sum())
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
        "bbox_in_software_window": bbox_in_window,
        "target_pixels_outside_window": outside_px,
    }


def _gate_mask(cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    yy, xx = np.mgrid[:PANEL_H, :PANEL_W]
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0


def _outside_coverage(gray: np.ndarray, gate: np.ndarray) -> dict[str, Any]:
    nz = gray > 0
    total = int(nz.sum())
    outside = int((nz & (~gate)).sum())
    return {
        "nonzero_total": total,
        "nonzero_outside_gate": outside,
        "coverage_outside_gate": 0.0 if total == 0 else outside / total,
    }


def _frame_metrics(frame: np.ndarray, zero_center: tuple[float, float]) -> dict[str, Any]:
    bg, sigma = _noise_stats(frame)
    h, w = frame.shape
    yy, xx = np.mgrid[:h, :w]
    disc = (xx - zero_center[0]) ** 2 + (yy - zero_center[1]) ** 2 <= ZERO_ORDER_RADIUS_PX ** 2
    win = (
        (xx >= SOFTWARE_WINDOW["x_min"]) & (xx <= SOFTWARE_WINDOW["x_max"])
        & (yy >= SOFTWARE_WINDOW["y_min"]) & (yy <= SOFTWARE_WINDOW["y_max"])
    )
    zero_disc_net = float((frame[disc] - bg).sum())
    window_net = float((frame[win] - bg).sum())
    target_zone = win & (~disc)
    target_px = int(((frame[target_zone] - bg) > max(NOISE_K * sigma, 30.0)).sum())
    return {
        "bg_median": bg,
        "bg_sigma": sigma,
        "zero_disc_net_energy": zero_disc_net,
        "window_net_energy": window_net,
        "zero_fraction_window": 0.0 if window_net <= 0 else zero_disc_net / window_net,
        "target_pixels": target_px,
        "discernible": target_px > 500,
    }


def _validate_out_dir(out: Path) -> None:
    """独立输出目录：已存在且非空即拒绝（防双会话复用同一记录目录）。"""
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"输出目录已存在且非空，拒绝复用: {out}")


def _load_candidates(candidate_root: Path) -> dict[str, dict[str, Any]]:
    """从 comparison_plan.json 读 plates 并校验 gray_path/gray_sha256/形状。"""
    plan_path = candidate_root / "comparison_plan.json"
    if not plan_path.exists():
        raise RuntimeError(f"comparison_plan.json 不存在: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf8"))
    plates: dict[str, dict[str, Any]] = {}
    for key in ("dt_pinn", "star_pinn"):
        if key not in plan.get("plates", {}):
            raise RuntimeError(f"comparison_plan 缺少 plates.{key}")
        gray_path = Path(plan["plates"][key]["gray_path"])
        sha = _sha256(gray_path)
        if sha != plan["plates"][key]["gray_sha256"]:
            raise RuntimeError(f"{key} gray993 SHA 校验失败")
        gray = np.load(gray_path)
        if gray.shape != (PANEL_H, PANEL_W):
            raise RuntimeError(f"{key} gray993 形状异常: {gray.shape}")
        plates[key.removesuffix("_pinn")] = {
            "key": key,
            "path": gray_path,
            "sha256": sha,
            "gray": gray.astype(np.uint16),
        }
    return plates


def _load_baseline_widths(pupil_record: Path) -> dict[str, float]:
    """读当日新基准 record.json 的两轴 half_width_px。"""
    rec = json.loads(pupil_record.read_text(encoding="utf8"))
    axes = rec.get("geometry", {}).get("axes", {})
    widths: dict[str, float] = {}
    for axis in ("x", "y"):
        if axis not in axes:
            raise RuntimeError(f"新基准记录缺 geometry.axes.{axis}: {pupil_record}")
        widths[axis] = float(axes[axis]["half_width_px"])
    return widths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="协议预演：不取锁不开设备，可无候选")
    parser.add_argument("--candidate-root", type=Path, default=CANDIDATE_ROOT_DEFAULT)
    parser.add_argument("--pupil-baseline", type=Path, default=DEFAULT_PUPIL_BASELINE)
    parser.add_argument("--plate", default="dt", choices=("dt", "star"), help="判据4 使用的候选盘")
    parser.add_argument("--target-exposure-ms", type=float, default=None)
    parser.add_argument("--settle-s", type=float, default=SETTLE_S)
    parser.add_argument("--knife-exposure-ms", type=float, default=KNIFE_EXPOSURE_MS)
    parser.add_argument("--skip", choices=("knife", "c3", "c4"), action="append", default=[],
                        help="跳过某段（默认全跑：knife→c3→c4 顺序单锁单设备会话）")
    parser.add_argument("--declare-go", action="store_true",
                        help="显式允许写入 operator_declared_go（默认不宣告；三判据全真才为 True）")
    args = parser.parse_args(argv)

    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.transfer.hardware import opened_device

    skip = set(args.skip)
    # ---- 输入校验（dry-run 也走这一段：可无候选、可无基准 → 预演仍可完成） ----
    plates: dict[str, dict[str, Any]] = {}
    if not args.dry_run:
        needs_plates = "c3" not in skip or "c4" not in skip
        if needs_plates:
            plates = _load_candidates(args.candidate_root)
        elif "knife" not in skip:
            # 只跑刀口段也校验候选（保持与判据3/4一致的输入纪律）
            plates = _load_candidates(args.candidate_root)
    baseline_widths: dict[str, float] | None = None
    if not args.dry_run and "knife" not in skip:
        baseline_widths = _load_baseline_widths(args.pupil_baseline)

    out = args.out
    if not args.dry_run:
        _validate_out_dir(out)
        if "knife" in skip and "c3" in skip and "c4" in skip:
            raise RuntimeError("无可采集段（全部 skip）")
    out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "schema": "onsite_retest_20261223/1",
        "direction": "real-optical-path-onsite",
        "started_utc": _utc(),
        "operator": os.environ.get("USERNAME", "unknown"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": _sha256(Path(__file__)),
        "candidate_root": str(args.candidate_root),
        "pupil_baseline": str(args.pupil_baseline),
        "skipped": sorted(skip),
        "prefixed_thresholds": {
            "full_scale": FULL_SCALE,
            "saturation_guard": SATURATION_GUARD,
            "linear_peak_upper": LINEAR_UPPER,
            "noise_k": NOISE_K,
            "linear_r2_min": LINEAR_R2_MIN,
            "radius_rel_diff_max": RADIUS_REL_DIFF_MAX,
            "knife_steps": KNIFE_STEPS,
            "knife_repeats": KNIFE_REPEATS,
            "knife_exposure_ms": args.knife_exposure_ms,
            "zero_order_radius_px": ZERO_ORDER_RADIUS_PX,
            "repeats": REPEATS,
            "flat_exposure_ms": FLAT_EXPOSURE_MS,
            "min_feature_fwhm_multiple": MIN_FEATURE_FWHM_MULTIPLE,
            "target_side_px": TARGET_SIDE_PX,
            "software_window": SOFTWARE_WINDOW,
            "target_window_peak_min": TARGET_WINDOW_PEAK_MIN,
            "target_window_peak_max": TARGET_WINDOW_PEAK_MAX,
            "gate_k_sigma": GATE_K_SIGMA,
            "zero_residual_vs_flat_go": ZERO_RESIDUAL_VS_FLAT_GO,
            "gated_full_ratio_go": GATED_FULL_RATIO_GO,
        },
        "frames": [],
        "status": "dry_run" if args.dry_run else "running",
    }
    if not args.dry_run:
        record["plates"] = {k: {"path": str(v["path"]), "sha256": v["sha256"]} for k, v in plates.items()}
    if args.dry_run:
        baseline._atomic_json(out / "record.json", record)
        print(json.dumps({
            "dry_run": True,
            "lock_free": True,
            "plates_checked": sorted(plates),
            "baseline_record": str(args.pupil_baseline) if args.pupil_baseline else None,
            "out": str(out),
        }, ensure_ascii=False))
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
                    "ccd_bit_depth": cam.bit_depth,
                    "ccd_shape": list(baseline.CCD_SHAPE),
                }
                if record["devices"]["slm_serial"] != "22030108":
                    raise RuntimeError("SLM 驱动板序列号不符")
                if record["devices"]["wavelength_nm_and_two_pi_gray"] != [1064, 993]:
                    raise RuntimeError("SLM 波长或 2π 灰阶不符")
                two_pi_gray = 993
                yy, xx = np.ogrid[:PANEL_H, :PANEL_W]
                center_xy: tuple[float, float] | None = None

                def set_exposure(ms: float) -> float:
                    actual = baseline._set_exposure(cam, ms)
                    if abs(actual - ms) > max(1e-4, 0.01 * ms):
                        raise RuntimeError(f"曝光读回不符: 请求 {ms} 实读 {actual}")
                    return float(actual)

                def grab(label: str, gray: np.ndarray, exposure_ms: float) -> dict[str, Any]:
                    """下发灰度→稳定→设曝光→采帧；饱和即停；逐帧原子写 record。"""
                    nonlocal center_xy
                    np.save(out / f"{label}_gray.npy", gray)
                    slm.display_data(gray)
                    time.sleep(args.settle_s)
                    actual = set_exposure(exposure_ms)
                    frame = baseline._read_frame(cam).astype(np.float64)
                    np.save(out / f"{label}.npy", frame)
                    peak = int(frame.max())
                    saturated = int(np.count_nonzero(frame >= SATURATION_GUARD))
                    noise = _noise_stats(frame)[1]
                    pky, pkx = np.unravel_index(int(frame.argmax()), frame.shape)
                    item: dict[str, Any] = {
                        "label": label,
                        "exposure_ms": actual,
                        "peak": peak,
                        "saturated_px": saturated,
                        "noise_sigma": noise,
                        "peak_xy": [int(pkx), int(pky)],
                        "full_frame_sum": float(frame.sum()),
                        "captured_utc": _utc(),
                    }
                    if center_xy is None and peak > 10 * max(noise, 1e-9):
                        center_xy = (float(pkx), float(pky))
                    if center_xy is not None:
                        cy, cx = np.ogrid[:frame.shape[0], :frame.shape[1]]
                        disc = (cx - center_xy[0]) ** 2 + (cy - center_xy[1]) ** 2 <= ZERO_ORDER_RADIUS_PX ** 2
                        item["zero_disc_peak"] = int(frame[disc].max())
                        item["zero_disc_sum"] = float(frame[disc].sum())
                    record["frames"].append(item)
                    baseline._atomic_json(out / "record.json", record)
                    if saturated > 0:
                        raise RuntimeError(f"{label} 出现 {saturated} 个饱和像素，立即停机")
                    return item

                # ============ 判据1：双轴刀口重标定（4 次重复） ============
                if "knife" not in skip:
                    grab("knife_flat_ref", np.zeros((PANEL_H, PANEL_W), dtype=np.uint16), args.knife_exposure_ms)
                    if center_xy is None:
                        raise RuntimeError("刀口段未能定位零级中心")
                    record["exposure"] = {
                        "mode": "knife_only",
                        "common_exposure_ms": float(args.knife_exposure_ms),
                        "zero_order_center_xy": list(center_xy),
                    }
                    geometry: dict[str, Any] = {"exposure_ms": float(args.knife_exposure_ms), "axes": {}}
                    for axis, grid, span in (("x", xx, PANEL_W), ("y", yy, PANEL_H)):
                        estimates = []
                        for repeat in range(KNIFE_REPEATS):
                            # 跨重复换种子；跨会话（重跑脚本）种子表固定 → 可复现
                            phase = np.random.default_rng(2024 + repeat).uniform(-np.pi, np.pi, (PANEL_H, PANEL_W))
                            values = []
                            for i, pos in enumerate(np.linspace(0, span, KNIFE_STEPS + 1)):
                                item = grab(
                                    f"knife_{axis}_{repeat}_{i:02d}",
                                    np.where(grid < pos, _phase_to_gray(phase, two_pi_gray), 0).astype(np.uint16),
                                    float(args.knife_exposure_ms),
                                )
                                values.append(item["zero_disc_sum"])
                            record[f"knife_{axis}_{repeat}"] = values
                            estimates.append(_profile(values, span))
                        center = float(np.mean([e["center_px"] for e in estimates]))
                        width = float(np.mean([e["half_width_px"] for e in estimates]))
                        dc = float(np.ptp([e["center_px"] for e in estimates]) / 2)
                        dw = float(np.ptp([e["half_width_px"] for e in estimates]) / 2)
                        step = span / KNIFE_STEPS
                        # 旧归档基准（同口径分列，不作翻案依据）
                        compare = {
                            date: {
                                "archive_half_width_px": old_r,
                                "relative_diff": abs(width - old_r) / old_r,
                                "within_10pct": abs(width - old_r) / old_r <= RADIUS_REL_DIFF_MAX,
                            }
                            for date, old_r in ARCHIVE_R_HALF[axis].items()
                        }
                        legacy = {
                            date: {
                                "archive_legacy_inward_px": old_r,
                                "relative_diff": abs(width - old_r) / old_r,
                            }
                            for date, old_r in ARCHIVE_LEGACY_R_HALF[axis].items()
                        }
                        # 当日新基准（与旧基准并列分列）
                        new_base = {
                            "source_record": str(args.pupil_baseline),
                            "half_width_px": baseline_widths[axis],
                            "relative_diff": abs(width - baseline_widths[axis]) / baseline_widths[axis],
                            "within_10pct": abs(width - baseline_widths[axis]) / baseline_widths[axis] <= RADIUS_REL_DIFF_MAX,
                        } if baseline_widths else None
                        geometry["axes"][axis] = {
                            "center_px": center,
                            "center_error_px": dc + step,
                            "half_width_px": width,
                            "half_width_error_px": dw + step,
                            "step_px": step,
                            "repeats": estimates,
                            "repeatability_ok": max(dc, dw) <= step,
                            "compare_archive_same_caliber": compare,
                            "compare_archive_legacy_convention_diagnostic_only": legacy,
                            "any_archive_within_10pct": any(v["within_10pct"] for v in compare.values()),
                            "compare_today_baseline_same_caliber": new_base,
                        }
                    record["geometry"] = geometry
                    record["criterion1_go"] = bool(
                        all(
                            a["repeatability_ok"]
                            and (
                                a["any_archive_within_10pct"]
                                or (a["compare_today_baseline_same_caliber"] or {}).get("within_10pct", False)
                            )
                            and 0 < a["center_px"] < (PANEL_W if ax == "x" else PANEL_H)
                            for ax, a in geometry["axes"].items()
                        )
                    )
                    record["criterion1_baseline_met"] = bool(
                        all(
                            (a["compare_today_baseline_same_caliber"] or {}).get("within_10pct", False)
                            for a in geometry["axes"].values()
                        )
                    )

                # ============ 判据3：600px 目标实显（候选盘） ============
                if "c3" not in skip:
                    zero_gray = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
                    grab("flat_ref", zero_gray, FLAT_EXPOSURE_MS)
                    flat_metrics = _flat_metrics(np.load(out / "flat_ref.npy"))
                    record["flat"] = flat_metrics
                    zero_center = (float(flat_metrics["zero_order_peak_xy"][0]),
                                   float(flat_metrics["zero_order_peak_xy"][1]))
                    record["zero_order_center_xy"] = list(zero_center)

                    dt_gray = plates["dt"]["gray"]
                    sweep: list[dict[str, Any]] = []
                    chosen_ms: float | None = None
                    for ms in EXPOSURE_SWEEP_MS:
                        lbl = f"dt_sweep_{ms:.2f}ms"
                        it = grab(lbl, dt_gray, ms)
                        frame = np.load(out / f"{lbl}.npy")
                        tm = _target_metrics(frame, zero_center)
                        tp = tm.get("target_peak")
                        sweep.append({
                            "exposure_ms": ms,
                            "overall_peak": it["peak"],
                            "saturated_px": it["saturated_px"],
                            "target_peak": tp,
                            "target_pixels": tm.get("target_pixels"),
                            "centroid_xy": tm.get("centroid_xy"),
                            "bbox_xyxy": tm.get("bbox_xyxy"),
                            "discernible": tm.get("discernible"),
                        })
                        # 优先：峰值入窗（无饱和且 >= PEAK_MIN）。回退：沿扫档取最高无饱和且
                        # 可判读（target_peak 不为 None）的档位，与 20261223 晨间判据3协议一致；
                        # 弥散光况下整形光峰值远低于 PEAK_MIN，零级先饱和，物理上到不了入窗档。
                        if it["saturated_px"] == 0 and tp is not None and TARGET_WINDOW_PEAK_MIN <= tp <= TARGET_WINDOW_PEAK_MAX:
                            chosen_ms = ms
                            break
                        if it["saturated_px"] == 0 and tp is not None and tp > TARGET_WINDOW_PEAK_MAX:
                            below = [s for s in sweep if s["saturated_px"] == 0 and s["target_peak"] is not None and s["target_peak"] <= TARGET_WINDOW_PEAK_MAX]
                            chosen_ms = below[-1]["exposure_ms"] if below else ms
                            break
                        if ms == EXPOSURE_SWEEP_MS[-1]:
                            candidates = [s for s in sweep if s["saturated_px"] == 0 and s["target_peak"] is not None]
                            if not candidates:
                                raise RuntimeError("曝光扫描中不存在无饱和且可判读的档位")
                            chosen_ms = candidates[-1]["exposure_ms"]
                            record["chosen_target_exposure_fallback"] = "highest_unsaturated_discernible"
                    record["dt_sweep"] = sweep
                    if chosen_ms is None:
                        raise RuntimeError("曝光扫描未能选出无饱和且峰值入窗的目标曝光档")
                    record["chosen_target_exposure_ms"] = chosen_ms

                    results: dict[str, list[dict[str, Any]]] = {}
                    for shape in ("dt", "star"):
                        gray = plates[shape]["gray"]
                        reps = []
                        for r in range(REPEATS):
                            it = grab(f"{shape}_r{r}", gray, chosen_ms)
                            frame = np.load(out / f"{shape}_r{r}.npy")
                            tm = _target_metrics(frame, zero_center)
                            tm["peak"] = it["peak"]
                            tm["saturated_px"] = it["saturated_px"]
                            reps.append(tm)
                        results[shape] = reps
                    record["target_results"] = results

                    flat_fwhm_x = flat_metrics["fwhm_x_px"]
                    flat_fwhm_y = flat_metrics["fwhm_y_px"]
                    two_fwhm_x = None if flat_fwhm_x is None else MIN_FEATURE_FWHM_MULTIPLE * flat_fwhm_x
                    two_fwhm_y = None if flat_fwhm_y is None else MIN_FEATURE_FWHM_MULTIPLE * flat_fwhm_y
                    verdicts: dict[str, dict[str, Any]] = {}
                    for shape in ("dt", "star"):
                        reps = results[shape]
                        discs = [r for r in reps if r.get("discernible")]
                        complete = [r for r in reps if r.get("bbox_in_software_window")]
                        # 软件窗完整性：不得裁窗证明完整 —— bbox 必须整窗内含
                        box_ok = (
                            two_fwhm_x is not None
                            and two_fwhm_y is not None
                            and TARGET_SIDE_PX >= max(two_fwhm_x, two_fwhm_y)
                        )
                        verdicts[shape] = {
                            "discernible_repeats": len(discs),
                            "complete_in_window_repeats": len(complete),
                            "outer_box_ge_2fwhm": bool(box_ok),
                            "outer_box_multiple_of_fwhm_x": None if flat_fwhm_x is None else TARGET_SIDE_PX / flat_fwhm_x,
                            "outer_box_multiple_of_fwhm_y": None if flat_fwhm_y is None else TARGET_SIDE_PX / flat_fwhm_y,
                            "go_outer_box": bool(
                                len(discs) == REPEATS and len(complete) == REPEATS and box_ok
                            ),
                        }
                    record["verdicts_c3"] = verdicts
                    record["criterion3_go"] = bool(all(v["go_outer_box"] for v in verdicts.values()))

                # ============ 判据4：光瞳门控 vs 全面板（当日重标定几何） ============
                if "c4" not in skip:
                    if "geometry" not in record:
                        raise RuntimeError("判据4 需要判据1 几何（本次运行自采或 --skip knife 未跳过）")
                    pupil = record["geometry"]["axes"]
                    cx = float(pupil["x"]["center_px"])
                    cy = float(pupil["y"]["center_px"])
                    rx = GATE_K_SIGMA * float(pupil["x"]["half_width_px"])
                    ry = GATE_K_SIGMA * float(pupil["y"]["half_width_px"])
                    gate = _gate_mask(cx, cy, rx, ry)
                    record["gate"] = {
                        "center_panel_px": [cx, cy],
                        "knife_half_width_px": [float(pupil["x"]["half_width_px"]), float(pupil["y"]["half_width_px"])],
                        "gate_semi_axes_px": [rx, ry],
                        "k_sigma": GATE_K_SIGMA,
                        "panel_coverage_fraction": float(gate.mean()),
                        "criterion1_converged": bool(
                            pupil["x"]["repeatability_ok"] and pupil["y"]["repeatability_ok"]
                        ),
                    }
                    gray993 = plates[args.plate]["gray"]
                    gated = np.where(gate, gray993, 0).astype(np.uint16)

                    target_exposure_ms = args.target_exposure_ms
                    if target_exposure_ms is None:
                        target_exposure_ms = record.get("chosen_target_exposure_ms")
                    if target_exposure_ms is None:
                        raise RuntimeError("无法确定目标曝光（未给出且本次运行判据3 未选档）")

                    if "flat" not in record:
                        grab("flat_ref", np.zeros((PANEL_H, PANEL_W), dtype=np.uint16), FLAT_EXPOSURE_MS)
                        record["flat"] = _flat_metrics(np.load(out / "flat_ref.npy"))
                    flat_frame = np.load(out / "flat_ref.npy")
                    zero_center = (float(record["flat"]["zero_order_peak_xy"][0]),
                                   float(record["flat"]["zero_order_peak_xy"][1]))
                    scale = float(target_exposure_ms) / FLAT_EXPOSURE_MS
                    flat_m = _frame_metrics(flat_frame, zero_center)
                    scaled_flat_zero_disc_net = flat_m["zero_disc_net_energy"] * scale
                    record["scaled_flat_zero_disc_net"] = scaled_flat_zero_disc_net

                    arms: dict[str, list[dict[str, Any]]] = {}
                    for arm, gray_arm in (("gated", gated), ("full", gray993)):
                        reps = []
                        for r in range(REPEATS):
                            it = grab(f"{arm}_r{r}", gray_arm, float(target_exposure_ms))
                            frame = np.load(out / f"{arm}_r{r}.npy")
                            m = _frame_metrics(frame, zero_center)
                            m["peak"] = it["peak"]
                            m["saturated_px"] = it["saturated_px"]
                            m["zero_residual_vs_flat"] = (
                                None if scaled_flat_zero_disc_net <= 0 else m["zero_disc_net_energy"] / scaled_flat_zero_disc_net
                            )
                            reps.append(m)
                        arms[arm] = reps
                    record["arms"] = arms
                    record["outside_coverage"] = {
                        "gated": _outside_coverage(gated, gate),
                        "full": _outside_coverage(gray993, gate),
                    }

                    g_res = [r["zero_residual_vs_flat"] for r in arms["gated"]]
                    f_res = [r["zero_residual_vs_flat"] for r in arms["full"]]
                    g_mean = float(np.mean([v for v in g_res if v is not None]))
                    f_mean = float(np.mean([v for v in f_res if v is not None]))
                    g_ratio = None if f_mean <= 0 else g_mean / f_mean
                    coverage_ok = record["outside_coverage"]["gated"]["coverage_outside_gate"] == 0.0
                    suppression_ok = g_mean < ZERO_RESIDUAL_VS_FLAT_GO
                    gate_covers = g_ratio is not None and g_ratio <= GATED_FULL_RATIO_GO
                    discernible_ok = all(r["discernible"] for r in arms["gated"]) and all(
                        r["discernible"] for r in arms["full"]
                    )
                    new_baseline_ok = bool(record.get("criterion1_baseline_met"))
                    record["verdicts_c4"] = {
                        "outside_coverage_zero": bool(coverage_ok),
                        "zero_residual_vs_flat_gated_mean": g_mean,
                        "zero_residual_vs_flat_full_mean": f_mean,
                        "gated_full_ratio": g_ratio,
                        "suppression_ok": bool(suppression_ok),
                        "gate_covers_beam_ok": bool(gate_covers),
                        "discernible_ok": bool(discernible_ok),
                        "new_baseline_required": True,
                        "new_baseline_met": new_baseline_ok,
                    }
                    # 新基准不成立 → 判据4 只能条件性 NO-GO，不得判 GO
                    record["criterion4_go"] = bool(
                        coverage_ok and suppression_ok and gate_covers and discernible_ok and new_baseline_ok
                    )
                    record["criterion4_conditional"] = not new_baseline_ok

                record["status"] = "complete"
                # 显式 GO 声明：默认不宣告；仅 --declare-go 且三判据全真才写
                if args.declare_go:
                    all_go = bool(
                        record.get("criterion1_go")
                        and record.get("criterion3_go")
                        and record.get("criterion4_go")
                    )
                    record["operator_declared_go"] = {
                        "declared": all_go,
                        "reason": "三判据全真" if all_go else "存在判据未通过或段被跳过",
                    }
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["finished_utc"] = _utc()
        try:
            lock_free = not lock.is_locked()
        except Exception:
            lock_free = None
        record["lock_free"] = lock_free
        baseline._atomic_json(out / "record.json", record)
        baseline._atomic_json(out / "summary.json", {
            "status": record.get("status"),
            "error": record.get("error"),
            "skipped": record.get("skipped"),
            "criterion1_go": record.get("criterion1_go"),
            "criterion1_baseline_met": record.get("criterion1_baseline_met"),
            "criterion3_go": record.get("criterion3_go"),
            "criterion4_go": record.get("criterion4_go"),
            "criterion4_conditional": record.get("criterion4_conditional"),
            "operator_declared_go": record.get("operator_declared_go"),
            "lock_free": record.get("lock_free"),
        }, )
    print(json.dumps({k: record.get(k) for k in (
        "status", "criterion1_go", "criterion3_go", "criterion4_go",
        "criterion4_conditional", "error",
    )}, ensure_ascii=False, default=str)[:3000])
    return 0


def _phase_to_gray(phase: np.ndarray, two_pi_gray: int) -> np.ndarray:
    return np.ascontiguousarray(
        np.clip(np.round(np.mod(phase, 2 * np.pi) / (2 * np.pi) * two_pi_gray), 0, 1023).astype(np.uint16)
    )


if __name__ == "__main__":
    raise SystemExit(main())
