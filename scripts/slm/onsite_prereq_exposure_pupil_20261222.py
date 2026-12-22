"""2026-12-22 真实光路前置低风险补采：曝光窗独立标定 + 光瞳几何刀口复测。

单次 SLM 开机、单次相机开机、单次台架锁；不取 DM、不跑冻结三指标整形扫描。
所有原始帧与下发灰度写入 data/debug/ 下独立时间戳目录，判据阈值在采集前固定。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
LINEAR_UPPER = int(0.88 * FULL_SCALE)
NOISE_K = 10
LINEAR_R2_MIN = 0.99
RADIUS_REL_DIFF_MAX = 0.10
MODULATION_MIN_REL_DROP = 0.25
ZERO_ORDER_RADIUS_PX = 40.0
FLAT_EXPOSURES_MS = (0.020, 0.035, 0.050, 0.070, 0.090, 0.110)
SHAPED_EXPOSURES_MS = (0.3, 0.6, 0.9, 1.2, 1.5, 2.0, 2.5)
KNIFE_STEPS = 64
KNIFE_REPEATS = 2
SETTLE_S = 0.5
# 12-16 与 12-21 归档剖面按 issue270 同一 16/84% 口径重算的半宽（原始记录均为 8-bit 饱和平场）
ARCHIVE_R_HALF = {
    "x": {"20261216": 109.00556078418799, "20261221": 174.62605249627023},
    "y": {"20261216": 126.70913695557152, "20261221": 166.13130589887248},
}
# 归档原记录的旧口径 r_half_inward_px（仅分列，不用于 10% 判定）
ARCHIVE_LEGACY_R_HALF = {
    "x": {"20261216": 193.29204924847943, "20261221": 131.56289895287898},
    "y": {"20261216": 109.1684147469033, "20261221": 108.641},
}


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _noise_floor(frame: np.ndarray) -> float:
    return float(NOISE_K * 1.4826 * np.median(np.abs(frame[:128, :128].astype(np.float64)
                                                   - np.median(frame[:128, :128]))))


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
    candidates = []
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


def _phase_to_gray(phase: np.ndarray, two_pi_gray: int) -> np.ndarray:
    return np.ascontiguousarray(
        np.clip(np.round(np.mod(phase, 2 * np.pi) / (2 * np.pi) * two_pi_gray), 0, 1023).astype(np.uint16)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--phase", choices=("both", "exposure", "knife"), default="both")
    parser.add_argument("--knife-exposure-ms", type=float, default=0.05)
    parser.add_argument("--settle-s", type=float, default=SETTLE_S)
    args = parser.parse_args(argv)

    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.transfer.hardware import opened_device

    plate_path = baseline.PLATES_DIR / "cross_final_phase_rad.npy"
    plates_manifest = json.loads((baseline.PLATES_DIR / "manifest.json").read_text(encoding="utf8"))
    files = plates_manifest["files"]
    if _sha256(plate_path) != files[plate_path.name]["sha256"]:
        raise RuntimeError("冻结十字相位盘 SHA 校验失败")
    shaped_plate = np.load(plate_path)
    if shaped_plate.shape != (PANEL_H, PANEL_W) or not np.isfinite(shaped_plate).all():
        raise RuntimeError("冻结十字相位盘形状或数值异常")

    lock = DeviceLock.default("bench")
    if Path("bench.lock").exists() or lock.is_locked():
        raise RuntimeError("仓库哨兵或台架锁已占用，终止")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "schema": "onsite_prereq_exposure_pupil/1",
        "direction": "real-optical-path-onsite",
        "started_utc": _utc(),
        "operator": os.environ.get("USERNAME", "unknown"),
        "git_head": baseline.subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": _sha256(Path(__file__)),
        "plate_sha256": _sha256(plate_path),
        "phase": args.phase,
        "prefixed_thresholds": {
            "full_scale": FULL_SCALE,
            "saturation_guard": SATURATION_GUARD,
            "linear_peak_upper": LINEAR_UPPER,
            "noise_k": NOISE_K,
            "linear_r2_min": LINEAR_R2_MIN,
            "radius_rel_diff_max": RADIUS_REL_DIFF_MAX,
            "modulation_min_rel_drop": MODULATION_MIN_REL_DROP,
            "knife_steps": KNIFE_STEPS,
            "knife_repeats": KNIFE_REPEATS,
            "zero_order_radius_px": ZERO_ORDER_RADIUS_PX,
        },
        "frames": [],
        "status": "dry_run" if args.dry_run else "running",
    }
    if args.dry_run:
        baseline._atomic_json(out / "record.json", record)
        print(json.dumps({"dry_run": True, "lock_free": True, "plate_ok": True}, ensure_ascii=False))
        return 0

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
                    "ccd_full_scale": cam.effective_full_scale(np.zeros((2, 2), dtype=np.uint16)),
                    "ccd_shape": list(baseline.CCD_SHAPE),
                    "ccd_exposure_range_ms": list(cam.get_exposure_range()),
                    "ccd_gain": getattr(cam, "gain", None),
                }
                if record["devices"]["slm_serial"] != "22030108":
                    raise RuntimeError("SLM 驱动板序列号不符")
                if record["devices"]["wavelength_nm_and_two_pi_gray"] != [1064, 993]:
                    raise RuntimeError("SLM 波长或 2π 灰阶不符")
                two_pi_gray = 993
                yy, xx = np.ogrid[:PANEL_H, :PANEL_W]
                center_xy = None

                def set_exposure(ms: float) -> float:
                    actual = baseline._set_exposure(cam, ms)
                    if abs(actual - ms) > max(1e-4, 0.01 * ms):
                        raise RuntimeError(f"曝光读回不符: 请求 {ms} 实读 {actual}")
                    return float(actual)

                def grab(label: str, phase: np.ndarray, exposure_ms: float) -> dict[str, Any]:
                    nonlocal center_xy
                    gray = _phase_to_gray(phase, two_pi_gray)
                    np.save(out / f"{label}_gray.npy", gray)
                    slm.display_data(gray)
                    time.sleep(args.settle_s)
                    actual = set_exposure(exposure_ms)
                    frame = baseline._read_frame(cam)
                    np.save(out / f"{label}.npy", frame)
                    peak = int(frame.max())
                    saturated = int(np.count_nonzero(frame >= SATURATION_GUARD))
                    noise = _noise_floor(frame)
                    pky, pkx = np.unravel_index(frame.argmax(), frame.shape)
                    item = {
                        "label": label,
                        "exposure_ms": actual,
                        "peak": peak,
                        "saturated_px": saturated,
                        "noise_floor": noise,
                        "peak_xy": [int(pkx), int(pky)],
                        "full_frame_sum": float(frame.astype(np.float64).sum()),
                        "linear_peak": (saturated == 0 and noise <= peak <= LINEAR_UPPER),
                        "captured_utc": _utc(),
                    }
                    if center_xy is None and peak > 10 * noise:
                        center_xy = (float(pkx), float(pky))
                    if center_xy is not None:
                        cy, cx = np.ogrid[:frame.shape[0], :frame.shape[1]]
                        disc = (cx - center_xy[0]) ** 2 + (cy - center_xy[1]) ** 2 <= ZERO_ORDER_RADIUS_PX ** 2
                        item["zero_disc_peak"] = int(frame[disc].max())
                        item["zero_disc_sum"] = float(frame[disc].astype(np.float64).sum())
                    record["frames"].append(item)
                    baseline._atomic_json(out / "record.json", record)
                    if saturated > 0:
                        raise RuntimeError(f"{label} 出现 {saturated} 个饱和像素，立即停机")
                    return item

                if args.phase in ("both", "exposure"):
                    # (1) 平场曝光阶梯：每档 2 帧，独立确定线性窗口
                    flat_items = []
                    for i, ms in enumerate(FLAT_EXPOSURES_MS):
                        pair = [
                            grab(f"flat_exp{i:02d}_r{r}", np.zeros((PANEL_H, PANEL_W)), ms)
                            for r in range(2)
                        ]
                        flat_items.extend(pair)
                        if max(it["peak"] for it in pair) > LINEAR_UPPER:
                            break
                    flat_exposures = sorted({it["exposure_ms"] for it in flat_items})
                    flat_linear_exposures = [
                        ms for ms in flat_exposures
                        if all(it["linear_peak"] for it in flat_items if it["exposure_ms"] == ms)
                    ]
                    flat_energy = np.array([
                        np.mean([it["zero_disc_sum"] for it in flat_items if it["exposure_ms"] == ms])
                        for ms in flat_linear_exposures
                    ])
                    r2_flat = _r2(flat_energy, np.array(flat_linear_exposures))
                    common_exposure = flat_linear_exposures[-1] if flat_linear_exposures else None
                    record["exposure"] = {
                        "flat_sweep": flat_items,
                        "flat_linear_exposures_ms": flat_linear_exposures,
                        "flat_linear_r2": r2_flat,
                        "flat_linearity_metric": "zero_disc_sum vs exposure_ms",
                        "common_exposure_ms": common_exposure,
                        "flat_peak_at_common": max(
                            it["peak"] for it in flat_items if it["exposure_ms"] == common_exposure
                        ) if common_exposure else None,
                        "zero_order_center_xy": center_xy,
                    }
                    if common_exposure is None or len(flat_linear_exposures) < 4 or r2_flat < LINEAR_R2_MIN:
                        raise RuntimeError(
                            f"平场线性曝光窗未建立: exposures={flat_linear_exposures}, r2={r2_flat}"
                        )

                    # (2) 整形帧曝光阶梯 + 同曝光独立记录
                    shaped_items = []
                    for i, ms in enumerate(SHAPED_EXPOSURES_MS):
                        pair = [
                            grab(f"shaped_exp{i:02d}_r{r}", shaped_plate, ms)
                            for r in range(2)
                        ]
                        shaped_items.extend(pair)
                        if max(it["peak"] for it in pair) > LINEAR_UPPER:
                            break
                    shaped_common = grab("shaped_common", shaped_plate, common_exposure)
                    shaped_exposures = sorted({it["exposure_ms"] for it in shaped_items})
                    shaped_linear_exposures = [
                        ms for ms in shaped_exposures
                        if all(it["linear_peak"] for it in shaped_items if it["exposure_ms"] == ms)
                    ]
                    shaped_peaks = np.array([
                        np.mean([it["peak"] for it in shaped_items if it["exposure_ms"] == ms])
                        for ms in shaped_linear_exposures
                    ])
                    r2_shaped = _r2(shaped_peaks, np.array(shaped_linear_exposures))
                    # 调制探针：40px 周期倾斜光栅，证明 SLM 真在调制
                    ramp = np.mod(xx * (2 * np.pi / 40.0), 2 * np.pi)
                    probe = grab("modulation_probe", ramp, common_exposure)
                    flat_common_peak = max(
                        it["zero_disc_peak"] for it in flat_items if it["exposure_ms"] == common_exposure
                    )
                    mod_drop = 1.0 - probe["zero_disc_peak"] / max(1, flat_common_peak)
                    record["exposure"].update({
                        "shaped_sweep": shaped_items,
                        "shaped_linear_exposures_ms": shaped_linear_exposures,
                        "shaped_linear_r2": r2_shaped,
                        "shaped_linearity_metric": "mean peak vs exposure_ms",
                        "shaped_common": shaped_common,
                        "modulation_probe": probe,
                        "modulation_rel_drop": mod_drop,
                    })

                # 调制探针仅作诊断，不参与冻结曝光窗判据
                if args.phase in ("both", "exposure"):
                    record["exposure"]["shaped_zero_disc_suppression"] = (
                        shaped_common["zero_disc_sum"] / max(1.0, np.mean([
                            it["zero_disc_sum"] for it in flat_items if it["exposure_ms"] == common_exposure
                        ]))
                    )
                    record["exposure"]["criterion2_go"] = bool(
                        len(flat_linear_exposures) >= 4 and r2_flat >= LINEAR_R2_MIN
                        and len(shaped_linear_exposures) >= 4 and r2_shaped >= LINEAR_R2_MIN
                        and shaped_common["linear_peak"]
                    )

                # (3) 光瞳几何复测：双轴半平面随机相位刀口，单一非饱和曝光、2 次重复
                knife_exposure = common_exposure if args.phase in ("both", "exposure") else args.knife_exposure_ms
                if args.phase == "knife":
                    grab("knife_flat_ref", np.zeros((PANEL_H, PANEL_W)), knife_exposure)
                    if center_xy is None:
                        raise RuntimeError("刀口模式未能定位零级中心")
                    record["exposure"] = {
                        "mode": "knife_only",
                        "common_exposure_ms": knife_exposure,
                        "zero_order_center_xy": center_xy,
                    }
                geometry: dict[str, Any] = {"exposure_ms": knife_exposure, "axes": {}}
                for axis, grid, span in (("x", xx, PANEL_W), ("y", yy, PANEL_H)):
                    estimates = []
                    for repeat in range(KNIFE_REPEATS):
                        phase = np.random.default_rng(2024 + repeat).uniform(-np.pi, np.pi, (PANEL_H, PANEL_W))
                        values = []
                        for i, pos in enumerate(np.linspace(0, span, KNIFE_STEPS + 1)):
                            item = grab(f"knife_{axis}_{repeat}_{i:02d}", np.where(grid < pos, phase, 0.0), knife_exposure)
                            values.append(item["zero_disc_sum"])
                        record[f"knife_{axis}_{repeat}"] = values
                        estimates.append(_profile(values, span))
                    center = float(np.mean([e["center_px"] for e in estimates]))
                    width = float(np.mean([e["half_width_px"] for e in estimates]))
                    dc = float(np.ptp([e["center_px"] for e in estimates]) / 2)
                    dw = float(np.ptp([e["half_width_px"] for e in estimates]) / 2)
                    step = span / KNIFE_STEPS
                    compare = {}
                    for date, old_r in ARCHIVE_R_HALF[axis].items():
                        compare[date] = {
                            "archive_half_width_px": old_r,
                            "relative_diff": abs(width - old_r) / old_r,
                            "within_10pct": abs(width - old_r) / old_r <= RADIUS_REL_DIFF_MAX,
                        }
                    legacy = {
                        date: {
                            "archive_legacy_inward_px": old_r,
                            "relative_diff": abs(width - old_r) / old_r,
                        }
                        for date, old_r in ARCHIVE_LEGACY_R_HALF[axis].items()
                    }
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
                    }
                record["geometry"] = geometry
                record["criterion1_go"] = bool(
                    all(
                        a["repeatability_ok"] and a["any_archive_within_10pct"] and 0 < a["center_px"] < (PANEL_W if ax == "x" else PANEL_H)
                        for ax, a in geometry["axes"].items()
                    )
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
            "status": record["status"],
            "error": record.get("error"),
            "devices": record.get("devices"),
            "exposure": record.get("exposure"),
            "geometry": record.get("geometry"),
            "criterion1_go": record.get("criterion1_go"),
            "criterion2_go": record.get("exposure", {}).get("criterion2_go"),
        })
    print(json.dumps(record.get("exposure", {}).get("criterion2_go"), ensure_ascii=False))
    print(json.dumps(record.get("criterion1_go"), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
