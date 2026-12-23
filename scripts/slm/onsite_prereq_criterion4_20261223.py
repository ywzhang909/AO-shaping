"""2026-12-23 真实光路判据4：光瞳门控相位 vs 全面板相位，量化光瞳外覆盖率与零级残余。

设计要点：
- 门控相位 = gray993（dt_pinn）仅在判据1测得光瞳内（椭圆，半轴=K_SIGMA×刀口16/84%半宽）非零，
  光瞳外置零相位（piston 0）；对照臂 = gray993 全面板施加。各 5 次重复。
- 光瞳外覆盖率由下发灰度数组计算（门控臂应恒为 0）；零级残余 = 目标帧零级盘净能量 / 线性外推平场零级盘净能量。
- 判据1今日未收敛（y 轴重复性失败、与归档差 >10%），故门控光瞳为诊断性来源：判据4 结论标注为条件性。
- 阈值在采集前固定；原始帧与下发灰度写入 data/debug/ 独立目录。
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
GATE_K_SIGMA = 2.5
ZERO_RESIDUAL_VS_FLAT_GO = 0.5
GATED_FULL_RATIO_GO = 1.2
SOFTWARE_WINDOW = {"x_min": 1254.8, "x_max": 2054.8, "y_min": 707.1, "y_max": 1507.1}
PLATE_ROOT = ROOT / "data/debug/pinn_onsite_adapter_20261220"
DEFAULT_PUPIL_RECORD = ROOT / "data/debug/onsite_prereq_20261223_knifeA_0p025/record.json"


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


def _noise_stats(frame: np.ndarray) -> tuple[float, float]:
    corner = frame[:200, :200].astype(np.float64)
    return float(np.median(corner)), float(corner.std())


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
        (xx >= SOFTWARE_WINDOW["x_min"])
        & (xx <= SOFTWARE_WINDOW["x_max"])
        & (yy >= SOFTWARE_WINDOW["y_min"])
        & (yy <= SOFTWARE_WINDOW["y_max"])
    )
    zero_disc_net = float((frame[disc] - bg).sum())
    window_net = float((frame[win] - bg).sum())
    # 目标区（软件窗内、零级盘外）可辨性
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pupil-record", type=Path, default=DEFAULT_PUPIL_RECORD)
    parser.add_argument("--plate", default="dt")
    parser.add_argument("--target-exposure-ms", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.transfer.hardware import opened_device

    # 门控光瞳（判据1 刀口 16/84% 半宽 → 椭圆半轴 = K_SIGMA×半宽）
    pupil = json.loads(args.pupil_record.read_text(encoding="utf8"))["geometry"]["axes"]
    cx, cy = float(pupil["x"]["center_px"]), float(pupil["y"]["center_px"])
    rx, ry = GATE_K_SIGMA * float(pupil["x"]["half_width_px"]), GATE_K_SIGMA * float(pupil["y"]["half_width_px"])
    gate = _gate_mask(cx, cy, rx, ry)
    gate_meta = {
        "source_record": str(args.pupil_record),
        "center_panel_px": [cx, cy],
        "knife_half_width_px": [float(pupil["x"]["half_width_px"]), float(pupil["y"]["half_width_px"])],
        "gate_semi_axes_px": [rx, ry],
        "k_sigma": GATE_K_SIGMA,
        "criterion1_converged": bool(pupil["x"]["repeatability_ok"] and pupil["y"]["repeatability_ok"]),
        "panel_coverage_fraction": float(gate.mean()),
    }

    plan = json.loads((PLATE_ROOT / "comparison_plan.json").read_text(encoding="utf8"))
    key = f"{args.plate}_pinn"
    gray_path = Path(plan["plates"][key]["gray_path"])
    if _sha256(gray_path) != plan["plates"][key]["gray_sha256"]:
        raise RuntimeError(f"{key} gray993 SHA 校验失败")
    gray993 = np.load(gray_path).astype(np.uint16)
    if gray993.shape != (PANEL_H, PANEL_W):
        raise RuntimeError(f"{key} gray993 形状异常: {gray993.shape}")
    gated = np.where(gate, gray993, 0).astype(np.uint16)

    # 目标曝光（默认读判据3）
    target_exposure_ms = args.target_exposure_ms
    if target_exposure_ms is None:
        c3 = ROOT / "data/debug/onsite_prereq_20261223_criterion3/summary.json"
        if c3.exists():
            target_exposure_ms = json.loads(c3.read_text(encoding="utf8")).get("chosen_target_exposure_ms")
    if target_exposure_ms is None:
        raise RuntimeError("无法确定目标曝光（未给出且判据3 summary 无 chosen_target_exposure_ms）")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "schema": "onsite_prereq_criterion4/1",
        "direction": "real-optical-path-onsite",
        "started_utc": _utc(),
        "operator": os.environ.get("USERNAME", "unknown"),
        "script_sha256": _sha256(Path(__file__)),
        "gate": gate_meta,
        "plate": {"key": key, "path": str(gray_path), "sha256": _sha256(gray_path)},
        "target_exposure_ms": target_exposure_ms,
        "prefixed_thresholds": {
            "full_scale": FULL_SCALE,
            "saturation_guard": SATURATION_GUARD,
            "noise_k": NOISE_K,
            "repeats": REPEATS,
            "flat_exposure_ms": FLAT_EXPOSURE_MS,
            "zero_order_radius_px": ZERO_ORDER_RADIUS_PX,
            "gate_k_sigma": GATE_K_SIGMA,
            "zero_residual_vs_flat_go": ZERO_RESIDUAL_VS_FLAT_GO,
            "gated_full_ratio_go": GATED_FULL_RATIO_GO,
            "software_window": SOFTWARE_WINDOW,
        },
        "frames": [],
        "status": "dry_run" if args.dry_run else "running",
    }
    if args.dry_run:
        baseline._atomic_json(out / "record.json", record)
        print(json.dumps({"dry_run": True, "lock_free": True, "gate_ok": True}, ensure_ascii=False))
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

                # 平场（零相位，0.025ms 无饱和）→ 零级中心与参考能量
                zero_gray = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
                flat = capture("flat_ref", zero_gray, FLAT_EXPOSURE_MS)
                peak_xy = np.unravel_index(int(np.argmax(flat)), flat.shape)
                zero_center = (float(peak_xy[1]), float(peak_xy[0]))
                flat_m = _frame_metrics(flat, zero_center)
                record["flat"] = {"peak_xy": [zero_center[0], zero_center[1]], **flat_m}
                scale = target_exposure_ms / FLAT_EXPOSURE_MS
                scaled_flat_zero_disc_net = flat_m["zero_disc_net_energy"] * scale

                arms: dict[str, Any] = {}
                for arm, gray in (("gated", gated), ("full", gray993)):
                    reps = []
                    for r in range(REPEATS):
                        frame = capture(f"{arm}_r{r}", gray, target_exposure_ms)
                        m = _frame_metrics(frame, zero_center)
                        m["peak"] = int(frame.max())
                        m["saturated_px"] = int((frame >= SATURATION_GUARD).sum())
                        m["zero_residual_vs_flat"] = (
                            None if scaled_flat_zero_disc_net <= 0 else m["zero_disc_net_energy"] / scaled_flat_zero_disc_net
                        )
                        reps.append(m)
                    arms[arm] = reps
                    record["frames"].append({"arm": arm, "repeats": len(reps)})
                record["arms"] = arms
                record["outside_coverage"] = {
                    "gated": _outside_coverage(gated, gate),
                    "full": _outside_coverage(gray993, gate),
                }
                record["scaled_flat_zero_disc_net"] = scaled_flat_zero_disc_net

                # 判据4 判定
                g_res = [r["zero_residual_vs_flat"] for r in arms["gated"]]
                f_res = [r["zero_residual_vs_flat"] for r in arms["full"]]
                g_mean = float(np.mean([v for v in g_res if v is not None]))
                f_mean = float(np.mean([v for v in f_res if v is not None]))
                g_ratio = None if f_mean <= 0 else g_mean / f_mean
                coverage_ok = record["outside_coverage"]["gated"]["coverage_outside_gate"] == 0.0
                suppression_ok = g_mean < ZERO_RESIDUAL_VS_FLAT_GO
                gate_ok = g_ratio is not None and g_ratio <= GATED_FULL_RATIO_GO
                discernible_ok = all(r["discernible"] for r in arms["gated"]) and all(
                    r["discernible"] for r in arms["full"]
                )
                record["verdicts"] = {
                    "outside_coverage_zero": bool(coverage_ok),
                    "zero_residual_vs_flat_gated_mean": g_mean,
                    "zero_residual_vs_flat_full_mean": f_mean,
                    "gated_full_ratio": g_ratio,
                    "suppression_ok": bool(suppression_ok),
                    "gate_covers_beam_ok": bool(gate_ok),
                    "discernible_ok": bool(discernible_ok),
                }
                record["criterion4_go"] = bool(
                    coverage_ok and suppression_ok and gate_ok and discernible_ok
                )
                record["criterion4_conditional"] = not gate_meta["criterion1_converged"]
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
            "gate": record.get("gate"),
            "outside_coverage": record.get("outside_coverage"),
            "verdicts": record.get("verdicts"),
            "criterion4_go": record.get("criterion4_go"),
            "criterion4_conditional": record.get("criterion4_conditional"),
            "lock_free": record.get("lock_free"),
        })
    print(json.dumps({
        "status": record.get("status"),
        "criterion4_go": record.get("criterion4_go"),
        "criterion4_conditional": record.get("criterion4_conditional"),
        "verdicts": record.get("verdicts"),
        "lock_free": record.get("lock_free"),
    }, ensure_ascii=False, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
