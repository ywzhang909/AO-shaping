"""v4 on-site comparison capture (do not touch v3 or frozen modules).

Differences from v3 ``machine_capture.py``:
  * flat exposure is a CLI parameter (v3 hard-coded 0.034 ms);
  * the six-step optical probe is NOT repeated here (done as step 1);
  * the formal flat gate uses exactly 3 frames with a <=10% peak drift gate;
  * the frozen denominator uses E_new / E_flat_new;
  * the metric source is target_phase_inversion_bench_capture_20261211.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.tools.kernels.device_mutex import DeviceLock
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm import target_phase_tool_capture_20261211 as hardware
from scripts.slm.target_phase_net_20261214 import machine_capture as base

DEFAULT_FLAT_EXPOSURE_MS = 0.022
METRIC_SOURCE = (
    "scripts/slm/target_phase_inversion_bench_capture_20261211.py:"
    "_freeze_denominators/_group_metrics"
)
GEOMETRY_NOTE = (
    "CCD 坐标：目标边长 600 CCD px，中心 (1654.8, 1107.1)，"
    "相对零级中心 (1234, 1106) 离轴约 421 px；不是“600 px 离轴”。"
)


def observe(cam: Any, slm: Any, args: argparse.Namespace, result: dict[str, Any]) -> None:
    gray = np.load(args.probe_gray, allow_pickle=False)
    probe = np.load(args.probe_grid, allow_pickle=False)
    exposure = base.display(cam, slm, gray, float(args.flat_exposure_ms))
    frame, record = base.capture_frame(cam, args.out, "observation", exposure, None)
    result["frames"].append(record)
    base.write_json(args.out / "capture_manifest.json", result)
    # 无目标校准探针不受 2000–3600 门禁约束，但必须非饱和且有信号。
    if record["saturated_px"] or record["full_frame_peak"] <= 100:
        raise legacy.CaptureHardStop("现场校准探针饱和或信噪比不足")
    pair = args.out / "observation_pair.npz"
    np.savez(pair, frame=frame, probe=probe, exposure_ms=np.asarray(exposure))
    result["observation_pair"] = {"path": str(pair), "sha256": base.digest(pair)}
    base.write_json(args.out / "capture_manifest.json", result)


def compare(cam: Any, slm: Any, args: argparse.Namespace, result: dict[str, Any]) -> None:
    config = json.loads(args.plan.read_text(encoding="utf-8"))
    result["plan_sha256"] = base.digest(args.plan)
    bounds = config["geometry"]["software_window_bounds"]
    plates: dict[str, np.ndarray] = {}
    for label, item in config["plates"].items():
        path = Path(item["gray_path"])
        if base.digest(path) != item["gray_sha256"]:
            raise ValueError(f"相位盘哈希不符：{label}")
        gray = np.load(path, allow_pickle=False)
        if gray.shape != (1200, 1920) or gray.dtype != np.dtype("uint16"):
            raise ValueError(f"相位盘格式不符：{label}")
        plates[label] = gray
    if len(plates) != 6:
        raise ValueError("曝光阶梯要求恰好六个成形盘")

    flat_exposure = float(args.flat_exposure_ms)
    effective_flat = base.display(
        cam, slm, np.zeros((1200, 1920), dtype=np.uint16), flat_exposure
    )
    flat_records = []
    for repeat in range(3):
        _, record = base.capture_frame(
            cam, args.out, f"flat_{repeat:03d}", effective_flat, None
        )
        result["frames"].append(record)
        flat_records.append(record)
        base.write_json(args.out / "capture_manifest.json", result)
        if not record["pass"]:
            raise legacy.CaptureHardStop(f"正式flat门禁失败：{record}")
    peaks = [float(r["window_peak"]) for r in flat_records]
    central = float(np.median(peaks))
    drift = (float(max(peaks)) - float(min(peaks))) / central
    result["flat_gate"] = {
        "exposure_ms": effective_flat,
        "window_peaks": peaks,
        "median_peak": central,
        "peak_drift_fraction": drift,
        "gate": "peak in [2000,3600], sat=0, three-frame drift <= 10%",
        "target_band": "2050-3450",
        "pass": bool(drift <= 0.10),
    }
    base.write_json(args.out / "capture_manifest.json", result)
    if drift > 0.10:
        raise legacy.CaptureHardStop("平场三帧峰值漂移超过10%：光路不稳定，停止")

    # 平场线性检查：外推系数 E_new/E_flat_new 的前提。用扣暗全帧总能量（非峰值），
    # 过原点拟合，记录最大相对残差；超限 => needs-decision，不冻结、不放宽门禁。
    lin_rows = []
    for lin_exp in args.linearity_exposures_ms:
        eff = base.display(cam, slm, np.zeros((1200, 1920), dtype=np.uint16), float(lin_exp))
        frame, record = base.capture_frame(cam, args.out, f"flatlin_{lin_exp:g}", eff, None)
        result["frames"].append(record)
        dark = float(legacy._corner_dark_level(frame))
        net = float(np.asarray(frame, dtype=np.float64).sum()) - dark * frame.size
        lin_rows.append({"exposure_ms": eff, "dark_level": dark, "net_total": net,
                         "saturated_px": record["saturated_px"],
                         "window_peak": record["window_peak"]})
        base.write_json(args.out / "capture_manifest.json", result)
        if record["saturated_px"]:
            raise legacy.CaptureHardStop(f"线性检查帧饱和：{lin_exp} ms")
    x = np.asarray([r["exposure_ms"] for r in lin_rows])
    y = np.asarray([r["net_total"] for r in lin_rows])
    slope = float((x * y).sum() / (x * x).sum())
    resid = (y - slope * x) / (slope * x)
    max_resid = float(np.max(np.abs(resid)))
    result["flat_linearity"] = {
        "rows": lin_rows, "slope_per_ms": slope,
        "relative_residuals": resid.tolist(), "max_abs_relative_residual": max_resid,
        "gate": f"through-origin fit of dark-subtracted total, max|resid| <= {args.linearity_gate}",
        "pass": bool(max_resid <= args.linearity_gate),
    }
    base.write_json(args.out / "capture_manifest.json", result)
    if max_resid > args.linearity_gate:
        raise legacy.CaptureHardStop(
            f"needs-decision: 平场线性残差 {max_resid:.3f} 超限，外推分母不成立")

    rows = []
    for exposure in config["candidate_exposures_ms"]:
        for label, gray in plates.items():
            effective = base.display(cam, slm, gray, float(exposure))
            _, record = base.capture_frame(
                cam, args.out, f"ladder_{exposure:g}_{label}", effective, bounds
            )
            record["label"] = label
            record["gate_reason"] = (
                "ok" if record["pass"] else
                "saturated" if record["saturated_px"] else
                "peak<2000" if record["window_peak"] < 2000 else "peak>3600"
            )
            rows.append(record)
            result["ladder"] = rows
            base.write_json(args.out / "capture_manifest.json", result)
    exposure = base.select_exposure(rows, set(plates))
    factor = exposure / flat_exposure
    frozen = {
        **config,
        "frozen_at_utc": hardware._utc_now(),
        "exposure_ms": exposure,
        "flat_exposure_ms": flat_exposure,
        "flat_extrapolation_factor": factor,
        "geometry_note": GEOMETRY_NOTE,
        "metric_source": METRIC_SOURCE,
        "flat_gate": result["flat_gate"],
        "flat_linearity": result["flat_linearity"],
        "selection": "六盘实测共同通过，选择距2000/3600最近边界余量最大的候选档",
        "denominator": (
            "full-frame flat at E_flat_new * (E_new / E_flat_new); "
            "分子分母异曝光，分母为线性外推"
        ),
        "group_rule": "各指标先取组中位数，再三指标同时优于transfer",
        "instance_rule": "按重复序号配对，EE↑且CV↓且Pearson↑才计胜",
        "diagnostics_only": "扣台基/扣零级不参与冻结判定",
    }
    base.write_json(args.out / "frozen_config.json", frozen)
    result["frozen_config_sha256"] = base.digest(args.out / "frozen_config.json")
    base.write_json(args.out / "capture_manifest.json", result)

    for repeat in range(args.repeats):
        for label, gray in plates.items():
            effective = base.display(cam, slm, gray, exposure)
            _, record = base.capture_frame(
                cam, args.out, f"{label}_{repeat:03d}", effective, bounds
            )
            result["frames"].append(record)
            base.write_json(args.out / "capture_manifest.json", result)
            if not record["pass"]:
                raise legacy.CaptureHardStop(f"正式成形帧门禁失败：{record}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["observe", "compare"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe-gray", type=Path)
    parser.add_argument("--probe-grid", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--flat-exposure-ms", type=float, default=DEFAULT_FLAT_EXPOSURE_MS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--linearity-exposures-ms", type=float, nargs="+",
                        default=[0.020, 0.022, 0.024, 0.026])
    parser.add_argument("--linearity-gate", type=float, default=0.05)
    parser.add_argument("--wait-until-idle", type=float, default=900)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210)
    args = parser.parse_args(argv)
    if args.mode == "compare" and args.plan is None:
        parser.error("compare 模式需要 --plan")
    if args.mode == "observe" and (args.probe_gray is None or args.probe_grid is None):
        parser.error("observe 模式需要 --probe-gray 与 --probe-grid")
    args.out.mkdir(parents=True, exist_ok=False)

    lock = DeviceLock.default("bench")
    if not lock.acquire(timeout=args.wait_until_idle):
        raise RuntimeError(f"设备被占用：{lock.holder()}")
    result: dict[str, Any] = {
        "command": [str(Path(__file__).resolve()), *(argv if argv else sys.argv[1:])],
        "acquired_at": hardware._utc_now(),
        "status": "pending",
        "frames": [],
        "mode": args.mode,
        "flat_exposure_ms_requested": float(args.flat_exposure_ms),
    }
    cam = slm = None
    cam_open = slm_open = usable = False
    errors: list[str] = []
    code = 3
    try:
        time.sleep(float(args.post_acquire_delay_s))
        if hardware.REPO_BENCH_LOCK.exists() or hardware._camera_occupiers():
            raise legacy.CaptureHardStop("锁后仍有设备占用，未尝试SDK打开")
        from ao_shaping.drivers.ccd.common import create_camera
        from ao_shaping.drivers.slm.santec import Santec

        slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
        hardware._open_once(slm, "SLM")
        slm_open = True
        slm.require_drive_board()
        usable = True
        if list(slm.get_wavelength_info()) != [1064, 993]:
            raise legacy.CaptureHardStop("波长/2π灰度回读不符")
        cam = create_camera(
            "daheng", cam_id=0,
            exposure_time_ms=float(args.flat_exposure_ms), bit_depth=12,
        )
        hardware._open_once(cam, "相机")
        cam_open = True
        if args.mode == "observe":
            observe(cam, slm, args, result)
        else:
            compare(cam, slm, args, result)
        result["status"] = "ok"
        code = 0
    except Exception as exc:
        result.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        logger.exception("采集停止，不重试SDK或修改门禁")
    finally:
        release = hardware._shutdown_sequence(
            cam, slm,
            cam_opened=cam_open, slm_opened=slm_open,
            slm_reset_enabled=usable,
            panel_shape=(1200, 1920), lock=None, close_errors=errors,
        )
        lock.release()
        release["lock_release"] = {
            "released": not lock.is_locked(), "at_utc": hardware._utc_now(),
        }
        if errors:
            code = 3
        result.update(release=release, released_at=hardware._utc_now(), exit_code=code)
        base.write_json(args.out / "capture_manifest.json", result)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
