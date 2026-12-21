from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.tools.kernels.device_mutex import DeviceLock
from scripts.slm import probe_optical_path_validity as optical
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm import target_phase_tool_capture_20261211 as hardware


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_exposure(rows: list[dict[str, Any]], labels: set[str]) -> float:
    """Select only an actually measured exposure passing all plates in the plan."""
    passing: list[tuple[float, float]] = []
    for exposure in sorted({row["exposure_ms"] for row in rows}):
        group = [row for row in rows if row["exposure_ms"] == exposure]
        if {row["label"] for row in group} != labels or len(group) != len(labels):
            continue
        if not all(row["pass"] for row in group):
            continue
        peaks = [row["window_peak"] for row in group]
        margin = min(min(peaks) - 2000, 3600 - max(peaks))
        passing.append((margin, exposure))
    if not passing:
        raise legacy.CaptureHardStop("候选曝光中无全部成形盘共同通过的曝光；不修改门禁")
    return float(max(passing)[1])


def capture_frame(
    cam: Any, out: Path, label: str, exposure: float, bounds: dict[str, float] | None
) -> tuple[np.ndarray, dict[str, Any]]:
    frame = legacy._read_frame(cam)
    window = (
        frame
        if bounds is None
        else frame[
            int(np.ceil(bounds["y_min"])) : int(np.floor(bounds["y_max"])) + 1,
            int(np.ceil(bounds["x_min"])) : int(np.floor(bounds["x_max"])) + 1,
        ]
    )
    if window.size == 0:
        raise ValueError("冻结窗口为空")
    peak = int(window.max())
    saturated = int(np.count_nonzero(frame >= 4095))
    path = out / f"{label}.npy"
    np.save(path, frame, allow_pickle=False)
    if path.stat().st_size >= 100_000_000:
        raise legacy.CaptureHardStop("原始帧文件超过100MB")
    py, px = np.unravel_index(int(np.argmax(frame)), frame.shape)
    return frame, {
        "label": label,
        "path": str(path),
        "sha256": digest(path),
        "shape": list(frame.shape),
        "dtype": str(frame.dtype),
        "file_bytes": path.stat().st_size,
        "exposure_ms": exposure,
        "window_peak": peak,
        "full_frame_peak": int(frame.max()),
        "full_frame_peak_xy": [int(px), int(py)],
        "saturated_px": saturated,
        "pass": bool(2000 <= peak <= 3600 and saturated == 0),
        "captured_at_utc": hardware._utc_now(),
    }


def display(cam: Any, slm: Any, gray: np.ndarray, exposure: float) -> float:
    effective = legacy._set_exposure(cam, exposure)
    if abs(effective - exposure) > 0.0001:
        raise legacy.CaptureHardStop(f"曝光回读不符：{effective} != {exposure}")
    slm.display_data(np.ascontiguousarray(gray))
    time.sleep(0.5)
    for _ in range(3):
        legacy._read_frame(cam)
    return effective


class BorrowedDevice:
    """Let the existing optical probe reuse the single opened SDK handle."""

    def __init__(self, device: Any) -> None:
        self.device = device

    def __getattr__(self, name: str) -> Any:
        return getattr(self.device, name)

    def __enter__(self) -> Any:
        return self.device

    def __exit__(self, *_args: object) -> None:
        return None


def optical_probe(cam: Any, slm: Any, out: Path) -> None:
    import ao_shaping.drivers.ccd.common as camera_module
    import ao_shaping.drivers.slm.santec as slm_module

    camera_factory, slm_factory = camera_module.create_camera, slm_module.Santec
    camera_module.create_camera = lambda *_a, **_k: BorrowedDevice(cam)
    slm_module.Santec = lambda *_a, **_k: BorrowedDevice(slm)
    try:
        args = optical.build_parser().parse_args(
            [
                "--exposures",
                "0.02,0.027,0.034,0.04",
                "--defocus-exposure-ms",
                "0.034",
                "--defocus-amps",
                "0,0.5,1,-1",
                "--frames",
                "2",
                "--defocus-frames",
                "3",
                "--pupil-center",
                "1050,712",
                "--defocus-radius",
                "487",
                "--out-root",
                str(out / "optical"),
                "--session",
                "new_exposure",
                "--no-plot",
                "--wait-until-idle",
                "900",
            ]
        )
        if optical.run_probe(args) != 0:
            raise legacy.CaptureHardStop("六步光路前置探测未通过")
    finally:
        camera_module.create_camera, slm_module.Santec = camera_factory, slm_factory


def observe(
    cam: Any, slm: Any, args: argparse.Namespace, result: dict[str, Any]
) -> None:
    optical_probe(cam, slm, args.out)
    gray = np.load(args.probe_gray, allow_pickle=False)
    probe = np.load(args.probe_grid, allow_pickle=False)
    exposure = display(cam, slm, gray, 0.034)
    frame, record = capture_frame(cam, args.out, "observation", exposure, None)
    result["frames"].append(record)
    # 这是无目标校准探针，2000–3600门禁仅用于六个成形盘；探针须非饱和且可见。
    if record["saturated_px"] or record["full_frame_peak"] <= 100:
        raise legacy.CaptureHardStop("现场校准探针饱和或信噪比不足")
    pair = args.out / "observation_pair.npz"
    np.savez(pair, frame=frame, probe=probe, exposure_ms=np.asarray(exposure))
    result["observation_pair"] = {"path": str(pair), "sha256": digest(pair)}


def compare(
    cam: Any, slm: Any, args: argparse.Namespace, result: dict[str, Any]
) -> None:
    config = json.loads(args.plan.read_text(encoding="utf-8"))
    result["plan_sha256"] = digest(args.plan)
    bounds = config["geometry"]["software_window_bounds"]
    plates = {}
    for label, item in config["plates"].items():
        path = Path(item["gray_path"])
        if digest(path) != item["gray_sha256"]:
            raise ValueError(f"相位盘哈希不符：{label}")
        gray = np.load(path, allow_pickle=False)
        if gray.shape != (1200, 1920) or gray.dtype != np.dtype("uint16"):
            raise ValueError(f"相位盘格式不符：{label}")
        plates[label] = gray
    if len(plates) != 6:
        raise ValueError("曝光阶梯要求恰好六个成形盘")
    optical_probe(cam, slm, args.out)
    # 各曝光档预先声明；阶梯中失败的盘仅用于筛曝光，不能进入正式判定。
    rows = []
    for exposure in config["candidate_exposures_ms"]:
        for label, gray in plates.items():
            effective = display(cam, slm, gray, float(exposure))
            _, record = capture_frame(
                cam, args.out, f"ladder_{exposure:g}_{label}", effective, bounds
            )
            record["label"] = label
            rows.append(record)
            result["ladder"] = rows
            write_json(args.out / "capture_manifest.json", result)
    exposure = select_exposure(rows, set(plates))
    frozen = {
        **config,
        "frozen_at_utc": hardware._utc_now(),
        "exposure_ms": exposure,
        "flat_exposure_ms": 0.034,
        "flat_extrapolation_factor": exposure / 0.034,
        "selection": "六盘实测共同通过，选择距2000/3600最近边界余量最大的候选档",
        "denominator": "full-frame flat E(0) at0.034ms * E_new/0.034; uncorrected",
        "group_rule": "各指标先取组中位数，再三指标同时优于transfer",
        "instance_rule": "按重复序号配对，EE↑且CV↓且Pearson↑才计胜",
        "diagnostics_only": "扣台基/扣零级不参与冻结判定",
    }
    write_json(args.out / "frozen_config.json", frozen)
    result["frozen_config_sha256"] = digest(args.out / "frozen_config.json")
    effective = display(cam, slm, np.zeros((1200, 1920), dtype=np.uint16), 0.034)
    for repeat in range(args.repeats):
        _, record = capture_frame(cam, args.out, f"flat_{repeat:03d}", effective, None)
        result["frames"].append(record)
        if not record["pass"]:
            raise legacy.CaptureHardStop(f"正式flat门禁失败：{record}")
    flat_records = list(result["frames"])
    flat_energies = [
        float(np.load(item["path"], allow_pickle=False).sum(dtype=np.float64))
        for item in flat_records
    ]
    flat_peak_xy = np.asarray([item["full_frame_peak_xy"] for item in flat_records])
    result["frozen_denominators"] = {
        "total_energy": float(np.median(flat_energies)) * exposure / 0.034,
        "flat_native_total_energies": flat_energies,
        "flat_exposure_ms": 0.034,
        "shaping_exposure_ms": exposure,
        "exposure_factor": exposure / 0.034,
        "flat_centroid_xy": np.median(flat_peak_xy, axis=0).tolist(),
        "flat_position_estimator": "median of flat full-frame peak positions",
        "zero_order_radius_px": 40.0,
        "frozen_at_utc": hardware._utc_now(),
        "note": "全帧未扣减平场能量中位数按曝光比外推；分子分母异曝光",
    }
    write_json(args.out / "frozen_denominators.json", result["frozen_denominators"])
    write_json(args.out / "capture_manifest.json", result)
    # 同重复序号按形状交错方法，避免一方法整组独占一个时间段。
    for repeat in range(args.repeats):
        for label, gray in plates.items():
            effective = display(cam, slm, gray, exposure)
            _, record = capture_frame(
                cam, args.out, f"{label}_{repeat:03d}", effective, bounds
            )
            result["frames"].append(record)
            write_json(args.out / "capture_manifest.json", result)
            if not record["pass"]:
                raise legacy.CaptureHardStop(f"正式成形帧门禁失败：{record}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["observe", "compare"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe-gray", type=Path)
    parser.add_argument("--probe-grid", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--wait-until-idle", type=float, default=900)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    lock = DeviceLock.default("bench")
    if not lock.acquire(timeout=args.wait_until_idle):
        raise RuntimeError(f"设备被占用：{lock.holder()}")
    result: dict[str, Any] = {
        "command": sys.argv,
        "acquired_at": hardware._utc_now(),
        "status": "pending",
        "frames": [],
        "mode": args.mode,
    }
    cam = slm = None
    cam_open = slm_open = usable = False
    errors: list[str] = []
    code = 3
    try:
        time.sleep(args.post_acquire_delay_s)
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
        cam = create_camera("daheng", cam_id=0, exposure_time_ms=0.034, bit_depth=12)
        hardware._open_once(cam, "相机")
        cam_open = True
        if args.mode == "observe":
            observe(cam, slm, args, result)
        else:
            compare(cam, slm, args, result)
        result["status"] = "ok"
        code = 0
    except Exception as exc:  # 保留主错误，finally确保物理设备关闭及证据落盘。
        result.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        logger.exception("采集停止，不重试SDK或修改门禁")
    finally:
        release = hardware._shutdown_sequence(
            cam,
            slm,
            cam_opened=cam_open,
            slm_opened=slm_open,
            slm_reset_enabled=usable,
            panel_shape=(1200, 1920),
            lock=None,
            close_errors=errors,
        )
        lock.release()
        release["lock_release"] = {
            "released": not lock.is_locked(),
            "at_utc": hardware._utc_now(),
        }
        if errors:
            code = 3
        result.update(release=release, released_at=hardware._utc_now(), exit_code=code)
        write_json(args.out / "capture_manifest.json", result)
        optical._write_pending_record()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
