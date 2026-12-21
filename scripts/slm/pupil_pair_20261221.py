"""一次开机完成双轴刀口与十字目标同曝光对照。"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

import target_phase_inversion_bench_capture_20261211 as baseline
from ao_shaping.drivers.ccd.common import create_camera
from ao_shaping.drivers.slm.santec import Santec
from ao_shaping.tools.kernels.device_mutex import DeviceLock
from ao_shaping.tools.slm.transfer.hardware import opened_device

PANEL = (1200, 1920)
EXPOSURE_MS = 0.025
STEPS = 32
METRICS = ("ee_roi", "cv", "target_pearson")


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError(reason)


def plates() -> dict[str, np.ndarray]:
    root = baseline.PLATES_DIR
    files = json.loads((root / "manifest.json").read_text(encoding="utf8"))["files"]
    result = {}
    for name in ("final", "inverted"):
        path = root / f"cross_{name}_phase_rad.npy"
        require(baseline._sha256_file(path) == files[path.name]["sha256"], str(path))
        result[name] = np.load(path)
        require(result[name].shape == PANEL and np.isfinite(result[name]).all(), name)
    require(
        np.array_equal(result["final"], np.load(root / "cross_transfer_phase_rad.npy")),
        "transfer != final",
    )
    return result


def profile(values: list[float], span: int) -> tuple[float, float]:
    decay = values[0] - values[-1]
    require(decay > 0.1 * values[0], "刀口衰减不足")
    fraction = (values[0] - np.asarray(values)) / decay
    # 随机相位半平面在半径40像素核内带来单点散斑起伏；反向跳变门只检查
    # 3点中心平滑后的剖面，仍保持原-0.1阈值，不掩盖持续反向或失去调制。
    smooth = np.convolve(np.pad(fraction, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    require(np.min(np.diff(smooth)) >= -0.1, "刀口反向跳变")
    points = np.linspace(0, span, STEPS + 1)
    left, mid, right = np.interp(
        [0.16, 0.5, 0.84], np.maximum.accumulate(fraction), points
    )
    return float(mid), float((right - left) / 2)


def run(
    cam: Any,
    slm: Any,
    out: Path,
    record: dict[str, Any],
    commands: dict[str, np.ndarray],
) -> None:
    slm.require_drive_board()
    record["wavelength_gray"] = list(map(int, slm.get_wavelength_info()))
    require(record["wavelength_gray"] == [1064, 993], "波长或灰阶不符")
    xy = np.load(baseline.PLATES_DIR / "camera_xy.npy")
    obj = baseline._load_target_objective("cross")
    x0, y0 = np.ceil(xy.min(axis=(0, 1))).astype(int)
    x1, y1 = np.floor(xy.max(axis=(0, 1))).astype(int)

    def grab(label: str, phase: np.ndarray, *, knife: bool = False) -> np.ndarray:
        require(not Path("bench.lock").exists(), "仓库哨兵已占用")
        gray = np.ascontiguousarray(
            slm.create_phase_from_array(phase, max_grayscale=993)
        )
        np.save(out / f"{label}_gray.npy", gray)
        slm.display_data(gray)
        time.sleep(0.5)
        exposure = float(cam.get_exposure_time_ms())
        require(abs(exposure - EXPOSURE_MS) < 1e-6, f"曝光读回 {exposure}")
        frame = baseline._read_frame(cam)
        np.save(out / f"{label}.npy", frame)
        peak = int(frame.max())
        window = int(frame[y0 : y1 + 1, x0 : x1 + 1].max())
        saturated = int(np.count_nonzero(frame >= 4015))
        record["frames"].append(
            dict(
                label=label,
                exposure_ms=exposure,
                peak=peak,
                window_peak=window,
                saturated_px=saturated,
                peak_xy=list(
                    map(int, np.unravel_index(frame.argmax(), frame.shape)[::-1])
                ),
            )
        )
        baseline._atomic_json(out / "record.json", record)
        require(not saturated, f"{label} 饱和")
        gate_peak = peak if label == "flat" else window
        require(
            knife or 2000 <= gate_peak <= 3600,
            f"{label} 峰值 {gate_peak} 超出2000–3600",
        )
        return frame

    flat = grab("flat", np.zeros(PANEL))
    cx, cy = record["frames"][0]["peak_xy"]
    yy, xx = np.ogrid[: flat.shape[0], : flat.shape[1]]
    core = (xx - cx) ** 2 + (yy - cy) ** 2 <= 40**2
    sampled = baseline._sample_window(flat, xy)
    frozen = dict(
        total_energy=float(flat.sum()),
        flat_core_mean_by_shape={"cross": float(sampled[obj.core].mean())},
        flat_centroid_xy=[cx, cy],
        zero_order_radius_px=40,
        dark_level_estimated=baseline._corner_dark_level(flat),
    )
    record["frozen"] = frozen
    require(frozen["flat_core_mean_by_shape"]["cross"] > 0, "平场核心均值无效")
    y, x = np.ogrid[: PANEL[0], : PANEL[1]]
    geometry = record["geometry"] = {}
    for axis, grid, span in [("x", x, PANEL[1]), ("y", y, PANEL[0])]:
        estimates = []
        for repeat in range(2):
            phase = np.random.default_rng(2024 + repeat).uniform(-np.pi, np.pi, PANEL)
            values = []
            for i, pos in enumerate(np.linspace(0, span, STEPS + 1)):
                frame = grab(
                    f"{axis}_{repeat}_{i:02}",
                    np.where(grid < pos, phase, 0.0),
                    knife=True,
                )
                values.append(float(frame[core].sum()))
            record[f"{axis}_{repeat}"] = values
            estimates.append(profile(values, span))
        center, width = np.mean(estimates, axis=0)
        dc, dw = np.ptp(estimates, axis=0) / 2
        step = span / STEPS
        geometry[axis] = dict(
            center=center,
            width=width,
            center_error=dc + step,
            width_error=dw + step,
            repeats=estimates,
        )
        require(
            max(dc, dw) <= step
            and width > dw + step
            and min(center, span - center) > width + dc + dw + 2 * step,
            "光瞳重复性或边界未通过",
        )
    a, b = geometry["x"], geometry["y"]
    record["asymmetry_resolved"] = bool(
        abs(a["width"] - b["width"]) > a["width_error"] + b["width_error"]
    )
    mask = ((x - a["center"]) / a["width"]) ** 2 + (
        (y - b["center"]) / b["width"]
    ) ** 2 <= 1
    for i in range(5):
        for name, phase in commands.items():
            frame = grab(f"{name}_{i}", np.where(mask, phase, 0.0))
            m = baseline._group_metrics(frame, xy, obj, frozen, "cross")
            record["frames"][-1]["metrics"] = {k: float(m[k]) for k in METRICS}
    record["medians"] = {
        name: {
            k: float(
                np.median(
                    [
                        row["metrics"][k]
                        for row in record["frames"]
                        if row["label"].startswith(name)
                    ]
                )
            )
            for k in METRICS
        }
        for name in commands
    }
    record["status"] = "complete"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    commands = plates()
    lock = DeviceLock.default("bench")
    require(not Path("bench.lock").exists() and not lock.is_locked(), "设备已占用")
    if not args.device:
        logger.info("离线相位与互斥检查通过")
        return
    out = Path("data/debug") / datetime.now(UTC).strftime("pupil_pair_%Y%m%dT%H%M%SZ")
    out.mkdir(exist_ok=False)
    logger.info("证据目录 {}", out)
    record = {
        "frames": [],
        "status": "stopped",
        "started": datetime.now(UTC).isoformat(),
    }
    try:
        with lock:
            require(not Path("bench.lock").exists(), "仓库哨兵已占用")
            with (
                opened_device(
                    create_camera(
                        "daheng", 0, exposure_time_ms=EXPOSURE_MS, bit_depth=12
                    ),
                    attempts=1,
                ) as cam,
                opened_device(
                    Santec(slm_number=1, wavelength=1064, video_mode=0), attempts=1
                ) as slm,
            ):
                run(cam, slm, out, record, commands)
    except (RuntimeError, ValueError, OSError, TimeoutError) as error:
        record["error"] = str(error)
        raise
    finally:
        record["finished"] = datetime.now(UTC).isoformat()
        record["lock_free"] = not lock.is_locked()
        baseline._atomic_json(out / "record.json", record)


if __name__ == "__main__":
    main()
