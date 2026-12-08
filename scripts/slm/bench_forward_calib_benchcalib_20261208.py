"""Bench-side evidence for the 2026-12-08 frozen-forward calibration.

This script is the on-device half of the task.  It never writes a second FFT
implementation: it only (a) replays the eight archived pilot phases on the real
SLM, (b) captures flat/dark/gated probes under the same exposure policy, and
(c) measures the flat-field PSF and the flat:shaping exposure ratio offline.
The corresponding offline proxy layers live in ``forward_recalib_20261208.py``
(read-only from this script's point of view).

Commands
--------
    python scripts/slm/bench_forward_calib_benchcalib_20261208.py capture \
        --out data/debug/bench_forward_calib_20261208/replay \
        --wait-until-idle 600
    python scripts/slm/bench_forward_calib_benchcalib_20261208.py analyze \
        --out data/debug/bench_forward_calib_20261208/replay \
        --evidence data/debug/bench_forward_calib_20261208/analysis.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "libs", ROOT / "scripts"):
    _text = str(_candidate)
    if _text not in sys.path:
        sys.path.insert(0, _text)

from ao_shaping.tools.kernels import device_mutex
from ao_shaping.tools.kernels.device_mutex import DeviceLock
from ao_shaping.tools.slm.transfer.capture import clock
from ao_shaping.tools.slm.transfer.hardware import (
    opened_device,
    prepare_camera_sdk,
)

PILOT = ROOT / "data/debug/slm_transfer/pilot_multishape_20261128_4shapes"
PANEL_H, PANEL_W = 1200, 1920
PUPIL_CENTRE = (1050.0, 712.5)
PUPIL_RADIUS = 262.0
CCD_PIXEL_UM = 2.2
WINDOW_STEP_CCD_PX = 2.0
CCD_PER_CAMERA_PX = 2.0  # 2592x1944 CCD -> 1296x972 camera frame (binning 2)
CAMERA_PX_PER_MODEL_PX = 0.9231234723925487
EXPOSURE_SCALE = 0.2 / 0.05  # shaping exposure / flat exposure, both here and in pilot

# Frozen task-ROI geometry.  Frozen *before* the 2026-12-08 capture so every
# number below is derived from one stated chain: 1 CCD px = 2.2 um and 1 camera
# px = 2 CCD px (binning 2).
TASK_WINDOW_UM = 220.0                      # full task window width
TASK_WINDOW_CCD_PX = round(TASK_WINDOW_UM / CCD_PIXEL_UM)      # 100, exact
TASK_WINDOW_HALF_CCD_PX = TASK_WINDOW_CCD_PX / 2.0             # 50
TASK_TARGET_EDGE_UM = 80.0                    # full task target edge
TASK_TARGET_EDGE_CCD_PX = TASK_TARGET_EDGE_UM / CCD_PIXEL_UM  # 36.3636.., not integral
#: Half-span used for the target crop.  Rounded *up* so the crop always contains
#: the whole 80 um target; the resulting physical span and its excess over the
#: nominal target are both recorded, never silently rounded away.
TASK_TARGET_HALF_CCD_PX = math.ceil(TASK_TARGET_EDGE_CCD_PX / 2.0)   # 19
# Historical pilot window, measured off the archived grid (capture_*.npz):
# ``camera_xy`` is (221, 221, 2) with step 2.0 CCD px, so ``window_span=220`` is a
# HALF-span in CCD px and the grid is endpoint-inclusive (2*220+1 = 221 samples,
# spanning 440 CCD px = 968 um = 4.36x the 220 um task window).
PILOT_GRID_SAMPLES = 221
PILOT_WINDOW_HALF_CCD_PX = 220.0
PILOT_WINDOW_FULL_CCD_PX = 440.0
#: Camera-native sampling of the frozen task window: 51 samples, 2 CCD px apart,
#: spanning exactly 100 CCD px = 220 um.
TASK_WINDOW_SAMPLES = int(round(TASK_WINDOW_CCD_PX / WINDOW_STEP_CCD_PX)) + 1
#: Camera-native sampling of the frozen target crop: 20 samples, 2 CCD px apart,
#: spanning exactly 38 CCD px = 83.6 um.
TASK_TARGET_SAMPLES = int(round(2.0 * TASK_TARGET_HALF_CCD_PX / WINDOW_STEP_CCD_PX)) + 1


def task_roi_geometry() -> dict[str, Any]:
    """Every length in the ROI chain, each with its unit, decided before capture."""
    return {
        "ccd_pixel_um": CCD_PIXEL_UM,
        "ccd_per_camera_px": CCD_PER_CAMERA_PX,
        "camera_pixel_um": CCD_PIXEL_UM * CCD_PER_CAMERA_PX,
        "task_window": {
            "full_um": TASK_WINDOW_UM,
            "full_ccd_px": TASK_WINDOW_CCD_PX,
            "half_ccd_px": TASK_WINDOW_HALF_CCD_PX,
            "half_camera_px": TASK_WINDOW_HALF_CCD_PX / CCD_PER_CAMERA_PX,
            "camera_samples_in_crop": 2 * int(TASK_WINDOW_HALF_CCD_PX / CCD_PER_CAMERA_PX) + 1,
            "note": "100 CCD px is exact; the crop spans 100 CCD px edge to edge and "
                    "holds 51 camera samples (25 per side, endpoint inclusive).",
        },
        "task_target": {
            "full_um": TASK_TARGET_EDGE_UM,
            "full_ccd_px": TASK_TARGET_EDGE_CCD_PX,
            "half_ccd_px_exact": TASK_TARGET_EDGE_CCD_PX / 2.0,
            "frozen_half_ccd_px": TASK_TARGET_HALF_CCD_PX,
            "sampling_step_ccd_px": WINDOW_STEP_CCD_PX,
            "camera_samples_in_crop": TASK_TARGET_SAMPLES,
            "crop_step_ccd_px": 2.0 * TASK_TARGET_HALF_CCD_PX / (TASK_TARGET_SAMPLES - 1),
            "physical_span_ccd_px": 2.0 * TASK_TARGET_HALF_CCD_PX,
            "physical_span_um": 2.0 * TASK_TARGET_HALF_CCD_PX * CCD_PIXEL_UM,
            "excess_over_target_um": 2.0 * TASK_TARGET_HALF_CCD_PX * CCD_PIXEL_UM
                                     - TASK_TARGET_EDGE_UM,
            "note": "36.36 CCD px is not integral; frozen half-span 19 CCD px gives "
                    "an 83.6 um crop that contains the 80 um target (+4.5%).  At the "
                    "camera-native 2 CCD px step the crop holds 20 samples "
                    "(38 CCD px / 19 steps); a 39-sample crop would need a 1 CCD px "
                    "step, which the binned 1296x972 camera frame cannot resolve.",
        },
        "pilot_historical_window": {
            "window_span_config_px": PILOT_WINDOW_HALF_CCD_PX,
            "meaning": "half-span in CCD px",
            "grid_samples_per_side": PILOT_GRID_SAMPLES,
            "grid_samples_note": "2*220+1 = 221, endpoint inclusive (+1, not 441)",
            "full_window_ccd_px": PILOT_WINDOW_FULL_CCD_PX,
            "full_window_um": PILOT_WINDOW_FULL_CCD_PX * CCD_PIXEL_UM,
            "task_window_ratio": PILOT_WINDOW_FULL_CCD_PX / TASK_WINDOW_CCD_PX,
        },
        "pilot_historical_core": {
            "core_samples_per_side": 37,
            "core_span_ccd_px": 72.0,
            "core_span_um": 72.0 * CCD_PIXEL_UM,
            "ratio_to_task_target": 72.0 * CCD_PIXEL_UM / TASK_TARGET_EDGE_UM,
            "config_side_px": 80.0,
            "config_side_um": 80.0 * CCD_PIXEL_UM,
            "note": "config side=80 px would be 176 um if read as a pitch span; the "
                    "materialised core mask measured on every capture_*.npz is 37x37 "
                    "samples spanning 72 CCD px = 158.4 um.  Both are ~2x the task "
                    "target edge; the measured value is the one used.",
        },
    }


def task_roi_crop(
    frame: np.ndarray, centre_ccd_px: tuple[float, float], half_ccd_px: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Crop ``frame`` (camera px) to a symmetric ROI of ``half_ccd_px`` CCD px.

    Returns the crop and the index boundaries actually used, so a review can see
    which indices were taken and how they map back to CCD px.
    """
    array = np.asarray(frame)
    cy = int(round(float(centre_ccd_px[1]) / CCD_PER_CAMERA_PX))
    cx = int(round(float(centre_ccd_px[0]) / CCD_PER_CAMERA_PX))
    half_camera = int(round(half_ccd_px / CCD_PER_CAMERA_PX))
    y0, y1 = max(cy - half_camera, 0), min(cy + half_camera + 1, array.shape[0])
    x0, x1 = max(cx - half_camera, 0), min(cx + half_camera + 1, array.shape[1])
    info = {
        "centre_ccd_px": [float(centre_ccd_px[0]), float(centre_ccd_px[1])],
        "centre_camera_px": [cx, cy],
        "requested_half_ccd_px": float(half_ccd_px),
        "crop_index": {"x0": x0, "x1": x1, "y0": y0, "y1": y1},
        "crop_samples": [y1 - y0, x1 - x0],
        "span_ccd_px": [(y1 - y0 - 1) * CCD_PER_CAMERA_PX,
                        (x1 - x0 - 1) * CCD_PER_CAMERA_PX],
    }
    return array[y0:y1, x0:x1], info


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _acquire(args: argparse.Namespace) -> DeviceLock:
    verdict = device_mutex.wait_until_idle(
        float(args.wait_until_idle),
        slm_number=int(args.slm_number),
        cam_id=int(args.cam_id),
        cam_type="daheng",
        exposure_ms=0.2,
        own_paths=[Path(__file__).resolve()],
    )
    if not verdict.ok:
        raise SystemExit(
            f"设备不可用 ({verdict.status}/{verdict.kind}): "
            f"{verdict.headline()} —— {verdict.remedy or verdict.detail}"
        )
    lock = verdict.lock if verdict.lock is not None else DeviceLock.default()
    if not lock.is_locked():
        lock.acquire(timeout=0.0)
    return lock


def _grab(camera: Any, frames: int, settle_s: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if settle_s > 0:
        time.sleep(settle_s)
    images: list[np.ndarray] = []
    stamps: list[dict[str, Any]] = []
    for _ in range(int(frames)):
        stamp = clock()
        image = np.asarray(camera.get_numpy_image(n_sample=1, skip_first=False)).copy()
        stamps.append(dict(**stamp, end_monotonic_ns=time.monotonic_ns()))
        images.append(image)
    return np.stack(images), stamps


def _gated_gray(slm: Any, phase: np.ndarray) -> np.ndarray:
    yy, xx = np.mgrid[0 : phase.shape[0], 0 : phase.shape[1]]
    mask = ((xx - PUPIL_CENTRE[0]) ** 2 + (yy - PUPIL_CENTRE[1]) ** 2) <= PUPIL_RADIUS**2
    return slm.create_phase_from_array(np.asarray(phase, dtype=np.float64) * mask)


def cmd_capture(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"输出目录非空 (加 --force 才会复用): {out}")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "bench-forward-calib-capture/v1",
        "created_utc": _utc(),
        "pilot_dir": str(PILOT.relative_to(ROOT)),
        "pilot_config_sha256": _sha256(PILOT / "config.json"),
        "frames_per_condition": int(args.frames),
        "settle_s": float(args.settle_s),
        "pupil_centre_panel_px": list(PUPIL_CENTRE),
        "pupil_radius_panel_px": PUPIL_RADIUS,
        "conditions": [],
    }
    lock = _acquire(args)
    acquired = _utc()
    try:
        from ao_shaping.drivers.ccd.common import create_camera, get_camera_exposure_range
        from ao_shaping.drivers.slm.santec import Santec

        prepare_camera_sdk("daheng")
        # --- frozen task-ROI geometry: the units that every later number is quoted in --
        manifest["task_roi_geometry"] = task_roi_geometry()
        with opened_device(
            create_camera("daheng", int(args.cam_id), exposure_time_ms=0.05, bit_depth=12)
        ) as camera:
            low, high = get_camera_exposure_range(camera)
            manifest["camera_exposure_range_ms"] = [float(low), float(high)]
            with opened_device(
                Santec(slm_number=int(args.slm_number), wavelength=1064, video_mode=0)
            ) as slm:
                slm.set_phase_overlay(None)
                info = slm.get_device_info() or {}
                manifest["devices"] = {
                    "slm": {key: str(value) for key, value in info.items()},
                    "camera_model": "Daheng NIR",
                    "cam_id": int(args.cam_id),
                    "bit_depth": 12,
                }
                flat_gray = slm.create_phase_from_array(
                    np.zeros((PANEL_H, PANEL_W), dtype=np.float64)
                )

                def record(label: str, exposure_ms: float, images: np.ndarray,
                           stamps: list[dict[str, Any]], source: str | None = None) -> None:
                    name = f"{label}_{exposure_ms:g}ms.npy"
                    np.save(out / name, images)
                    row = {
                        "label": label,
                        "file": name,
                        "sha256": _sha256(out / name),
                        "exposure_ms": float(exposure_ms),
                        "shape": list(images.shape),
                        "stamps": stamps,
                    }
                    if source is not None:
                        row["source"] = source
                        row["source_sha256"] = _sha256(PILOT / source)
                    manifest["conditions"].append(row)

                for exposure in (0.05, 0.2):
                    camera.reset_exposure_time(exposure)
                    slm.display_data(flat_gray)
                    images, stamps = _grab(camera, args.frames, args.settle_s)
                    record("flat", exposure, images, stamps)
                camera.reset_exposure_time(0.2)
                # NOTE: the frozen forward never models a blocked panel, and the
                # panel keeps whatever phase was last written, so this "dark"
                # frame is NOT a dark frame -- it saturates the arm.  It is kept
                # (labelled) only because its brightest pixels bound the readout
                # noise floor; the real bias comes from the corner proxy, which
                # pilot_analysis.json already uses.
                images, stamps = _grab(camera, args.frames, args.settle_s)
                record("dark", 0.2, images, stamps)

                rows = json.loads((PILOT / "manifest.json").read_text(encoding="utf-8"))
                for row in rows:
                    source = str(row["file"])
                    with np.load(PILOT / source) as saved:
                        gray = np.asarray(saved["panel_gray"]).copy()
                    slm.display_data(gray)
                    images, stamps = _grab(camera, args.frames, args.settle_s)
                    record(f"phase_{row['label']}", 0.2, images, stamps, source)

                with np.load(PILOT / "capture_0007.npz") as saved:
                    panel_phase = np.asarray(saved["panel_phase"]).copy()
                for label, gray in (
                    ("probe_ungated", slm.create_phase_from_array(panel_phase)),
                    ("probe_pupil_gated", _gated_gray(slm, panel_phase)),
                ):
                    slm.display_data(gray)
                    images, stamps = _grab(camera, args.frames, args.settle_s)
                    record(label, 0.2, images, stamps, "capture_0007.npz")

                slm.display_data(flat_gray)
                camera.reset_exposure_time(0.05)
    finally:
        released = _utc()
        lock.release()
    manifest["occupancy"] = {
        "acquired_utc": acquired,
        "released_utc": released,
        "released_cleanly": True,
    }
    (out / "capture_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"capture -> {out} ({len(manifest['conditions'])} conditions)")
    return 0


def _fwhm_xy(image: np.ndarray) -> tuple[float, float] | None:
    """Contiguous half-maximum run through the peak, in array (row, col) order."""
    frame = np.asarray(image, dtype=np.float64)
    peak_index = np.unravel_index(int(np.argmax(frame)), frame.shape)
    threshold = 0.5 * float(frame[peak_index])
    if threshold <= 0:
        return None
    widths: list[float] = []
    for axis in (1, 0):
        line = frame[peak_index[0], :] if axis == 1 else frame[:, peak_index[1]]
        centre = peak_index[axis]
        above = line >= threshold
        left = centre
        while left > 0 and above[left - 1]:
            left -= 1
        right = centre
        while right < above.size - 1 and above[right + 1]:
            right += 1
        widths.append(float(right - left + 1))
    return widths[0], widths[1]


def _sample_window(image: np.ndarray, grid: np.ndarray, ccd_per_camera: float = 1.0) -> np.ndarray:
    """Sample a binned camera frame on a grid given in unbinned CCD px.

    The grid and the frame do **not** share a pixel pitch: the pilot window grid
    is in CCD px (2592x1944) while the captured frame is the binned 1296x972
    camera image.  Sampling the grid as if they did silently doubles the apparent
    PSF, so the division happens here and nowhere else.
    """
    image = np.asarray(image, dtype=np.float64).mean(axis=0)
    xs = np.clip(np.rint(grid[..., 0] / ccd_per_camera).astype(int), 0, image.shape[1] - 1)
    ys = np.clip(np.rint(grid[..., 1] / ccd_per_camera).astype(int), 0, image.shape[0] - 1)
    return image[ys, xs]


def _window_samples(npz_path: Path, frames: np.ndarray, ccd_per_camera: float = 1.0) -> np.ndarray:
    with np.load(npz_path) as saved:
        grid = np.asarray(saved["camera_xy"], dtype=np.float64)
    return _sample_window(frames, grid, ccd_per_camera)


def _grid_xy(centre_xy: tuple[float, float], *, half_span_px: float, n_samples: int) -> np.ndarray:
    """``(n, n, 2)`` camera grid: exactly ``n_samples`` per axis, spanning 2*half_span px.

    Built with ``linspace`` rather than ``round(half_span / step)`` so the grid is
    the geometry this calibration froze, whatever rounding the helper's sample
    count would have picked.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    axis = np.linspace(centre_xy[0] - half_span_px, centre_xy[0] + half_span_px, n_samples), \
        np.linspace(centre_xy[1] - half_span_px, centre_xy[1] + half_span_px, n_samples)
    xs, ys = np.meshgrid(axis[0], axis[1], indexing="xy")
    return np.ascontiguousarray(np.stack((xs, ys), axis=-1))


def _peak_ccd_xy(frame: np.ndarray, ccd_per_camera: float) -> tuple[float, float]:
    """``(x, y)`` of the brightest camera cell, in unbinned CCD px."""
    iy, ix = np.unravel_index(int(np.argmax(frame)), frame.shape[-2:])
    return (float(ix) * ccd_per_camera + 0.5 * ccd_per_camera,
            float(iy) * ccd_per_camera + 0.5 * ccd_per_camera)


def fwhm_units(xy: tuple[float, float] | None, unit: str) -> dict[str, Any] | None:
    """Express one FWHM in every dimension used by the calibration chain."""
    if xy is None:
        return None
    if unit == "ccd_px":
        ccd = np.asarray(xy, dtype=np.float64)
    elif unit == "window_sample":
        ccd = np.asarray(xy, dtype=np.float64) * WINDOW_STEP_CCD_PX
    elif unit == "camera_px":
        ccd = np.asarray(xy, dtype=np.float64) * CCD_PER_CAMERA_PX
    else:
        raise ValueError(f"unknown FWHM unit: {unit}")
    return {
        "input_unit": unit,
        "input_xy": [float(v) for v in xy],
        "ccd_px_xy": [float(v) for v in ccd],
        "ccd_um_xy": [float(v * CCD_PIXEL_UM) for v in ccd],
        "camera_px_iso": float(np.sqrt(np.prod(ccd))),
        "model_px_iso": float(np.sqrt(np.prod(ccd)) / CAMERA_PX_PER_MODEL_PX),
    }


def _corner_bias(frame: np.ndarray, edge: int = 64) -> float:
    """Background proxy from the four corners when no dark frame was captured."""
    return float(
        np.median(
            np.concatenate(
                [
                    frame[:edge, :edge].ravel(),
                    frame[:edge, -edge:].ravel(),
                    frame[-edge:, :edge].ravel(),
                    frame[-edge:, -edge:].ravel(),
                ]
            )
        )
    )


def cmd_analyze_pilot(args: argparse.Namespace) -> int:
    """Offline PSF / exposure audit of the pilot capture and the preflight flat."""
    pilot = Path(args.pilot)
    shapes = ("star", "square", "circle")
    flat_frames = []
    exposure_frames = []
    for shape in shapes:
        for path in sorted(pilot.glob(f"{shape}_flat_light_read_*.npy")):
            flat_frames.append((path, np.load(path).astype(np.float64), 0.05))
        for path in sorted(pilot.glob(f"{shape}_exposure_read_*.npy")):
            exposure_frames.append((path, np.load(path).astype(np.float64), 0.2))
    if not flat_frames or not exposure_frames:
        raise SystemExit("pilot 平场/整形帧不足")
    flat_bias = np.median([_corner_bias(frame) for _, frame, _ in flat_frames])
    shaping_bias = np.median([_corner_bias(frame) for _, frame, _ in exposure_frames])
    flat_mean = np.mean(
        [np.clip(frame - flat_bias, 0.0, None) for _, frame, _ in flat_frames], axis=0
    )
    shaping_mean = np.mean(
        [np.clip(frame - shaping_bias, 0.0, None) for _, frame, _ in exposure_frames], axis=0
    )
    flat_fwhm = _fwhm_xy(flat_mean)
    window_fwhm = _fwhm_xy(
        _window_samples(pilot / "capture_0007.npz", flat_mean[None, ...])
    )

    preflight = Path(args.preflight_flat)
    preflight_frames = np.load(preflight)["frames"].astype(np.float64)
    preflight_bias = _corner_bias(preflight_frames[0])
    preflight_fwhm = _fwhm_xy(
        np.mean(np.clip(preflight_frames - preflight_bias, 0.0, None), axis=0)
    )

    flat_total = float(flat_mean.sum())
    shaping_total = float(shaping_mean.sum())
    scale = 0.2 / 0.05
    evidence = {
        "schema": "bench-forward-calib-pilot-analysis/v1",
        "created_utc": _utc(),
        "pilot_dir": str(pilot),
        "pilot_config_sha256": _sha256(pilot / "config.json"),
        "flat": {
            "file_count": len(flat_frames),
            "exposure_ms": 0.05,
            "bias_proxy_counts": float(flat_bias),
            "full_frame_fwhm": fwhm_units(flat_fwhm, "ccd_px"),
            "window_grid_fwhm": fwhm_units(window_fwhm, "window_sample"),
        },
        "shaping": {
            "file_count": len(exposure_frames),
            "exposure_ms": 0.2,
            "bias_proxy_counts": float(shaping_bias),
        },
        "preflight_flat": {
            "file": str(preflight),
            "shape": list(preflight_frames.shape[-2:]),
            "bias_proxy_counts": float(preflight_bias),
            "full_frame_fwhm": fwhm_units(preflight_fwhm, "camera_px"),
        },
        "exposure_normalization": {
            "flat_ms": 0.05,
            "shaping_ms": 0.2,
            "flat_scale_to_shaping": scale,
            "flat_total_counts": flat_total,
            "flat_total_counts_at_shaping": flat_total * scale,
            "shaping_total_counts": shaping_total,
            "shaping_over_flat_at_same_exposure": shaping_total / (flat_total * scale),
            "method": (
                "corner-median background proxy per condition, clip at zero; "
                "sum over full 2592x1944 CCD frame"
            ),
        },
        "fwhm_rule": "peak row/column contiguous run above half maximum",
    }
    Path(args.evidence).parent.mkdir(parents=True, exist_ok=True)
    Path(args.evidence).write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    return 0


def _forward_on_grid(config: dict[str, Any], xy: np.ndarray, *, gated: bool) -> Any:
    """Rebuild the frozen forward on one grid, with the gate as an optional layer."""
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        FrozenDefocusParameters,
    )
    from ao_shaping.tools.slm.transfer.device import resolve_device
    from ao_shaping.utils.wavefront.pupil_gate import PupilGate

    raw = json.loads(Path(config["checkpoint"]).read_text(encoding="utf-8"))
    params = FrozenDefocusParameters.from_dicts(
        raw, raw["ramp_matrix"], grid_size=raw["grid_size"],
        fft_size=raw["fft_size"], pixel_samples=raw["pixel_samples"],
    ).effective_parameters()
    forward = FrozenDefocusForward(
        params, xy, device=resolve_device(None), pupil_gate=PupilGate() if gated else None
    )
    if config.get("fixed_exposure_ms"):
        forward.exposure_ms = float(config["fixed_exposure_ms"])
    return forward


def _normalised_prediction(
    model_raw: np.ndarray,
    flat_model_raw: np.ndarray,
    measured_flat: np.ndarray,
    exposure_scale: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """One gain + one residual-PSF convention for every model variant and anchor.

    The flat was captured at 0.05 ms and the shaping frames at 0.2 ms, so the
    flat-derived gain carries the :data:`EXPOSURE_SCALE` factor explicitly; it is
    one scalar per variant, never tuned per shape.
    """
    from slm.forward_recalib_20261208 import (
        apply_psf_shift,
        background_subtracted,
        residual_psf_sigma,
    )

    measured_bg = background_subtracted(measured_flat)
    flat_bg = background_subtracted(flat_model_raw)
    bg = background_subtracted(model_raw)
    flat_sum = float(flat_bg.sum())
    gain = float(measured_bg.sum() / flat_sum) if flat_sum > 0.0 else 1.0
    target_fwhm = _fwhm_xy(measured_bg)
    if target_fwhm is None:
        raise SystemExit("重放平场 PSF 无法测量，无法做统一后处理")
    sigma = residual_psf_sigma(flat_bg, target_fwhm)
    shifted = apply_psf_shift(bg, sigma, np.zeros(2))
    pipeline = {
        "flat_gain": gain,
        "exposure_scale": exposure_scale,
        "gain": gain * exposure_scale,
        "residual_psf_sigma_samples": [float(v) for v in sigma],
        "measured_flat_fwhm_samples": [float(v) for v in target_fwhm],
        "convention": "median-subtracted and floor-clipped; flat-sum gain times "
                      "0.2/0.05 exposure scale; one residual Gaussian PSF, no extra "
                      "registration shift (anchor already aligns the frames)",
    }
    return gain * exposure_scale * shifted, pipeline


def _scored_metrics(
    predicted: np.ndarray, measured: np.ndarray, objective: Any
) -> dict[str, Any]:
    """EE_ROI / core CV / peak and intensity ratios / window Pearson, one convention."""
    from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics
    from slm.forward_recalib_20261208 import background_subtracted

    p = background_subtracted(predicted)
    m = background_subtracted(measured)
    pm = image_metrics(p, objective)
    mm = image_metrics(m, objective)
    m_peak = mm["target_peak"]
    m_sum = float(m.sum())
    corr = float(np.corrcoef(p.ravel(), m.ravel())[0, 1]) if p.std() and m.std() else None
    return {
        "ee_roi": {"measured": mm["ee_roi"], "predicted": pm["ee_roi"]},
        "core_cv": {"measured": mm["cv"], "predicted": pm["cv"]},
        "target_peak_counts": {"measured": m_peak, "predicted": pm["target_peak"]},
        "peak_ratio": pm["target_peak"] / m_peak if m_peak else None,
        "total_intensity_ratio": float(p.sum() / m_sum) if m_sum > 0 else None,
        "window_pearson": corr,
        "target_pearson": {"measured": mm["target_pearson"],
                           "predicted": pm["target_pearson"]},
    }


def cmd_verify(args: argparse.Namespace) -> int:
    """Compare replayed frames against the frozen forward, ungated vs gated."""
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        ShapeObjective,
        target_at,
    )
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        recentre_window,
    )
    from slm.analyze_pilot_run_20261128 import objective_for, predict_frame
    from slm.forward_recalib_20261208 import (
        ZERO_DISK_RADIUS_SAMPLES,
        central_fraction,
        dc_power_fraction,
        legacy_amplitude,
        pedestal_energy_fraction,
        pupil_gate,
    )

    out = Path(args.out)
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    by_label: dict[str, dict[str, Any]] = {}
    for row in manifest["conditions"]:
        by_label.setdefault(row["label"], {})[row["exposure_ms"]] = row
    config = json.loads((PILOT / "config.json").read_text(encoding="utf-8"))
    pilot_rows = json.loads((PILOT / "manifest.json").read_text(encoding="utf-8"))
    pilot_by_file = {str(row["file"]): row for row in pilot_rows}

    flat = np.load(out / by_label["flat"][0.05]["file"]).astype(np.float64).mean(axis=0)
    flat_peak = _peak_ccd_xy(flat, CCD_PER_CAMERA_PX)
    zero_xy = tuple(float(v) for v in config["zero_xy"])
    xy_pilot = np.asarray(recentre_window(
        zero_xy, half_span_px=float(config["window_span"]),
        step_px=float(config["window_step"]),
    ), dtype=np.float64)
    xy_today = _grid_xy(
        flat_peak, half_span_px=PILOT_WINDOW_HALF_CCD_PX, n_samples=PILOT_GRID_SAMPLES
    )
    xy_task = _grid_xy(
        flat_peak, half_span_px=TASK_WINDOW_HALF_CCD_PX, n_samples=TASK_WINDOW_SAMPLES
    )
    anchors = {
        "pilot_20261128_peak": xy_pilot,
        "replay_flat_005ms_peak": xy_today,
    }

    conditions = []
    for row in manifest["conditions"]:
        if row["exposure_ms"] != 0.2:
            continue
        if not (row["label"].startswith("phase_") or row["label"].startswith("probe_")):
            continue
        source = row.get("source")
        if not source:
            continue
        with np.load(PILOT / source) as saved:
            model_phase = np.asarray(saved["model_phase"], dtype=np.float64)
        shape = str(pilot_by_file[source]["label"]).split("_")[0]
        replay = np.load(out / row["file"]).astype(np.float64)
        conditions.append({
            "label": row["label"], "shape": shape, "source": source,
            "frames": replay, "phase": model_phase,
        })

    zero_phase = np.zeros_like(conditions[0]["phase"])
    evidence: dict[str, Any] = {
        "schema": "bench-forward-calib-verify/v1",
        "created_utc": _utc(),
        "capture_manifest_sha256": _sha256(out / "capture_manifest.json"),
        "config_sha256": _sha256(PILOT / "config.json"),
        "task_roi_geometry": task_roi_geometry(),
        "anchors": {
            "pilot_zero_xy_ccd_px": list(zero_xy),
            "replay_flat_peak_ccd_px": list(flat_peak),
            "pilot_grid_samples": [int(xy_pilot.shape[0]), int(xy_pilot.shape[1])],
            "replay_grid_samples": [int(xy_today.shape[0]), int(xy_today.shape[1])],
            "task_grid_samples": [int(xy_task.shape[0]), int(xy_task.shape[1])],
        },
        "conditions": [],
        "anchored": {},
        "exposure_policy": {
            "flat_ms": 0.05, "shaping_ms": 0.2,
            "flat_02ms_saturated": True,
            "flat_02ms_unusable_for_normalisation": True,
            "normalisation": "0.05 ms flat x4 equivalent; gain fitted on the "
                             "0.05 ms flat, applied to 0.2 ms shaping frames",
        },
    }

    for anchor_name, xy in anchors.items():
        forwards = {
            "ungated": _forward_on_grid(config, xy, gated=False),
            "gated": _forward_on_grid(config, xy, gated=True),
        }
        flat_measured = _sample_window(flat[None, ...], xy, CCD_PER_CAMERA_PX)
        pipelines: dict[str, dict[str, Any]] = {}
        for variant, forward in forwards.items():
            pipelines[variant] = {"flat_raw": predict_frame(forward, zero_phase)}
        # Fit both variants through the identical post-processing pipeline.
        normalised: dict[str, dict[str, Any]] = {}
        for variant, info in pipelines.items():
            _, fitted = _normalised_prediction(
                info["flat_raw"], info["flat_raw"], flat_measured, EXPOSURE_SCALE
            )
            normalised[variant] = fitted
        centre = forwards["ungated"].sample_grid_index(
            float(zero_xy[0]), float(zero_xy[1])
        )

        rows = []
        for cond in conditions:
            measured = _sample_window(cond["frames"], xy, CCD_PER_CAMERA_PX)
            if anchor_name == "pilot_20261128_peak":
                shape = cond["shape"].split("_")[0]
                objective = objective_for(config, shape)
            else:
                target = target_at(xy, cond["shape"], flat_peak,
                                   float(config.get("side", 80.0)))
                objective = ShapeObjective(target)
            measured_zero = central_fraction(measured, centre, ZERO_DISK_RADIUS_SAMPLES)
            row: dict[str, Any] = {
                "label": cond["label"], "shape": cond["shape"], "source": cond["source"],
                "dc_power_fraction": {
                    "legacy_intensity_weights": dc_power_fraction(
                        cond["phase"], legacy_amplitude(forwards["ungated"]) ** 2
                    ),
                    "gated_disc_weights": dc_power_fraction(
                        cond["phase"], pupil_gate(forwards["gated"])
                    ),
                },
                "zero_order_fraction_r12": {"measured": measured_zero},
            }
            for variant, forward in forwards.items():
                raw = predict_frame(forward, cond["phase"])
                predicted, _ = _normalised_prediction(
                    raw, pipelines[variant]["flat_raw"], flat_measured, EXPOSURE_SCALE
                )
                row[variant] = _scored_metrics(predicted, measured, objective)
                row["zero_order_fraction_r12"][variant] = central_fraction(
                    predicted, centre, ZERO_DISK_RADIUS_SAMPLES
                )
                row.setdefault("model_pedestal_energy_fraction", {})[variant] = \
                    pedestal_energy_fraction(raw)
            rows.append(row)
        evidence["anchored"][anchor_name] = {
            "pipelines": normalised,
            "rows": rows,
            "summary": {
                **{
                    key: {
                        "median_ee_roi_predicted": float(np.median([
                            row[key]["ee_roi"]["predicted"] for row in rows
                        ])),
                        "median_core_cv_predicted": float(np.median([
                            row[key]["core_cv"]["predicted"] for row in rows
                        ])),
                        "median_peak_ratio": float(np.median([
                            row[key]["peak_ratio"] for row in rows
                            if row[key]["peak_ratio"] is not None
                        ])),
                        "median_total_intensity_ratio": float(np.median([
                            row[key]["total_intensity_ratio"] for row in rows
                            if row[key]["total_intensity_ratio"] is not None
                        ])),
                        "median_window_pearson": float(np.median([
                            row[key]["window_pearson"] for row in rows
                            if row[key]["window_pearson"] is not None
                        ])),
                        "median_zero_order_fraction_r12": float(np.median([
                            row["zero_order_fraction_r12"][key] for row in rows
                        ])),
                        "median_model_pedestal_energy_fraction": float(np.median([
                            row["model_pedestal_energy_fraction"][key] for row in rows
                        ])),
                    }
                    for key in ("ungated", "gated")
                },
                "measured": {
                    "median_ee_roi": float(np.median([
                        row["gated"]["ee_roi"]["measured"] for row in rows
                    ])),
                    "median_core_cv": float(np.median([
                        row["gated"]["core_cv"]["measured"] for row in rows
                        if row["gated"]["core_cv"]["measured"] is not None
                    ])),
                    "median_zero_order_fraction_r12": float(np.median([
                        row["zero_order_fraction_r12"]["measured"] for row in rows
                    ])),
                },
            },
            "dc_power_fraction_median": {
                "legacy_intensity_weights": float(np.median([
                    row["dc_power_fraction"]["legacy_intensity_weights"] for row in rows
                ])),
                "gated_disc_weights": float(np.median([
                    row["dc_power_fraction"]["gated_disc_weights"] for row in rows
                ])),
            },
        }

    # Task-ROI crop (100 CCD px window / 80 um target) is reported separately: it
    # is a sub-crop of the same replay frames, never a new shaping experiment.
    task_rows = []
    task_forwards = {
        "ungated": _forward_on_grid(config, xy_task, gated=False),
        "gated": _forward_on_grid(config, xy_task, gated=True),
    }
    task_pipelines: dict[str, dict[str, Any]] = {}
    flat_task = _sample_window(flat[None, ...], xy_task, CCD_PER_CAMERA_PX)
    for variant, forward in task_forwards.items():
        flat_raw = predict_frame(forward, zero_phase)
        _, task_pipelines[variant] = _normalised_prediction(
            flat_raw, flat_raw, flat_task, EXPOSURE_SCALE
        )
        task_pipelines[variant]["flat_raw"] = flat_raw
    task_centre = task_forwards["ungated"].sample_grid_index(
        float(zero_xy[0]), float(zero_xy[1])
    )
    for cond in conditions:
        measured = _sample_window(cond["frames"], xy_task, CCD_PER_CAMERA_PX)
        target = target_at(xy_task, cond["shape"], flat_peak,
                           float(config.get("side", 80.0)))
        objective = ShapeObjective(target)
        entry: dict[str, Any] = {
            "label": cond["label"], "shape": cond["shape"],
            "zero_order_fraction_r12": {
                "measured": central_fraction(measured, task_centre,
                                             ZERO_DISK_RADIUS_SAMPLES)
            },
        }
        for variant, forward in task_forwards.items():
            raw = predict_frame(forward, cond["phase"])
            info = task_pipelines[variant]
            predicted, _ = _normalised_prediction(
                raw, info["flat_raw"], flat_task, EXPOSURE_SCALE
            )
            entry[variant] = _scored_metrics(predicted, measured, objective)
            entry["zero_order_fraction_r12"][variant] = central_fraction(
                predicted, task_centre, ZERO_DISK_RADIUS_SAMPLES
            )
        task_rows.append(entry)
    evidence["task_roi"] = {
        "grid_samples": [int(xy_task.shape[0]), int(xy_task.shape[1])],
        "pipelines": {
            variant: {k: v for k, v in info.items() if k != "flat_raw"}
            for variant, info in task_pipelines.items()
        },
        "note": "100 CCD px task window, 2 CCD px step; target is the 80 um "
                "pilot shape on a 38 CCD px frozen half-span.  Same gain/PSF "
                "convention as the anchored sections, fitted on the 51x51 flat.",
        "rows": task_rows,
    }

    path = Path(args.evidence)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"verify -> {path}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    out = Path(args.out)
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    by_label: dict[str, dict[str, Any]] = {}
    for row in manifest["conditions"]:
        by_label.setdefault(row["label"], {})[row["exposure_ms"]] = row

    flat = np.load(out / by_label["flat"][0.05]["file"]).astype(np.float64)
    # The recorded "dark" at 0.2 ms saturates 26 pixels; it is not a usable dark
    # frame.  Use the corner proxy on the unsaturated 0.05 ms flat instead.
    flat_bias = _corner_bias(flat)
    flat_sub = np.clip(flat - flat_bias, 0.0, None)
    flat_fwhm = _fwhm_xy(np.mean(flat_sub, axis=0))
    if flat_fwhm is None:
        raise SystemExit("平场 PSF 无法测量")

    pilot_flat = PILOT / "star_flat_light_read_001.npy"
    pilot_window = _window_samples(
        PILOT / "capture_0007.npz", np.load(pilot_flat).astype(np.float64)[None, ...]
    )
    pilot_fwhm = _fwhm_xy(pilot_window)
    scale = float(args.exposure_shaping_ms) / float(args.exposure_flat_ms)

    evidence = {
        "schema": "bench-forward-calib-analysis/v1",
        "created_utc": _utc(),
        "capture_manifest_sha256": _sha256(out / "capture_manifest.json"),
        "camera_frame_shape": list(flat.shape[-2:]),
        "ccd_per_camera_px": CCD_PER_CAMERA_PX,
        "flat_full_frame": fwhm_units(flat_fwhm, "camera_px"),
        "pilot_window_flat": fwhm_units(pilot_fwhm, "window_sample") if pilot_fwhm else None,
        "exposure": {
            "flat_ms": float(args.exposure_flat_ms),
            "shaping_ms": float(args.exposure_shaping_ms),
            "flat_scale_to_shaping": scale,
            "flat_total_counts": float(flat_sub.sum()),
            "flat_total_counts_at_shaping": float(flat_sub.sum() * scale),
            "corner_bias_proxy_counts": float(flat_bias),
            "dark_02ms_unusable": True,
        },
        "authoritative_source": (
            "本次平场全帧实测；与 spot_fwhm_camera_px=15.52 (sweep 各向同性) "
            "及既有 16x13 CCD px 各向异性口径对账"
        ),
    }
    Path(args.evidence).parent.mkdir(parents=True, exist_ok=True)
    Path(args.evidence).write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture")
    cap.add_argument("--out", required=True)
    cap.add_argument("--frames", type=int, default=3)
    cap.add_argument("--settle-s", type=float, default=0.3)
    cap.add_argument("--wait-until-idle", type=float, default=600.0)
    cap.add_argument("--slm-number", type=int, default=1)
    cap.add_argument("--cam-id", type=int, default=0)
    cap.add_argument("--force", action="store_true")
    cap.set_defaults(handler=cmd_capture)

    pilot = sub.add_parser("analyze_pilot")
    pilot.add_argument("--pilot", default=str(PILOT))
    pilot.add_argument(
        "--preflight-flat",
        default=(
            "data/debug/bench_forward_calib_20261208/optical_preflight/"
            "bench_forward_calib/20261208_110729Z/exposure_0.05ms.npz"
        ),
    )
    pilot.add_argument("--evidence", required=True)
    pilot.set_defaults(handler=cmd_analyze_pilot)

    ana = sub.add_parser("analyze")
    ana.add_argument("--out", required=True)
    ana.add_argument("--evidence", required=True)
    ana.add_argument("--exposure-flat-ms", type=float, default=0.05)
    ana.add_argument("--exposure-shaping-ms", type=float, default=0.2)
    ana.set_defaults(handler=cmd_analyze)

    verify = sub.add_parser("verify")
    verify.add_argument("--out", required=True)
    verify.add_argument("--evidence", required=True)
    verify.set_defaults(handler=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
