"""SLM gray-to-phase LUT calibration runner.

Drives a Santec SLM-200 in half-screen blazed-grating mode and a camera in
its back-focal-plane (2f) setup, scans gray depth or offset, measures the +1
diffraction efficiency of both halves in the same frame (drift-canceled ratio),
inverts to a phase LUT, and saves artifacts.

Usage::

    python -m ao_shaping.tools.slm.calibration.lut_runner [OPTIONS]
"""

from __future__ import annotations

import pickle
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import click
import numpy as np
from loguru import logger

from ao_shaping.drivers.slm.santec import Santec
from ao_shaping.utils.cli.params import option, with_params
from ao_shaping.utils.image.hardware_utils import open_camera
from ao_shaping.utils.slm.slm_lut import (
    build_inverse_lut,
    depth_pattern,
    invert_depth_scan,
    invert_offset_scan,
    offset_pattern,
    save_lut,
    stack_halves,
)

# λ=1064 nm, f=0.125 m, d=8 µm → p_cam ≈ 3.31 µm → scale ≈ 5021 px·period
_DIFFRACTION_SCALE_PX = 5021.0  # λ·f / (d·p_cam) in px·period


def _expected_x_offset(period: int) -> int:
    """Expected +1-order x-offset from center for a given grating period."""
    return int(round(_DIFFRACTION_SCALE_PX / period))


def _locate_spots(
    calib_frame: np.ndarray,
    period_ref: int,
    period_test: int,
    spot_window: int,
) -> dict[str, tuple[int, int]]:
    """Locate +1-order spots for ref and test halves in calibration frame.

    The optical train is a strict 2f Fourier system (SLM at front focal
    plane, camera at back focal plane, ``f = 125 mm``).  The lens Fourier-
    transforms the SLM field, so the CAMERA coordinate is spatial FREQUENCY:
    SLM in-plane position is erased.  Both half-screen gratings are vertical
    stripes (phase varies along x), hence:

    * the 0-order, the ref +1 order and the test +1 order all land on the
      SAME camera row (the optical-axis row), separated only along x by
      ``_expected_x_offset(period)`` (e.g. 78 px for P64, 157 px for P32);
    * the optical axis is the frame GLOBAL maximum (0-order), never the
      geometric frame center — the beam axis is not pixel-perfectly centered.

    This corrects an earlier near-field assumption (ref spot on top half
    band, test on bottom half band), which is invalid for this 2f setup and
    would fail the moment the panel modulates.

    Args:
        calib_frame: 2-D camera image (float or uint).
        period_ref: Blaze period of reference half (pixels).
        period_test: Blaze period of test half (pixels).
        spot_window: Odd-sized pixel window for spot ROI.

    Returns:
        Dict with keys ``ref``, ``test``, ``center`` mapping to ``(cx, cy)``.
        Exits with ``sys.exit(1)`` if spots cannot be found.

    Raises:
        SystemExit: If the diffraction spots cannot be located.
    """
    h, w = calib_frame.shape[:2]

    x_off_ref = _expected_x_offset(period_ref)
    x_off_test = _expected_x_offset(period_test)

    # 0-order = global maximum (optical axis).  Both +1 orders share its row.
    gy, gx = np.unravel_index(np.argmax(calib_frame), calib_frame.shape)
    gx, gy = int(gx), int(gy)

    # Narrow band around the 0-order row (all orders are on the same row).
    # The x-window must be NARROW (spot_window//2) so it cannot swallow a
    # neighboring order: ref/test sit only 79 px apart and 78 px from the
    # 0-order, so a wide x-window would select the brighter neighbor and
    # then fail the distance check.  A ±20 px window around the theoretical
    # offset covers the true spot (theory is good to ~5 px) while excluding
    # adjacent orders (>58 px away).
    y_half = spot_window * 3
    x_half = spot_window // 2
    y0 = max(gy - y_half, 0)
    y1 = min(gy + y_half + 1, h)

    # A "+1 spot" must stand out twice against its own window mean AND carry
    # at least 1% of the frame maximum (the 0-order).  The second condition
    # rejects the Gaussian tail of the 0-order leaking into the window: such
    # a tail is locally "significant" vs its window but carries ~1e-9 of the
    # 0-order energy and must not be mistaken for a diffraction spot.
    frame_max = float(calib_frame.max())

    def _peak_at(xc: int) -> tuple[int, int, float] | None:
        """Peak within the row band at a narrow x-window centered at ``xc``.

        Requires the local maximum to stand out against its own window
        (``peak > 2 * window_mean``) and against the frame maximum
        (``peak > 1% * frame_max``); a flat/no-signal window therefore
        returns ``None`` instead of fabricating a spot from background.
        """
        x0 = max(xc - x_half, 0)
        x1 = min(xc + x_half + 1, w)
        sub = calib_frame[y0:y1, x0:x1]
        if sub.size == 0:
            return None
        dy, dx = np.unravel_index(np.argmax(sub), sub.shape)
        peak_val = float(sub[dy, dx])
        if peak_val <= 2.0 * float(sub.mean()) or peak_val <= 0.01 * frame_max:
            return None
        return int(x0 + dx), int(y0 + dy), peak_val

    def _side_candidates(
        x_off: int,
    ) -> tuple[tuple[int, int, float] | None, tuple[int, int, float] | None]:
        """Candidate +1 peaks at ``gx - x_off`` (left) and ``gx + x_off``."""
        left = _peak_at(gx - x_off)
        right = _peak_at(gx + x_off)
        return left, right

    ref_left, ref_right = _side_candidates(x_off_ref)
    test_left, test_right = _side_candidates(x_off_test)

    if ref_left is None and ref_right is None:
        logger.error(
            "Cannot locate +1-order spot for REF half (period={}, expect ±{} px). "
            "Check laser alignment and SLM camera.",
            period_ref,
            x_off_ref,
        )
        sys.exit(1)

    ref_l: tuple[int, int, float] = ref_left if ref_left is not None else (0, 0, -1.0)
    ref_r: tuple[int, int, float] = ref_right if ref_right is not None else (0, 0, -1.0)
    side = -1 if ref_l[2] > ref_r[2] else +1
    ref_spot = (ref_l[0], ref_l[1]) if side == -1 else (ref_r[0], ref_r[1])

    test_peak = test_left if side == -1 else test_right
    if test_peak is None:
        logger.error(
            "Cannot locate +1-order spot for TEST half (period={}, expect ±{} px). "
            "Check laser alignment and SLM camera.",
            period_test,
            x_off_test,
        )
        sys.exit(1)
    test_spot = (test_peak[0], test_peak[1])

    logger.info(
        "Spots located — center(0th): {}, ref: {} (period={}, side={:+d}), "
        "test: {} (period={})",
        (gx, gy),
        ref_spot,
        period_ref,
        side,
        test_spot,
        period_test,
    )

    return {
        "ref": ref_spot,
        "test": test_spot,
        "center": (gx, gy),
    }


# ── Measurement helpers ─────────────────────────────────────────────────────


def _joint_exposure_settle(
    rois: list[tuple[tuple[int, int], int]],
    full_well: float,
    camera,
    exposure_ms: float,
    bright_floor: float,
    saturation_stop: float,
    max_rounds: int = 8,
    settle_s: float = 0.05,
) -> float:
    """Set exposure ONCE before the scan and iterate until all spot ROIs sit
    in the safe band.  Returns the settled exposure.

    LUT calibration requires a CONSTANT exposure across every gray point — the
    ``invert_depth_scan`` model assumes the ref/test ratio is drift-canceled
    by measuring both halves from the same frame, but NOT by changing exposure
    mid-scan.  Adjusting exposure inside the scan loop would silently invalidate
    every ratio.  So exposure is fixed here, before the scan starts.

    Args:
        rois: List of ``((cx, cy), window)`` spot regions to guard.
        full_well: Maximum pixel value (255 for 8-bit, 65535 for 16-bit).
        camera: Camera instance with ``reset_exposure_time``.
        exposure_ms: Initial exposure time.
        bright_floor: Minimum normalized ROI mean to avoid underexposure.
        saturation_stop: Maximum normalized ROI max to avoid saturation.
        max_rounds: Max adjustment rounds.
        settle_s: Sleep after each exposure change.

    Returns:
        Settled exposure in ms.
    """
    if not rois:
        return exposure_ms

    for rnd in range(max_rounds):
        camera.reset_exposure_time(exposure_ms)
        time.sleep(settle_s)
        frame = np.asarray(
            camera.get_numpy_image(n_sample=1, skip_first=True),
            dtype=np.float64,
        )
        h, w = frame.shape[:2]
        max_norm = 0.0
        mean_norm_sum = 0.0
        n_rois = 0
        for (cx, cy), win in rois:
            half_win = win // 2
            y0 = max(cy - half_win, 0)
            y1 = min(cy + half_win + 1, h)
            x0 = max(cx - half_win, 0)
            x1 = min(cx + half_win + 1, w)
            roi = frame[y0:y1, x0:x1]
            if roi.size == 0:
                continue
            max_norm = max(max_norm, float(np.max(roi)) / full_well)
            mean_norm_sum += float(np.mean(roi)) / full_well
            n_rois += 1
        if n_rois == 0:
            return exposure_ms
        mean_norm = mean_norm_sum / n_rois
        logger.info(
            "曝光标定[{}/{}]: exp={:.3f}ms  ROI max={:.3f} mean={:.4f}",
            rnd + 1,
            max_rounds,
            exposure_ms,
            max_norm,
            mean_norm,
        )
        if max_norm > saturation_stop and exposure_ms > 0.01:
            exposure_ms = max(exposure_ms / 2.0, 0.01)
            continue
        if mean_norm < bright_floor and exposure_ms < 10000:
            exposure_ms = min(exposure_ms * 2.0, 10000.0)
            continue
        return exposure_ms
    logger.warning(
        "曝光标定在 {} 轮后仍未收敛, 使用 exp={:.3f}ms 继续",
        max_rounds,
        exposure_ms,
    )
    return exposure_ms


def _measure_power(
    frame: np.ndarray,
    spot_center: tuple[int, int],
    spot_window: int,
) -> tuple[float, np.ndarray]:
    """Extract +1-order power from a spot ROI (no camera interaction).

    Sums the spot_window×spot_window ROI centered on *spot_center* after
    subtracting a median background estimated from the 2-pixel border ring.
    Exposure is fixed for the whole scan by ``_joint_exposure_settle`` before
    the loop starts, so ref and test are always measured from the same frame
    with the same exposure — laser drift cancels in the ratio.

    Args:
        frame: Camera frame (uint8, uint16 or float64).
        spot_center: ``(cx, cy)`` of the tracked spot.
        spot_window: Odd-sized ROI dimension.

    Returns:
        ``(power, frame)`` — background-subtracted integrated intensity.
    """
    h, w = frame.shape[:2]
    half_win = spot_window // 2
    cx, cy = spot_center

    y0 = max(cy - half_win, 0)
    y1 = min(cy + half_win + 1, h)
    x0 = max(cx - half_win, 0)
    x1 = min(cx + half_win + 1, w)

    roi = frame[y0:y1, x0:x1].astype(np.float64)
    if roi.size == 0:
        return 0.0, frame

    # Background: median of the 2-pixel border ring
    border_mask = np.zeros_like(roi, dtype=bool)
    border_mask[:2, :] = True
    border_mask[-2:, :] = True
    border_mask[:, :2] = True
    border_mask[:, -2:] = True
    bg = float(np.median(roi[border_mask])) if border_mask.any() else 0.0

    return float(np.sum(roi - bg)), frame


def _check_spot_drift(
    spot_center: tuple[int, int],
    frame: np.ndarray,
    expected_center: tuple[int, int],
    period: int,
    spot_window: int,
) -> tuple[int, int]:
    """Re-track spot via ROI centroid if drift exceeds threshold.

    Args:
        spot_center: Current tracked spot center ``(cx, cy)``.
        frame: Current camera frame.
        expected_center: ``(cx, cy)`` from calibration frame.
        period: Grating period (for expected x-offset).
        spot_window: ROI window size.

    Returns:
        Updated spot center ``(cx, cy)``.
    """
    h, w = frame.shape[:2]
    spot_window // 2
    cx, cy = spot_center

    # Check drift against calibration position
    drift_x = abs(cx - expected_center[0])
    drift_y = abs(cy - expected_center[1])
    threshold = spot_window // 4

    if drift_x < threshold and drift_y < threshold:
        return spot_center

    logger.warning(
        "Spot drift detected ({}, {}), re-locating within expected band",
        drift_x,
        drift_y,
    )

    # Re-locate: search within a window around expected position
    y0 = max(expected_center[1] - spot_window * 2, 0)
    y1 = min(expected_center[1] + spot_window * 2, h)
    x0 = max(expected_center[0] - spot_window * 2, 0)
    x1 = min(expected_center[0] + spot_window * 2, w)

    band = frame[y0:y1, x0:x1].astype(np.float64)
    if band.size == 0:
        return spot_center

    idx = np.unravel_index(np.argmax(band), band.shape)
    new_cy = int(y0 + idx[0])
    new_cx = int(x0 + idx[1])
    logger.info("Spot re-located: ({}, {}) → ({}, {})", cx, cy, new_cx, new_cy)
    return (new_cx, new_cy)


# ── CLI command ──────────────────────────────────────────────────────────────


@dataclass
class LutRunnerParams:
    """CLI surface of the SLM gray-to-phase LUT calibration (``slm-lut``).

    Field order *is* the ``--help`` order, identical to the ``@click.option``
    stack this command had before its ``with_params`` migration, because that
    order is frozen by ``tests/ao_shaping/runners/test_cli_help_golden.py``
    under both ``main:slm-lut`` and ``tools.slm.slm_lut_runner:run``. Each
    dataclass default is the single source of truth for the CLI default
    (``option(...)`` must not carry ``default=``); ``show_default=True`` is
    preserved per-field because the frozen help renders ``[default: ...]`` only
    on the five options that carried it.

    The shared :mod:`ao_shaping.tools.slm.params` groups are deliberately NOT
    spliced in: :class:`~ao_shaping.tools.slm.params.SlmBenchParams` spells the
    backend ``--cam-type`` (this command has always spelled it ``--camera-type``),
    has no help text at all, defaults ``--exposure-ms`` to ``3.0`` where the
    LUT's starting exposure is ``0.03``, and its members are not contiguous here
    (``--cam-id`` sits between ``--camera-type`` and ``--settle-time``), so
    splicing would rename flags, drop help text and change bench numbers.
    """

    method: Annotated[
        str,
        option(
            "--method",
            type=click.Choice(["depth", "offset"], case_sensitive=False),
            show_default=True,
            help="Scan method: depth=scale blaze peak gray; "
            "offset=uniform gray-offset scan.",
        ),
    ] = "depth"
    period_ref: Annotated[
        int, option("--period-ref", help="Reference half blaze period (SLM px).")
    ] = 64
    period_test: Annotated[
        int, option("--period-test", help="Test half blaze period (SLM px).")
    ] = 32
    gray_step: Annotated[
        int, option("--gray-step", help="Scan step over gray values.")
    ] = 16
    exposure_ms: Annotated[
        float, option("--exposure-ms", help="Initial camera exposure (ms).")
    ] = 0.03
    n_frames: Annotated[
        int, option("--n-frames", help="Frames averaged per gray point.")
    ] = 10
    camera_type: Annotated[
        str,
        option(
            "--camera-type",
            type=click.Choice(["miicam", "daheng"], case_sensitive=False),
            show_default=True,
            help="Camera type.",
        ),
    ] = "miicam"
    cam_id: Annotated[int, option("--cam-id", help="Camera device ID.")] = 0
    settle_time: Annotated[
        float, option("--settle-time", help="SLM settle wait after write (s).")
    ] = 0.3
    slm_number: Annotated[
        int, option("--slm-number", help="SLM device number.")
    ] = 1
    slm_wavelength: Annotated[
        int, option("--slm-wavelength", help="SLM working wavelength (nm).")
    ] = 1064
    spot_window: Annotated[
        int, option("--spot-window", help="Odd-sized pixel window around spot.")
    ] = 41
    bright_floor: Annotated[
        float, option("--bright-floor", help="Min normalized ROI mean.")
    ] = 0.02
    saturation_stop: Annotated[
        float, option("--saturation-stop", help="Max normalized ROI max.")
    ] = 0.9
    output: Annotated[
        str,
        option(
            "-o",
            "--output",
            type=click.Path(),
            show_default=True,
            help="Output directory for artifacts.",
        ),
    ] = "data/slm_lut"
    display: Annotated[
        bool,
        option(
            "--display/--no-display",
            show_default=True,
            help="Show matplotlib figures (blocking) instead of just saving PNGs.",
        ),
    ] = False


@dataclass(frozen=True)
class _GrayScan:
    """What a gray scan reads but never changes, frozen once before the loop.

    Carrying those nine values as one snapshot keeps ``_run_gray_scan`` down to
    six arguments.  The drift-tracking centers deliberately are NOT fields: they
    move during the scan, so they stay plain arguments and come back as results.
    """

    g_values: np.ndarray
    ref_pattern: np.ndarray
    ref_calib_center: tuple
    test_calib_center: tuple
    half_h: int
    slm_width: int
    slm_bits: int
    gray_for_2pi: int
    final_exposure_ms: float


def _run_gray_scan(params, *, slm, camera, scan: _GrayScan, ref_center, test_center):
    # Body is the loop that used to sit inline in run(), verbatim apart from the
    # nine read-only values now reached through ``scan``.
    #
    # Exposure stays fixed for the whole scan (set beforehand by
    # _joint_exposure_settle): invert_depth_scan assumes one constant exposure
    # across gray points, so nothing in here may touch it.
    #
    # The centers come back because spot-drift re-tracking updates them mid-scan
    # and the artifact records write the final positions.
    #
    # Written as comments, not a docstring: test_probe_flags pins every string
    # constant inside every function body of a hardware probe (it is the guard
    # against a body rename corrupting a dict key or log format), and a docstring
    # is one of those constants. Comments keep that golden at zero churn.
    eta = np.zeros(len(scan.g_values), dtype=np.float64)
    p_ref_arr = np.zeros(len(scan.g_values), dtype=np.float64)
    p_test_arr = np.zeros(len(scan.g_values), dtype=np.float64)

    for i, g in enumerate(scan.g_values):
        if params.method == "depth":
            # Test half: blaze with peak_gray = g
            test_pattern = depth_pattern(
                params.period_test, int(g), scan.half_h, scan.slm_width
            )
        else:
            # Test half: offset blaze (full depth + gray_offset = g)
            test_pattern = offset_pattern(
                params.period_test,
                scan.gray_for_2pi,
                int(g),
                scan.slm_bits,
                scan.half_h,
                scan.slm_width,
            )

        combined = stack_halves(scan.ref_pattern, test_pattern, axis=0)
        slm.display_data(combined, wait_time_s=params.settle_time)

        # Capture and average
        frame = np.asarray(
            camera.get_numpy_image(n_sample=params.n_frames, skip_first=True),
            dtype=np.float64,
        )

        # Period-check: re-track spots if drift exceeds threshold
        ref_center = _check_spot_drift(
            ref_center,
            frame,
            scan.ref_calib_center,
            params.period_ref,
            params.spot_window,
        )
        test_center = _check_spot_drift(
            test_center,
            frame,
            scan.test_calib_center,
            params.period_test,
            params.spot_window,
        )

        # NOTE: exposure is fixed for the whole scan (set before the loop
        # via _joint_exposure_settle).  Do NOT adjust exposure here —
        # invert_depth_scan assumes a constant exposure across gray points.

        # Measure both powers from the same frame (drift-canceled ratio)
        p_ref, _ = _measure_power(frame, ref_center, params.spot_window)
        p_test, _ = _measure_power(frame, test_center, params.spot_window)

        # Drift-canceled ratio
        if p_ref > 0:
            eta[i] = p_test / p_ref
        else:
            eta[i] = 0.0
            logger.warning("g={}: P_ref=0, ratio undefined (set to 0)", g)

        p_ref_arr[i] = p_ref
        p_test_arr[i] = p_test

        if (i + 1) % max(1, len(scan.g_values) // 10) == 0 or i == len(scan.g_values) - 1:
            logger.info(
                "[{}/{}] g={}, eta={:.4f}, P_ref={:.1f}, P_test={:.1f}, exp={:.3f}ms",
                i + 1,
                len(scan.g_values),
                g,
                eta[i],
                p_ref,
                p_test,
                scan.final_exposure_ms,
            )
    return eta, p_ref_arr, p_test_arr, ref_center, test_center

def _lr_open_camera(params: LutRunnerParams) -> tuple[Any, float]:
    """打开远场相机并按位深估计饱和满量程。"""
    logger.info(
        "Opening {} camera (id={}, exposure={:.3f} ms)...",
        params.camera_type,
        params.cam_id,
        params.exposure_ms,
    )
    if params.camera_type == "daheng":
        camera = open_camera("daheng", params.cam_id, params.exposure_ms)
    else:
        camera = open_camera("miicam", params.cam_id, params.exposure_ms)

    # Estimate full-well based on bit depth (for saturation detection)
    cam_bit_depth = getattr(camera, "bit_depth", None) or getattr(camera, "_bit_depth", 8)
    full_well = float((1 << cam_bit_depth) - 1)
    logger.info("Camera: {} bit, full_well={:.0f}", cam_bit_depth, full_well)
    return camera, full_well


def _lr_calibration_frame(
    slm: Santec,
    camera: Any,
    params: LutRunnerParams,
    gray_for_2pi: float,
    half_h: int,
    slm_width: int,
    run_dir: Path,
    full_well: float,
    final_exposure_ms: float,
) -> tuple[Any, Any, float]:
    """双半屏满深闪耀定标帧 → 光斑中心与稳定后的曝光。"""
    # Reference half: full-depth blaze at gray_for_2pi
    ref_calib = depth_pattern(params.period_ref, gray_for_2pi, half_h, slm_width)
    # Test half: also full-depth blaze for calibration
    test_calib = depth_pattern(params.period_test, gray_for_2pi, half_h, slm_width)
    calib_pattern = stack_halves(ref_calib, test_calib, axis=0)

    slm.display_data(calib_pattern)

    calib_frame = np.asarray(
        camera.get_numpy_image(n_sample=params.n_frames, skip_first=True),
        dtype=np.float64,
    )
    logger.info(
        "Calibration frame captured: shape={}, max={}",
        calib_frame.shape,
        calib_frame.max(),
    )

    spots = _locate_spots(
        calib_frame, params.period_ref, params.period_test, params.spot_window
    )
    ref_center = spots["ref"]
    test_center = spots["test"]

    # Joint exposure settle BEFORE the scan — exposure must stay constant
    # across every gray point so invert_depth_scan's model holds.
    final_exposure_ms = _joint_exposure_settle(
        [(ref_center, params.spot_window), (test_center, params.spot_window)],
        full_well,
        camera,
        final_exposure_ms,
        params.bright_floor,
        params.saturation_stop,
    )

    logger.info(
        "Spot centers — ref: {}, test: {}",
        ref_center,
        test_center,
    )

    # Save calibration frame
    np.save(run_dir / "calibration_frame.npy", calib_frame)
    return ref_center, test_center, final_exposure_ms


def _lr_save_plot(
    run_dir: Path,
    params: LutRunnerParams,
    g_values: np.ndarray,
    eta: np.ndarray,
    phi: np.ndarray,
    t_grid: np.ndarray,
    inverse_gray: np.ndarray,
    gray_for_2pi: float,
) -> None:
    """η / φ / 逆 LUT 三联图落盘 PNG（matplotlib 延迟导入）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (a) eta vs g
    axes[0].plot(g_values, eta, "o-", markersize=3)
    axes[0].set_xlabel("Gray value")
    axes[0].set_ylabel("η (+1 efficiency ratio)")
    axes[0].set_title(f"Diffraction efficiency ({params.method})")
    axes[0].grid(True, alpha=0.3)

    # (b) recovered phi vs g
    axes[1].plot(g_values, phi, "s-", markersize=3)
    axes[1].set_xlabel("Gray value")
    axes[1].set_ylabel("Phase (rad)")
    axes[1].set_title("Recovered phase vs gray")
    axes[1].grid(True, alpha=0.3)

    # (c) inverse LUT: phase → gray
    axes[2].plot(t_grid, inverse_gray, "D-", markersize=2)
    axes[2].set_xlabel("Phase (rad)")
    axes[2].set_ylabel("Gray value")
    axes[2].set_title("Inverse LUT (phase → gray)")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        f"SLM LUT Calibration — method={params.method}, λ={params.slm_wavelength}nm, "
        f"2π gray={gray_for_2pi}",
        fontsize=12,
    )
    fig.tight_layout()
    plot_path = run_dir / "lut_calibration.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    logger.info("Calibration plot saved: {}", plot_path)
    if params.display:
        plt.show()
    plt.close(fig)


def _lr_lut_meta(
    params: LutRunnerParams,
    ref_center: Any,
    test_center: Any,
    gray_for_2pi: float,
    final_exposure_ms: float,
) -> dict:
    """LUT 产物溯源元数据（save_lut 与 records.pkl 共用同一份）。"""
    spot_centers = {"ref": list(ref_center), "test": list(test_center)}
    return {
        "method": params.method,
        "period_ref": params.period_ref,
        "period_test": params.period_test,
        "gray_step": params.gray_step,
        "gray_for_2pi": gray_for_2pi,
        "slm_wavelength": params.slm_wavelength,
        "spot_centers": spot_centers,
        "exposure_final_ms": final_exposure_ms,
        "timestamp": datetime.now().isoformat(),
    }


@click.command()
@with_params(LutRunnerParams, kw_name="params")
def run(params: LutRunnerParams) -> None:
    """SLM gray-to-phase LUT calibration.

    Drives the Santec SLM-200 in half-screen blazed-grating mode, scans gray
    depth or offset, measures +1 diffraction efficiency of both halves (drift-
    canceled ratio), inverts to a phase LUT, and saves artifacts.
    """
    output_dir = Path(params.output)
    run_name = datetime.now().strftime("run-%Y%m%d_%H%M%S")
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    slm: Santec | None = None
    camera = None
    final_exposure_ms = params.exposure_ms

    try:
        # ═══════════════════════════════════════════════════════════════════
        # 1. Open SLM
        # ═══════════════════════════════════════════════════════════════════
        logger.info(
            "Connecting to SLM #{} (wavelength={} nm)...",
            params.slm_number,
            params.slm_wavelength,
        )
        slm = Santec(
            slm_number=params.slm_number,
            wavelength=params.slm_wavelength,
            video_mode=0,  # memory mode
        )
        slm.open()

        # Query device wavelength info — NEVER hardcode gray_for_2pi
        wl_device, gray_for_2pi = slm.get_wavelength_info()
        logger.info(
            "SLM #{} connected — device wl={}nm, 2pi gray={}",
            params.slm_number,
            wl_device,
            gray_for_2pi,
        )

        # Panel dimensions: Panel_Res = (width, height) for Santec
        slm_width, slm_height = slm.Panel_Res[0], slm.Panel_Res[1]
        logger.info(
            "SLM panel: {}x{} ({} bit)", slm_width, slm_height, slm.Gray_Scale_bits
        )

        # Warn if WavefrontCorrection is active
        if slm._correction.is_valid:
            logger.warning(
                "WavefrontCorrection is loaded — it will be applied on top of "
                "calibration patterns; results may be contaminated. Consider "
                "disabling correction before LUT calibration."
            )

        slm_bits = slm.Gray_Scale_bits
        max_gray = (1 << slm_bits) - 1  # e.g. 1023 for 10-bit

        # ═══════════════════════════════════════════════════════════════════
        # 2. Open camera
        # ═══════════════════════════════════════════════════════════════════
        camera, full_well = _lr_open_camera(params)

        # ═══════════════════════════════════════════════════════════════════
        # 3. Locate spots from CALIBRATION frame
        # ═══════════════════════════════════════════════════════════════════
        logger.info("Building calibration frame (full-depth blaze on both halves)...")
        # Half-screen patterns: ref on top, test on bottom.  Each half is
        # slm_height//2 rows so stack_halves produces the FULL panel height.
        half_h = slm_height // 2
        ref_center, test_center, final_exposure_ms = _lr_calibration_frame(
            slm, camera, params, gray_for_2pi, half_h, slm_width, run_dir,
            full_well, final_exposure_ms,
        )

        # ═══════════════════════════════════════════════════════════════════
        # 4. Build scan gray values
        # ═══════════════════════════════════════════════════════════════════
        # Both methods scan the full 0..max_gray range so the efficiency peak
        # stays BRACKETED even if the true 2π gray deviates from
        # get_wavelength_info() — otherwise argmax would sit on the scan edge
        # and invert_depth_scan would mis-assign the last point to 2π.
        max_g = max_gray

        g_values = np.arange(0, max_g + 1, params.gray_step, dtype=int)
        # Ensure last value included
        if g_values[-1] != max_g:
            g_values = np.append(g_values, max_g)

        logger.info(
            "Scan: method={}, {} gray points from {} to {}",
            params.method,
            len(g_values),
            g_values[0],
            g_values[-1],
        )

        # ═══════════════════════════════════════════════════════════════════
        # 5. Scan loop
        # ═══════════════════════════════════════════════════════════════════
        # Reference pattern (always full-depth blaze at gray_for_2pi), top half
        ref_pattern = depth_pattern(
            params.period_ref, gray_for_2pi, half_h, slm_width
        )
        # Per-spot expected calibration centers for drift detection
        scan = _GrayScan(
            g_values=g_values,
            ref_pattern=ref_pattern,
            ref_calib_center=ref_center,
            test_calib_center=test_center,
            half_h=half_h,
            slm_width=slm_width,
            slm_bits=slm_bits,
            gray_for_2pi=gray_for_2pi,
            final_exposure_ms=final_exposure_ms,
        )
        eta, p_ref_arr, p_test_arr, ref_center, test_center = _run_gray_scan(
            params,
            slm=slm,
            camera=camera,
            scan=scan,
            ref_center=ref_center,
            test_center=test_center,
        )

        logger.info(
            "Scan complete — max eta={:.4f} at g={}",
            float(np.max(eta)),
            int(g_values[np.argmax(eta)]),
        )

        # ═══════════════════════════════════════════════════════════════════
        # 6. Inversion + artifacts
        # ═══════════════════════════════════════════════════════════════════
        if params.method == "depth":
            phi = invert_depth_scan(eta)
        else:
            phi = invert_offset_scan(eta, g_values, gray_for_2pi)

        # Build inverse LUT: phase → gray
        t_grid, inverse_gray = build_inverse_lut(phi, g_values, n=1024)

        # ── Save plots ──
        _lr_save_plot(
            run_dir, params, g_values, eta, phi, t_grid, inverse_gray, gray_for_2pi
        )

        # ── Save LUT artifacts via slm_lut.save_lut ──
        meta = _lr_lut_meta(
            params, ref_center, test_center, gray_for_2pi, final_exposure_ms
        )

        lut_dir = run_dir / "lut"
        save_lut(lut_dir, g_values, phi, inverse_gray, meta=meta)
        logger.info("LUT saved to {}", lut_dir)

        # ── Save run record pkl ──
        patterns_summary = {
            "ref_period": params.period_ref,
            "test_period": params.period_test,
            "ref_pattern_shape": list(ref_pattern.shape),
        }
        record = {
            "g_values": g_values,
            "eta": eta,
            "phi": phi,
            "inverse_gray": inverse_gray,
            "t_grid": t_grid,
            "meta": meta,
            "p_ref": p_ref_arr,
            "p_test": p_test_arr,
            "patterns_summary": patterns_summary,
        }
        records_path = run_dir / "records.pkl"
        with open(records_path, "wb") as f:
            pickle.dump(record, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Run record saved: {}", records_path)

        # ═══════════════════════════════════════════════════════════════════
        # 7. Final summary
        # ═══════════════════════════════════════════════════════════════════
        peak_eta = float(np.max(eta))
        peak_g = int(g_values[np.argmax(eta)])

        # Monotonicity check of recovered phase
        phi_diff = np.diff(phi)
        n_non_mono = int(np.sum(phi_diff < 0))
        mono_pct = float(100.0 * (1.0 - n_non_mono / max(len(phi_diff), 1)))

        summary = (
            f"LUT calibration complete — method={params.method}\n"
            f"  max η = {peak_eta:.4f} at g = {peak_g} (gray_for_2pi={gray_for_2pi})\n"
            f"  phase monotonicity: {mono_pct:.1f}%\n"
            f"  final exposure: {final_exposure_ms:.3f} ms\n"
            f"  LUT saved to: {lut_dir}\n"
            f"  run dir: {run_dir}"
        )
        click.echo(summary)
        click.echo(
            f"\nLUT saved to {lut_dir}. Load into SLM via: slm.load_lut('{lut_dir}')"
        )

    except Exception as exc:  # 保留宽泛捕获: 设备 API 是多态实现 (实验系统/仿真/mock), 抛出的类型不可枚举
        logger.error("SLM LUT runner failed: {}", exc)
        raise
    finally:
        logger.info("Cleaning up devices...")
        if slm is not None:
            try:
                slm.close()
                logger.info("SLM disconnected")
            except Exception as exc:  # 保留宽泛捕获: 设备 API 是多态实现 (实验系统/仿真/mock), 抛出的类型不可枚举
                logger.warning("SLM disconnect failed: {}", exc)
        if camera is not None:
            try:
                camera.close()
                logger.info("Camera disconnected")
            except Exception as exc:  # 保留宽泛捕获: 本处契约是任何失败都不应向上抛出, 具体类型不可枚举
                logger.warning("Camera disconnect failed: {}", exc)


def main() -> None:
    """CLI entry point with unified exception handling."""
    try:
        run(standalone_mode=True)
    except SystemExit:
        raise
    except Exception as exc:  # 保留宽泛捕获: 内部调用链 run 的失败类型不可枚举
        click.echo(f"Error: {exc}")
        logger.exception("SLM LUT runner failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
