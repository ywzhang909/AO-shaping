"""S1: measure the illuminated-pupil radius on the panel with a **blaze half-plane**.

Why blaze, not random phase
----------------------------
``beam_extent.sweep_axis`` swept a half-plane of ``random_phase``. On this bench
pixel-scale phase is unresolvable, so a random phase leaves the far field a single
tight focus (``random_phase`` docstring) -- the 12-09 scan produced a *rising*
profile and the frozen ``decide_profile`` (which implements only a falling rule)
returned ``radius=0`` as an argmin-at-first-point artifact.

A blaze (linear phase ramp) is panel-resolvable: a ramp of period ``P`` displaces
the focal spot by ``tilt_shift_px(P) = 7400/P`` camera px (``TILT_SHIFT_SCALE``).
With period 32 that is 231 px, comfortably outside the 40 px ``core_radius``.
Sweeping the *boundary* of the ramp region ``coord < t`` across the panel therefore
moves light out of the 0-order core **monotonically** as ``t`` crosses the
illuminated pupil: a clean falling profile whose fall width is exactly the pupil
diameter and whose centre is the pupil centre. Both measured directly in **panel
pixels** (the sweep coordinate is the SLM panel coordinate), which is the quantity
in question (90 vs 262-270).

Single SLM open, both axes
---------------------------
Pre-validate (full-panel blaze moves the centroid by ~``tilt_shift_px`` in the
expected direction), then sweep x and y in the **same** SLM open, ≥``--axis-gap-s``
apart. One open avoids the board-hang rule (two open/close pairs <200 s apart).

Deliverables
-------------
* physical_radius_px + radius_uncertainty_px (panel px) per axis and a verdict;
* scan polarity + centre coordinates (panel px) per axis;
* the raw ``profile_rel`` / ``positions_px`` lists and every position's averaged
  frame (saved, ``frames_{axis}.npz``).

The frozen ``decide_profile`` is imported and run on the same profile purely as a
cross-check; it is not modified.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.tools.kernels.bench_kernels import (
    SLM_PANEL_H,
    SLM_PANEL_W,
    display_and_average,
    measure_flat_reference,
    ramp_panel,
    tilt_shift_px,
)
from ao_shaping.utils.image.frame_analysis import (
    core_fraction,
    despike_frame,
    smooth_frame,
)
from ao_shaping.utils.image.zero_order import zero_order_center_by_method

PANEL = (SLM_PANEL_H, SLM_PANEL_W)  # (1200, 1920)
PANEL_W, PANEL_H = SLM_PANEL_W, SLM_PANEL_H
WINDOW_SIZE = (1296, 972)  # match 12-09 acquisition window for comparability
WINDOW_MAX = (2592, 1944)  # full frame, in case the beam is far off-centre


# ---------------------------------------------------------------------------
# Offline profile scoring (new scorer; frozen decide_profile used as cross-check)
# ---------------------------------------------------------------------------


def _positions(axis: str, steps: int) -> list[float]:
    span = PANEL_W if axis == "x" else PANEL_H
    return [float(v) for v in np.linspace(0, span, int(steps) + 1)[1:]]


def score_profile(
    axis: str, positions: list[float], rel: list[float], step_px: float
) -> dict[str, Any]:
    """Score one axis's falling response.

    A falling profile (rel decreases as t crosses the pupil) has:
      * ``fall_lo`` -- first position where rel drops 3% below the flat (onset);
      * ``fall_hi`` -- first position where rel reaches ``floor + 2% of fall``
        (i.e. 98% of the way down -- the far edge of the pupil);
      * radius = (fall_hi - fall_lo) / 2; centre = (fall_lo + fall_hi) / 2.
    Also reported: a half-fall (rel_mid = (1+floor)/2) interpolated crossing pair,
    the monotonicity violation count, and the frozen decide_profile cross-check.
    """
    rel = np.asarray(rel, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    flat = rel[0]
    floor = float(rel.min())
    fall = max(flat - floor, 1e-9)

    # Monotonicity violation count (allow tiny noise: count steps that rise > 1%)
    rises = int(np.sum(np.diff(rel) > 0.01 * fall))

    # Onset: first position where rel is 3% below the flat value at the start.
    lo_idx = int(np.argmax(rel <= 0.97 * flat)) if np.any(rel <= 0.97 * flat) else -1
    # Far edge: first position reaching floor + 2% of the fall.
    hi_idx = (
        int(np.argmax(rel <= floor + 0.02 * fall))
        if np.any(rel <= floor + 0.02 * fall)
        else -1
    )

    # Half-fall crossing pair (interpolated) for a second estimate.
    mid = 0.5 * (flat + floor)
    below = rel <= mid
    lo_mid, hi_mid = -1.0, -1.0
    if np.any(below):
        i0 = int(np.argmax(below))
        if i0 > 0:
            lo_mid = float(pos[i0 - 1] + (mid - rel[i0 - 1])
                           / max(rel[i0] - rel[i0 - 1], 1e-9)
                           * (pos[i0] - pos[i0 - 1]))
        else:
            lo_mid = float(pos[i0])
        hi_mid = float(pos[i0])

    valid = lo_idx >= 0 and hi_idx >= 0 and hi_idx > lo_idx
    if valid:
        fall_lo = float(pos[lo_idx])
        fall_hi = float(pos[hi_idx])
        radius = (fall_hi - fall_lo) / 2.0
        centre = (fall_lo + fall_hi) / 2.0
    else:
        fall_lo = fall_hi = float("nan")
        radius = 0.0
        centre = float("nan")

    # Frozen decide_profile cross-check (imported; never modified).
    try:
        from ao_shaping.tools.slm.panel.beam_extent import decide_profile

        frozen = decide_profile(axis, [int(p) for p in positions],
                                [float(v) for v in rel])
    except Exception as exc:
        frozen = {"error": str(exc)}

    return {
        "axis": axis,
        "flat_rel": float(flat),
        "floor_rel": floor,
        "fall_lo_px": fall_lo,
        "fall_hi_px": fall_hi,
        "radius_px": radius,
        "centre_px": centre,
        "radius_uncertainty_px": step_px,
        "step_px": step_px,
        "fall_lo_mid_px": lo_mid,
        "fall_hi_mid_px": hi_mid,
        "radius_mid_px": (hi_mid - lo_mid) / 2.0 if lo_mid >= 0 and hi_mid >= 0 else float("nan"),
        "centre_mid_px": (lo_mid + hi_mid) / 2.0 if lo_mid >= 0 and hi_mid >= 0 else float("nan"),
        "monotone_rises": rises,
        "valid": valid,
        "positions_px": [float(p) for p in positions],
        "profile_rel": [float(v) for v in rel],
        "frozen_decide_profile": frozen,
    }


# ---------------------------------------------------------------------------
# Phase construction
# ---------------------------------------------------------------------------


def half_plane_blaze(axis: str, t: float, period: int) -> np.ndarray:
    """Ramp ``2*pi*(coord mod P)/P`` on the region ``coord < t``, flat elsewhere."""
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
    coord = xx if axis == "x" else yy
    ramp = 2.0 * np.pi * (coord % int(period)) / float(period)
    return np.where(coord < float(t), ramp, 0.0)


def full_panel_blaze(axis: str, period: int) -> np.ndarray:
    """Ramp across the whole panel along ``axis`` (pre-validation probe)."""
    return ramp_panel(period=period, axis=1 if axis == "x" else 0, panel_shape=PANEL)


def _measure_first_order_shift(
    frame: np.ndarray,
    fx: float,
    fy: float,
    exp_shift: float,
    *,
    axis: str,
    period: int,
) -> dict[str, Any]:
    """测 1 级位移 (椭圆口径, 交叉轴修正)。

    闪耀光栅把能量分到 0 级与 ±1 级; **0 级不随相位移动**, 直接取质心会把
    位移测成 0 (0 级锁存, 2026-12-11 实测: 同轴分量 ~2 px vs 理论 ~116 px)。
    这里用椭圆口径锁定**含 1 级的半高连通域**: 本台为交叉轴平台 (x 向光栅 →
    位移沿 y, y 向光栅 → 位移沿 x), 且位移符号未知, 故对两个候选期望位置各测
    一次, 取位移模长较大者。返回逐轴原始分量与模长。

    Args:
        frame: 光栅显示后的平均帧。
        fx, fy: 0 级 (平场) 椭圆中心。
        exp_shift: 理论位移模长 (相机 px)。
        axis: 光栅轴 ("x" / "y")。
        period: 光栅周期。

    Returns:
        记录字典 (含 ``measured_shift_px`` / ``ratio`` / ``ok``)。
    """
    sm = smooth_frame(despike_frame(np.asarray(frame, np.float64), 3), 5)
    # 交叉轴 + 未知符号 => 两个候选期望位置。
    if axis == "x":
        cands = [(fx, fy + exp_shift), (fx, fy - exp_shift)]
    else:
        cands = [(fx + exp_shift, fy), (fx - exp_shift, fy)]

    best: dict[str, Any] | None = None
    for cand in cands:
        bx, by = zero_order_center_by_method(
            sm, method="ellipse", expected_xy=cand, target_order=1
        )
        dx, dy = float(bx) - fx, float(by) - fy
        mag = float(np.hypot(dx, dy))
        if best is None or mag > best["magnitude_px"]:
            best = {
                "expected_xy": [float(cand[0]), float(cand[1])],
                "centroid_blaze": [float(bx), float(by)],
                "shift_x_px": dx,
                "shift_y_px": dy,
                "magnitude_px": mag,
            }
    assert best is not None
    shift = best["magnitude_px"]
    return {
        "period": period,
        "expected_shift_px": exp_shift,
        "measured_shift_px": shift,
        "shift_x_px": best["shift_x_px"],
        "shift_y_px": best["shift_y_px"],
        "centroid_blaze": best["centroid_blaze"],
        "centroid_flat": [float(fx), float(fy)],
        "ratio": shift / exp_shift if exp_shift else float("nan"),
        "ok": bool(abs(shift) >= 0.5 * exp_shift),
        "selected_expected_xy": best["expected_xy"],
        "note": (
            "交叉轴平台: 位移沿与光栅垂直的轴, 符号未知, 故取两个候选期望位置"
            "中位移模长较大者; 0 级锁存已由椭圆口径 + 目标阶连通域选择排除。"
        ),
    }


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------


def _git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"
    return out


def _auto_tune_exposure(
    cam, slm, *, panel, policy, target: float, max_iter: int = 2
) -> tuple[float, np.ndarray, Any]:
    """Adjust exposure so the flat peak sits near ``target`` (bounded)."""
    exp = 0.10
    frame, spot = measure_flat_reference(
        cam, slm, n_frames=7, panel_shape=panel, policy=policy, wait_time_s=0.5
    )
    for _ in range(max_iter + 1):
        if 110.0 <= spot.peak <= 230.0:
            break
        if spot.peak < 110.0:
            exp = min(exp * (target / max(spot.peak, 1.0)), 1.0)
        else:
            exp = max(exp * (target / spot.peak), 0.02)
        cam.reset_exposure_time(exp)
        exp = float(cam.get_exposure_time_ms())
        frame, spot = measure_flat_reference(
            cam, slm, n_frames=7, panel_shape=panel, policy=policy, wait_time_s=0.5
        )
    return exp, frame, spot


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _run(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.panel.probe_policy import probe_policy

    lock = DeviceLock.get_or_acquire(label="bench", timeout=30.0)
    if not lock._held:
        holder = lock.holder()
        logger.error("device lock not acquired; holder = {}", holder)
        raise RuntimeError(f"bench.lock held: {holder}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now().isoformat(timespec="seconds")
    logger.info("out_dir = {}", out_dir)
    logger.info("git HEAD = {}", _git_head())

    policy = probe_policy(args.frames)
    step_px = (
        (PANEL_W / args.steps) if args.axis_order[0] == "x" else (PANEL_H / args.steps)
    )
    payload: dict[str, Any] = {
        "created": started,
        "schema": "s1_pupil_blaze/v1",
        "slm_number": args.slm_number,
        "cam_type": args.cam_type,
        "cam_id": args.cam_id,
        "steps": args.steps,
        "frames": args.frames,
        "core_radius_px": args.core_radius,
        "periods_tried": [],
        "axes": {},
        "prevalidate": {},
        "verdict": {},
        "device_lock": {"label": lock.label, "path": str(lock.path)},
    }

    slm_closed = False
    cam = None
    try:
        with Santec(
            slm_number=args.slm_number, wavelength=args.slm_wavelength, video_mode=0
        ) as slm, create_camera(
            args.cam_type, args.cam_id, exposure_time_ms=0.10
        ) as cam_ctx:
            cam = cam_ctx
            payload["slm_sn"] = str(getattr(slm, "serial_number", ""))
            payload["cam_sn"] = str(getattr(cam, "serial_number", ""))

            # --- exposure auto-tune on the flat (default window) -------------
            exp, flat_frame, flat0 = _auto_tune_exposure(
                cam, slm, panel=PANEL, policy=policy, target=170.0
            )
            payload["exposure_ms"] = exp
            payload["flat0"] = {
                "peak": float(flat0.peak),
                "centroid": [float(flat0.centroid_x), float(flat0.centroid_y)],
                "fwhm_px": float(flat0.fwhm_px),
            }
            logger.info("exposure = {:.3f} ms  flat0 {}", exp, flat0.as_row())

            # --- set a window that contains the spot and its shifted order ----
            want = (WINDOW_SIZE, (int(round(flat0.centroid_x)), int(round(flat0.centroid_y))))
            try:
                (w, h), (cx, cy) = cam.reset_window(want[1], want[0])
            except Exception as exc:
                logger.warning("reset_window failed ({}); using full frame", exc)
                (w, h), (cx, cy) = cam.get_window()
            payload["window"] = {"size": [int(w), int(h)], "centre": [int(cx), int(cy)]}
            logger.info("window = {}x{} @ ({},{})", w, h, cx, cy)

            # Re-measure flat in the chosen window.
            flat_frame, flat = measure_flat_reference(
                cam, slm, n_frames=args.frames, panel_shape=PANEL,
                policy=policy, wait_time_s=0.5,
            )
            fx, fy = float(flat.centroid_x), float(flat.centroid_y)
            f0 = core_fraction(flat_frame, fx, fy, args.core_radius)
            payload["flat"] = {
                "peak": float(flat.peak),
                "centroid": [fx, fy],
                "fwhm_px": float(flat.fwhm_px),
                "core_fraction": f0,
            }
            logger.info("flat (windowed): {} core_fraction={:.4f}", flat.as_row(), f0)
            if f0 <= 0.0:
                raise RuntimeError("flat core_fraction == 0 -- no light in core")

            # --- pre-validation: full-panel blaze must displace the 1st order -
            for axis in args.axis_order:
                rec: dict[str, Any] | None = None
                for period in (args.period, args.period * 2):
                    blaze = full_panel_blaze(axis, period)
                    frame = display_and_average(
                        cam, slm, blaze, n_frames=args.frames,
                        policy=policy, wait_time_s=0.5,
                    )
                    exp_shift = tilt_shift_px(period)
                    rec = _measure_first_order_shift(
                        frame, fx, fy, exp_shift, axis=axis, period=period
                    )
                    logger.info(
                        "prevalidate {}: period={} shift={:.1f} (expect {:.1f}) "
                        "d=({:+.1f},{:+.1f}) -> {}",
                        axis, period, rec["measured_shift_px"], exp_shift,
                        rec["shift_x_px"], rec["shift_y_px"],
                        "OK" if rec["ok"] else "FAIL",
                    )
                    if rec["ok"]:
                        break
                payload["prevalidate"][axis] = rec
                if not rec["ok"]:
                    logger.error("pre-validation FAILED for axis {}", axis)

            ok_axes = [
                a for a in args.axis_order if payload["prevalidate"][a]["ok"]
            ]
            if not ok_axes:
                logger.error("probe unusable on both axes -> insufficient")
                payload["verdict"] = {
                    "status": "insufficient",
                    "reason": "prevalidation_probe_unusable",
                    "probe_response": payload["prevalidate"],
                }
                _write_payload(payload, out_dir / "s1_pupil_blaze.json")
                return 0

            # --- formal dual-axis sweep in the SAME open ----------------------
            for i, axis in enumerate(args.axis_order):
                if axis not in ok_axes:
                    payload["axes"][axis] = {
                        "skipped": "prevalidation_failed",
                        "prevalidate": payload["prevalidate"][axis],
                    }
                    continue
                if i > 0 and args.axis_gap_s > 0:
                    logger.info("waiting {} s between scans (LCOS/thermal)", args.axis_gap_s)
                    time.sleep(args.axis_gap_s)
                axis_result = _sweep_axis(
                    cam, slm, axis, args, fx, fy, f0, policy, out_dir
                )
                payload["axes"][axis] = axis_result
                logger.info(
                    "axis {}: radius={:.0f} px centre={:.0f} px floor={:.2f}",
                    axis, axis_result["radius_px"], axis_result["centre_px"],
                    axis_result["floor_rel"],
                )

            slm_closed = True
    finally:
        try:
            if cam is not None:
                cam.close()
        except Exception as exc:
            logger.warning("camera close error: {}", exc)
        lock.release()
        logger.info("device lock released")

    # --- verdict -------------------------------------------------------------
    axes_ok = {a: v for a, v in payload["axes"].items()
               if not v.get("skipped") and v.get("valid")}
    if not axes_ok:
        payload["verdict"] = {
            "status": "insufficient",
            "reason": "no_valid_falling_edge",
            "probe_response": payload["prevalidate"],
        }
    else:
        radii = [float(axes_ok[a]["radius_px"]) for a in axes_ok]
        centres = {
            a: [float(axes_ok[a]["fall_lo_px"]), float(axes_ok[a]["fall_hi_px"]),
                float(axes_ok[a]["centre_px"])]
            for a in axes_ok
        }
        payload["verdict"] = {
            "status": "measured",
            "physical_radius_px": float(min(radii)),
            "radius_source": "blaze_half_plane_fall_width",
            "radius_uncertainty_px": float(max(step_px, min(
                axes_ok[a]["radius_uncertainty_px"] for a in axes_ok))),
            "axis_radii_px": {a: float(axes_ok[a]["radius_px"]) for a in axes_ok},
            "axis_centres_px": centres,
            "scan_polarity": "fall_past_beam",
            "centre_coordinates_px": {
                a: [float(axes_ok[a]["centre_px"]), float(
                    axes_ok[a]["fall_lo_px"]), float(axes_ok[a]["fall_hi_px"])]
                for a in axes_ok
            },
            "note": "profile falls as the blaze boundary crosses the pupil",
        }
        logger.info(
            "VERDICT: physical_radius_px = {:.0f} ± {:.0f}",
            payload["verdict"]["physical_radius_px"],
            payload["verdict"]["radius_uncertainty_px"],
        )

    payload["device_lock"]["released"] = True
    _write_payload(payload, out_dir / "s1_pupil_blaze.json")
    logger.info("evidence -> {}", out_dir / "s1_pupil_blaze.json")
    return 0


def _sweep_axis(cam, slm, axis, args, fx, fy, f0, policy, out_dir) -> dict[str, Any]:
    positions = _positions(axis, args.steps)
    frames: list[np.ndarray] = []
    rel: list[float] = []
    for t in positions:
        phase = half_plane_blaze(axis, t, args.period)
        frame = display_and_average(
            cam, slm, phase, n_frames=args.frames, policy=policy, wait_time_s=0.5
        )
        cf = core_fraction(frame, fx, fy, args.core_radius)
        rel.append(cf / f0)
        frames.append(np.asarray(frame))
    step_px = positions[1] - positions[0] if len(positions) > 1 else 0.0
    scored = score_profile(axis, positions, rel, step_px)
    np.savez_compressed(
        out_dir / f"frames_{axis}.npz",
        **{f"t{i:02d}": frames[i] for i in range(len(frames))},
        positions=np.asarray(positions),
    )
    return scored


def _write_payload(payload: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--slm-wavelength", type=int, default=1064)
    ap.add_argument("--cam-type", default="daheng")
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--frames", type=int, default=7)
    ap.add_argument("--core-radius", type=float, default=40.0)
    ap.add_argument("--period", type=int, default=32,
                    help="blaze period px; tilt_shift_px = 7400/period camera px")
    ap.add_argument("--axis-gap-s", type=float, default=220.0,
                    help="delay between x and y scans inside the single open")
    ap.add_argument("--axis-order", default="xy")
    ap.add_argument("--out", default="data/capture/hwverify_s1_20261209T025400Z/stage1")
    ap.add_argument("--execute", action="store_true",
                    help="actually open SLM/camera (without it, print plan only)")
    args = ap.parse_args(argv)
    args.axis_order = tuple(a for a in args.axis_order if a in ("x", "y"))

    if not args.execute:
        print("plan only: pass --execute to open SLM + camera.")
        print(f"  out_dir = {args.out}")
        print(f"  steps = {args.steps}, frames = {args.frames}, period = {args.period}")
        print(f"  tilt_shift_px({args.period}) = {tilt_shift_px(args.period):.0f} camera px")
        print(f"  axis order = {''.join(args.axis_order)}, gap = {args.axis_gap_s} s")
        return 0

    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
