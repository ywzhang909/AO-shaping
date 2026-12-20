"""Measure the illuminated pupil on the panel, then hand its size to the sweep.

Runbook for the 2026-12-02 task: "how big is the pupil the SLM actually
illuminates, so the control-grid / phase-map size stops being a guess?"

Two routes, cross-checked in panel px:

* **route a, here** -- ``panel.beam_extent.sweep_axis`` half-plane boundary
  sweep on both axes.  Its ``radius_px`` is the centre-free half-width of the
  response fall, i.e. a *measured* radius, with one scan step of uncertainty
  (``--steps``).  Take the smaller axis: the number feeds ``aperture_m`` and an
  over-estimate makes that check toothless.
* **route b, printed for the next command** -- ``model_in_loop_hw_runbook.py
  --stage sweep`` defocus + coma/spherical sweep, then ``--stage calibrate``
  writes ``beam_waist_panel_px`` (already in panel px) into
  ``bench_geometry.json``.

Why collect_disc / zernike_radius are set to the measured radius
--------------------------------------------------------------
``calibrate`` converts the fitted waist with ``model_to_panel = 2 * collect_disc
/ region`` and cross-checks the tilt slope against ``aperture_m``.  Both scale
with the aperture, so a construction radius smaller than the lit pupil
under-estimates the waist by exactly that ratio.  When the fall-width radius is
``R``, the coherent setting is ``--zernike-radius R --collect-disc R`` (the
model's pupil then fills ``region / 2`` model px at 1 model px == ``R/(region/2)``
panel px) and ``--illumination-radius-px R`` on *both* stages -- ``stage_sweep``
stamps the first two into ``sweep_records.npz`` as provenance and
``stage_calibrate_sweep`` reads them back, so passing them only at calibrate
would be ignored.

Device discipline
-----------------
SLM #1's driver board hangs if two open/close pairs sit less than 200 s apart, so
the two axis scans are separated by ``--axis-gap-s`` (default 220) and the sweep
subprocess is only launched after that.  ``--drill`` replaces the SLM and camera
with stubs and checks the edge rule against a synthetic beam of known radius, so
this file can be self-checked before any device is opened.

Recompute (offline re-judgement)
--------------------------------
The evidence JSON keeps the raw ``profile_rel`` / ``positions_px``; ``verdict``
is only the post-processing result, so a rule fix can be re-applied to an old
scan without touching the bench.  ``--recompute <evidence.json>`` writes
``derived_verdict_<stamp>.json`` (beside the source unless ``--recompute-out``
says otherwise) and never modifies the source file.

Usage
-----
    python scripts/slm/measure_illumination_pupil_20261202.py --drill
    python scripts/slm/measure_illumination_pupil_20261202.py --plan-only --radius-px 330
    python scripts/slm/measure_illumination_pupil_20261202.py --run-sweep
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from loguru import logger

#: The panel the probe sweeps; kept local so ``--drill`` can size its truth.
PANEL_H, PANEL_W = 1200, 1920

#: Response fall used by ``--drill``: 1.0 -> 0.05 across the lit width, then flat.
_DRILL_FLOOR = 0.05


def _parse_pair(text: str, option: str) -> tuple[int, int]:
    """Parse ``x,y`` without accepting floats or negative garbage silently."""
    try:
        parts = [int(p.strip()) for p in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{option} expects two integers 'x,y'; got {text!r}"
        ) from exc
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"{option} expects exactly 'x,y'; got {text!r}"
        )
    return parts[0], parts[1]


def _sweep_axis(axis: str, args: argparse.Namespace) -> Any:
    from ao_shaping.tools.slm.panel.beam_extent import resolve_steps, sweep_axis

    return sweep_axis(
        axis=axis,
        steps=resolve_steps(args.steps),
        frames=args.frames,
        repeats=args.repeats,
        core_radius=args.core_radius,
        seed=args.seed,
        slm_number=args.slm_number,
        slm_wavelength=args.slm_wavelength,
        cam_type=args.cam_type,
        cam_id=args.cam_id,
        exposure_ms=args.exposure_ms,
        window_lo=getattr(args, "window_lo", None),
        window_hi=getattr(args, "window_hi", None),
    )


def _decide(results: dict[str, Any]) -> dict[str, Any]:
    """Panel-radius verdict from both axis scans (smallest wins, span = 2 * r)."""
    radius = float(min(results[a]["radius_px"] for a in ("x", "y")))
    step = float(max(results[a]["step_px"] for a in ("x", "y")))
    span = 2.0 * radius
    return {
        "radius_px": radius,
        "span_px": span,
        "radius_uncertainty_px": step,
        "radius_source": "scan_fall_width",
        "scan_centre_panel_px": [
            float(results["x"]["centre_px"]),
            float(results["y"]["centre_px"]),
        ],
        "collect_disc_px": int(round(radius)),
        "zernike_radius_px": int(round(radius)),
    }


def _runbook_commands(radius: int, args: argparse.Namespace,
                      centre: tuple[float, float] | None = None) -> list[str]:
    py = r".venv\Scripts\python.exe"
    common = (
        f"--zernike-radius {radius} --collect-disc {radius} "
        f"--illumination-radius-px {radius}"
    )
    if centre is not None:
        common += f" --pupil-center {int(round(centre[0]))},{int(round(centre[1]))}"
    return [
        f"{py} scripts/slm/model_in_loop_hw_runbook.py --stage sweep "
        f"--out {args.sweep_out} {common}",
        f"{py} scripts/slm/model_in_loop_hw_runbook.py --stage calibrate "
        f"--out {args.sweep_out} {common}",
    ]


def _recompute(args: argparse.Namespace) -> int:
    """Re-apply the current edge rule to a stored scan; no device is opened."""
    from ao_shaping.tools.slm.panel.beam_extent import decide_profile

    src = Path(args.recompute)
    doc = json.loads(src.read_text(encoding="utf-8"))
    source_verdict = doc.get("verdict")

    results: dict[str, Any] = {}
    axes: dict[str, Any] = {}
    for axis in ("x", "y"):
        stored = doc["axes"][axis]
        positions = [int(p) for p in stored["positions_px"]]
        profile = [float(v) for v in stored["profile_rel"]]
        decision = decide_profile(axis, positions, profile)
        step_px = stored.get("step_px")
        if step_px is None:
            step_px = float(positions[1] - positions[0]) if len(positions) > 1 else 0.0
        results[axis] = {
            "radius_px": decision["radius_px"],
            "step_px": float(step_px),
            "centre_px": decision["centre_px"],
        }
        axes[axis] = {
            **decision,
            "positions_px": positions,
            "profile_rel": profile,
        }

    verdict = _decide(results)
    payload = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "derived_from": str(src.resolve()),
        "rule": "argmin_first_minimum",
        "source_verdict": source_verdict,
        "verdict": verdict,
        "axes": axes,
    }

    out_dir = Path(args.recompute_out) if args.recompute_out else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = out_dir / f"derived_verdict_{stamp}.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    radius = verdict["radius_px"]
    centre = tuple(verdict["scan_centre_panel_px"])
    logger.info("recompute -> {}", dest)
    logger.info(
        "recomputed illumination: radius={:.0f} ±{:.0f} px, span (2x) = {:.0f} px",
        radius, verdict["radius_uncertainty_px"], verdict["span_px"],
    )
    logger.info("scan_centre_panel_px={}", list(centre))
    logger.info("rule={}", payload["rule"])
    for cmd in _runbook_commands(int(round(radius)), args, tuple(centre)):
        logger.info("NEXT: {}", cmd)
    return 0


def _write_evidence(payload: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"illumination_pupil_{stamp}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Offline drill: stub devices, synthetic beam of known radius
# ---------------------------------------------------------------------------


class _DrillSLM:
    def __init__(self, *a: Any, **k: Any) -> None:
        self.n = 0

    def __enter__(self) -> _DrillSLM:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def reset_exposure_time(self, ms: float) -> float:
        self.exposure = float(ms)
        return self.exposure


class _DrillFlat:
    centroid_x = 960.0
    centroid_y = 600.0
    peak = 255.0

    def as_row(self) -> str:
        return "drill flat"


def _drill_stubs(axis: str, *, radius_px: float, span: int) -> tuple[
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any],
]:
    """Return (Santec, create_camera, measure_flat_reference, display_and_average).

    ``display_and_average`` recovers the boundary position from the fraction of
    randomised pixels -- ``mask`` covers ``[0, t)`` along the axis -- so the
    synthetic fall is a function of the same ``t`` the real sweep reports.
    """
    centre = span / 2.0
    near, far = centre - radius_px, centre + radius_px

    def rel_at(t: float) -> float:
        if t < near:
            return 1.0
        if t > far:
            return _DRILL_FLOOR
        return 1.0 - (1.0 - _DRILL_FLOOR) * (t - near) / max(far - near, 1e-9)

    def frame_for(rel: float) -> np.ndarray:
        frame = np.zeros((64, 64), dtype=np.uint8)
        frame[32, 32] = max(1, int(round(255.0 * rel)))
        return frame

    def display_and_average(cam: Any, slm: Any, phase: np.ndarray, **k: Any) -> np.ndarray:
        t = float(np.mean(phase != 0.0)) * span
        return frame_for(rel_at(t))

    def core_fraction(img: np.ndarray, cx: float, cy: float, r: float) -> float:
        return float(img[32, 32]) / 255.0

    return (
        lambda *a, **k: _DrillSLM(),
        lambda *a, **k: _DrillSLM(),
        lambda *a, **k: (frame_for(1.0), _DrillFlat()),
        display_and_average,
        core_fraction,
    )


def _drill(args: argparse.Namespace) -> int:
    import ao_shaping.drivers.ccd.common as ccd_common
    import ao_shaping.drivers.slm.santec as santec_mod
    import ao_shaping.tools.slm.panel.beam_extent as be

    results: dict[str, Any] = {}
    for axis, span in (("x", PANEL_W), ("y", PANEL_H)):
        (
            fake_santec,
            fake_cam,
            fake_flat,
            fake_display,
            fake_core,
        ) = _drill_stubs(axis, radius_px=args.drill_radius_px, span=span)
        originals = (
            santec_mod.Santec,
            ccd_common.create_camera,
            be.measure_flat_reference,
            be.display_and_average,
            be.core_fraction,
        )
        santec_mod.Santec = fake_santec  # type: ignore[assignment]
        ccd_common.create_camera = fake_cam  # type: ignore[assignment]
        be.measure_flat_reference = fake_flat  # type: ignore[assignment]
        be.display_and_average = fake_display  # type: ignore[assignment]
        be.core_fraction = fake_core  # type: ignore[assignment]
        try:
            result = _sweep_axis(axis, args)
        finally:
            (
                santec_mod.Santec,
                ccd_common.create_camera,
                be.measure_flat_reference,
                be.display_and_average,
                be.core_fraction,
            ) = originals
        results[axis] = asdict(result)
        logger.info(
            "drill {}: radius={} px (truth {:.0f})  fall=[{}, {}]  step={}",
            axis,
            result.radius_px,
            args.drill_radius_px,
            result.fall_lo_px,
            result.fall_hi_px,
            result.step_px,
        )

    verdict = _decide(results)
    step = verdict["radius_uncertainty_px"]
    err = abs(verdict["radius_px"] - args.drill_radius_px)
    span_err = abs(verdict["span_px"] - 2.0 * args.drill_radius_px)
    logger.info(
        "drill verdict: radius={:.0f} span={:.0f} step={:.0f} (err {:.0f} px, "
        "span err {:.0f} px)",
        verdict["radius_px"],
        verdict["span_px"],
        step,
        err,
        span_err,
    )
    ok = err <= step
    logger.info("drill {}", "PASS" if ok else "FAIL")
    if not ok:
        return 1
    planned = int(round(verdict["radius_px"]))
    centre = tuple(verdict["scan_centre_panel_px"])
    for cmd in _runbook_commands(planned, args, centre):
        logger.info("drill -> {}", cmd)
    return 0


# ---------------------------------------------------------------------------
# Hardware run
# ---------------------------------------------------------------------------


def _run(args: argparse.Namespace) -> int:
    results: dict[str, Any] = {}
    for i, axis in enumerate(("x", "y")):
        if i and args.axis_gap_s > 0:
            logger.info("waiting {} s before the next SLM open (board hang guard)", args.axis_gap_s)
            time.sleep(args.axis_gap_s)
        logger.info("[*] boundary sweep, axis {}", axis)
        result = _sweep_axis(axis, args)
        results[axis] = asdict(result)
        logger.info("    radius={} px  edge={} px  step={} px  floor_rel={:.2f}",
                    result.radius_px, result.edge_px, result.step_px,
                    result.floor_rel)

    verdict = _decide(results)
    payload = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "slm_number": args.slm_number,
        "cam_type": args.cam_type,
        "cam_id": args.cam_id,
        "exposure_ms": args.exposure_ms,
        "steps": args.steps,
        "frames": args.frames,
        "repeats": args.repeats,
        "core_radius_px": args.core_radius,
        "seed": args.seed,
        "verdict": verdict,
        "axes": {
            a: {
                k: v for k, v in results[a].items()
                if k in ("axis", "edge_px", "radius_px", "centre_px", "fall_lo_px",
                         "fall_hi_px", "step_px", "floor_rel", "profile_rel",
                         "positions_px", "core_fraction_flat", "flat_centroid",
                         "flat_peak")
            }
            for a in ("x", "y")
        },
    }
    # Diagnostic-window runs carry extra provenance.  The frozen default (no
    # window) writes exactly the same keys as before, so archived evidence is
    # not perturbed by this branch.
    if args.window_lo is not None or args.window_hi is not None:
        payload["window_lo"] = list(args.window_lo) if args.window_lo else None
        payload["window_hi"] = list(args.window_hi) if args.window_hi else None
        payload["measurement_role"] = "diagnostic_only"
        for a in ("x", "y"):
            payload["axes"][a]["sweep_window"] = results[a]["sweep_window"]
    path = _write_evidence(payload, Path(args.out))
    logger.info("evidence -> {}", path)
    logger.info(
        "measured illumination: radius={:.0f} ±{:.0f} px, span (2x) = {:.0f} px",
        verdict["radius_px"], verdict["radius_uncertainty_px"], verdict["span_px"],
    )
    for cmd in _runbook_commands(int(round(verdict["radius_px"])), args,
                                tuple(verdict["scan_centre_panel_px"])):
        logger.info("NEXT: {}", cmd)

    if args.run_sweep:
        import subprocess

        cmds = _runbook_commands(int(round(verdict["radius_px"])), args,
                                tuple(verdict["scan_centre_panel_px"]))
        logger.info("launching sweep stage ({} s after the last SLM close)", args.axis_gap_s)
        time.sleep(args.axis_gap_s)
        rc = subprocess.call(cmds[0], shell=True)
        logger.info("sweep stage exit {}", rc)
        return rc
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--slm-wavelength", type=int, default=1064)
    ap.add_argument("--cam-type", default="daheng")
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--exposure-ms", type=float, default=0.15,
                    help="Daheng exposure. The current bench converges near 0.1 ms; "
                         "3 ms saturates and flattens the core-fraction response")
    from ao_shaping.tools.slm.panel.beam_extent import STEPS_MAX, STEPS_MIN, resolve_steps

    def bounded_steps(text: str) -> int:
        try:
            return resolve_steps(int(text))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    ap.add_argument("--steps", type=bounded_steps, default=32,
                    help="boundary positions per axis (default 32; allowed "
                         f"{STEPS_MIN}..{STEPS_MAX})")
    ap.add_argument("--window-lo", type=lambda t: _parse_pair(t, "--window-lo"),
                    default=None, metavar="X,Y",
                    help="diagnostic window lower corner in panel px (default: full panel)")
    ap.add_argument("--window-hi", type=lambda t: _parse_pair(t, "--window-hi"),
                    default=None, metavar="X,Y",
                    help="diagnostic window upper corner in panel px (default: full panel)")
    ap.add_argument("--frames", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--core-radius", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--axis-gap-s", type=float, default=220.0,
                    help="gap between SLM open/close pairs (SLM #1 hang guard)")
    ap.add_argument("--out", default="data/debug/pupil_size_20261202")
    ap.add_argument("--sweep-out", default="data/model_in_loop_hw_pupil_20261202")
    ap.add_argument("--drill", action="store_true", help="offline self-check, stubbed devices")
    ap.add_argument("--drill-radius-px", type=float, default=330.0)
    ap.add_argument("--plan-only", action="store_true", help="print commands for --radius-px")
    ap.add_argument("--radius-px", type=float, default=0.0,
                    help="with --plan-only: radius to plan the sweep against")
    ap.add_argument("--run-sweep", action="store_true",
                    help="after route a, launch the sweep stage with the measured radius")
    ap.add_argument("--recompute", type=str, default=None,
                    help="从已落盘证据 JSON 用当前判据离线复算，不接触硬件")
    ap.add_argument("--recompute-out", type=str, default="",
                    help="复算输出目录 (默认与源证据同目录)")
    args = ap.parse_args(argv)

    # Windowing is only meaningful as a pair, and a bad pair must fail before
    # any device opens rather than mid-sweep on the bench.
    if (args.window_lo is None) != (args.window_hi is None):
        ap.error("--window-lo and --window-hi must be given together")
    if args.window_lo is not None:
        from ao_shaping.tools.slm.panel.beam_extent import (
            resolve_window,
            SLM_PANEL_H,
            SLM_PANEL_W,
        )

        try:
            resolve_window(args.window_lo, args.window_hi, (SLM_PANEL_H, SLM_PANEL_W))
        except ValueError as exc:
            ap.error(str(exc))

    if args.recompute:
        return _recompute(args)
    if args.drill:
        return _drill(args)
    if args.plan_only:
        radius = int(round(args.radius_px)) or 330
        for cmd in _runbook_commands(radius, args):
            logger.info("{}", cmd)
        return 0
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
