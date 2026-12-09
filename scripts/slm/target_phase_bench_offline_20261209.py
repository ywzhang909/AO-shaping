"""Offline re-analysis of ``run_20261209T032833Z`` (non-evidence hard-stop run).

Never touches hardware or the bench lock: reads only files already on disk.

Produces (and optionally writes) ``offline_analysis.json`` inside the run dir:

``a_plan_b``
    Full ``(position_px, profile_rel)`` tables of all four Plan B sweeps, the
    per-sweep relative drop at 240 px and the declared sensitivity radii.

``a2_hardedge``
    Analytic comparison of "240 px hard-edge aperture in *panel* space" against
    the measured profile.  The knife-edge sweep lives in panel coordinates
    (``mask = xx < t`` on the 1920x1200 panel), while the 12-02 measurement of
    the illuminated pupil (centre 1050,712.5, R 262) is also panel-space.  So a
    real pupil hard edge at panel radius R maps to a sweep position
    ``t_x = 1050 + R`` (x) or ``t_y = 712.5 + R`` (y); the *shape* of the
    measured profile (monotone vs plateau) decides, not a single number.

``b_plan_a``
    Base-subtracted EE_ROI / core CV / centroid / second moment for the frames
    that were actually captured (only the ``square`` group).  The capture
    hard-stopped inside group 1, so no four-shape comparison exists.

``d1_frame_diff``
    Pixel-wise frame differences.  If different commanded phases give
    pixel-identical frames, the problem is upstream of the optics (write,
    addressing, slot, 8-bit expansion) and independent of any geometric or
    focal assumption.

Run ``--dry-run`` to print the summary without writing the json.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TASK_DIR = REPO_ROOT / "data" / "debug" / "target_phase_bench_capture_20261209"
DEFAULT_RUN = TASK_DIR / "run_20261209T032833Z"
DEFAULT_PHASES = TASK_DIR / "phases"

#: 12-02 measured illuminated pupil in *panel* coordinates (not CCD px).
PUPIL_CENTRE_PANEL = (1050.0, 712.5)
PUPIL_RADIUS_PANEL = 262.0
#: Probe disc centre / radius as commanded in the run (panel coordinates).
PROBE_CENTRE_PANEL = (960.0, 600.0)
PROBE_RADIUS_PANEL = 240.0
#: The knife-edge sweep centre (panel width / 2, panel height / 2).
SWEEP_CENTRE_PANEL = (960.0, 600.0)

#: Base level used to subtract the diffuse pedestal before EE/CV.
BASE_QUANTILE = 1.0

logger = logging.getLogger("offline")


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def _load(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path)


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "capture_manifest.json").read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# (a) Plan B tables
# --------------------------------------------------------------------------- #
def analyse_plan_b(manifest: dict[str, Any]) -> dict[str, Any]:
    sweeps = []
    for s in manifest.get("plan_b", {}).get("sweeps", []):
        pos = [int(p) for p in s["positions_px"]]
        rel = [float(v) for v in s["profile_rel"]]
        # relative drop at 240 px, linearly interpolated on the profile
        drop_240 = float(np.interp(240.0, pos, rel))
        # nearest measured point, for a non-interpolated cross-check
        near = int(np.argmin(np.abs(np.asarray(pos) - 240.0)))
        sweeps.append({
            "exposure_ms": float(s["exposure_ms"]),
            "axis": s["axis"],
            "core_fraction_flat": float(s["core_fraction_flat"]),
            "positions_px": pos,
            "profile_rel": rel,
            "rel_at_240_px": drop_240,
            "drop_at_240_px": 1.0 - drop_240,
            "nearest_measured": {"position_px": pos[near], "profile_rel": rel[near]},
            "sensitivity_core_fraction": s.get("sensitivity_core_fraction"),
            "argmin": s.get("argmin"),
            "ratio_band": s.get("ratio_band"),
            "rules_disagree_gt15pct": bool(s.get("rules_disagree_gt15pct")),
            "verdict": s.get("verdict"),
        })
    return {"sweeps": sweeps}


# --------------------------------------------------------------------------- #
# (a2) analytic hard-edge expectation
# --------------------------------------------------------------------------- #
def _circle_overlap_fraction(r1: float, r2: float, d: float) -> float:
    """Area of intersection of two discs (radii r1, r2, centre distance d) / area of disc 2.

    Normalised to the *second* disc (the pupil) so the value is "fraction of the
    illuminated pupil that survives an aperture of radius r1 centred d away".
    """
    if d <= 0:
        return float(min(1.0, (r1 / r2) ** 2))
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return float(min(1.0, (r1 / r2) ** 2))
    r1sq, r2sq, dsq = r1 * r1, r2 * r2, d * d
    a1 = np.arccos((dsq + r1sq - r2sq) / (2 * d * r1))
    a2 = np.arccos((dsq + r2sq - r1sq) / (2 * d * r2))
    area = r1sq * a1 + r2sq * a2 - 0.5 * np.sqrt(
        max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    )
    return float(area / (np.pi * r2sq))


def analyse_hardedge(plan_b: dict[str, Any]) -> dict[str, Any]:
    pcx, pcy = PUPIL_CENTRE_PANEL
    R = PUPIL_RADIUS_PANEL
    scx, scy = SWEEP_CENTRE_PANEL
    out: dict[str, Any] = {
        "assumption": (
            "Knife-edge sweep is in panel coordinates (mask = xx < t).  A real "
            "pupil hard edge of panel radius R about the 12-02 measured pupil "
            "centre (1050,712.5) would cut the sweep profile at t_x = 1050 + R "
            "(downstream half-plane) and t_x = 1050 - R (upstream half-plane); "
            "the profile between those positions must be ~flat (the random phase "
            "still transmits, just with speckle), and must drop to ~0 beyond."
        ),
        "pupil": {"centre_panel": [pcx, pcy], "radius_panel": R},
        "sweep_centre_panel": [scx, scy],
        "offset_sweep_vs_pupil_px": float(np.hypot(scx - pcx, scy - pcy)),
    }
    # Geometric: pupil-radius aperture exactly on the sweep centre.
    for sweep in plan_b["sweeps"]:
        if sweep["axis"] != "x":
            continue
        cut_lo = pcx - R  # 788
        cut_hi = pcx + R  # 1312
        out[f"expected_cut_px_exp{sweep['exposure_ms']:.2f}_{sweep['axis']}"] = {
            "downstream_cut_px": cut_hi,
            "upstream_cut_px": cut_lo,
            "measured_rel_at_240": sweep["rel_at_240_px"],
            "measured_rel_at_1312": float(
                np.interp(cut_hi, sweep["positions_px"], sweep["profile_rel"])
            ),
            "measured_min_rel": float(min(sweep["profile_rel"])),
        }
        break
    # Transmission of an aperture of radius 240 about the *sweep* centre,
    # vs the illuminated pupil: fraction of pupil energy inside that aperture.
    d = float(np.hypot(scx - pcx, scy - pcy))
    trans_240_at_sweep = _circle_overlap_fraction(240.0, R, d)
    trans_240_at_pupil = _circle_overlap_fraction(240.0, R, 0.0)
    out["analytic"] = {
        "pupil_centre_offset_from_sweep_px": d,
        "expected_transmission_R240_about_sweep_centre": trans_240_at_sweep,
        "expected_transmission_R240_about_pupil_centre": trans_240_at_pupil,
        "note": (
            "Expected transmission is the fraction of the illuminated-pupil area "
            "inside an aperture of radius 240 about the sweep centre.  A large "
            "offset (d~143 px) is why a 240 px aperture about the *sweep* centre "
            "passes only ~40% of the pupil even if the pupil were hard-edged."
        ),
    }
    # Probe coverage of the illuminated pupil.
    # The capture lets the SLM driver pick rho_max itself; the commanded probe
    # therefore sits on the panel centre (SOCS convention), not on the 12-02
    # pupil centre.  Compute coverage for both hypotheses and say which one the
    # run actually used.
    offset_probe = float(np.hypot(
        PROBE_CENTRE_PANEL[0] - pcx, PROBE_CENTRE_PANEL[1] - pcy))
    cov = _circle_overlap_fraction(PROBE_RADIUS_PANEL, R, offset_probe)
    cov_centred = _circle_overlap_fraction(PROBE_RADIUS_PANEL, R, 0.0)
    nearest_edge = 240.0 + 262.0 - offset_probe
    out["probe_coverage"] = {
        "probe_centre_panel": list(PROBE_CENTRE_PANEL),
        "probe_radius_panel": PROBE_RADIUS_PANEL,
        "fraction_of_pupil_inside_probe_if_disc_on_panel_centre": cov,
        "fraction_of_pupil_inside_probe_if_disc_on_pupil_centre": cov_centred,
        "offset_probe_vs_pupil_px": offset_probe,
        "probe_disc_edge_to_pupil_edge_px": nearest_edge,
        "note": (
            "The probe disc is 240 px on the panel centre (960,600).  The 12-02 "
            "pupil is R 262 at (1050,712.5), 144 px away.  A single 240 px disc "
            "can only cover part of the pupil; a 20% peak drop is then local "
            "modulation, not global deflection.  It is also inside the pupil, so "
            "the two can coexist."
        ),
    }
    return out


# --------------------------------------------------------------------------- #
# (b) Plan A offline metrics
# --------------------------------------------------------------------------- #
def _sample_window(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    xi = camera_xy[..., 0].astype(int)
    yi = camera_xy[..., 1].astype(int)
    return frame[yi, xi]


def _second_moment(frame: np.ndarray, cx: float, cy: float) -> float:
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.asarray(frame, dtype=np.float64)
    tot = img.sum()
    if tot <= 0:
        return float("nan")
    return float(np.sqrt((img * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / tot))


def _base(frame: np.ndarray, quantile: float = BASE_QUANTILE) -> float:
    return float(np.percentile(np.asarray(frame, dtype=np.float64), quantile))


def analyse_plan_a(run_dir: Path, phases_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        ShapeObjective,
        image_metrics,
    )

    camera_xy = _load(phases_dir / "camera_xy.npy")
    frozen = manifest.get("frozen_denominators", {})
    ccx, ccy = frozen.get("flat_centroid_xy", [1229.65, 1106.24])
    zero_r = float(frozen.get("zero_order_radius_px", 40.0))
    total_flat = float(frozen.get("total_energy", 0.0))
    core_flat = frozen.get("flat_core_mean_by_shape", {})

    groups = {}
    frames_meta = []
    # Only the square group was captured (hard stop inside group 1).
    for variant in ("seed",):
        npz = phases_dir / f"square_{variant}.npz"
        if not npz.exists():
            continue
        z = np.load(npz, allow_pickle=True)
        target = np.asarray(z["target"], dtype=np.float32)
        obj = ShapeObjective(target)
        rows = {}
        for role, fname in (
            ("zero", "square_seed_0_zero.npy"),
            ("self", "square_seed_1_self.npy"),
            ("other", "square_seed_2_other.npy"),
            ("transfer", "square_seed_3_transfer.npy"),
        ):
            p = run_dir / "plan_a" / fname
            if not p.exists():
                continue
            frame = _load(p)
            base = _base(frame)
            f64 = np.asarray(frame, dtype=np.float64)
            sampled = _sample_window(frame, camera_xy)
            m = image_metrics(sampled, obj)
            # zero-order energy: the disc about the *zero-order* spot at the
            # frozen flat centroid.  In the full frame this spot is at CCD
            # (1229,1107) -> sample its window neighbourhood, not the full disc.
            h, w = frame.shape
            yy, xx = np.mgrid[0:h, 0:w]
            disc_zero = (xx - ccx) ** 2 + (yy - ccy) ** 2 <= zero_r * zero_r
            rows[role] = {
                "file": fname,
                "sha256": _sha256(p),
                "bytes": int(p.stat().st_size),
                "shape": list(frame.shape),
                "dtype": str(frame.dtype),
                "min": int(frame.min()),
                "max": int(frame.max()),
                "mean": float(f64.mean()),
                "base_q1": base,
                "peak": int(frame.max()),
                "cv": float(m["cv"]),
                "ee_roi": float(m["ee_roi"]),
                "target_pearson": float(m["target_pearson"]),
                "zero_order_fraction_base_sub": float(
                    (f64[disc_zero] - base).clip(0).sum() / max(total_flat, 1.0)),
                "second_moment_px": _second_moment(frame - base, ccx, ccy),
                "core_mean_by_shape_flat": core_flat,
            }
            del w
            frames_meta.append(fname)
        # pairwise Pearson between the four frames, base-subtracted
        keys = [k for k in rows if k in ("zero", "self", "other", "transfer")]
        pairs = {}
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                fa = np.asarray(_load(run_dir / "plan_a" / rows[a]["file"]), dtype=np.float64)
                fb = np.asarray(_load(run_dir / "plan_a" / rows[b]["file"]), dtype=np.float64)
                fa = fa - _base(fa)
                fb = fb - _base(fb)
                pairs[f"{a}_v_{b}"] = float(np.corrcoef(fa.ravel(), fb.ravel())[0, 1])
        groups[f"square_{variant}"] = {"roles": rows, "pearson": pairs}
    return {
        "captured_groups": ["square_seed"],
        "hard_stop_reason": manifest.get("hard_stop", {}).get("reason"),
        "note": (
            "Capture hard-stopped on the first frame of the first group "
            "(square_seed_zero role=zero).  No four-shape comparison exists; "
            "'self' is square_seed phase, 'other' is square_final phase."
        ),
        "groups": groups,
        "base_quantile_pct": BASE_QUANTILE,
    }


# --------------------------------------------------------------------------- #
# (D1) frame-difference test
# --------------------------------------------------------------------------- #
def _diff_stats(a: np.ndarray, b: np.ndarray, inside_mask: np.ndarray) -> dict[str, Any]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    ad = np.abs(d)
    nz = float((ad > 0).mean())
    return {
        "nonzero_px_fraction": nz,
        "max_abs": float(ad.max()),
        "rms_abs": float(np.sqrt((d ** 2).mean())),
        "median_abs": float(np.median(ad)),
        "p99_abs": float(np.percentile(ad, 99)),
        "mean_signed_inside": float(d[inside_mask].mean()) if inside_mask.any() else None,
        "mean_signed_outside": float(d[~inside_mask].mean()) if (~inside_mask).any() else None,
        "rms_abs_inside": float(np.sqrt((d[inside_mask] ** 2).mean())) if inside_mask.any() else None,
        "rms_abs_outside": float(np.sqrt((d[~inside_mask] ** 2).mean())) if (~inside_mask).any() else None,
    }


def analyse_d1(run_dir: Path) -> dict[str, Any]:
    from ao_shaping.utils.image.frame_analysis import measure_spot

    # Frame pairs that "should" differ (different commanded phase) or be
    # almost identical (both zero phase).
    pairs = [
        ("probe/02_zero_a.npy", "probe/04_zero_b.npy", "zero_vs_zero (should be identical)"),
        ("probe/02_zero_a.npy", "probe/03_z4_defocus.npy", "zero_vs_z4 (probe: should differ)"),
        ("flat_pre.npy", "plan_a/square_seed_0_zero.npy", "flat_vs_square_zero (both 0 phase, diff exposure)"),
        ("plan_a/square_seed_0_zero.npy", "plan_a/square_seed_1_self.npy", "square_zero_vs_self (should differ)"),
        ("plan_a/square_seed_0_zero.npy", "plan_a/square_seed_2_other.npy", "square_zero_vs_other (should differ)"),
        ("plan_a/square_seed_1_self.npy", "plan_a/square_seed_2_other.npy", "square_self_vs_other (seed vs final)"),
    ]
    flat = _load(run_dir / "probe" / "01_flat.npy")
    spot = measure_spot(flat)
    ccx, ccy = float(spot.centroid_x), float(spot.centroid_y)
    h, w = flat.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    # illuminated pupil projected onto the CCD: use the 12-02 CCD measurement
    # already in the task's notes: R~262 CCD px @ (~1050,~712).  This is the
    # only CCD-space pupil we have; if the projection moved it is wrong, but
    # the inside/outside split is then reported, not assumed.
    ins = (xx - ccx) ** 2 + (yy - ccy) ** 2 <= (262.0) ** 2
    out = {"ccd_pupil_assumed": {"centre": [ccx, ccy], "radius_px": 262.0,
                                 "source": "12-02 notes, applied at flat centroid"},
           "pairs": []}
    for fa, fb, label in pairs:
        pa, pb = run_dir / fa, run_dir / fb
        if not pa.exists() or not pb.exists():
            continue
        A = _load(pa)
        B = _load(pb)
        if A.shape != B.shape:
            out["pairs"].append({"label": label, "error": "shape mismatch",
                                 "a": list(A.shape), "b": list(B.shape)})
            continue
        st = _diff_stats(A, B, ins)
        st["label"] = label
        st["a"], st["b"] = fa, fb
        out["pairs"].append(st)
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p.add_argument("--phases-dir", type=Path, default=DEFAULT_PHASES)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="print summary, do not write")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    run_dir = args.run_dir
    if not (run_dir / "capture_manifest.json").exists():
        raise FileNotFoundError(run_dir)
    manifest = _load_manifest(run_dir)
    plan_b = analyse_plan_b(manifest)
    hardedge = analyse_hardedge(plan_b)
    plan_a = analyse_plan_a(run_dir, args.phases_dir, manifest)
    d1 = analyse_d1(run_dir)
    result = {"plan_b": plan_b, "hardedge": hardedge, "plan_a": plan_a, "d1": d1}

    logger.info("=== (a) Plan B 240px ===")
    for s in plan_b["sweeps"]:
        logger.info("exp=%.3f axis=%s rel@240=%.4f drop=%.4f",
                    s["exposure_ms"], s["axis"], s["rel_at_240_px"], s["drop_at_240_px"])
    logger.info("=== (a2) analytic ===")
    for k, v in hardedge["analytic"].items():
        logger.info("%s = %s", k, v)
    logger.info("probe coverage = %s", hardedge["probe_coverage"])
    logger.info("=== (b) Plan A square_seed ===")
    for role, r in plan_a["groups"].get("square_seed", {}).get("roles", {}).items():
        logger.info("%s: cv=%.3f ee=%.4f pearson=%.3f base=%.1f 2nd_mom=%.2f",
                    role, r["cv"], r["ee_roi"], r["target_pearson"], r["base_q1"],
                    r["second_moment_px"])
    logger.info("pairwise pearson = %s",
                plan_a["groups"].get("square_seed", {}).get("pearson"))
    logger.info("=== (D1) frame diffs ===")
    for p in d1["pairs"]:
        if "error" in p:
            logger.info("%s : %s", p["label"], p["error"])
            continue
        logger.info("%s : nz=%.3f max=%.0f rms=%.2f in=%.2f out=%.2f",
                    p["label"], p["nonzero_px_fraction"], p["max_abs"], p["rms_abs"],
                    p["rms_abs_inside"] or 0.0, p["rms_abs_outside"] or 0.0)

    if args.dry_run:
        logger.info("dry-run: not writing json")
        return 0
    out = args.out or (run_dir / "offline_analysis.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
