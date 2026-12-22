#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline validation of the pupil-boundary signal redesign (2026-12-11).

Read-only: loads captured references and scan frames from data/capture, computes
the new self-located relative radial profile signal (RELPROF) and the zero-order
depletion signal (ZOD), and prints a JSON summary. Writes nothing.

Signal definition (see report/beam-shaping/logs/plans/pupil_boundary_signal_redesign_20261211.md):
  * zero-order centre is self-located in each frame (never the registered window)
  * the profile is a frame-minus-no-blaze-reference radial mean (baseline cancels)
  * r99 / falling edge are measured on the probe's own first-order feature
  * a detectability gate (feature SNR) refuses to emit r99 when there is no signal

Usage:
  .venv/Scripts/python.exe scripts/slm/pupil_boundary_signal_validate_20261211.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

DARK_BASE = 15.0
BIN_PX = 2
SMOOTH_PX = 60
R_MIN = 60.0
R_MAX = 400.0
SNR_MIN = 4.0
FAR_MIN = 550.0
FAR_MAX = 850.0
EDGE_FRACTION = 0.10
R99_TOL_PX = 15.0

# Physics-anchored detectability gate constants.
# The single-frame SNR gate alone is fooled by noise bumps on weak frames
# (radial-mean noise is ~0.02 counts/px, so a noise fluctuation reaches 6-18x
# sigma), so the gate keys on the *probe's own signature* instead:
#   * radial: the per-pass stacked high-passed profile must peak inside the
#     physical first-order band (the registered blaze ring sits at ~235 px);
#   * azimuthal: for an azimuthally-localised (sector-wedge) probe, the
#     far-field energy in that band must concentrate in the probe's own wedge.
RING_BAND_PX = (200.0, 270.0)
RADIAL_SNR_MIN = 5.0
AZ_WEDGE_DEG = 30.0
AZ_T_MIN = 3.0

DATASETS = {
    "hwverify_s2b3_20261210": {
        "manifest": "s2b3_manifest.json",
        "flat": "references/flat_start.npy",
        "ref_pairs": [["references/blaze_full.npy", "references/flat_start.npy"]],
        "scan_stages": ["coarse", "sector_A", "sector_B"],
    },
    "hwverify_s2b2_20261210": {
        "manifest": "s2b2_manifest.json",
        "flat": "references/flat_start.npy",
        "ref_pairs": [
            ["references/blaze_start.npy", "references/flat_start.npy"],
            ["references/blaze_end.npy", "references/flat_end.npy"],
        ],
        "scan_stages": ["coarse", "edge", "peak"],
    },
    "hwverify_s2b_20261210": {
        "manifest": "s2b_manifest.json",
        "flat": "references/flat_start.npy",
        "ref_pairs": [
            ["references/blaze_start.npy", "references/flat_start.npy"],
            ["references/blaze_end.npy", "references/flat_end.npy"],
        ],
        "scan_stages": ["coarse", "edge", "peak"],
    },
}


def _load(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float64)


def _radial_mean(img: np.ndarray, cx: float, cy: float, rmax: float) -> np.ndarray:
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    rad = np.hypot(xx - cx, yy - cy)
    nb = int(math.ceil(rmax / BIN_PX))
    idx = np.minimum((rad / BIN_PX).astype(np.int64), nb - 1)
    lo = rad < rmax
    sums = np.bincount(idx[lo].ravel(), weights=img[lo].ravel(), minlength=nb)
    cnts = np.bincount(idx[lo].ravel(), minlength=nb)
    return sums / np.maximum(cnts, 1)


def _self_center(img: np.ndarray, seed_x: float, seed_y: float, s: int = 25) -> tuple[float, float]:
    y0, x0 = max(0, int(seed_y) - s), max(0, int(seed_x) - s)
    y1, x1 = min(img.shape[0], int(seed_y) + s), min(img.shape[1], int(seed_x) + s)
    sub = img[y0:y1, x0:x1]
    ay, ax = np.unravel_index(int(np.argmax(sub)), sub.shape)
    ay, ax = y0 + ay, x0 + ax
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (np.hypot(xx - ax, yy - ay) <= 12) & (sub > 0.5 * sub.max()) & (sub > 0)
    w = sub[m]
    if w.size < 3 or w.sum() <= 0:
        return float(ax), float(ay)
    return float((xx[m] * w).sum() / w.sum()), float((yy[m] * w).sum() / w.sum())


def _feature(prof: np.ndarray, label: str) -> dict[str, Any]:
    """Locate the first-order feature on a radial profile; gate on SNR."""
    n = prof.size
    kern = np.ones(int(SMOOTH_PX / BIN_PX)) / int(SMOOTH_PX / BIN_PX)
    hp = prof - np.convolve(prof, kern, mode="same")
    lo = int(R_MIN / BIN_PX)
    hi = min(int(R_MAX / BIN_PX), n)
    if hi <= lo + 4:
        return {"signal": label, "status": "NON_DETECTABLE", "why": "band_too_small"}
    pk = lo + int(np.argmax(hp[lo:hi]))
    amp = float(hp[pk])
    fa = min(int(FAR_MIN / BIN_PX), n)
    fb = min(int(FAR_MAX / BIN_PX), n)
    sig = float(hp[fa:fb].std()) if fb > fa + 4 else float("nan")
    snr = amp / sig if sig and sig > 0 else float("inf")
    out: dict[str, Any] = {
        "signal": label,
        "r_peak_px": float((pk + 0.5) * BIN_PX),
        "amp_counts_px": amp,
        "noise_counts_px": sig,
        "snr": float(snr),
    }
    if not np.isfinite(snr) or snr < SNR_MIN or amp <= 0:
        out["status"] = "NON_DETECTABLE"
        out["r99_px"] = None
        out["r_edge_px"] = None
        return out
    thr = EDGE_FRACTION * amp
    edge = None
    run = 0
    for j in range(pk + 2, n):
        run = run + 1 if hp[j] < thr else 0
        if run >= 3:
            edge = j - 2
            break
    if edge is None:
        edge = n - 1
    r_pk = (pk + 0.5) * BIN_PX
    radii = (np.arange(pk, edge + 1) + 0.5) * BIN_PX
    pos = np.clip(hp[pk : edge + 1], 0, None)
    w = pos * radii
    tot = float(w.sum())
    if tot <= 0:
        out.update({"status": "NON_DETECTABLE", "r99_px": None, "r_edge_px": float((edge + 0.5) * BIN_PX)})
        return out
    cum = np.cumsum(w) / tot
    r99 = float(radii[int(np.searchsorted(cum, 0.99))])
    # feature energy in counts (annulus area = 2*pi*r*bin)
    feat_counts = float((pos * 2.0 * np.pi * radii * BIN_PX).sum())
    out.update(
        {"status": "DETECTABLE", "r99_px": r99, "r_edge_px": float((edge + 0.5) * BIN_PX),
         "feature_counts": feat_counts}
    )
    return out


def _core_energy(img: np.ndarray, cx: float, cy: float, r: float = 25.0) -> float:
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    m = np.hypot(xx - cx, yy - cy) <= r
    return float((img - DARK_BASE)[m].sum())


def _relprof(frame: np.ndarray, ref: np.ndarray, seed: tuple[float, float], label: str) -> dict[str, Any]:
    cx, cy = _self_center(frame, seed[0], seed[1])
    prof_f = _radial_mean(frame - DARK_BASE, cx, cy, R_MAX + 200)
    prof_r = _radial_mean(ref - DARK_BASE, cx, cy, R_MAX + 200)
    D = prof_f - prof_r
    out = _feature(D, label)
    out["center_cam"] = [cx, cy]
    # conservation: fixed ring band gain (counts) vs zero-order core depletion (counts)
    n = D.size
    b0, b1 = int(150 / BIN_PX), min(int(350 / BIN_PX), n)
    ring_gain = float((D[b0:b1] * 2.0 * np.pi * ((np.arange(b0, b1) + 0.5) * BIN_PX) * BIN_PX).sum())
    core = _core_energy(frame, cx, cy) - _core_energy(ref, cx, cy)
    out["ring_gain_counts"] = ring_gain
    out["core_depletion_counts"] = -core
    out["zod_ratio"] = (ring_gain / (-core)) if core < 0 else None
    return out


def _selfrelprof(frame: np.ndarray, seed: tuple[float, float], label: str) -> dict[str, Any]:
    cx, cy = _self_center(frame, seed[0], seed[1])
    prof = _radial_mean(frame - DARK_BASE, cx, cy, R_MAX + 200)
    out = _feature(prof, label)
    out["center_cam"] = [cx, cy]
    return out


def _seed_of(ref: np.ndarray) -> tuple[float, float]:
    ay, ax = np.unravel_index(int(np.argmax(ref)), ref.shape)
    return float(ax), float(ay)


def _refs_block(root: Path, ds: dict[str, Any]) -> dict[str, Any]:
    seed = _seed_of(_load(root / ds["flat"]))
    res: dict[str, Any] = {"seed_cam": list(seed), "pairs": []}
    for bp, rp in ds["ref_pairs"]:
        blaze = _load(root / bp)
        ref = _load(root / rp)
        a = _relprof(blaze, ref, seed, f"relprof({Path(bp).name})")
        b = _selfrelprof(blaze, seed, f"selfrelprof({Path(bp).name})")
        res["pairs"].append({"blaze": Path(bp).name, "ref": Path(rp).name,
                             "relprof": a, "selfrelprof": b,
                             "cross_dr99_px": (None if a["status"] != "DETECTABLE" or b["status"] != "DETECTABLE"
                                               else float(b["r99_px"] - a["r99_px"]))})
    return res


def _hp(prof: np.ndarray) -> np.ndarray:
    """High-pass a radial profile (subtract SMOOTH_PX boxcar)."""
    kern = np.ones(int(SMOOTH_PX / BIN_PX)) / int(SMOOTH_PX / BIN_PX)
    return prof - np.convolve(prof, kern, mode="same")


def _wedge_excess(
    img: np.ndarray, cx: float, cy: float, theta_deg: float
) -> tuple[float, float]:
    """Far-field energy in the first-order band within the probe's own 30 deg
    wedge vs the opposite wedge, normalised by the frame's own annulus mean
    (exposure-independent). Returns (wedge_excess, anti_excess)."""
    half = int(np.ceil(RING_BAND_PX[1])) + 5
    y0 = max(0, int(cy) - half)
    y1 = min(img.shape[0], int(cy) + half)
    x0 = max(0, int(cx) - half)
    x1 = min(img.shape[1], int(cx) + half)
    sub = img[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rad = np.hypot(xx - cx, yy - cy)
    az = (np.degrees(np.arctan2(yy - cy, xx - cx)) + 360.0) % 360.0
    m = (rad >= RING_BAND_PX[0]) & (rad <= RING_BAND_PX[1])
    v = sub[m]
    if v.size < 100 or v.mean() <= 0:
        return float("nan"), float("nan")
    v = v / v.mean()
    b = ((az[m] / AZ_WEDGE_DEG).astype(int)) % int(360.0 / AZ_WEDGE_DEG)
    nb = int(360.0 / AZ_WEDGE_DEG)
    bins = np.array([v[b == k].mean() if (b == k).any() else 1.0 for k in range(nb)])
    idx = int(theta_deg / AZ_WEDGE_DEG) % nb
    return float(bins[idx] - 1.0), float(bins[(idx + nb // 2) % nb] - 1.0)


def _scan_block(root: Path, ds: dict[str, Any], man: dict[str, Any]) -> dict[str, Any]:
    flat = _load(root / ds["flat"])
    seed = _seed_of(flat)
    recs = [r for r in man.get("records", []) if r.get("stage") in ds["scan_stages"]]
    per_pass: dict[str, list[dict[str, Any]]] = {}
    # per-pass accumulators for the physics-anchored gate
    stack: dict[str, np.ndarray] = {}
    wedge_ex: dict[str, list[float]] = {}
    for r in recs:
        pass_id = r.get("stage", "?")
        if r.get("stage") in ("sector_A", "sector_B"):
            pass_id = r["stage"]
        fr = _load(root / r["frame"])
        # self-referential RELPROF: exposure-independent, so it is valid for
        # scan frames whose exposure may differ from the reference flat.
        res = _selfrelprof(fr, seed, "relprof")
        res["stage"] = r.get("stage")
        res["radius"] = r.get("radius", r.get("center_panel", [None])[0] if r.get("center_panel") else None)
        per_pass.setdefault(pass_id, []).append(res)
        # accumulate the high-passed radial profile for the stacked test
        cx, cy = _self_center(fr, seed[0], seed[1])
        prof = _radial_mean(fr - DARK_BASE, cx, cy, R_MAX + 200)
        hp = _hp(prof)
        if pass_id not in stack:
            stack[pass_id] = np.zeros_like(hp)
        L = min(stack[pass_id].size, hp.size)
        stack[pass_id][:L] += hp[:L]
        # azimuthal wedge test (only for sector-wedge probes with an azimuth)
        th = r.get("theta_deg")
        if isinstance(th, (int, float)) and math.isfinite(th):
            we, _ae = _wedge_excess(fr, cx, cy, float(th))
            if np.isfinite(we):
                wedge_ex.setdefault(pass_id, []).append(we)
    agg: dict[str, Any] = {}
    for k, v in per_pass.items():
        snrs = [x["snr"] for x in v if np.isfinite(x["snr"])]
        det = sum(1 for x in v if x["status"] == "DETECTABLE")
        r99s = [x["r99_px"] for x in v if x["status"] == "DETECTABLE" and x["r99_px"] is not None]
        rec = {
            "n": len(v),
            "n_detectable": det,
            "snr_median": float(np.median(snrs)) if snrs else None,
            "snr_max": float(np.max(snrs)) if snrs else None,
            "r99_median_px": float(np.median(r99s)) if r99s else None,
            "r99_spread_px": float(np.max(r99s) - np.min(r99s)) if r99s else None,
        }
        # physics-anchored gate on the stacked profile
        if k in stack:
            hp = stack[k] / len(v)
            n = hp.size
            lo = int(RING_BAND_PX[0] / BIN_PX)
            hi = min(int(RING_BAND_PX[1] / BIN_PX), n)
            band = hp[lo:hi]
            band_max = float(band.max())
            band_r = float((lo + int(np.argmax(band)) + 0.5) * BIN_PX)
            fa = min(int(FAR_MIN / BIN_PX), n)
            fb = min(int(FAR_MAX / BIN_PX), n)
            sig = float(hp[fa:fb].std()) if fb > fa + 4 else float("nan")
            radial_snr = band_max / sig if sig and sig > 0 else float("inf")
            # global feature (any radius) for the naive comparison
            glo = int(R_MIN / BIN_PX)
            ghi = min(int(R_MAX / BIN_PX), n)
            gpk = glo + int(np.argmax(hp[glo:ghi]))
            we = wedge_ex.get(k, [])
            az_mean = float(np.mean(we)) if we else None
            az_se = float(np.std(we) / math.sqrt(len(we))) if len(we) > 1 else None
            az_t = (az_mean / az_se) if (az_mean is not None and az_se) else None
            # sector-wedge probes must also localise in azimuth; full/disk
            # probes (and the full-blaze references) are azimuthally symmetric
            # and therefore governed by the radial test alone.
            azimuthal_probe = bool(wedge_ex.get(k))
            radial_ok = bool(radial_snr >= RADIAL_SNR_MIN and band_max > 0)
            az_ok = bool(az_t is not None and az_t >= AZ_T_MIN) if azimuthal_probe else True
            rec["physics_gate"] = {
                "stacked_peak_r_px": float((gpk + 0.5) * BIN_PX),
                "stacked_peak_counts_px": float(hp[gpk]),
                "band_max_counts_px": band_max,
                "band_r_px": band_r,
                "stacked_far_sigma_counts_px": sig,
                "radial_snr": float(radial_snr),
                "radial_ok": radial_ok,
                "az_n": len(we),
                "az_wedge_excess_mean": az_mean,
                "az_wedge_excess_t": az_t,
                "az_ok": az_ok,
                "verdict": "DETECTABLE" if (radial_ok and az_ok) else "NON_DETECTABLE",
            }
        agg[k] = rec
    return {"seed_cam": list(seed), "by_pass": agg}


def main() -> int:
    root = Path(__file__).resolve().parents[2] / "data" / "capture"
    refs_only = "--refs-only" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        root = Path(args[0])
    report: dict[str, Any] = {"root": str(root), "refs_only": refs_only, "constants": {
        "r_min": R_MIN, "r_max": R_MAX, "snr_min": SNR_MIN, "far": [FAR_MIN, FAR_MAX],
        "edge_fraction": EDGE_FRACTION, "r99_tol_px": R99_TOL_PX,
        "dark_base": DARK_BASE}}
    for name, ds in DATASETS.items():
        base = root / name
        entry: dict[str, Any] = {"references": _refs_block(base, ds)}
        if not refs_only:
            man = json.loads((base / ds["manifest"]).read_text(encoding="utf-8"))
            entry["scan"] = _scan_block(base, ds, man)
        report[name] = entry
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
