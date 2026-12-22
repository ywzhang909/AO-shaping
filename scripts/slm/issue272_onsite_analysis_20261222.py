"""Offline analysis of the 2026-12-22 issue #272 on-site capture (no hardware access).

All quantities are computed from full-frame raw uint8 frames with median-background
diagnostics only (no physical dark frames: no software shutter, no beam blocking).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _window(bs: np.ndarray, cy: float, cx: float, half: int) -> np.ndarray:
    y0, y1 = max(0, int(round(cy)) - half), min(bs.shape[0], int(round(cy)) + half + 1)
    x0, x1 = max(0, int(round(cx)) - half), min(bs.shape[1], int(round(cx)) + half + 1)
    return bs[y0:y1, x0:x1]


def _fwhm(profile: np.ndarray) -> float:
    peak = float(profile.max())
    if peak <= 0:
        return 0.0
    idx = int(np.argmax(profile))
    half = peak / 2.0
    lo = idx
    while lo > 0 and profile[lo] > half:
        lo -= 1
    hi = idx
    while hi < len(profile) - 1 and profile[hi] > half:
        hi += 1
    return float(hi - lo)


def _centroid(bs: np.ndarray, cy: float, cx: float, half: int) -> tuple[float, float]:
    w = _window(bs, cy, cx, half)
    yy, xx = np.mgrid[0:w.shape[0], 0:w.shape[1]]
    total = float(w.sum())
    if total <= 0:
        return float(cy), float(cx)
    y0, x0 = int(round(cy)) - half, int(round(cx)) - half
    return (float((w * yy).sum() / total + y0), float((w * xx).sum() / total + x0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cap = args.capture if args.capture.is_absolute() else ROOT / args.capture
    out = args.out or (cap / "analysis.json")
    manifest = json.loads((cap / "manifest.json").read_text("utf-8"))
    frames = manifest["frames"]
    by_name = {f["name"]: f for f in frames}

    def bs_of(f: dict) -> np.ndarray:
        raw = np.load(cap / f["frame_file"]).astype(np.float64)
        return np.maximum(raw - float(np.median(raw)), 0.0)

    flat = by_name["flat_000_pre"]
    bs_flat = bs_of(flat)
    cy0, cx0 = _centroid(bs_flat, *manifest["zero_order_cy_cx"], 40)
    fwhm_row = _fwhm(bs_flat[int(round(cy0)), :])
    fwhm_col = _fwhm(bs_flat[:, int(round(cx0))])
    # diffraction spacing from the measured first-order peaks of a strong lut frame
    strong = bs_of(by_name["lut_g0480"])
    row = strong[int(round(cy0)) - 3:int(round(cy0)) + 4].mean(axis=0)
    cand = [i for i in range(40, len(row) - 40) if abs(i - cx0) > 60 and row[i] > 10]
    left = max(cand, key=lambda i: row[i] if i < cx0 else -1)
    right = max(cand, key=lambda i: row[i] if i > cx0 else -1)
    order_dx = 0.5 * ((cx0 - left) + (right - cx0))
    c_minus, c_plus = cx0 - order_dx, cx0 + order_dx

    result: dict = {
        "capture": str(cap.relative_to(ROOT)),
        "manifest_sha256": _sha256(cap / "manifest.json"),
        "analysis_basis": "full-frame raw counts minus per-frame median background; no dark frames (no shutter/beam blocking)",
        "flat": {
            "zero_order_cy_cx": [cy0, cx0],
            "fwhm_row_px": fwhm_row, "fwhm_col_px": fwhm_col,
            "peak": flat["frame_max"], "saturated_pixels": flat["saturated_pixels"],
            "first_order_spacing_ccd_px": order_dx,
            "first_order_centers_cx": [c_minus, c_plus],
        },
    }

    # ---- Item 5: measured gray -> phase LUT and finite-difference gradient ----
    lut = []
    for f in frames:
        if f["group"] != "item5_lut":
            continue
        bs = bs_of(f)
        e0 = float(_window(bs, cy0, cx0, 20).sum())
        e1 = float(_window(bs, cy0, c_plus, 20).sum() + _window(bs, cy0, c_minus, 20).sum())
        lut.append({"gray": int(f["gray_high"]), "e0": e0, "e1": e1, "ratio": e1 / (e0 + e1)})
    lut.sort(key=lambda x: x["gray"])
    gs = np.array([x["gray"] for x in lut], dtype=float)
    rs = np.array([x["ratio"] for x in lut], dtype=float)
    mask_fit = gs <= 993.0

    def model(p: np.ndarray, g: np.ndarray) -> np.ndarray:
        g2pi, gamma, amp, bg = p
        phase = 2.0 * np.pi * np.power(np.maximum(g, 0.0) / g2pi, gamma)
        return bg + amp * np.sin(phase / 2.0) ** 2

    fit = least_squares(
        lambda p: model(p, gs[mask_fit]) - rs[mask_fit],
        x0=[993.0, 1.0, 0.94, 0.03],
        bounds=([900.0, 0.5, 0.5, 0.0], [1100.0, 1.5, 1.2, 0.2]),
    )
    g2pi, gamma, amp, bg = [float(v) for v in fit.x]
    rmse = float(np.sqrt(np.mean(fit.fun ** 2)))
    linear_rmse = float(np.sqrt(np.mean((model([993.0, 1.0, amp, bg], gs[mask_fit]) - rs[mask_fit]) ** 2)))
    # Invert sin^2 branch-wise to obtain a measured phase sequence (mod 2*pi unwrapped 0..2*pi).
    g_peak = float(gs[mask_fit][np.argmax(rs[mask_fit])])
    for x in lut:
        g, r = x["gray"], x["ratio"]
        frac = np.clip((r - bg) / amp, 0.0, 1.0)
        phi = 2.0 * np.arcsin(np.sqrt(frac))
        if g > g_peak:
            phi = 2.0 * np.pi - phi
        x["inferred_phase_rad"] = float(phi)
        x["linear_phase_rad"] = float(2.0 * np.pi * g / 993.0)
    # Preserve all intervals, including reversals near the nominal endpoint.
    phi = np.array([x['inferred_phase_rad'] for x in lut])[mask_fit]
    gradients = np.diff(phi) / np.diff(gs[mask_fit])
    result['item5_lut'] = {
        'fit': {'gray_at_2pi': g2pi, 'gamma': gamma, 'sin2_amplitude': amp,
                'background': bg, 'rmse': rmse, 'nominal_same_amplitude_rmse': linear_rmse},
        'basis': 'conditional branch inversion of intensity ratio, not an absolute phase calibration',
        'monotonic_inferred_phase': bool(np.all(gradients >= 0)),
        'intervals': [{'from_gray': int(lo), 'to_gray': int(hi), 'rad_per_gray': float(d)}
                      for lo, hi, d in zip(gs[mask_fit][:-1], gs[mask_fit][1:], gradients, strict=True)],
        'curve': lut,
    }
    # A split ramp shifts the entire carrier; it cannot isolate one gray level.
    result['split_carrier'] = [
        {'gray_step': f['gray_step'], 'window_sum': float(_window(
            bs_of(f), cy0, cx0 + order_dx * 32 / f['period_px'], 40).sum())}
        for f in frames if f['group'] == 'item5_signed'
    ]

    # ---- Item 4: gray-domain vs phase-domain blur crosstalk ----
    ct = []
    for f in frames:
        if f["group"] != "item4_crosstalk":
            continue
        bs = bs_of(f)
        e0 = float(_window(bs, cy0, cx0, 12).sum())
        orders = [float(_window(bs, cy0, cx0 + sign * d, 12).sum())
                  for sign, d in ((-1, 59), (1, 59), (-1, 177), (1, 177), (-1, 295), (1, 295))]
        ct.append({"name": f["name"], "domain": f["domain"], "sigma_px": f["sigma_px"],
                   "repeat": f["repeat"], "e0": e0, "orders": orders,
                   "order_sum": sum(orders), "frame_max": f["frame_max"]})
    by_key = {(x["domain"], x["sigma_px"], x["repeat"]): x for x in ct}
    ct_cmp = []
    for sigma in (2.0, 6.0):
        for rep in (1, 2):
            g = by_key[("gray", sigma, rep)]
            p = by_key[("phase", sigma, rep)]
            diff = [abs(a - b) / max(1.0, 0.5 * (a + b)) for a, b in zip(g["orders"], p["orders"])]
            ct_cmp.append({"sigma_px": sigma, "repeat": rep,
                           "relative_order_diff": diff,
                           "max_relative_order_diff": max(diff)})
    # repeatability floor: same pattern, two repeats
    rep_floor = []
    for domain, sigma in (("gray", 0.0), ("gray", 2.0), ("gray", 6.0), ("phase", 2.0), ("phase", 6.0)):
        a, b = by_key[(domain, sigma, 1)], by_key[(domain, sigma, 2)]
        d = [abs(x - y) / max(1.0, 0.5 * (x + y)) for x, y in zip(a["orders"], b["orders"])]
        rep_floor.append({"domain": domain, "sigma_px": sigma, "max_repeat_relative_diff": max(d)})
    result["item4_crosstalk"] = {
        "distinct_gray_arrays": len({f["gray_sha256"] for f in frames if f["group"] == "item4_crosstalk"}),
        "frames": ct, "gray_vs_phase": ct_cmp, "repeatability_floor": rep_floor,
        "mean_repeatability_floor": float(np.mean([x["max_repeat_relative_diff"] for x in rep_floor])),
    }

    # ---- Item 3: actual spherical aberration scan ----
    df = []
    for f in frames:
        if f["group"] != "item3_defocus":
            continue
        bs = bs_of(f)
        w = _window(bs, cy0, c_plus, 60)
        e1 = float(_window(bs, cy0, c_plus, 20).sum())
        py, px = _centroid(bs, cy0, c_plus, 60)
        fwhm_x = _fwhm(w[int(round(py - (cy0 - 60))), :])
        fwhm_y = _fwhm(w[:, int(round(px - (c_plus - 60)))])
        df.append({"r40_rad": f["defocus_rad"], "plus1_energy": e1,
                   "e0": float(_window(bs, cy0, cx0, 20).sum()),
                   "fwhm_x_px": fwhm_x, "fwhm_y_px": fwhm_y, "frame_max": f["frame_max"]})
    df.sort(key=lambda x: x["r40_rad"])
    e1_vals = np.array([x["plus1_energy"] for x in df])
    result["item3_spherical"] = {
        "scan": df, "plus1_energy_range": [float(e1_vals.min()), float(e1_vals.max())],
        "plus1_energy_peak_at_rad": df[int(np.argmax(e1_vals))]["r40_rad"],
        "physical_z_readout": None,
        "note": "R40=6*rho^4-6*rho^2+1; not Noll-4",
    }

    # ---- Independent holdout frames ----
    ho = []
    for f in frames:
        if f["group"] != "holdout":
            continue
        bs = bs_of(f)
        total = float(bs.sum())
        cy, cx = _centroid(bs, cy0, cx0, 50)
        ho.append({"name": f["name"], "total_background_subtracted_sum": total,
                   "center_window_energy": float(_window(bs, cy0, cx0, 50).sum()),
                   "centroid_cy_cx": [cy, cx], "frame_max": f["frame_max"],
                   "saturated_pixels": f["saturated_pixels"],
                   "zernike_coeffs": f["zernike_coeffs"], "blaze_period_px": f["blaze_period_px"]})
    a, b = ho[0], next(x for x in ho if x["name"] == "holdout_00_repeat")
    denom = max(1.0, 0.5 * (a["center_window_energy"] + b["center_window_energy"]))
    result["holdout"] = {
        "frame_count": len(ho),
        "frames": ho,
        "repeat_pair_relative_diff": abs(a["center_window_energy"] - b["center_window_energy"]) / denom,
        "seed": 27220261222,
        "saturated_pixels_total": sum(x["saturated_pixels"] for x in ho),
    }

    if manifest['exit_code'] or manifest['errors']:
        raise ValueError('capture failed')
    for line in (cap / 'SHA256SUMS.txt').read_text().splitlines():
        expected, filename = line.split('  ', 1)
        if _sha256(cap / filename) != expected:
            raise ValueError(filename)
    for frame in frames:
        raw = np.load(cap / frame['frame_file'])
        if raw.shape != (1944, 2592) or raw.dtype != np.uint8 or raw.max() != frame['frame_max'] or raw.max() == 255:
            raise ValueError(frame['name'])
    for group in sorted({f['group'] for f in frames}):
        subset = [f for f in frames if f['group'] == group]
        target = out.parent / group / 'manifest.json'
        target.parent.mkdir(exist_ok=True)
        record = {**manifest, 'frames': subset, 'frame_count': len(subset),
                  'paths_relative_to': result['capture'], 'source_sha256': result['manifest_sha256']}
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(len(frames), 'verified', result['item5_lut']['fit'])
    print([v for v in result['item5_lut']['intervals'] if v['rad_per_gray'] < 0])
    print([(v['r40_rad'], v['plus1_energy']) for v in df])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
