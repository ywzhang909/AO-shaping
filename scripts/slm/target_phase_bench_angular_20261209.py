"""Non-evidence Plan A: angular decomposition of the measured frame changes.

Read-only.  Reuses the saved ``_gray.npy`` phase maps and the four captured
square frames.  The question:

    different commanded phases *do* change the frame (max|d| up to 1875 counts)
    yet change nothing the shape metrics can see (window EE 0.29-0.31,
    Pearson 0.29-0.55, peak ratio ~1.0).  What *kind* of change is it?

Decomposition per frame (relative to the same-exposure transfer frame):
  * DC          : mean over the area the commanded phase actually covers
  * low frequency: Gaussian sigma=32 px, and sigma=12 px
  * high freq   : what is left

Plus: where the commanded phase differs from 0 (the "commanded area"), the
RMS of the grey phase map there (phase actually written), and the change of
that area's mean brightness (how much zero-order was moved).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN = REPO_ROOT / "data/debug/target_phase_bench_capture_20261209/run_20261209T032833Z"


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter(a.astype(np.float64), sigma)


def _decompose(d: np.ndarray) -> dict:
    dc = float(d.mean())
    lo32 = _blur(d, 32.0)
    lo12 = _blur(d, 12.0)
    return {
        "dc": dc,
        "rms_low_sigma32": float(np.sqrt(((d - lo32) ** 2).mean())),
        "rms_low_sigma12": float(np.sqrt(((d - lo12) ** 2).mean())),
        "rms_high": float(np.sqrt(((d - lo12) ** 2 - (d - lo32) ** 2).clip(0).mean())) if False else
        float(np.sqrt((((d - lo12) - (d - lo32)) ** 2).mean())),
        "rms_total": float(np.sqrt((d ** 2).mean())),
    }


def main() -> int:
    frames = {}
    for role, name in (
        ("zero", "plan_a/square_seed_0_zero"),
        ("self", "plan_a/square_seed_1_self"),
        ("other", "plan_a/square_seed_2_other"),
        ("transfer", "plan_a/square_seed_3_transfer"),
    ):
        frames[role] = np.load(RUN / f"{name}.npy").astype(np.float64)
    grays = {
        "zero": np.load(RUN / "phases/plan_a/plan_a_square_seed_0_zero_gray.npy"),
        "self": np.load(RUN / "phases/plan_a/plan_a_square_seed_1_self_gray.npy"),
        "other": np.load(RUN / "phases/plan_a/plan_a_square_seed_2_other_gray.npy"),
        "transfer": np.load(RUN / "phases/plan_a/plan_a_square_seed_3_transfer_gray.npy"),
    }

    # commanded area in panel coordinates: the phase gray map is 1200x1920 as
    # the panel.  Grey is 10-bit 0..1023, phase = grey/1024*2pi.
    out = {"generated_from": "run_20261209T032833Z", "note": "non-evidence", "frames": {}}
    for role in ("self", "other"):
        g = grays[role]
        area = g != 0
        phi = g / 1024.0 * 2 * np.pi
        yy, xx = np.nonzero(area)
        gx0, gx1 = xx.min(), xx.max()
        gy0, gy1 = yy.min(), yy.max()
        # panel -> CCD mapping assumed: same scale, offset chosen so the
        # commanded-area bounding box centre sits on the zero-order spot
        # (1229.65, 1106.24).  This is a *hypothesis*; we report the numbers
        # the hypothesis produces and say so.
        ccx, ccy = 1229.65, 1106.24
        pcx, pcy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
        dx, dy = ccx - pcx, ccy - pcy
        # refine dx,dy by the point that maximises |transfer - self| in the
        # CCD frame: the commanded area is where phase is written, which is
        # also where the reconstruction will appear.
        d = np.abs(frames["self"] - frames["transfer"])
        iy, ix = np.unravel_index(np.argmax(d), d.shape)
        yy_c, xx_c = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        centred = ((xx_c - ix) ** 2 + (yy_c - iy) ** 2) <= 40 ** 2
        out["frames"][role] = {
            "commanded_area_panel_px": int(area.sum()),
            "commanded_area_bbox_panel": [int(gx0), int(gx1), int(gy0), int(gy1)],
            "commanded_area_centre_panel": [float(pcx), float(pcy)],
            "commanded_area_frac_of_panel": float(area.mean()),
            "phase_rms_rad_in_area": float(np.sqrt((phi[area] ** 2).mean())),
            "phase_max_rad_in_area": float(phi[area].max()),
            "brightest_change_ccd_xy": [int(ix), int(iy)],
            "assumed_ccd_centre_of_commanded_area": [ccx, ccy],
            "assumed_offset_panel_to_ccd": [float(dx), float(dy)],
            "mean_brightness_change_in_change_spot_40px": float(
                (frames[role][centred] - frames["transfer"][centred]).mean()),
            "decomposition_vs_transfer": _decompose(frames[role] - frames["transfer"]),
        }

    # zero-order removal: energy change in a 40 px disc about the zero spot
    yy, xx = np.mgrid[0:frames["zero"].shape[0], 0:frames["zero"].shape[1]]
    disc = ((xx - 1229.65) ** 2 + (yy - 1106.24) ** 2) <= 40 ** 2
    base = float(np.percentile(frames["transfer"], 1.0))
    out["zero_order_disc_energy_frac_of_total"] = {
        role: float(((frames[role][disc] - base).clip(0).sum()) /
                    ((frames[role] - base).clip(0).sum()))
        for role in frames
    }

    # angular decomposition of the peak height: the zero-order peak is the
    # brightest pixel; if the command moved light out of it, its peak drops,
    # which is a *flux* change, not a *shape* change.
    for role in frames:
        f = frames[role]
        out.setdefault("peak", {})[role] = float(f.max())

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
