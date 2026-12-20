"""Offline pupil / target-size feasibility evidence for the issue #270 bench test.

This script is read-only with respect to the bench: it never opens a device.
It consolidates the frozen geometry facts already recorded in the repository
and reports the CCD-target <-> SLM-panel mapping under both documented scales,
so the unresolved scale conflict is explicit rather than hidden.

Frozen facts (not re-fitted here):
* SLM panel 1920x1200, illuminated pupil centre (1050, 712.5), radius 262 px
  (2026-12-02 measurement, frozen in SLMPanelConfig).
* Knife-edge radii R~235/250 were unstable and are NOT adopted.
* Measured flat-field far-field spot FWHM 15.52 CCD px (bench_geometry.json),
  historically quoted as 16x13 CCD px.
* Model grid 256, pupil fraction 0.5 -> pupil radius 128 model px.
* Capture analysis crops 1944 CCD px and resamples to the 256 grid.

Two CCD-per-model-pixel scales coexist in the frozen geometry:
* 0.9231234723925487 (bench_geometry ``camera_px_per_model_px``), flagged
  UNTRUSTWORTHY in its own calibration notes (physical tilt check 0.13x).
* 7.2531 (recommended corrected scale in the same notes), close to the
  crop-derived 1944/256 = 7.59375.
They differ by ~8x; the report keeps both and does not pick one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

PANEL_H = 1200
PANEL_W = 1920
PUPIL_CX = 1050.0
PUPIL_CY = 712.5
PUPIL_RADIUS = 262.0
MODEL_GRID = 256
PUPIL_FRAC = 0.5
CROP_SIDE = 1944
CCD_PIXEL_UM = 2.2
CCD_SATURATION = 4095

GEOMETRY_JSON = ROOT / "data" / "model_in_loop_hw" / "bench_geometry.json"
DEFAULT_OUT = (
    ROOT
    / "data"
    / "debug"
    / "yan2026_phase_retrieval"
    / "offline"
    / "target_size_feasibility_20261220.json"
)


def _load_geometry() -> dict[str, Any]:
    with GEOMETRY_JSON.open(encoding="utf-8") as handle:
        return json.load(handle)


def analyse() -> dict[str, Any]:
    geom = _load_geometry()
    panel_px_per_model = (2 * PUPIL_RADIUS) / MODEL_GRID
    model_pupil_radius = PUPIL_FRAC * MODEL_GRID
    crop_scale = CROP_SIDE / MODEL_GRID
    recorded_scale = float(geom["camera_px_per_model_px"])
    corrected_scale = 7.2531
    fwhm_ccd = float(geom["spot_fwhm_camera_px"])

    pupil_area = 3.141592653589793 * PUPIL_RADIUS**2
    panel_area = PANEL_H * PANEL_W
    pupil_fraction = pupil_area / panel_area

    target_edge_ccd = 600.0
    target_half_ccd = target_edge_ccd / 2
    target_under_recorded = target_edge_ccd / recorded_scale
    target_under_crop = target_edge_ccd / crop_scale
    target_under_corrected = target_edge_ccd / corrected_scale

    return {
        "kind": "offline-evidence",
        "device_touched": False,
        "scope": "target-size feasibility and CCD<->SLM mapping; not a shaping-quality result",
        "frozen_facts": {
            "panel_hw": [PANEL_H, PANEL_W],
            "pupil_center_panel_px": [PUPIL_CX, PUPIL_CY],
            "pupil_radius_panel_px": PUPIL_RADIUS,
            "pupil_radius_knife_unstable": [235, 250],
            "knife_radius_adopted": False,
            "model_grid": MODEL_GRID,
            "model_pupil_radius": model_pupil_radius,
            "crop_side_ccd_px": CROP_SIDE,
            "ccd_pixel_um": CCD_PIXEL_UM,
            "ccd_saturation_dn": CCD_SATURATION,
            "flat_spot_fwhm_ccd_px": fwhm_ccd,
            "geometry_json": str(GEOMETRY_JSON.relative_to(ROOT)),
        },
        "mapping": {
            "panel_px_per_model_px": panel_px_per_model,
            "model_px_per_panel_px": 1 / panel_px_per_model,
            "crop_ccd_px_per_model_px": crop_scale,
            "recorded_ccd_px_per_model_px": recorded_scale,
            "corrected_ccd_px_per_model_px": corrected_scale,
            "recorded_scale_trustworthy": False,
            "scale_conflict_factor": corrected_scale / recorded_scale,
            "scale_note": (
                "recorded 0.923 is flagged UNTRUSTWORTHY in bench_geometry "
                "calibration_notes (physical tilt check 0.13x); corrected 7.2531 "
                "and crop-derived 7.59375 agree within ~4.7%"
            ),
        },
        "pupil_occupancy": {
            "pupil_area_panel_px2": pupil_area,
            "panel_area_px2": panel_area,
            "pupil_area_fraction": pupil_fraction,
            "unmodulated_fraction": 1 - pupil_fraction,
        },
        "target_edge_600_ccd_px": {
            "target_edge_ccd_px": target_edge_ccd,
            "target_half_ccd_px": target_half_ccd,
            "target_edge_physical_um": target_edge_ccd * CCD_PIXEL_UM,
            "as_model_px_recorded_scale": target_under_recorded,
            "as_model_px_crop_scale": target_under_crop,
            "as_model_px_corrected_scale": target_under_corrected,
            "fits_in_model_grid_under_recorded": target_under_recorded <= MODEL_GRID,
            "fits_in_model_grid_under_crop": target_under_crop <= MODEL_GRID,
            "fwhm_multiple": target_edge_ccd / fwhm_ccd,
        },
        "conclusion": {
            "resolvability": (
                "a 600 CCD px edge spans ~38.7 measured PSF FWHM, far above the "
                "~2.3x FWHM feasibility floor, so the target is not diffraction-limited"
            ),
            "modulation_ceiling": (
                "only ~9.36% of the panel area is inside the illuminated pupil; "
                "~90.64% of incident light is unmodulated and stays in zero order, "
                "which caps delivered-light efficiency regardless of target size"
            ),
            "scale_risk": (
                "under the UNTRUSTWORTHY 0.923 scale a 600 px edge maps to ~650 model px "
                "(exceeds the 256 grid); under the corrected/crop scale it maps to ~79-83 "
                "model px (fits). The two conclusions conflict by ~8x and cannot be "
                "reconciled offline; use the measured flat-field FWHM as the anchor"
            ),
            "verdict": (
                "geometric feasibility is CONDITIONAL pending pupil geometry (R=262 vs "
                "~235/250) and CCD-scale arbitration (#267 v5 lane); this lane validates "
                "recover_phase only and makes no beam-shaping claim"
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    args = parser.parse_args()
    payload = analyse()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
