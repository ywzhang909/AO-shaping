"""真实标定函数收窄系数复算（离线只读，不占设备）。

按 runbook stage_calibrate_sweep 的逐字参数构造 SweepRecord，仅把 Zernike
宽度模式的系数收窄到 |c|<=CMAX；tilt/flat/ramp 保留（它们是焦距标尺，
不是宽度响应，ramp 的大系数按设计保留）。直接调用真实
calibrate_bench_geometry_from_sweep，打印门控三要素。
"""
import sys
from dataclasses import asdict

import numpy as np

from ao_shaping.optimizer.wfless.model_in_loop_shaping import (
    SweepRecord,
    calibrate_bench_geometry_from_sweep,
)

CMAX = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
d = np.load("data/model_in_loop_hw_pupil_20261202/sweep_records.npz", allow_pickle=False)
all_records = [
    SweepRecord(
        label=str(d["label"][i]),
        mode=str(d["mode"][i]),
        coefficient=float(d["coefficient"][i]),
        axis=str(d["axis"][i]),
        fwhm_px=float(d["fwhm_px"][i]),
        centroid_x=float(d["centroid_x"][i]),
        centroid_y=float(d["centroid_y"][i]),
        peak=float(d["peak"][i]),
        hollowness=float(d["hollowness"][i]),
        shift_x=float(d["shift_x"][i]),
        shift_y=float(d["shift_y"][i]),
        shift_corr=float(d["shift_corr"][i]),
    )
    for i in range(len(d["label"]))
]
WIDTH_MODES = {"defocus", "astig_x", "astig_y", "coma_x", "coma_y", "spherical"}
kept = [
    r for r in all_records
    if r.mode not in WIDTH_MODES or abs(r.coefficient) <= CMAX
]
print(f"CMAX={CMAX}  records {len(all_records)} -> {len(kept)}", flush=True)
print("kept modes/coeffs:", flush=True)
for mode in sorted(set(r.mode for r in kept)):
    cs = sorted(r.coefficient for r in kept if r.mode == mode)
    print(f"  {mode}: {cs}", flush=True)

dropped: dict[str, str] = {}
geo = calibrate_bench_geometry_from_sweep(
    kept,
    region=256,
    far_field_size=4096,
    model_to_panel=2.0 * 262 / 256,
    dropped=dropped,
    aperture_m=262 * 8e-6,
    camera_pixel_m=2.2e-6,
    focal_length_m=0.125,
)
print("\n=== geo ===", flush=True)
print(asdict(geo), flush=True)
print("notes:", geo.calibration_notes, flush=True)
print("dropped:", dropped, flush=True)
import re

m = re.search(r"joint rel-RMS ([\d.]+)%", geo.calibration_notes)
fit_rms = float(m.group(1)) / 100.0 if m else float("nan")
waist_determined = "waist fitted" in geo.calibration_notes
w = geo.beam_waist_panel_px
# Hard-edge aperture radius is the gate quantity (route b new口径): it is the
# illuminated pupil radius in panel pixels, distinct from the Gaussian waist.
aperture = (
    geo.aperture_radius_panel_px
    if geo.aperture_radius_panel_px > 0
    else float(geo.panel_disc_radius)
)
print(
    f"\nGATE cmax={CMAX}: fit_rms={fit_rms:.1%} "
    f"(<=10%? {fit_rms <= 0.10}); waist_determined={waist_determined} "
    f"(consistent with fit_rms gate? {waist_determined == (fit_rms <= 0.10)}); "
    f"beam_waist_panel_px={w:.1f}; "
    f"aperture_radius_panel_px={geo.aperture_radius_panel_px:.1f} "
    f"in [240,270]? {240 <= aperture <= 270}",
    flush=True,
)
