"""把路线 (b) 标定几何写入运行路径 data/model_in_loop_hw/bench_geometry.json（离线一shot）。

与 scripts/slm/diag_calibrate_narrow_coeffs.py 逐字同参（CMAX=1.0、region=256、
far_field_size=4096、model_to_panel=2*262/256、aperture_m=262*8e-6、
camera_pixel_m=2.2e-6、focal_length_m=0.125）重算，GATE 三要素
（fit_rms<=10% / waist 判定 / aperture_radius_panel_px in [240,270]）与期望值核对
通过后才备份旧文件并写入；写入后 round-trip 自检。
只读 data/model_in_loop_hw_pupil_20261202/sweep_records.npz，不修改任何采集数据。
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ao_shaping.optimizer.wfless.model_in_loop_shaping import (
    BenchGeometry,
    SweepRecord,
    calibrate_bench_geometry_from_sweep,
)

SRC = Path("data/model_in_loop_hw_pupil_20261202/sweep_records.npz")
DST = Path("data/model_in_loop_hw/bench_geometry.json")

CMAX = 1.0
WIDTH_MODES = {"defocus", "astig_x", "astig_y", "coma_x", "coma_y", "spherical"}

# 期望值来自 CMAX=1.0 复算 GATE（55 -> 35 条记录），与 diag 输出逐位一致。
EXPECTED = {
    "panel_disc_radius": 262,
    "region": 256,
    "beam_waist_panel_px": 524.0,
    "far_field_size": 4096,
    "camera_px_per_model_px": 0.9231234723925487,
    "spot_fwhm_camera_px": 15.520277539548033,
    "spot_fwhm_model_px": 16.660935197607614,
    "correlation": 0.9540733242384101,
    "method": "sweep",
    "aperture_radius_panel_px": 262.0,
}


def main() -> int:
    d = np.load(SRC, allow_pickle=False)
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
    kept = [
        r for r in all_records if r.mode not in WIDTH_MODES or abs(r.coefficient) <= CMAX
    ]
    if len(kept) != 35:
        raise SystemExit(f"records {len(all_records)} -> {len(kept)} != 35 (期望 35)")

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

    # ---- GATE 三要素 ----
    m = re.search(r"joint rel-RMS ([\d.]+)%", geo.calibration_notes)
    fit_rms = float(m.group(1)) / 100.0 if m else float("nan")
    waist_determined = "waist fitted" in geo.calibration_notes
    aperture = (
        geo.aperture_radius_panel_px
        if geo.aperture_radius_panel_px > 0
        else float(geo.panel_disc_radius)
    )
    assert fit_rms <= 0.10, f"fit_rms={fit_rms:.1%} 超 10% 门禁"
    assert waist_determined, "waist 未确定，与 fit_rms 门禁不一致"
    assert 240 <= aperture <= 270, f"aperture_radius_panel_px={aperture} 不在 [240,270]"

    # ---- 逐字段核对期望值 ----
    for field, val in EXPECTED.items():
        actual = getattr(geo, field)
        assert actual == val, f"{field}: {actual!r} != {val!r}"

    # ---- 备份旧文件并写入运行路径 ----
    if DST.exists():
        bak = DST.with_name(DST.name + ".bak_20261203")
        shutil.copy2(DST, bak)
        print(f"backup -> {bak}", flush=True)

    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(geo.to_json(), encoding="utf-8")
    print(f"wrote   -> {DST}", flush=True)

    # ---- round-trip 自检 ----
    parsed = BenchGeometry.from_json_text(DST.read_text(encoding="utf-8"))
    assert parsed == geo, "round-trip 不一致"
    print("round-trip ok (from_json_text == 写入对象)", flush=True)

    print(json.dumps(asdict(geo), indent=2, ensure_ascii=False), flush=True)
    print(
        f"GATE: fit_rms={fit_rms:.1%}; waist_determined={waist_determined}; "
        f"aperture_radius_panel_px={aperture} in [240,270]",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())