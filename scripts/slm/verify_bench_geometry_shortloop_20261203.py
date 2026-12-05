"""离线短闭环验证：用运行路径的新几何走一遍 stage_shape 的非设备路径。

只读取 data/model_in_loop_hw/bench_geometry.json，在独立派生目录复制一份几何，
再直接调用 model_in_loop_hw_runbook.stage_shape(dry_run=True)。绝不调用 runbook
的 --dry-run 入口：那个入口会把旧合成几何写回 ``--out/bench_geometry.json``。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ao_shaping.optimizer.wfless.model_in_loop_shaping import BenchGeometry
from scripts.slm.model_in_loop_hw_runbook import stage_shape

DEFAULT_GEOMETRY = ROOT / "data" / "model_in_loop_hw" / "bench_geometry.json"
DEFAULT_OUT = ROOT / "data" / "model_in_loop_hw_shortloop_20261203"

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


def _parse_pupil(text: str) -> tuple[int, int]:
    a, b = text.split(",", 1)
    return int(a), int(b)


def run(geometry_path: Path, out_dir: Path, target_cam_px: float,
        iterations: int, pupil: tuple[int, int]) -> dict[str, object]:
    text = geometry_path.read_text(encoding="utf-8")
    geo = BenchGeometry.from_json_text(text)
    actual = asdict(geo)
    for field, want in EXPECTED.items():
        got = actual[field]
        if got != want:
            raise SystemExit(f"geometry field {field}: {got!r} != {want!r}")

    # Round-trip 自检：读进来再写出去必须逐字节等价（dict 层面）。
    if BenchGeometry.from_json_text(json.dumps(actual, indent=2)) != geo:
        raise SystemExit("geometry round-trip mismatch")

    # stage_shape 的硬件分支会读 beam_offset.json；dry-run 不读，所以这里显式校验。
    offset_path = geometry_path.with_name("beam_offset.json")
    offset = json.loads(offset_path.read_text(encoding="utf-8"))
    if tuple(offset.get("pupil_center_panel", ())) != pupil:
        raise SystemExit(
            f"beam_offset pupil {offset.get('pupil_center_panel')!r} != {pupil!r}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_geometry.json").write_text(text, encoding="utf-8")
    (out_dir / "beam_offset.json").write_text(
        json.dumps(offset, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    side = geo.model_side_for_camera(target_cam_px)
    args = SimpleNamespace(
        dry_run=True,
        target_cam_px=target_cam_px,
        shape_iterations=iterations,
        pupil_center=f"{pupil[0]},{pupil[1]}",
        slm_number=1,
        slm_wavelength=1064,
        out=out_dir,
    )
    stage_shape(args, out_dir)

    summary = {
        "geometry_path": str(geometry_path),
        "beam_offset_path": str(offset_path),
        "beam_offset_pupil_checked": True,
        "geometry": actual,
        "target_cam_px": target_cam_px,
        "target_model_px": side,
        "panel_pupil_center": list(pupil),
        "shape_iterations": iterations,
        "stage_shape_dry_run": "ok",
        "device_opened": False,
        "notes": "stage_shape 的非设备路径；未打开 SLM/CCD；未写入运行路径几何。",
    }
    (out_dir / "shortloop_check.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--target-cam-px", type=float, default=40.0)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--pupil-center", default="1050,712")
    args = ap.parse_args()
    summary = run(
        args.geometry, args.out, args.target_cam_px, args.iterations,
        _parse_pupil(args.pupil_center),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
