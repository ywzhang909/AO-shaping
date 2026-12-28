# -*- coding: utf-8 -*-
"""候选新目标几何契约探测（只读冻结模型；不生成相位盘）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "data/debug/forward_inverse_ready_20261228"
for p in (str(ROOT), str(ROOT / "src"), str(OLD)):
    if p not in sys.path:
        sys.path.insert(0, p)

import frozen_inverse_ready_20261228 as old  # noqa: E402
from ao_shaping.algorithm.signal_processing.multishape_objective import target_at  # noqa: E402

CENTRE = old.TARGET_CENTRE


def custom_hexagon(xy, centre, side):
    x = xy[..., 0] - centre[0]
    y = xy[..., 1] - centre[1]
    ax = np.abs(x)
    ay = np.abs(y)
    # 顶点在左右两侧的正六边形，外接半径 side/2；平顶形状
    r = side / 2.0
    return ((ax <= r) & (ay <= r * np.sqrt(3.0) / 2.0) & (ax * np.sqrt(3.0) + ay <= r * np.sqrt(3.0))).astype(np.float32)


def custom_checkerboard(xy, centre, side, n=4):
    x = xy[..., 0] - centre[0]
    y = xy[..., 1] - centre[1]
    u = np.floor((x + side / 2.0) / (side / n)).astype(int)
    v = np.floor((y + side / 2.0) / (side / n)).astype(int)
    inside = (u >= 0) & (u < n) & (v >= 0) & (v < n)
    mask = inside & (((u + v) % 2) == 0)
    # 保证 ink 包围盒仍 >= side
    return mask.astype(np.float32)


def custom_letter_h(xy, centre, side):
    x = xy[..., 0] - centre[0]
    y = xy[..., 1] - centre[1]
    h = side / 2.0
    bar = side * 0.18
    left = (np.abs(x + (h - bar / 2.0)) <= bar / 2.0) & (np.abs(y) <= h)
    right = (np.abs(x - (h - bar / 2.0)) <= bar / 2.0) & (np.abs(y) <= h)
    mid = (np.abs(y) <= bar / 2.0) & (np.abs(x) <= h)
    return (left | right | mid).astype(np.float32)


def main() -> int:
    forward, zero, xy, meta, affine = old.build_chain("cpu")
    out = {}
    specs = []
    for side in (600.0, 620.0, 640.0, 660.0):
        for shape in ("grid", "gaussian", "airy"):
            specs.append({"shape": shape, "target_centre_xy": CENTRE, "side_px": side, "shape_params": {}})
    for shape, fn in (
        ("hexagon", custom_hexagon),
        ("checkerboard", custom_checkerboard),
        ("letter_h", custom_letter_h),
    ):
        for side in (600.0, 620.0, 640.0):
            specs.append({"shape": shape, "target_centre_xy": CENTRE, "side_px": side, "shape_params": {"fn": fn}})
    for spec in specs:
        shape = spec["shape"]
        side = spec["side_px"]
        fn = spec.get("shape_params", {}).get("fn")
        if fn is not None:
            target = fn(xy, CENTRE, side)
        else:
            target = np.asarray(target_at(xy, shape, CENTRE, side), dtype=np.float32)
        geom_spec = {"shape": shape, "target_centre_xy": CENTRE, "side_px": side}
        rep = old.geometry_report(xy, target, geom_spec, zero, forward)
        key = f"{shape}@{int(side)}"
        out[key] = {
            "ink_w": rep["ink_bbox_ccd_px"]["width_px"],
            "ink_h": rep["ink_bbox_ccd_px"]["height_px"],
            "ink_cells": rep["ink_area_cells"],
            "checks": rep["checks"],
            "all_pass": rep["all_checks_pass"],
            "fft_error": rep["fft_window_error"],
        }
        print(
            f"{key}: ink={rep['ink_bbox_ccd_px']['width_px']:.0f}x{rep['ink_bbox_ccd_px']['height_px']:.0f} "
            f"cells={rep['ink_area_cells']} pass={rep['all_checks_pass']} "
            f"fail={[k for k, v in rep['checks'].items() if not v]}"
        )
        sys.stdout.flush()
    outp = Path(__file__).resolve().parent / "evidence" / "probe_geometry.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
