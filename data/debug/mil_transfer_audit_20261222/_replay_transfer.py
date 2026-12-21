"""离线复算：用冻结分母从真实 transfer 成形帧重算三项指标。

本脚本只读 comparison_v4 的原始帧、冻结配置与既有分析文件，不访问设备。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for rel in ("", "src"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.slm.target_phase_inversion_bench_capture_20261211 import (
    _group_metrics,
    _load_target_objective,
)
from scripts.slm.target_phase_offzero_geometry_20261211 import camera_window

BASE = ROOT / "data" / "debug" / "target_phase_net_machine_20261214" / "comparison_v4"
CAP = BASE / "formal_capture"
cfg = json.loads((CAP / "frozen_config.json").read_text(encoding="utf-8"))
analysis = json.loads((CAP / "analysis_v4.json").read_text(encoding="utf-8"))
frozen = analysis["frozen_denominators"]
geo = cfg["geometry"]
xy = camera_window(
    tuple(geo["target_centre_xy"]),
    span_px=float(geo["target_side_px"]) + 200.0,
    stride_px=2.0,
)
objectives = {
    shape: _load_target_objective(shape) for shape in ("cross", "star")
}
print("window", xy.shape[0], "xy range", float(xy[..., 0].min()), float(xy[..., 0].max()))

for shape in ("cross", "star"):
    vals = []
    for i in range(5):
        p = CAP / f"{shape}_transfer_{i:03d}.npy"
        frame = np.load(p)
        m = _group_metrics(frame, xy, objectives[shape], frozen, shape)
        vals.append({k: m[k] for k in ("ee_roi", "cv", "target_pearson")})
    med = {k: float(np.median([v[k] for v in vals])) for k in ("ee_roi", "cv", "target_pearson")}
    ref = analysis["group_medians"]["transfer"]
    print(shape, "median", {k: round(v, 8) for k, v in med.items()},
          "absdiff", {k: round(abs(med[k] - ref[k]), 12) for k in med})
