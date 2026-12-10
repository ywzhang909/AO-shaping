"""跨形状角向残差相关性：判定实测外环角向结构是真实整形信号还是固定伪影。

若同一幅度下不同形状的实测角向残差互相不相关 → 是形状依赖的真实信号。
若高度相关 → 是固定背景/杂散光伪影（与整形无关）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CAP = ROOT / "data/capture/multishape_20261210"
OUTER_R = 100.0


def _load_angular_residual(frame_path, centre, shape):
    """返回实测帧在给定 221×221 网格上的角向残差（外环用）。"""
    frame = np.load(frame_path).astype(np.float64)
    flat = np.load(CAP / "references" / "flat_start.npy").astype(np.float64)
    # 用简单网格：以 centre 为中心，2px 步长，±220px
    n = 221
    step = 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    rows = np.round(centre[1] + (yy - (n - 1) / 2) * step).astype(int)
    cols = np.round(centre[0] + (xx - (n - 1) / 2) * step).astype(int)
    flat_s = flat[rows, cols]
    dev = frame[rows, cols] - flat_s
    dx = cols - centre[0]
    dy = rows - centre[1]
    r = np.sqrt(dx * dx + dy * dy)
    bins = np.arange(0, 220, 4.0)
    idx = np.clip(np.digitize(r, bins[1:-1]), 0, len(bins) - 2)
    rm = np.zeros(dev.shape)
    for b in range(len(bins) - 1):
        m = idx == b
        if m.any():
            rm[m] = float(dev[m].mean())
    resid = dev - rm
    outer = r > OUTER_R
    return resid[outer]


def run():
    manifest = json.loads(
        (CAP / "stage3_manifest.json").read_text(encoding="utf-8")
    )
    centre = tuple(manifest["references"]["flat_start"]["peak_xy_cam"])
    centre = (float(centre[0]), float(centre[1]))

    # 取 A08 幅度，收集所有形状的外环角向残差
    shapes = {}
    for fr in manifest["frames"]:
        if fr.get("status") != "ok" or not fr.get("saved"):
            continue
        if fr["amplitude_index"] != 8:
            continue
        resid = _load_angular_residual(CAP / fr["frame_path"], centre, fr["shape"])
        shapes[fr["shape"]] = resid

    names = sorted(shapes)
    print(f"{'shape':9s} {'n_outer':>8s} {'std':>8s} {'mean':>8s}")
    for s in names:
        v = shapes[s]
        print(f"{s:9s} {v.size:8d} {v.std():8.2f} {v.mean():8.2f}")

    print()
    print("=== 跨形状角向残差相关性矩阵（A08，外环 r>100px）===")
    header = " ".join(f"{s[:6]:>7s}" for s in names)
    print(f"{'':9s} {header}")
    for a in names:
        row = []
        for b in names:
            if a == b:
                row.append("  1.000 ")
            else:
                ra = np.ravel(shapes[a])
                rb = np.ravel(shapes[b])
                if ra.std() < 1e-12 or rb.std() < 1e-12:
                    row.append("    —   ")
                else:
                    c = float(np.corrcoef(ra, rb)[0, 1])
                    row.append(f"{c:7.3f} ")
        print(f"{a:9s} {''.join(row)}")


if __name__ == "__main__":
    run()
