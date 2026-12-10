"""判定实测外环角向结构是真实整形信号还是固定背景。

三个测试：
1. 平场自身的角向残差（flat 扣除其径向均值）与实测角向残差的相关——
   若高，说明背景结构主导，扣除平场后仍残留。
2. 跨形状相关性随幅度的变化——若随幅度升高而升高，是幅度依赖的真实信号；
   若恒定，是固定背景。
3. 外环角向残差的标准差随幅度的变化——固定背景不随幅度增长。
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
N = 221
STEP = 2.0


def _grid(centre):
    yy, xx = np.mgrid[0:N, 0:N]
    rows = np.round(centre[1] + (yy - (N - 1) / 2) * STEP).astype(int)
    cols = np.round(centre[0] + (xx - (N - 1) / 2) * STEP).astype(int)
    return rows, cols


def _angular_resid(values, centre, rows, cols):
    dx = cols - centre[0]
    dy = rows - centre[1]
    r = np.sqrt(dx * dx + dy * dy)
    bins = np.arange(0, 220, 4.0)
    idx = np.clip(np.digitize(r, bins[1:-1]), 0, len(bins) - 2)
    rm = np.zeros(values.shape)
    for b in range(len(bins) - 1):
        m = idx == b
        if m.any():
            rm[m] = float(values[m].mean())
    return values - rm, r


def run():
    manifest = json.loads((CAP / "stage3_manifest.json").read_text(encoding="utf-8"))
    centre = tuple(manifest["references"]["flat_start"]["peak_xy_cam"])
    centre = (float(centre[0]), float(centre[1]))
    rows, cols = _grid(centre)

    flat = np.load(CAP / "references" / "flat_start.npy").astype(np.float64)
    flat_s = flat[rows, cols]

    flat_resid, r = _angular_resid(flat_s, centre, rows, cols)
    outer = r > OUTER_R
    flat_res = flat_resid[outer]
    print(f"平场外环角向残差: n={flat_res.size} std={flat_res.std():.3f} "
          f"mean={flat_res.mean():+.3f}")

    # 收集所有形状/幅度的外环角向残差
    data = {}  # (shape, amplitude_index) -> resid
    for fr in manifest["frames"]:
        if fr.get("status") != "ok" or not fr.get("saved"):
            continue
        frame = np.load(CAP / fr["frame_path"]).astype(np.float64)
        dev = frame[rows, cols] - flat_s
        resid, _ = _angular_resid(dev, centre, rows, cols)
        data[(fr["shape"], fr["amplitude_index"])] = resid[outer]

    shapes = sorted({s for s, _ in data})

    # 测试 1：平场角向残差 vs 实测角向残差
    print()
    print("=== 测试 1：平场角向残差 与 实测(A08)角向残差 的相关 ===")
    for s in shapes:
        v = data[(s, 8)]
        if flat_res.std() < 1e-12 or v.std() < 1e-12:
            c = None
        else:
            c = float(np.corrcoef(flat_res, v)[0, 1])
        print(f"  {s:9s} corr_with_flat={c:+.3f}" if c is not None else f"  {s:9s} —")

    # 测试 2：外环角向残差 std 随幅度
    print()
    print("=== 测试 2：外环角向残差 std 随幅度（跨形状平均）===")
    amps = sorted({a for _, a in data})
    for a in amps:
        stds = [data[(s, a)].std() for s in shapes if (s, a) in data]
        print(f"  A{a:02d}  std~{np.mean(stds):.3f}  (n={len(stds)})")

    # 测试 3：跨形状相关 随幅度
    print()
    print("=== 测试 3：跨形状角向残差平均相关 随幅度 ===")
    for a in amps:
        mats = []
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                s1, s2 = shapes[i], shapes[j]
                if (s1, a) in data and (s2, a) in data:
                    v1, v2 = data[(s1, a)], data[(s2, a)]
                    if v1.std() > 1e-12 and v2.std() > 1e-12:
                        mats.append(float(np.corrcoef(v1, v2)[0, 1]))
        if mats:
            print(f"  A{a:02d}  mean_cross_corr={np.mean(mats):+.3f}  "
                  f"min={np.min(mats):+.3f}  max={np.max(mats):+.3f}")


if __name__ == "__main__":
    run()
