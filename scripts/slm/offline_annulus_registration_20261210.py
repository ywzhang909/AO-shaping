"""径向分区 2D 相关 + 配准平移搜索：模型变化量到底在哪个半径对上了实测？

背景：
* 外围 r>100px 相关性约 0.1，但整形目标本身只有约 80–100px 跨度，
  因此 r>100px 已是目标之外的背景区，那里由固定背景主导。
* 本脚本把模型变化量 ``pred - pred_zero`` 与实测偏差 ``meas - flat`` 的
  2D Pearson 按同心环分解，看模型究竟在哪个半径段复现了整形结构。
* 再做配准平移搜索（对实测偏差整像素平移 ±20px），找最大相关平移；
  若平移后核心区相关仍高、外围仍低，则确认失配在外围背景而非配准。

注：Pearson 对整体缩放与符号不变，所以 phase_gain / 符号不影响相关，
真正能改变相关的只有配准（平移/旋转）。旋转已在别处扫过（阴性）。
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
)
from scripts.slm.diag_forward_baseline_stage3_20261210 import _build_grid, _pearson
from scripts.slm.eval_forward_prediction_baseline_20261210 import _control_grid

DEFAULT_CAPTURE = ROOT / "data/capture/multishape_20261210"
DEFAULT_CHECKPOINT = ROOT / "data/slm_models/22030108/latest"

ANNULI = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 150), (150, 200)]
SHIFT_RANGE = 20


def run():
    manifest = json.loads((DEFAULT_CAPTURE / "stage3_manifest.json").read_text(encoding="utf-8"))
    beam = manifest["references"]["flat_start"]["peak_xy_cam"]
    centre = (float(beam[0]), float(beam[1]))
    flat = np.load(DEFAULT_CAPTURE / "references" / "flat_start.npy").astype(np.float64)
    grid = _build_grid(centre, flat.shape)
    rows, cols = grid["rows"], grid["cols"]
    flat_s = flat[rows, cols]

    params = replace(load_frozen_parameters(DEFAULT_CHECKPOINT), origin_xy=centre)
    fwd = FrozenDefocusForward(params, grid["xy"], device="cpu")
    grid_size = int(params.grid_size)
    zero = _control_grid(np.zeros((1200, 1920), np.float32), grid_size)
    with torch.no_grad():
        pred_zero = fwd.predict(torch.as_tensor(zero[None], device="cpu"), exposure_ms=1.0)[
            0
        ].detach().cpu().numpy().astype(np.float64)

    dx = cols - centre[0]
    dy = rows - centre[1]
    r = np.sqrt(dx * dx + dy * dy)

    ann_shapes = {name: (r >= lo) & (r < hi) for name, (lo, hi) in
                  zip([f"{lo}-{hi}" for lo, hi in ANNULI], ANNULI)}

    entries = [fr for fr in manifest["frames"]
               if fr.get("status") == "ok" and fr.get("saved") and fr["amplitude_index"] == 8]

    # 汇总：各环平均相关（baseline）
    acc = {name: [] for name in ann_shapes}
    acc_shift = {name: [] for name in ann_shapes}
    shift_picks = []

    with torch.no_grad():
        for fr in entries:
            phase = np.load(DEFAULT_CAPTURE / fr["phase_path"]).astype(np.float32)
            frame = np.load(DEFAULT_CAPTURE / fr["frame_path"]).astype(np.float64)
            pred = fwd.predict(
                torch.as_tensor(_control_grid(phase, grid_size)[None], device="cpu"),
                exposure_ms=max(float(fr.get("exposure_ms", 0.1)), 1e-6),
            )[0].detach().cpu().numpy().astype(np.float64)
            mc = pred - pred_zero
            md = frame[rows, cols] - flat_s

            for name, m in ann_shapes.items():
                acc[name].append(_pearson(mc[m], md[m]))

            # 配准平移搜索（整像素，对实测偏差）
            best = (-2.0, 0, 0)
            for sy in range(-SHIFT_RANGE, SHIFT_RANGE + 1, 2):
                for sx in range(-SHIFT_RANGE, SHIFT_RANGE + 1, 2):
                    mds = np.roll(np.roll(md, sy, axis=0), sx, axis=1)
                    # 无效边缘裁掉
                    valid = np.ones_like(md, dtype=bool)
                    if sy > 0:
                        valid[:sy, :] = False
                    elif sy < 0:
                        valid[sy:, :] = False
                    if sx > 0:
                        valid[:, :sx] = False
                    elif sx < 0:
                        valid[:, sx:] = False
                    c = _pearson(mc[valid], mds[valid])
                    if c is not None and c > best[0]:
                        best = (c, sy, sx)
            shift_picks.append({"shape": fr["shape"], "best_c": best[0],
                                "sy": best[1], "sx": best[2]})

            for name, m in ann_shapes.items():
                mds = np.roll(np.roll(md, best[1], axis=0), best[2], axis=1)
                acc_shift[name].append(_pearson(mc[m], mds[m]))

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    print("=== 各同心环 2D 相关（A08，6 形状平均）===")
    print(f"{'annulus_px':12s} {'baseline':>9s} {'best_shift':>10s}")
    for name in ann_shapes:
        b = mean(acc[name])
        s = mean(acc_shift[name])
        bs = f"{b:+.3f}" if b is not None else "—"
        ss = f"{s:+.3f}" if s is not None else "—"
        print(f"{name:12s} {bs:>9s} {ss:>10s}")

    print()
    print("=== 每帧最佳平移（整像素）===")
    for p in shift_picks:
        print(f"{p['shape']:9s} best_c={p['best_c']:+.3f} sy={p['sy']:+d} sx={p['sx']:+d}")


if __name__ == "__main__":
    run()
