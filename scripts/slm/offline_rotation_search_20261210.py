"""旋转搜索：模型角向残差是否只是实测角向残差的旋转版本？

若存在某个旋转角使角向相关性显著为正，则外环失配是坐标配准问题（可离线修复）；
若所有角度下相关性都接近 0，则是相位→远场角向传递的物理失配（须上机实测）。

方法：在外环上把模型角向残差按角度旋转 θ（绕光束中心），对每个 θ 计算与
实测角向残差的 Pearson 相关，扫描 θ ∈ [0, 360°)。峰值 > 0.3 视为配准问题。
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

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
OUTER_R = 100.0
N_THETA = 36  # 10° 步长


def _angular_residual(values, centre, rows, cols, r, idx, bins):
    rm = np.zeros(values.shape)
    for b in range(len(bins) - 1):
        m = idx == b
        if m.any():
            rm[m] = float(values[m].mean())
    return values - rm, rm


def run():
    manifest = json.loads(
        (DEFAULT_CAPTURE / "stage3_manifest.json").read_text(encoding="utf-8")
    )
    beam = manifest["references"]["flat_start"]["peak_xy_cam"]
    centre = (float(beam[0]), float(beam[1]))

    flat = np.load(DEFAULT_CAPTURE / "references" / "flat_start.npy").astype(np.float64)
    grid = _build_grid(centre, flat.shape)
    rows, cols = grid["rows"], grid["cols"]
    outer = grid["outer"]
    flat_s = flat[rows, cols]

    params = replace(load_frozen_parameters(DEFAULT_CHECKPOINT), origin_xy=centre)
    fwd = FrozenDefocusForward(params, grid["xy"], device="cpu")
    grid_size = int(params.grid_size)

    zero = _control_grid(np.zeros((1200, 1920), np.float32), grid_size)
    with torch.no_grad():
        pred_zero = fwd.predict(
            torch.as_tensor(zero[None], device="cpu"), exposure_ms=1.0
        )[0].detach().cpu().numpy().astype(np.float64)

    dx = cols - centre[0]
    dy = rows - centre[1]
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.degrees(np.arctan2(dy, dx))
    bins = np.arange(0, 220, 4.0)
    idx = np.clip(np.digitize(r, bins[1:-1]), 0, len(bins) - 2)

    entries = [fr for fr in manifest["frames"] if fr.get("status") == "ok" and fr.get("saved")]
    with torch.no_grad():
        for fr in entries:
            if fr["shape"] != "square" or fr["amplitude_index"] not in (7, 8):
                continue
            phase = np.load(DEFAULT_CAPTURE / fr["phase_path"]).astype(np.float32)
            frame = np.load(DEFAULT_CAPTURE / fr["frame_path"]).astype(np.float64)
            pred = fwd.predict(
                torch.as_tensor(_control_grid(phase, grid_size)[None], device="cpu"),
                exposure_ms=max(float(fr.get("exposure_ms", 0.1)), 1e-6),
            )[0].detach().cpu().numpy().astype(np.float64)
            mc = pred - pred_zero
            md = frame[rows, cols] - flat_s

            ang_p, _ = _angular_residual(mc, centre, rows, cols, r, idx, bins)
            ang_m, _ = _angular_residual(md, centre, rows, cols, r, idx, bins)

            # 旋转模型角向残差：按角度最近邻重排（flat 一维处理）
            th_flat = theta.ravel()
            ap_flat = ang_p.ravel()
            o_flat = outer.ravel()
            am_flat = ang_m.ravel()
            order = np.argsort(th_flat)
            th_sorted = th_flat[order]
            ap_sorted = ap_flat[order]
            results = []
            for k in range(N_THETA):
                dth = k * 360.0 / N_THETA
                tgt = (th_flat + dth + 180.0) % 360.0 - 180.0
                j = np.searchsorted(th_sorted, tgt)
                j = np.clip(j, 1, len(th_sorted) - 1)
                # 取较近的邻居
                left = np.abs(th_sorted[j - 1] - tgt)
                right = np.abs(th_sorted[j] - tgt)
                j = np.where(left < right, j - 1, j)
                ap_rot = ap_sorted[j]
                c = _pearson(ap_rot[o_flat], am_flat[o_flat])
                results.append((dth, c))

            peak = max(results, key=lambda x: x[1] if x[1] is not None else -1)
            base = results[0]
            print(
                f"square A{fr['amplitude_index']:02d} A={fr['A_rad']:.2f} "
                f"θ0={base[1]:+.3f} peak_θ={peak[0]:.0f}° peak_c={peak[1]:+.3f}"
            )


if __name__ == "__main__":
    run()
