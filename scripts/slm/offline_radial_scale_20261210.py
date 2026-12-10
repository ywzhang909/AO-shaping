"""径向尺度扫描：模型角向残差按半径缩放后与实测角向残差的相关峰值。

若存在尺度 c 使相关显著 >0，则失配是径向坐标映射漂移（外环越靠外越偏）；
若所有尺度下都接近 0，则确认是相位→远场角向传递的物理失配。

做法：对每个 c，把模型角向残差在半径 r 处的值映射到半径 c*r 处（最近邻），
再与实测角向残差在对应半径处相关。扫 c ∈ [0.5, 2.0]。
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
OUTER_R = 100.0
SCALES = [round(0.5 + 0.05 * i, 2) for i in range(31)]  # 0.50..2.00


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
    bins = np.arange(0, 220, 4.0)
    idx = np.clip(np.digitize(r, bins[1:-1]), 0, len(bins) - 2)

    with torch.no_grad():
        for fr in manifest["frames"]:
            if fr["shape"] not in ("square", "triangle") or fr["amplitude_index"] != 8:
                continue
            phase = np.load(DEFAULT_CAPTURE / fr["phase_path"]).astype(np.float32)
            frame = np.load(DEFAULT_CAPTURE / fr["frame_path"]).astype(np.float64)
            pred = fwd.predict(
                torch.as_tensor(_control_grid(phase, grid_size)[None], device="cpu"),
                exposure_ms=max(float(fr.get("exposure_ms", 0.1)), 1e-6),
            )[0].detach().cpu().numpy().astype(np.float64)
            mc = pred - pred_zero
            md = frame[rows, cols] - flat_s

            def _resid(v):
                rm = np.zeros(v.shape)
                for b in range(len(bins) - 1):
                    m = idx == b
                    if m.any():
                        rm[m] = float(v[m].mean())
                return v - rm

            ang_p = _resid(mc).ravel()
            ang_m = _resid(md).ravel()
            o = outer.ravel()
            r_f = r.ravel()
            # 排序半径以便最近邻映射
            order = np.argsort(r_f)
            r_s = r_f[order]
            ap_s = ang_p[order]

            best = None
            for c in SCALES:
                tgt = np.clip(r_f * c, 0, r_f.max())
                j = np.searchsorted(r_s, tgt)
                j = np.clip(j, 1, len(r_s) - 1)
                left = np.abs(r_s[j - 1] - tgt)
                right = np.abs(r_s[j] - tgt)
                j = np.where(left < right, j - 1, j)
                ap_map = ap_s[j]
                cc = _pearson(ap_map[o], ang_m[o])
                if best is None or cc > best[1]:
                    best = (c, cc)
            print(
                f"{fr['shape']:8s} A{fr['amplitude_index']:02d} "
                f"best_c={best[0]:.2f} best_corr={best[1]:+.3f}"
            )


if __name__ == "__main__":
    run()
