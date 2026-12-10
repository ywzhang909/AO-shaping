"""分解外环 r>100px 的相关性失配：径向分量 vs 角向分量。

背景：径向剖面角向平均后与实测吻合很好（bin_corr 0.76–0.96），但外环 2D
像素级相关性接近零。本脚本把外环偏差分解为
  dev(r,θ) = radial_mean(r) + angular_residual(r,θ)
比较模型与实测的角向残差相关性，判定失配究竟在径向尺度还是角向形状。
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


def _decompose(values: np.ndarray, centre: tuple[float, float],
               rows: np.ndarray, cols: np.ndarray,
               outer: np.ndarray) -> tuple[float, float]:
    """返回 (径向分量的 std, 角向残差相对径向的 std 比)。

    角向残差 = values - radial_mean(r)，仅在外环内评估。
    """
    dx = cols - centre[0]
    dy = rows - centre[1]
    r = np.sqrt(dx * dx + dy * dy)
    # 径向均值（按 bin）
    bins = np.arange(0, 220, 4.0)
    idx = np.clip(np.digitize(r, bins[1:-1]), 0, len(bins) - 2)
    rmean = np.zeros(values.shape)
    for b in range(len(bins) - 1):
        m = idx == b
        if m.any():
            rmean[m] = float(values[m].mean())
    ang = values - rmean
    o = outer & (r > OUTER_R)
    return float(values[o].std()), float(ang[o].std())


def run() -> dict[str, Any]:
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

    entries = [fr for fr in manifest["frames"] if fr.get("status") == "ok" and fr.get("saved")]
    out = []
    with torch.no_grad():
        for fr in entries:
            if fr["amplitude_index"] not in (6, 7, 8):
                continue
            phase = np.load(DEFAULT_CAPTURE / fr["phase_path"]).astype(np.float32)
            frame = np.load(DEFAULT_CAPTURE / fr["frame_path"]).astype(np.float64)
            pred = fwd.predict(
                torch.as_tensor(_control_grid(phase, grid_size)[None], device="cpu"),
                exposure_ms=max(float(fr.get("exposure_ms", 0.1)), 1e-6),
            )[0].detach().cpu().numpy().astype(np.float64)
            mc = pred - pred_zero
            md = frame[rows, cols] - flat_s

            # 径向分量相关性（各自外环）
            r_pred, a_pred = _decompose(mc, centre, rows, cols, outer)
            r_meas, a_meas = _decompose(md, centre, rows, cols, outer)

            # 角向残差的两方相关性
            dx = cols - centre[0]
            dy = rows - centre[1]
            r = np.sqrt(dx * dx + dy * dy)
            bins = np.arange(0, 220, 4.0)
            idx = np.clip(np.digitize(r, bins[1:-1]), 0, len(bins) - 2)

            def _rmean(v):
                rm = np.zeros(v.shape)
                for b in range(len(bins) - 1):
                    m = idx == b
                    if m.any():
                        rm[m] = float(v[m].mean())
                return rm

            ang_p = mc - _rmean(mc)
            ang_m = md - _rmean(md)
            ang_corr = _pearson(ang_p[outer], ang_m[outer])

            out.append({
                "shape": str(fr["shape"]),
                "tier": f"A{fr['amplitude_index']:02d}",
                "A_rad": float(fr["A_rad"]),
                "full_outer_corr": _pearson(mc[outer], md[outer]),
                "angular_residual_corr": ang_corr,
                "pred_ang_rel": a_pred / r_pred if r_pred > 1e-9 else None,
                "meas_ang_rel": a_meas / r_meas if r_meas > 1e-9 else None,
                "pred_total": r_pred,
                "meas_total": r_meas,
            })
    return out


if __name__ == "__main__":
    res = run()
    print(f"{'shape':9s} {'tier':5s} {'A':>5s} {'full_o':>8s} {'ang_corr':>9s} "
          f"{'pred_ang':>9s} {'meas_ang':>9s}")
    for s in sorted(res, key=lambda x: (x["shape"], x["A_rad"])):
        pa = f"{s['pred_ang_rel']:.3f}" if s["pred_ang_rel"] is not None else "—"
        ma = f"{s['meas_ang_rel']:.3f}" if s["meas_ang_rel"] is not None else "—"
        ac = f"{s['angular_residual_corr']:+.3f}" if s["angular_residual_corr"] is not None else "—"
        fc = f"{s['full_outer_corr']:+.3f}" if s["full_outer_corr"] is not None else "—"
        print(f"{s['shape']:9s} {s['tier']:5s} {s['A_rad']:5.2f} "
              f"{fc:>8s} {ac:>9s} {pa:>9s} {ma:>9s}")
