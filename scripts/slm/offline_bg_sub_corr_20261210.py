"""最终判定：扣除共同背景后，模型外环角向残差是否与实测相关。

若相关从 ~0 跳到显著正值 → 模型其实预测了真实形状信号，只是被共同背景掩盖，
评估指标（外围 Pearson）本身受背景污染，需改进测量/参照。
若仍为 ~0 → 模型确实未预测出形状信号，须上机实测真实远场。

共同背景估计 = 同一幅度下 6 个形状的实测角向残差的均值（跨形状平均）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.slm.offline_background_probe_20261210 import _angular_resid, _grid
from scripts.slm.offline_pred_vs_deviation_20261210 import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CAPTURE,
)
from scripts.slm.diag_forward_baseline_stage3_20261210 import _build_grid, _pearson

OUTER_R = 100.0


def run():
    manifest = json.loads((DEFAULT_CAPTURE / "stage3_manifest.json").read_text(encoding="utf-8"))
    centre = tuple(manifest["references"]["flat_start"]["peak_xy_cam"])
    centre = (float(centre[0]), float(centre[1]))
    rows, cols = _grid(centre)
    flat = np.load(DEFAULT_CAPTURE / "references" / "flat_start.npy").astype(np.float64)
    flat_s = flat[rows, cols]
    _, r = _angular_resid(flat_s, centre, rows, cols)
    outer = r > OUTER_R

    # 收集所有形状 A08 的实测角向残差
    meas = {}
    for fr in manifest["frames"]:
        if fr.get("status") != "ok" or not fr.get("saved"):
            continue
        if fr["amplitude_index"] != 8:
            continue
        frame = np.load(DEFAULT_CAPTURE / fr["frame_path"]).astype(np.float64)
        dev = frame[rows, cols] - flat_s
        resid, _ = _angular_resid(dev, centre, rows, cols)
        meas[fr["shape"]] = resid[outer]

    shapes = sorted(meas)
    common = np.mean([meas[s] for s in shapes], axis=0)
    print(f"共同背景估计（A08 跨形状均值）: std={common.std():.3f}")

    # 模型角向残差：需要重跑模型
    import torch
    from dataclasses import replace
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        load_frozen_parameters,
    )
    from scripts.slm.eval_forward_prediction_baseline_20261210 import _control_grid

    params = replace(load_frozen_parameters(DEFAULT_CHECKPOINT), origin_xy=centre)
    fwd = FrozenDefocusForward(params, _build_grid(centre, flat.shape)["xy"], device="cpu")
    grid_size = int(params.grid_size)
    zero = _control_grid(np.zeros((1200, 1920), np.float32), grid_size)
    with torch.no_grad():
        pred_zero = fwd.predict(torch.as_tensor(zero[None], device="cpu"), exposure_ms=1.0)[
            0
        ].detach().cpu().numpy().astype(np.float64)

    print(f"\n{'shape':9s} {'raw_corr':>9s} {'bg_sub_corr':>11s}")
    for s in shapes:
        fr = next(
            f for f in manifest["frames"]
            if f.get("status") == "ok" and f.get("saved")
            and f["shape"] == s and f["amplitude_index"] == 8
        )
        phase = np.load(DEFAULT_CAPTURE / fr["phase_path"]).astype(np.float32)
        with torch.no_grad():
            pred = fwd.predict(
                torch.as_tensor(_control_grid(phase, grid_size)[None], device="cpu"),
                exposure_ms=max(float(fr.get("exposure_ms", 0.1)), 1e-6),
            )[0].detach().cpu().numpy().astype(np.float64)
        mc = pred - pred_zero
        model_resid, _ = _angular_resid(mc, centre, rows, cols)
        mres = model_resid[outer]

        raw = _pearson(mres, meas[s])
        # 扣除共同背景
        bg_sub = meas[s] - common
        after = _pearson(mres, bg_sub)
        print(f"{s:9s} {raw:+.3f}  {after:+.3f}")


if __name__ == "__main__":
    run()
