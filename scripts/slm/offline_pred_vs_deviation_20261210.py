"""诊断：实测帧是否含可预测的整形图案（扣除平场后的偏量 vs 模型预测）。

背景：修复矩阵（``offline_gate_psf_matrix_20261210``）显示外围 r>100px 的相关性
在所有组合下都贴近平场基线（0.09）。本脚本进一步判定问题在哪一侧：

* ``pred_vs_dev``：模型预测 vs 实测扣平场（``meas - flat``）的整窗相关性。
  若为 0，说明实测帧里根本不存在模型能预测的「相对平场的整形偏量」。
* ``pred_vs_dev_outer``：同一指标的外围版本（评估相关性口径）。
* 三个标准差对照：模型外围、实测偏量外围、平场外围——用于判断
  「模型预测的图案尺度」与「实测里真实存在的结构尺度」是否可比分。

用途：在上机前把「离线可解释的部分」和「必须上机才能解释的部分」划清。
"""
from __future__ import annotations

import argparse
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
DEFAULT_OUT = ROOT / "data/debug/gate_psf_matrix_20261210/deviation.json"


def _pearson_pair(a: np.ndarray, b: np.ndarray) -> float | None:
    return _pearson(a, b)


def run(
    capture_dir: Path, checkpoint: Path, device: str, limit: int
) -> dict[str, Any]:
    manifest = json.loads(
        (capture_dir / "stage3_manifest.json").read_text(encoding="utf-8")
    )
    beam = (manifest.get("references", {}).get("flat_start", {}) or {}).get(
        "peak_xy_cam"
    )
    if not (isinstance(beam, (list, tuple)) and len(beam) == 2):
        raise ValueError("缺 references.flat_start.peak_xy_cam")
    centre = (float(beam[0]), float(beam[1]))

    flat = np.load(capture_dir / "references" / "flat_start.npy").astype(np.float64)
    grid = _build_grid(centre, flat.shape)
    flat_s = flat[grid["rows"], grid["cols"]]
    outer = grid["outer"]

    params = replace(
        load_frozen_parameters(checkpoint), origin_xy=centre
    )
    fwd = FrozenDefocusForward(params, grid["xy"], device=device)
    grid_size = int(params.grid_size)

    # 零相位命令的模型预测：模型自己的「平场」参考。与几何对齐用同一 origin。
    with torch.no_grad():
        pred_zero = fwd.predict(
            torch.as_tensor(
                _control_grid(np.zeros((1200, 1920), np.float32), grid_size)[None],
                device=device,
            ),
            exposure_ms=1.0,
        )
        pred_zero = pred_zero[0].detach().cpu().numpy().astype(np.float64)

    entries = [
        fr
        for fr in manifest.get("frames") or []
        if fr.get("status") == "ok" and fr.get("saved")
    ]
    if limit > 0:
        entries = entries[:limit]

    samples: list[dict[str, Any]] = []
    with torch.no_grad():
        for fr in entries:
            phase = np.load(capture_dir / fr["phase_path"]).astype(np.float32)
            frame = np.load(capture_dir / fr["frame_path"]).astype(np.float64)
            pred = fwd.predict(
                torch.as_tensor(_control_grid(phase, grid_size)[None]),
                exposure_ms=max(float(fr.get("exposure_ms", 0.1)), 1e-6),
            )
            pred = pred[0].detach().cpu().numpy().astype(np.float64)
            meas_s = frame[grid["rows"], grid["cols"]]
            dev = meas_s - flat_s
            # 模型「整形变化量」= 模型预测 - 模型零相位预测；与实测扣平场同口径。
            model_change = pred - pred_zero
            samples.append(
                {
                    "shape": str(fr["shape"]),
                    "tier": f"A{int(fr['amplitude_index']):02d}",
                    "A_rad": float(fr["A_rad"]),
                    "holdout": bool(fr.get("held_out", False)),
                    "pred_vs_dev": _pearson_pair(pred, dev),
                    "pred_vs_dev_outer": _pearson_pair(pred[outer], dev[outer]),
                    "change_vs_dev": _pearson_pair(model_change, dev),
                    "change_vs_dev_outer": _pearson_pair(
                        model_change[outer], dev[outer]
                    ),
                    "pred_std": float(pred.std()),
                    "dev_std": float(dev.std()),
                    "pred_outer_std": float(pred[outer].std()),
                    "dev_outer_std": float(dev[outer].std()),
                    "flat_outer_std": float(flat_s[outer].std()),
                    "pred_peak": float(pred.max()),
                    "meas_peak": float(frame.max()),
                    "model_change_peak": float(np.abs(model_change).max()),
                    "model_change_rms": float(np.sqrt((model_change**2).mean())),
                }
            )
    return {
        "capture_dir": str(capture_dir),
        "checkpoint": str(checkpoint),
        "beam_centre_px": list(centre),
        "grid": {"outer_r_px": 100.0},
        "n_samples": len(samples),
        "samples": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    payload = run(args.capture_dir, args.checkpoint, args.device, args.limit)
    (args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"{'shape':8s} {'tier':4s} {'A':>5s} {'chg_dev':>8s} {'chg_dev_o':>9s} "
          f"{'pred_std':>9s} {'dev_std':>8s} {'flat_std':>9s} {'mchg_rms':>9s}")
    for s in payload["samples"]:
        def fmt(v: float | None) -> str:
            return "—" if v is None else f"{v:+.3f}"
        print(
            f"{s['shape']:8s} {s['tier']:4s} {s['A_rad']:5.2f} "
            f"{fmt(s['change_vs_dev']):>8s} {fmt(s['change_vs_dev_outer']):>9s} "
            f"{s['pred_std']:9.1f} {s['dev_std']:8.1f} {s['flat_outer_std']:9.1f} "
            f"{s['model_change_rms']:9.1f}"
        )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
