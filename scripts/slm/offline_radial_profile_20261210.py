"""径向剖面对照：模型整形变化量 vs 实测扣平场偏量的角向平均径向剖面。

目的：判定外环 r>100px 相关性近零的根因是
(a) 径向尺度错位（模型把能量放在错误半径，整体可缩放对齐）——可离线标定修复；
(b) 径向形状失配（模型与实测的径向函数形态不同，仅靠缩放无法对齐）——须上机实测。

做法：对每帧，计算模型变化量 ``pred - pred_zero`` 与实测偏量 ``meas - flat`` 的
角向平均径向剖面（按离光束中心半径分 bin），再比较两者的峰位、峰值比与
逐 bin 相关性。所有帧汇总，跨形状/幅度看趋势。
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
from scripts.slm.diag_forward_baseline_stage3_20261210 import _build_grid
from scripts.slm.eval_forward_prediction_baseline_20261210 import _control_grid

DEFAULT_CAPTURE = ROOT / "data/capture/multishape_20261210"
DEFAULT_CHECKPOINT = ROOT / "data/slm_models/22030108/latest"
DEFAULT_OUT = ROOT / "data/debug/gate_psf_matrix_20261210/radial_profile.json"

# 径向分 bin：从 0 到面板边缘，2px 步长。
RADIAL_BINS = np.arange(0, 200, 2.0)
RADIAL_LABELS = [f"r{int(b)}px" for b in RADIAL_BINS]


def _radial_profile(values: np.ndarray, centre: tuple[float, float],
                    rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """角向平均径向剖面：每个 bin 内取均值，返回 len(bins)-1 个 bin 均值。"""
    dx = cols - centre[0]
    dy = rows - centre[1]
    r = np.sqrt(dx * dx + dy * dy)
    idx = np.clip(np.digitize(r, RADIAL_BINS[1:-1]), 0, len(RADIAL_BINS) - 2)
    prof = np.zeros(len(RADIAL_BINS) - 1)
    for b in range(len(prof)):
        mask = idx == b
        if mask.any():
            prof[b] = float(values[mask].mean())
    return prof


def run(capture_dir: Path, checkpoint: Path, device: str,
        limit: int) -> dict[str, Any]:
    manifest = json.loads(
        (capture_dir / "stage3_manifest.json").read_text(encoding="utf-8")
    )
    beam = manifest["references"]["flat_start"]["peak_xy_cam"]
    centre = (float(beam[0]), float(beam[1]))

    flat = np.load(capture_dir / "references" / "flat_start.npy").astype(np.float64)
    grid = _build_grid(centre, flat.shape)
    rows, cols = grid["rows"], grid["cols"]
    flat_s = flat[rows, cols]

    params = replace(load_frozen_parameters(checkpoint), origin_xy=centre)
    fwd = FrozenDefocusForward(params, grid["xy"], device=device)
    grid_size = int(params.grid_size)

    zero_ctrl = _control_grid(
        np.zeros((1200, 1920), np.float32), grid_size
    )
    with torch.no_grad():
        pred_zero = fwd.predict(
            torch.as_tensor(zero_ctrl[None], device=device),
            exposure_ms=1.0,
        )[0].detach().cpu().numpy().astype(np.float64)

    entries = [
        fr for fr in manifest.get("frames") or []
        if fr.get("status") == "ok" and fr.get("saved")
    ]
    if limit > 0:
        entries = entries[:limit]

    per_frame: list[dict[str, Any]] = []
    # 汇总：跨帧径向剖面均值（按幅度等级分组）
    tier_acc: dict[str, list[np.ndarray]] = {}
    tier_acc_meas: dict[str, list[np.ndarray]] = {}

    with torch.no_grad():
        for fr in entries:
            phase = np.load(capture_dir / fr["phase_path"]).astype(np.float32)
            frame = np.load(capture_dir / fr["frame_path"]).astype(np.float64)
            pred = fwd.predict(
                torch.as_tensor(_control_grid(phase, grid_size)[None],
                                device=device),
                exposure_ms=max(float(fr.get("exposure_ms", 0.1)), 1e-6),
            )[0].detach().cpu().numpy().astype(np.float64)
            model_change = pred - pred_zero
            meas_dev = frame[rows, cols] - flat_s

            prof_pred = _radial_profile(model_change, centre, rows, cols)
            prof_meas = _radial_profile(meas_dev, centre, rows, cols)

            # 峰位（最大均值所在 bin）
            def peak_bin(p: np.ndarray) -> int:
                return int(np.argmax(np.abs(p))) if np.abs(p).max() > 1e-9 else -1

            # 逐 bin 相关性
            if prof_pred.std() > 1e-12 and prof_meas.std() > 1e-12:
                bin_corr = float(np.corrcoef(prof_pred, prof_meas)[0, 1])
            else:
                bin_corr = None

            tier = f"A{int(fr['amplitude_index']):02d}"
            tier_acc.setdefault(tier, []).append(prof_pred)
            tier_acc_meas.setdefault(tier, []).append(prof_meas)

            per_frame.append({
                "shape": str(fr["shape"]),
                "tier": tier,
                "A_rad": float(fr["A_rad"]),
                "holdout": bool(fr.get("held_out", False)),
                "pred_peak_bin": peak_bin(prof_pred),
                "meas_peak_bin": peak_bin(prof_meas),
                "pred_peak_val": float(np.abs(prof_pred).max()),
                "meas_peak_val": float(np.abs(prof_meas).max()),
                "bin_corr": bin_corr,
                "prof_pred_peak_radius_px": float(
                    RADIAL_BINS[peak_bin(prof_pred) + 1] if peak_bin(prof_pred) >= 0 else -1
                ),
                "prof_meas_peak_radius_px": float(
                    RADIAL_BINS[peak_bin(prof_meas) + 1] if peak_bin(prof_meas) >= 0 else -1
                ),
            })

    # 汇总：每幅度等级的平均径向剖面
    tier_summary: dict[str, Any] = {}
    for tier in sorted(tier_acc):
        mp = np.mean(tier_acc[tier], axis=0)
        mm = np.mean(tier_acc_meas[tier], axis=0)
        # 找平均剖面的峰位
        mp_peak = int(np.argmax(np.abs(mp)))
        mm_peak = int(np.argmax(np.abs(mm)))
        if mp.std() > 1e-12 and mm.std() > 1e-12:
            bin_corr = float(np.corrcoef(mp, mm)[0, 1])
        else:
            bin_corr = None
        tier_summary[tier] = {
            "n": len(tier_acc[tier]),
            "pred_peak_radius_px": float(RADIAL_BINS[mp_peak + 1]),
            "meas_peak_radius_px": float(RADIAL_BINS[mm_peak + 1]),
            "pred_peak_val": float(np.abs(mp).max()),
            "meas_peak_val": float(np.abs(mm).max()),
            "peak_radius_ratio": (float(RADIAL_BINS[mm_peak + 1]) /
                                  float(RADIAL_BINS[mp_peak + 1])
                                  if mp_peak >= 0 and mm_peak >= 0 and
                                  RADIAL_BINS[mp_peak + 1] > 0 else None),
            "bin_corr": bin_corr,
            "pred_profile": [round(float(x), 3) for x in mp],
            "meas_profile": [round(float(x), 3) for x in mm],
        }

    return {
        "capture_dir": str(capture_dir),
        "checkpoint": str(checkpoint),
        "beam_centre_px": list(centre),
        "radial_bins_px": [float(b) for b in RADIAL_BINS],
        "n_samples": len(per_frame),
        "per_frame": per_frame,
        "tier_summary": tier_summary,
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
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print("=== 按幅度等级：径向峰位与逐 bin 相关性 ===")
    print(f"{'tier':5s} {'n':>3s} {'pred_r_pk':>10s} {'meas_r_pk':>10s} "
          f"{'r_ratio':>8s} {'bin_corr':>9s} {'pred_pk':>9s} {'meas_pk':>9s}")
    for tier in sorted(payload["tier_summary"]):
        s = payload["tier_summary"][tier]
        ratio = f"{s['peak_radius_ratio']:.3f}" if s["peak_radius_ratio"] else "—"
        corr = f"{s['bin_corr']:+.3f}" if s["bin_corr"] is not None else "—"
        print(f"{tier:5s} {s['n']:3d} "
              f"{s['pred_peak_radius_px']:10.1f} {s['meas_peak_radius_px']:10.1f} "
              f"{ratio:>8s} {corr:>9s} {s['pred_peak_val']:9.2f} {s['meas_peak_val']:9.2f}")

    print()
    print("=== 高幅度 A07/A08 径向剖面（角向平均，每 bin 均值）===")
    for tier in ("A07", "A08"):
        if tier not in payload["tier_summary"]:
            continue
        s = payload["tier_summary"][tier]
        print(f"--- {tier} ---")
        print(f"{'r_px':>8s} {'pred':>10s} {'meas':>10s} {'diff':>10s}")
        for i, b in enumerate(payload["radial_bins_px"][:-1]):
            p = s["pred_profile"][i]
            m = s["meas_profile"][i]
            print(f"{b:8.0f} {p:10.2f} {m:10.2f} {m - p:10.2f}")

    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
