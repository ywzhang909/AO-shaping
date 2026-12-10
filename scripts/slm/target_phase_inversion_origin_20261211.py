"""离线：原点对齐前向下的留出形状反演对比（2026-12-11）。

复用 ``target_phase_inversion_20261210_bench_plates`` 的 PSF-aware 反演机械，
对同一冻结检查点、同一 PSF 口径（σ=6.79/5.94 CCD px）、同一半径，比较两种
原点设定下的留出形状反演指标：

- ``checkpoint``：沿用检查点拟合原点（历史口径，与既有稳健性扫描一致）；
- ``flat_peak``：以本会话全幅平场峰位更新相机原点及采样网格（origin 对齐修正）。

判定口径与既有冻结判据一致：EE_ROI 上升、核心 CV 下降、目标 Pearson 上升，
三项同时成立才算反演联合胜出（相对同半径 transfer 基线）。

全程离线：不占 SLM / CCD / 激光，不建 bench.lock，不采集。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from scripts.slm import target_phase_inversion_20261210 as tpi
from scripts.slm.target_phase_inversion_20261210_bench_plates import (
    _fit_psf_aware_nuisance,
    _psf_aware_params,
    _run_transfer,
)

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
from ao_shaping.tools.slm.transfer.capture import to_panel


def _build_forward(params, xy, radius, device, reference_frame=None):
    gate = tpi.PupilGate(centre_xy_px=tpi.PUPIL_CENTRE, radius_px=float(radius))
    return FrozenDefocusForward(
        params, xy, device=device,
        pupil_gate=gate, amplitude_gate=gate,
        reference_frame=reference_frame,
    )


def _zero_xy(flat: np.ndarray, xy: np.ndarray) -> tuple[float, float]:
    fy, fx = np.unravel_index(int(np.argmax(flat)), flat.shape)
    d = (xy[..., 0] - fx) ** 2 + (xy[..., 1] - fy) ** 2
    zi, zj = np.unravel_index(int(np.argmin(d)), d.shape)
    return (float(zj), float(zi))


def _joint_win(inv_m: dict, tr_m: dict) -> bool:
    cv_key = "cv"
    inv_cv = inv_m[cv_key]
    tr_cv = tr_m[cv_key]
    # image_metrics 在 mean<=0 时 cv=None，判为不满足（无法验证均匀性下降）。
    if inv_cv is None or tr_cv is None:
        return False
    return (
        inv_m["ee_roi"] >= tr_m["ee_roi"]
        and inv_cv <= tr_cv
        and inv_m["target_pearson"] >= tr_m["target_pearson"]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--radii", type=float, nargs="+", default=[262.0])
    ap.add_argument("--shapes", type=str, nargs="+", default=["star", "cross"])
    ap.add_argument("--psf-sigma-ccd-px", type=float, nargs=2,
                    default=[6.79, 5.94])
    ap.add_argument("--transfer-steps", type=int, default=200)
    ap.add_argument("--invert-steps", type=int, default=220)
    ap.add_argument("--out-root", type=Path,
                    default=ROOT / "data/debug/target_phase_inversion_origin_20261211")
    args = ap.parse_args(argv)

    device = args.device if __import__("torch").cuda.is_available() or args.device == "cpu" else "cpu"
    base_params, xy = tpi.load_checkpoint(device)
    sigma = (float(args.psf_sigma_ccd_px[0]), float(args.psf_sigma_ccd_px[1]))
    params, psf_info = _psf_aware_params(base_params, xy, sigma)
    print(f"[psf] sigma_ccd_px={sigma} psf_info={psf_info}")

    frames = tpi.load_manifest()
    flat = np.asarray(tpi.frame_for_label(frames, "flat_pre"), dtype=np.float64)
    zy = _zero_xy(flat, xy)
    print(f"[flat] peak(cam)=({int(np.argmax(flat) % flat.shape[1])},{int(np.argmax(flat) // flat.shape[1])})"
          f"  zero_xy(win)={zy}")
    print(f"[ckpt] origin={list(base_params.origin_xy)}")

    phase_meta = json.loads((tpi.PHASES_DIR / "phase_meta.json").read_text(encoding="utf-8"))

    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for sel_R in args.radii:
        tag = f"R{sel_R:g}".replace(".", "p")
        out_dir = out_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)

        # 两个原点设定的 forward + nuisance
        origins: dict[str, dict[str, Any]] = {}
        for orig_name, ref_frame in [("checkpoint", None), ("flat_peak", flat)]:
            fwd = _build_forward(params, xy, sel_R, device, reference_frame=ref_frame)
            if orig_name == "flat_peak":
                # align_reference_frame 已由 reference_frame 触发；确认原点已更新
                print(f"[origin] flat_peak origin_xy={list(fwd.params.origin_xy)}")
            theta, nuisance_info = _fit_psf_aware_nuisance(
                fwd, params, xy, frames, zy, device)
            origins[orig_name] = dict(fwd=fwd, theta=theta,
                                      nuisance_info=nuisance_info,
                                      origin_xy=list(fwd.params.origin_xy))
            print(f"[setup] {tag} origin={orig_name} "
                  f"origin_xy={list(fwd.params.origin_xy)} "
                  f"nuisance={theta.__dict__}")

        for shape in args.shapes:
            meta = phase_meta[f"{shape}_seed"]
            centre = tuple(float(v) for v in meta["centre_xy"])
            side = float(meta["side"])
            mp, target = tpi.phase_grid(shape, "seed")
            obj = ShapeObjective(np.asarray(target, dtype=np.float32))

            # transfer 基线（历史口径，不含 origin 对齐）
            fwd_gen = FrozenDefocusForward(base_params, xy)
            fwd_gen.exposure_ms = 0.2
            transfer_model = _run_transfer(
                fwd_gen, target, centre, side, shape, args.transfer_steps)

            row: dict[str, Any] = {"shape": shape, "radius_panel_px": sel_R}
            inv_phases: dict[str, np.ndarray] = {}
            for orig_name in ("checkpoint", "flat_peak"):
                o = origins[orig_name]
                fwd = o["fwd"]
                theta = o["theta"]
                inv = tpi.invert_phase(
                    fwd, params, target, mp, theta, zy, device,
                    steps=args.invert_steps)
                # transfer 经同一 origin 前向预测（公平对照）
                tr_pred = tpi.render_predicted(
                    fwd, params, transfer_model, theta, zy, device, gate_on=True)
                inv_pred = tpi.render_predicted(
                    fwd, params, inv["phase_model"], theta, zy, device, gate_on=True)
                inv_phases[orig_name] = np.asarray(to_panel(inv["phase_model"]), dtype=np.float64)
                tr_m = tpi.image_metrics(tr_pred, obj)
                inv_m = tpi.image_metrics(inv_pred, obj)
                row[orig_name] = dict(
                    transfer=tr_m, inversion=inv_m,
                    joint_win=_joint_win(inv_m, tr_m),
                    inv_panel_rms_rad=float(np.std(to_panel(inv["phase_model"]))),
                )
                print(f"[{tag}/{shape}/{orig_name}] "
                      f"transfer EE={tr_m['ee_roi']:.4f} CV={tr_m['cv']} "
                      f"P={tr_m['target_pearson']:.4f} | "
                      f"inv EE={inv_m['ee_roi']:.4f} CV={inv_m['cv']} "
                      f"P={inv_m['target_pearson']:.4f} "
                      f"joint_win={row[orig_name]['joint_win']}")
            results[f"{tag}/{shape}"] = row

            # 落盘对比
            np.save(out_dir / f"{shape}_inv_checkpoint_rad.npy", inv_phases["checkpoint"])
            np.save(out_dir / f"{shape}_inv_flatpeak_rad.npy", inv_phases["flat_peak"])

    summary = dict(
        schema="origin-inversion-compare/1",
        device=device, psf=psf_info, checkpoint=str(tpi.CHECKPOINT),
        psf_sigma_ccd_px=sigma,
        transfer_steps=args.transfer_steps, invert_steps=args.invert_steps,
        zero_xy_win=zy, flat_peak_note="全幅平场峰位更新相机原点",
        results=results,
    )
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] summary -> {out_root / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
