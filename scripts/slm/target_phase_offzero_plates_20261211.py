"""在当前冻结几何上生成离轴 cross/star 种子、迁移终盘与物理适配反演盘。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/slm"))

import target_phase_inversion_20261210 as tpi
from scripts.slm.target_phase_inversion_20261210_bench_plates import (
    _fit_psf_aware_nuisance,
    _psf_aware_params,
    _run_transfer,
    _sha256_file,
)
from scripts.slm.target_phase_offzero_geometry_20261211 import (
    TARGET_CENTRE_XY,
    TARGET_SIDE_PX,
    camera_window,
    geometry_report,
)
from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import FrozenDefocusForward
from ao_shaping.algorithm.signal_processing.multishape_objective import gs_seed, target_at
from ao_shaping.tools.slm.transfer.capture import to_panel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/debug/target_phase_offzero_20261211/phases")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--transfer-steps", type=int, default=60)
    parser.add_argument("--invert-steps", type=int, default=220)
    args = parser.parse_args()
    if (args.out_dir / "manifest.json").exists():
        raise FileExistsError(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base, old_xy = tpi.load_checkpoint(args.device)
    xy = camera_window()
    geometry = geometry_report(xy)
    sigma = (16.0 / 2.35482, 14.0 / 2.35482)
    # 适配只使用历史 square/triangle/circle 锚点和它们原来的相位、原来的 CCD 窗。
    old_params, _ = _psf_aware_params(base, old_xy, sigma)
    old_fwd = tpi.build_forward(old_params, old_xy, 487.0, args.device)
    frames = tpi.load_manifest()
    flat = tpi.frame_for_label(frames, "flat_pre")
    fy, fx = np.unravel_index(int(np.argmax(flat)), flat.shape)
    zi, zj = np.unravel_index(np.argmin((old_xy[..., 0] - fx)**2 + (old_xy[..., 1] - fy)**2), old_xy.shape[:2])
    theta, fit_info = _fit_psf_aware_nuisance(old_fwd, old_params, old_xy, frames, (float(zj), float(zi)), args.device)
    params, psf = _psf_aware_params(base, xy, sigma)
    fwd = tpi.build_forward(params, xy, 487.0, args.device)
    # 零级 Gaussian 的中心保持真实 CCD 位置；不能夹到新窗的边缘。
    zero_xy = ((float(fx) - xy[0, 0, 0]) / 2.0, (float(fy) - xy[0, 0, 1]) / 2.0)
    ramp = np.asarray(base.ramp_matrix, dtype=float)
    delta = np.asarray(TARGET_CENTRE_XY) - np.asarray(base.origin_xy)
    frequency = np.linalg.solve(ramp, delta)
    if not np.allclose(ramp @ frequency, delta, atol=1e-9):
        raise ValueError("CCD↔面板斜坡转换未闭合")
    np.save(args.out_dir / "camera_xy.npy", xy)
    records = {}
    for shape in ("cross", "star"):
        target = target_at(xy, shape, TARGET_CENTRE_XY, TARGET_SIDE_PX)
        np.save(args.out_dir / f"target_{shape}.npy", target)
        transfer_fwd = FrozenDefocusForward(base, xy, device=args.device)
        transfer_fwd.exposure_ms = 0.2
        seed = np.asarray(gs_seed(transfer_fwd, TARGET_CENTRE_XY, TARGET_SIDE_PX, shape), dtype=np.float64)
        transfer = _run_transfer(transfer_fwd, target, TARGET_CENTRE_XY, TARGET_SIDE_PX, shape, args.transfer_steps)
        inv = tpi.invert_phase(fwd, params, target, seed, theta, zero_xy, args.device, steps=args.invert_steps)
        for label, grid in (("seed", seed), ("final", transfer), ("transfer", transfer), ("inverted", inv["phase_model"])):
            panel = np.asarray(to_panel(grid), dtype=np.float64)
            path = args.out_dir / f"{shape}_{label}_phase_rad.npy"
            np.save(path, panel, allow_pickle=False)
            records[path.name] = {"sha256": _sha256_file(path), "shape": list(panel.shape), "dtype": str(panel.dtype)}
            np.savez_compressed(args.out_dir / f"{shape}_{label}.npz", model_phase=grid, panel_phase=panel, target=target)
        logger.info("{} 相位生成完成；模型诊断 {}", shape, inv["metrics"])
    manifest = {"geometry": geometry, "ramp_matrix": ramp.tolist(), "origin": list(base.origin_xy),
                "target_frequency_panel_cycles_per_pixel": frequency.tolist(), "ccd_delta_from_model_origin": delta.tolist(),
                "nuisance": theta.__dict__, "nuisance_fit": fit_info, "psf": psf,
                "fit_shapes": ["square", "triangle", "circle"], "holdout_shapes": ["cross", "star"],
                "checkpoint_sha256": _sha256_file(tpi.CHECKPOINT), "files": records,
                "transfer_steps": args.transfer_steps, "invert_steps": args.invert_steps,
                "note": "仅离线模型相位生成，未证明硬件收益"}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("几何 {}", geometry)
    return 0


if __name__ == "__main__":
    torch.set_num_threads(4)
    raise SystemExit(main())
