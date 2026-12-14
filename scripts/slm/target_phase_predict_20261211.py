from __future__ import annotations

"""一次现场观测适配后，在 CCD 坐标系生成可回放的反演与迁移终盘。"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from scipy.ndimage import map_coordinates

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective, gs_seed, target_at
from ao_shaping.tools.slm.transfer.capture import to_panel
from scripts.slm import target_phase_inversion_20261210 as inversion
from scripts.slm.target_phase_inversion_20261210_bench_plates import _psf_aware_params, _run_transfer
from scripts.slm.target_phase_offzero_geometry_20261211 import camera_window, geometry_report

ROOT = Path(__file__).resolve().parents[2]
PANEL_SHAPE = (1200, 1920)
CCD_SHAPE = (1944, 2592)


def file_record(path: Path) -> dict[str, Any]:
    """记录文件字节哈希及数组结构。"""
    array = np.load(path, allow_pickle=False)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shape": list(array.shape), "dtype": str(array.dtype)}


def gray993(phase: np.ndarray) -> np.ndarray:
    """先包裹弧度，再量化；负相位与多周相位具有相同物理编码。"""
    wrapped = np.remainder(np.asarray(phase, dtype=np.float64), 2 * np.pi)
    return np.rint(wrapped * (993.0 / (2 * np.pi))).astype(np.uint16)


def load_plate(phase_path: Path, gray_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """回放前同时验证弧度盘、993 盘与编码的一致性。"""
    phase = np.load(phase_path, allow_pickle=False)
    gray = np.load(gray_path, allow_pickle=False)
    if phase.shape != PANEL_SHAPE or phase.dtype != np.float64 or not np.isfinite(phase).all():
        raise ValueError("相位盘必须是有限 float64 1200×1920 弧度")
    if gray.shape != PANEL_SHAPE or gray.dtype != np.uint16 or int(gray.max()) > 993:
        raise ValueError("灰度盘必须是 uint16 1200×1920，范围 0..993")
    if not np.array_equal(gray993(phase), gray):
        raise ValueError("gray993 与弧度盘不一致")
    return phase, gray


def panel_grid(panel: np.ndarray, size: int) -> np.ndarray:
    """以圆周均值提取可见控制单元；面板之外的控制设零并在清单披露。"""
    if panel.shape != PANEL_SHAPE or 1920 % size:
        raise ValueError("现场相位盘与冻结控制网格不兼容")
    pitch = 1920 // size
    if 1200 % pitch:
        raise ValueError("面板高度必须位于控制单元边界")
    rows = 1200 // pitch
    cells = np.exp(1j * panel).reshape(rows, pitch, size, pitch)
    mean = cells.mean(axis=(1, 3))
    grid = np.zeros((size, size), dtype=np.float64)
    grid[:rows] = np.angle(mean)
    return grid


def sampled(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return map_coordinates(np.asarray(frame, dtype=np.float64),
                           [xy[..., 1], xy[..., 0]], order=1, mode="nearest")


def frozen_metrics(image: np.ndarray, target: np.ndarray, reference: np.ndarray,
                   xy: np.ndarray) -> dict[str, float | None]:
    """新批次以显式现场参考冻结分母；不挪用任何历史批次常数。"""
    from ao_shaping.algorithm.signal_processing.multishape_objective import target_pearson

    obj = ShapeObjective(np.asarray(target, dtype=np.float32))
    e0 = float(np.asarray(reference, dtype=np.float64).sum())
    core_mean = float(sampled(reference, xy)[obj.core].mean())
    if e0 <= 0 or core_mean <= 0:
        raise ValueError("现场参考全帧能量或核心均值非正，禁止回退")
    jacobian = abs(float(np.linalg.det(np.stack((xy[0, 1] - xy[0, 0],
                                                xy[1, 0] - xy[0, 0])))))
    values = np.asarray(image, dtype=np.float64)
    return {"ee_roi": float(values[obj.box].sum() * jacobian / e0),
            "core_cv": float(values[obj.core].std() / core_mean),
            "target_pearson": target_pearson(values, target),
            "ee_denominator_full_frame": e0, "core_denominator_reference_mean": core_mean,
            "sample_area_ccd_px2": jacobian}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation-phase", type=Path, required=True)
    parser.add_argument("--observation-frame", type=Path, required=True)
    parser.add_argument("--reference-flat", type=Path,
                        help="同曝光现场平场全帧；观测相位为常相位时可省略，直接使用该观测帧")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "data/slm_models/22030108/latest/frozen_parameters.json")
    parser.add_argument("--target", type=Path, help="可选 CCD 全帧目标 npy，禁止自动缩放")
    parser.add_argument("--shapes", nargs="+", default=["cross", "star"])
    parser.add_argument("--centre", nargs=2, type=float, default=[1654.8, 1107.1])
    parser.add_argument("--side", type=float, default=600.0)
    parser.add_argument("--gate-radius", type=float, default=487.0)
    parser.add_argument("--psf-sigma", nargs=2, type=float, default=[16 / 2.35482, 14 / 2.35482])
    parser.add_argument("--observation-exposure-ms", type=float, required=True,
                        help="观测帧曝光；新版冻结参数含 bias_counts 项，前向必须带曝光")
    parser.add_argument("--capture-exposure-ms", type=float, default=None,
                        help="上板采集估计曝光；缺省与观测同曝光（仅影响模型空间预测，不改盘）")
    parser.add_argument("--grid-size", type=int, default=None,
                        help="覆盖检查点控制网格；600 px 目标需 >=384（默认沿用检查点）")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--invert-steps", type=int, default=220)
    parser.add_argument("--transfer-steps", type=int, default=60)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.side < 600:
        raise ValueError("目标边长须 ≥600 CCD px")
    if args.invert_steps < 1 or args.transfer_steps < 1:
        raise ValueError("优化步数须为正")
    if args.out_dir.exists():
        raise FileExistsError("输出目录已存在，禁止覆盖")
    phase = np.load(args.observation_phase, allow_pickle=False)
    frame = np.load(args.observation_frame, allow_pickle=False)
    if (phase.shape != PANEL_SHAPE or not np.issubdtype(phase.dtype, np.floating)
            or not np.isfinite(phase).all()):
        raise ValueError("观测相位须为完整有限弧度盘")
    if args.reference_flat is None:
        if np.max(np.abs(np.angle(np.exp(1j * (phase - phase[0, 0]))))) > 1e-8:
            raise ValueError("非平相位观测须提供同曝光现场 --reference-flat，以冻结平场分母")
        args.reference_flat = args.observation_frame
    flat = np.load(args.reference_flat, allow_pickle=False)
    for array in (frame, flat):
        if array.shape != CCD_SHAPE or array.dtype != np.uint16:
            raise ValueError("CCD 输入须为原生 uint16 1944×2592 全帧")
    raw = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    base = FrozenDefocusParameters.from_dicts(raw, raw["ramp_matrix"], grid_size=args.grid_size or raw["grid_size"],
                                            fft_size=raw["fft_size"], pixel_samples=raw["pixel_samples"]).effective_parameters()
    xy = camera_window(tuple(args.centre), span_px=args.side + 200)
    fy, fx = np.unravel_index(int(np.argmax(flat)), flat.shape)
    geometry = geometry_report(xy, centre_xy=tuple(args.centre), side_px=args.side,
                               zero_xy=(float(fx), float(fy)))
    params, psf = _psf_aware_params(base, xy, tuple(args.psf_sigma))
    forward = inversion.build_forward(params, xy, args.gate_radius, args.device)
    forward.exposure_ms = float(args.observation_exposure_ms)
    observed_grid = panel_grid(np.asarray(phase, dtype=np.float64), int(params.grid_size))
    physical = inversion.physical_intensity(forward, observed_grid, float(params.gain), float(params.background))
    zero_xy = ((float(fx) - xy[0, 0, 0]) / 2, (float(fy) - xy[0, 0, 1]) / 2)
    nuisance, fit = inversion.fit_nuisance({"现场观测": physical}, {"现场观测": sampled(frame, xy)},
                                          zero_xy, args.device, psf_sigma_grid=(0.0,))
    if nuisance.exposure_gain <= 0:
        raise ValueError("现场观测拟合得到非正增益，停止输出")
    ramp = np.asarray(base.ramp_matrix, dtype=np.float64)
    delta = np.asarray(args.centre) - np.asarray(base.origin_xy)
    frequency = np.linalg.solve(ramp, delta)
    if not np.allclose(ramp @ frequency, delta):
        raise ValueError("CCD→SLM 斜坡换算未闭合")
    args.out_dir.mkdir(parents=True)
    np.save(args.out_dir / "camera_xy.npy", xy)
    files: dict[str, Any] = {}
    results: dict[str, Any] = {}
    for shape in args.shapes:
        target = target_at(xy, shape, tuple(args.centre), args.side)
        if args.target:
            full_target = np.load(args.target, allow_pickle=False)
            if full_target.shape != CCD_SHAPE or not np.isfinite(full_target).all() or full_target.min() < 0:
                raise ValueError("自定义目标须为有限非负 CCD 全帧，不做缩放")
            yy, xx = np.nonzero(full_target)
            if not len(xx) or min(np.ptp(xx), np.ptp(yy)) < 600:
                raise ValueError("自定义目标两个轴的支持跨度须 ≥600 CCD px")
            if np.any((xx - fx) ** 2 + (yy - fy) ** 2 <= 40 ** 2):
                raise ValueError("自定义目标与冻结零级盘重叠")
            if (xx.min() < xy[..., 0].min() or xx.max() > xy[..., 0].max()
                    or yy.min() < xy[..., 1].min() or yy.max() > xy[..., 1].max()):
                raise ValueError("自定义目标超出声明的 CCD 软件窗，禁止静默裁切")
            target = sampled(full_target, xy).astype(np.float32)
        transfer_forward = FrozenDefocusForward(base, xy, device=args.device)
        transfer_forward.exposure_ms = float(args.capture_exposure_ms or args.observation_exposure_ms)
        seed = np.asarray(gs_seed(transfer_forward, tuple(args.centre), args.side, shape), dtype=np.float64)
        transfer = _run_transfer(transfer_forward, target, tuple(args.centre), args.side, shape, args.transfer_steps)
        result = inversion.invert_phase(forward, params, target, seed, nuisance, zero_xy,
                                        args.device, steps=args.invert_steps)
        np.save(args.out_dir / f"target_{shape}.npy", target)
        np.savez_compressed(args.out_dir / f"{shape}_seed.npz", model_phase=seed, target=target)
        for label, grid in (("transfer", transfer), ("inverted", result["phase_model"])):
            panel = np.asarray(to_panel(grid), dtype=np.float64)
            pp = args.out_dir / f"{shape}_{label}_phase_rad.npy"
            gp = args.out_dir / f"{shape}_{label}_gray993.npy"
            np.save(pp, panel, allow_pickle=False)
            np.save(gp, gray993(panel), allow_pickle=False)
            load_plate(pp, gp)
            np.save(args.out_dir / f"{shape}_{label}_grid.npy", grid)
            np.savez_compressed(args.out_dir / f"{shape}_{label}.npz", model_phase=grid, panel_phase=panel, target=target)
            if label == "transfer":
                np.save(args.out_dir / f"{shape}_final_phase_rad.npy", panel)
            prediction = inversion.render_predicted(forward, params, grid, nuisance, zero_xy, args.device)
            results[f"{shape}_{label}"] = frozen_metrics(prediction, target, flat, xy)
        results[f"{shape}_trace"] = result["loss_trace"]
    for path in args.out_dir.glob("*.npy"):
        files[path.name] = file_record(path)
    manifest = {"geometry": geometry, "ramp_matrix": ramp.tolist(), "origin": list(base.origin_xy),
                "target_frequency_panel_cycles_per_pixel": frequency.tolist(),
                "nuisance": asdict(nuisance), "fit": fit, "psf": psf,
                "gate_radius_panel_px": args.gate_radius, "metrics_prediction_only": results,
                "reference_source": file_record(args.reference_flat),
                "denominator_sources": {"ee_roi": f"{args.reference_flat}:sum(float64(full_frame))",
                                        "core_cv": f"{args.reference_flat}:mean(bilinear_sample[ShapeObjective.core])"},
                "observation_phase": file_record(args.observation_phase),
                "observation_frame": file_record(args.observation_frame),
                "checkpoint": str(args.checkpoint), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "phase_projection": "可见控制单元圆周均值；面板外控制置零；单次观测不足以识别几何与光瞳",
                "gray_encoding": "wrap(phi,2pi) -> round(phi*993/(2pi)); uint16; direct display_data",
                "metrics_note": "模型预测；EE采样面积换算、CV现场平场核心均值分母；未证明机上收益",
                "invert_steps": args.invert_steps, "transfer_steps": args.transfer_steps, "files": files}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("已输出 {}，分母来源 {}", args.out_dir, manifest["denominator_sources"])
    return 0


if __name__ == "__main__":
    torch.set_num_threads(4)
    raise SystemExit(main())
