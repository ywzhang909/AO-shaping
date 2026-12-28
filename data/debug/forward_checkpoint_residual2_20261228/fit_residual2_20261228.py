"""用两张十字锚点帧联合标定离焦、PSF和校准前残差。"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from ao_shaping.algorithm.signal_processing.forward_residual_layers import (  # noqa: E402
    ZeroOrderLayer,
)
from scripts.slm.forward_model_validation_20261228 import (  # noqa: E402
    FROZEN_CAPTURE,
    PLATES_DIR,
    _build_forward,
    _diagnostics,
    _predict,
    _sample_window,
    apply_affine,
    fit_affine_nuisance,
    load_checkpoint,
    panel_grid,
)

SOURCE = OUT.parent / "forward_checkpoint_residual_20261228/frozen_parameters.json"
EXPOSURE = 1.2


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name: str, data: dict[str, Any]) -> Path:
    path = OUT / name
    path.write_bytes(
        (
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode()
    )
    return path


def fit_layer(
    base: np.ndarray, xy: np.ndarray, targets: np.ndarray, plane: bool
) -> tuple[ZeroOrderLayer, float]:
    """消去固定线性列，按两锚点互换时的预测误差优化高斯几何参数。"""
    columns = [base.ravel(), np.ones(base.size)]
    if plane:
        columns.extend(axis.ravel() - axis.mean() for axis in np.moveaxis(xy, -1, 0))
    fixed = np.column_stack(columns)
    q, _ = np.linalg.qr(fixed)
    projected = q @ (q.T @ targets)
    residual = targets - projected
    norms = np.linalg.norm(targets, axis=0)
    cross_error = projected[:, ::-1] - targets

    def gaussian(theta: np.ndarray) -> ZeroOrderLayer:
        cx, cy, sx, sy = map(float, theta)
        return ZeroOrderLayer(1.0, (cx, cy), (sx, sy), EXPOSURE)

    def score(theta: np.ndarray) -> float:
        spot = gaussian(theta).pattern(xy, EXPOSURE).ravel()
        orthogonal = spot - q @ (q.T @ spot)
        amplitudes = (orthogonal @ residual) / (orthogonal @ orthogonal)
        error = cross_error + orthogonal[:, None] * amplitudes[::-1]
        return float(np.mean(np.linalg.norm(error, axis=0) / norms))

    result = minimize(
        score,
        [1272.5, 1164, 4, 4],
        method="L-BFGS-B",
        bounds=[(1250, 1320), (1130, 1200), (1, 15), (1, 15)],
        options={"eps": 1e-5},
    )
    if not result.success:
        raise RuntimeError(result.message)
    layer = gaussian(result.x)
    design = np.column_stack((fixed, layer.pattern(xy, EXPOSURE).ravel()))
    coef = np.linalg.lstsq(design, targets.mean(axis=1), rcond=None)[0]
    if coef[0] <= 0 or coef[-1] < 0:
        raise ValueError("拟合得到非物理增益或零级幅值")
    # 验证驱动先叠加残差再做仿射校准，必须除去线性增益。
    gradient = tuple(map(float, coef[2:4] / coef[0])) if plane else (0.0, 0.0)
    return replace(
        layer,
        amplitude_counts=float(coef[-1] / coef[0]),
        gradient_counts_per_px=gradient,
    ), float(result.fun)


def main() -> None:
    torch.set_num_threads(4)
    logger.add(OUT / "fit.log", mode="w", level="INFO", format="{message}")
    params, _ = load_checkpoint(SOURCE)
    camera = PLATES_DIR / "camera_xy.npy"
    plate = PLATES_DIR / "cross_transfer_phase_rad.npy"
    xy = np.load(camera)
    phase = panel_grid(np.load(plate), params.grid_size)
    paths = [FROZEN_CAPTURE / f"cross_transfer_{i:03d}.npy" for i in range(2)]
    frames = [_sample_window(np.load(p), xy) for p in paths]
    targets = np.column_stack([f.ravel() for f in frames]).astype(np.float64)
    trials = []
    for focus, sigma in product(
        (0.026, 0.030, 0.034), ((7.0, 11.0), (8.0, 12.0), (9.0, 13.0))
    ):
        forward = _build_forward(
            "bench_gate_psf", replace(params, defocus_diopter=focus), xy, "cpu", sigma
        )
        base = _predict(forward, phase, EXPOSURE, "cpu")
        for plane in (False, True):
            layer, score = fit_layer(base, xy.astype(np.float64), targets, plane)
            raw = base + layer.pattern(xy, EXPOSURE)
            nuisance = fit_affine_nuisance(raw, frames)
            pred = apply_affine(raw, nuisance)
            trials.append(
                dict(
                    defocus_diopter=focus,
                    blaze_sigma_actual_ccd_px=sigma,
                    zero_order=asdict(layer),
                    loo_relative_l2=score,
                    nuisance=nuisance,
                    residuals={
                        p.stem: _diagnostics(pred, f)
                        for p, f in zip(paths, frames, strict=True)
                    },
                )
            )
            logger.info(
                "D={} sigma={} gradient={} LOO={:.7f}", focus, sigma, plane, score
            )
    winner = min(trials, key=lambda item: item["loo_relative_l2"])
    checkpoint = json.loads(SOURCE.read_text(encoding="utf8"))
    checkpoint.pop("residual_layers", None)  # 旧检查点的重复字段含上轮增益和幅值。
    checkpoint.update(
        {
            key: winner[key]
            for key in ("defocus_diopter", "blaze_sigma_actual_ccd_px", "zero_order")
        }
    )
    path = save("frozen_parameters.json", checkpoint)
    save(
        "fit_meta.json",
        dict(
            sha256=digest(path),
            grid_size=params.grid_size,
            origin=params.origin_xy,
            inputs={
                str(p.relative_to(ROOT).as_posix()): digest(p)
                for p in [SOURCE, camera, plate, *paths]
            },
            fit_frames=[p.stem for p in paths],
            holdout_used_for_selection=True,
            leakage="探索阶段查看过留出帧和候选模型结果，存在间接选型泄露。最终数值搜索仅用两张锚点。",
            winner=winner,
            trials=trials,
        ),
    )
    logger.info("sha256={} LOO={}", digest(path), winner["loo_relative_l2"])


if __name__ == "__main__":
    main()
