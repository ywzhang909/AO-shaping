#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""固定参数离线反演入口（2026-12-28）。

本入口只做离线计算：不打开、不枚举任何 SLM/相机设备，只读冻结检查点与
``validation/validation.json``，并把结果写在本目录内。

冻结来源
--------
* 检查点：``data/debug/forward_checkpoint_residual2_20261228/frozen_parameters.json``
  （SHA256 必须为 :data:`EXPECTED_CHECKPOINT_SHA256`）。
* 仿射校准：``validation/validation.json`` 中
  ``variants.bench_gate_psf.nuisance_affine`` 的精确系数。
* 前向链：与 ``scripts/slm/forward_model_validation_20261228.py`` 的
  ``bench_gate_psf`` 变体一致（PSF-aware 参数 + 相位/幅值双门控 + 零级层 +
  仿射）。复用 ``FrozenDefocusForward.predict``，不新增 FFT。

子命令
------
``verify``      复算 bench_gate_psf 对 cross/star 冻结相位盘的预测，与
                ``validation.json`` 中参考指标比对（只读，不拟合）。
``gradcheck``   合成输入上的 autograd 与中心有限差分梯度对照。
``synthetic``   合成输入冒烟：输出有限、梯度有限非零、短程优化损失下降。
``invert``      为未见目标（``rectangle``、``annular``、``pentagon``）按几何
                契约生成目标盘并运行固定预算离线反演，写出相位盘与清单。
``all``         依次执行以上全部步骤。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _rel in ("", "src"):
    _path = str(ROOT / _rel)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (  # noqa: E402
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.algorithm.signal_processing.forward_residual_layers import (  # noqa: E402
    ZeroOrderLayer,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (  # noqa: E402
    assert_target_within_fft_window,
    target_at,
)
from ao_shaping.tools.slm.transfer.capture import to_panel  # noqa: E402
from scripts.slm.forward_model_validation_20261228 import (  # noqa: E402
    DEFAULT_GATE_RADIUS,
    PUPIL_CENTRE,
    _build_forward,
    load_checkpoint,
    sampled_metrics,
)
from scripts.slm.mil_transfer_frozen_gate_20261222 import (  # noqa: E402
    FROZEN_ANALYSIS_JSON,
    FROZEN_CONFIG_JSON,
    PLATES_DIR,
    _sha256_array,
    load_frozen_baseline,
)
from scripts.slm.target_phase_offzero_geometry_20261211 import camera_window  # noqa: E402
from scripts.slm.target_phase_predict_20261211 import (  # noqa: E402
    gray993,
    load_plate,
    panel_grid,
)

CHECKPOINT = ROOT / "data/debug/forward_checkpoint_residual2_20261228/frozen_parameters.json"
VALIDATION_JSON = (
    ROOT / "data/debug/forward_checkpoint_residual2_20261228/validation/validation.json"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "abc78c52a1dc585d972af43b08deff915befabbdc02f1dbda234db6facf9ed4f"
)
EXPECTED_AFFINE = {"scale": 17.698634721479756, "offset": -69.10855440912674}
EXPECTED_PSF_SIGMA = (8.0, 12.0)
EXPECTED_GATE_CENTRE = (1050.0, 712.5)
EXPECTED_GATE_RADIUS = 487.0
EXPECTED_GRID_SIZE = 384
EXPECTED_FFT_SIZE = 1024
EXPOSURE_MS = 1.2
PANEL_SHAPE = (1200, 1920)
GRAY_SCALE = 993
TARGET_CENTRE = (1654.8, 1107.1)
TARGET_SIDE_PX = 600.0
WINDOW_SPAN_PX = 800.0
WINDOW_STRIDE_PX = 2.0
FULL_CCD_SHAPE_HW = (1944, 2592)
PIXEL_SIZE_UM = 2.2
LEGACY_ZERO_ORDER_RADIUS_PX = 40.0
INVERSION_STEPS = 200
INVERSION_LR = 0.05

#: 相对拟合（square/triangle/circle）与留出/探索（cross/star）均未见的目标。
TARGET_SPECS: dict[str, dict[str, Any]] = {
    "rectangle": {
        "shape": "rectangle",
        "side_px": 600.0,
        "aspect_ratio": 1.1,
        "target_centre_xy": list(TARGET_CENTRE),
        "shape_params": {"aspect_ratio": 1.1},
        "note": (
            "矩形短边 600 px、长边 660 px（target_at 的 aspect_ratio=1.1）；"
            "声明包围盒 x∈[1324.8,1984.8], y∈[807.1,1407.1]。"
        ),
    },
    "annular": {
        "shape": "annular",
        "side_px": 600.0,
        "target_centre_xy": list(TARGET_CENTRE),
        "shape_params": {"inner_radius": 180.0, "outer_radius": 300.0},
        "note": (
            "create_target_shape('annular', inner_radius=180, outer_radius=300) "
            "显式几何参数（文档 API，栅格 1 px = 1 CCD px），外径 600 px、内径 360 px；"
            "默认 target_at('annular', side=600) 外径仅 306 px，不满足≥600 px，"
            "已按契约阻断默认调用而非缩放既有相位盘。"
        ),
    },
    "pentagon": {
        "shape": "pentagon",
        "side_px": 664.0,
        "target_centre_xy": list(TARGET_CENTRE),
        "shape_params": {},
        "note": (
            "正五边形（尖角朝上，外接圆半径=side/2，target_at 文档 API）。"
            "side=600 时实测 ink 仅 570×544 px（<600），故取显式几何参数 side=664，"
            "实测 ink 630×602 px、面积 65557 采样单元；声明包围盒 "
            "x∈[1322.8,1986.8], y∈[775.1,1439.1]，与冻结零级中心 "
            "(1272.899,1164.053) 的 40 px 圆盘间隙 9.9 px（>0）。"
            "不对既有相位盘做缩放，仅调整目标几何尺寸参数。"
        ),
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"不可序列化类型: {type(value)!r}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def load_frozen_affine(path: Path = VALIDATION_JSON) -> dict[str, float]:
    """读取并精确校验 bench_gate_psf 的冻结仿射系数。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    affine = payload["variants"]["bench_gate_psf"]["nuisance_affine"]
    scale = float(affine["scale"])
    offset = float(affine["offset"])
    if scale != EXPECTED_AFFINE["scale"] or offset != EXPECTED_AFFINE["offset"]:
        raise RuntimeError(
            f"冻结仿射系数漂移：读到 scale={scale}, offset={offset}，"
            f"期望 {EXPECTED_AFFINE}"
        )
    return {"scale": scale, "offset": offset}


def frozen_checkpoint() -> tuple[FrozenDefocusParameters, dict[str, Any], dict[str, Any]]:
    """校验检查点哈希并返回（有效参数、原始 JSON、SHA256）。"""
    digest = _sha256_file(CHECKPOINT)
    if digest != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"冻结检查点 SHA256 不匹配：{digest} != {EXPECTED_CHECKPOINT_SHA256}"
        )
    raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    params, meta = load_checkpoint(CHECKPOINT)
    if int(params.grid_size) != EXPECTED_GRID_SIZE or int(params.fft_size) != EXPECTED_FFT_SIZE:
        raise RuntimeError(
            f"冻结控制网格/FFT 尺寸漂移：grid={params.grid_size}, fft={params.fft_size}"
        )
    if tuple(params.blaze_sigma_actual_ccd_px) != EXPECTED_PSF_SIGMA:
        raise RuntimeError(f"冻结 PSF sigma 漂移：{params.blaze_sigma_actual_ccd_px}")
    if raw.get("blaze_sigma_actual_ccd_px") is None:
        raise RuntimeError("冻结检查点缺少 blaze_sigma_actual_ccd_px")
    return params, raw, meta


def load_camera_xy() -> np.ndarray:
    """冻结相机采样窗；与既有 camera_xy.npy 逐点一致才复用。"""
    xy = camera_window(TARGET_CENTRE, span_px=WINDOW_SPAN_PX, stride_px=WINDOW_STRIDE_PX)
    stored_path = PLATES_DIR / "camera_xy.npy"
    if not stored_path.is_file():
        raise RuntimeError(f"缺少冻结采样窗文件：{stored_path}")
    stored = np.asarray(np.load(stored_path), dtype=np.float64)
    if xy.shape != stored.shape or not np.array_equal(xy, stored):
        raise RuntimeError("camera_window() 与既有 camera_xy.npy 不一致，拒绝复用")
    return xy


def build_chain(
    device: str,
) -> tuple[FrozenDefocusForward, ZeroOrderLayer, np.ndarray, dict[str, Any], dict[str, float]]:
    """构建冻结 bench_gate_psf 前向链：双门控 + PSF + 零级 + 仿射。"""
    params, raw, meta = frozen_checkpoint()
    affine = load_frozen_affine()
    xy = load_camera_xy()
    if (
        tuple(PUPIL_CENTRE) != EXPECTED_GATE_CENTRE
        or float(DEFAULT_GATE_RADIUS) != EXPECTED_GATE_RADIUS
    ):
        raise RuntimeError(
            f"双门控常量与冻结不一致：centre={PUPIL_CENTRE}, radius={DEFAULT_GATE_RADIUS}"
        )
    forward = _build_forward(
        "bench_gate_psf", params, xy, device, sigma=EXPECTED_PSF_SIGMA
    )
    zero = ZeroOrderLayer(**raw["zero_order"])
    return forward, zero, xy, meta, affine


def predict_calibrated(
    forward: FrozenDefocusForward,
    zero: ZeroOrderLayer,
    affine: dict[str, float],
    phase_grid: Any,
    xy: np.ndarray,
    *,
    exposure_ms: float = EXPOSURE_MS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """冻结前向：控制网格 -> 原始预测 + 零级 -> 仿射校准（对 phase 可微）。"""
    if exposure_ms != EXPOSURE_MS:
        raise ValueError(f"零级层只适用于冻结曝光 {EXPOSURE_MS} ms，收到 {exposure_ms}")
    if isinstance(phase_grid, np.ndarray):
        phase = torch.as_tensor(phase_grid, dtype=torch.float32, device=forward.device)
    else:
        phase = phase_grid.to(dtype=torch.float32)
    if phase.ndim == 2:
        phase = phase[None]
    out = forward.predict(phase, exposure_ms=exposure_ms)
    if out.ndim == 3:
        out = out[0]
    zero_pattern = zero.pattern(xy, exposure_ms)
    zero_t = torch.as_tensor(zero_pattern, dtype=out.dtype, device=out.device)
    raw = out + zero_t
    cal = raw * float(affine["scale"]) + float(affine["offset"])
    return cal, raw


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / denom) if denom > 0 else 0.0


def target_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """诊断指标（不构成冻结三指标判定）。"""
    mask = np.asarray(target, dtype=np.float64) > 0.5
    arr = np.asarray(pred, dtype=np.float64)
    total = float(arr.sum())
    core = arr[mask]
    mean_core = float(core.mean()) if core.size else 0.0
    return {
        "target_pearson": _pearson(arr, mask.astype(np.float64)),
        "ee_roi": float(core.sum() / total) if total > 0 else 0.0,
        "core_cv": float(core.std() / mean_core) if mean_core > 1e-12 else 0.0,
        "window_peak": float(arr.max()),
        "window_mean": float(arr.mean()),
        "total": total,
        "target_cells": int(mask.sum()),
    }


def inversion_loss(cal: torch.Tensor, target_t: torch.Tensor) -> torch.Tensor:
    """固定形状损失：归一化 L2 + Pearson 形状项（均在相机采样窗上）。"""
    p = cal.clamp_min(0.0)
    p_norm = p / (p.sum() + 1e-12)
    t_norm = target_t / (target_t.sum() + 1e-12)
    l2 = ((p_norm - t_norm) ** 2).sum() * target_t.numel()
    pz = p - p.mean()
    tz = target_t - target_t.mean()
    denom = torch.sqrt((pz * pz).sum() * (tz * tz).sum()) + 1e-12
    pear = (pz * tz).sum() / denom
    return (1.0 - pear) + l2


def _visible_rows_for(grid_size: int) -> int:
    pitch = PANEL_SHAPE[1] // grid_size
    if PANEL_SHAPE[1] % grid_size or PANEL_SHAPE[0] % pitch:
        raise ValueError("控制网格不能整除面板尺寸")
    return PANEL_SHAPE[0] // pitch


def invert_control_grid(
    forward: FrozenDefocusForward,
    zero: ZeroOrderLayer,
    affine: dict[str, float],
    xy: np.ndarray,
    target: np.ndarray,
    *,
    steps: int = INVERSION_STEPS,
    lr: float = INVERSION_LR,
    init: np.ndarray | None = None,
    log_every: int = 20,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """固定参数离线反演：Adam 优化可见控制行的相位，不可见行恒零。"""
    grid_size = int(forward.params.grid_size)
    visible = _visible_rows_for(grid_size)
    if init is None:
        theta0 = np.zeros((visible, grid_size), dtype=np.float32)
    else:
        theta0 = np.asarray(init, dtype=np.float32)
        if theta0.shape != (visible, grid_size):
            raise ValueError(f"初始相位形状应为 {(visible, grid_size)}，收到 {theta0.shape}")
    theta = torch.tensor(
        theta0, dtype=torch.float32, device=forward.device, requires_grad=True
    )
    target_t = torch.as_tensor(
        np.asarray(target, dtype=np.float32), device=forward.device
    )
    optimizer = torch.optim.Adam([theta], lr=float(lr))
    history: list[dict[str, float]] = []
    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        grid = torch.zeros(
            (grid_size, grid_size), dtype=torch.float32, device=forward.device
        )
        grid = torch.cat([theta, grid[visible:]], dim=0)
        cal, _ = predict_calibrated(forward, zero, affine, grid, xy)
        loss = inversion_loss(cal, target_t)
        loss.backward()
        grad = theta.grad
        if grad is None or not bool(torch.isfinite(grad).all()):
            raise FloatingPointError(f"第 {step} 步梯度非有限")
        if step == 0 or step == int(steps) - 1 or (step + 1) % log_every == 0:
            history.append(
                {"step": int(step + 1), "loss": float(loss.detach().cpu())}
            )
        optimizer.step()
    theta_np = theta.detach().cpu().numpy().astype(np.float64)
    if theta_np.shape != (visible, grid_size):
        raise RuntimeError(f"反演输出形状异常：{theta_np.shape}")
    result = np.zeros((grid_size, grid_size), dtype=np.float64)
    result[:visible] = theta_np
    return result, history


def sample_target_mask(
    xy: np.ndarray,
    spec: dict[str, Any],
) -> np.ndarray:
    """按冻结采样窗生成目标掩膜。

    ``rectangle`` 与 ``pentagon`` 直接走 ``target_at``；``annular`` 使用
    ``create_target_shape`` 的显式 ``inner_radius/outer_radius``（文档 API），
    采样映射与 ``target_at`` 相同（栅格 1 px = 1 CCD px），不使用任何缩放。
    """
    shape = str(spec["shape"])
    centre = tuple(float(v) for v in spec["target_centre_xy"])
    side = float(spec["side_px"])
    params = dict(spec.get("shape_params", {}))
    if shape == "rectangle":
        return np.asarray(
            target_at(xy, shape, centre, side, aspect_ratio=float(params["aspect_ratio"])),
            dtype=np.float32,
        )
    if shape == "pentagon":
        return np.asarray(target_at(xy, shape, centre, side), dtype=np.float32)
    if shape != "annular":
        raise ValueError(f"未登记目标形状：{shape}")
    from scipy.ndimage import map_coordinates

    from ao_shaping.utils.image.target.patterns import create_target_shape

    extent = side
    size = max(512, 2 * int(np.ceil((extent + 8) / 2)))
    middle = size / 2.0
    raster = create_target_shape(
        shape,
        (size, size),
        side=side,
        radius_ratio=side / size,
        center=(middle, middle),
        inner_radius=float(params["inner_radius"]),
        outer_radius=float(params["outer_radius"]),
    )
    sampled = map_coordinates(
        raster,
        [xy[..., 1] - centre[1] + middle, xy[..., 0] - centre[0] + middle],
        order=1,
        mode="constant",
        cval=0.0,
    )
    return np.asarray(sampled, dtype=np.float32)


def geometry_report(
    xy: np.ndarray,
    target: np.ndarray,
    spec: dict[str, Any],
    zero: ZeroOrderLayer,
    forward: FrozenDefocusForward,
) -> dict[str, Any]:
    """检查目标是否满足冻结采样窗/全画幅/尺度/零级避让/FFT 窗口契约。"""
    shape = str(spec["shape"])
    cx, cy = (float(v) for v in spec["target_centre_xy"])
    side = float(spec["side_px"])
    aspect_ratio = float(spec.get("aspect_ratio", 1.0)) if shape == "rectangle" else 1.0
    extent_x = side * aspect_ratio
    extent_y = side
    box = {
        "x_min": cx - extent_x / 2.0,
        "x_max": cx + extent_x / 2.0,
        "y_min": cy - extent_y / 2.0,
        "y_max": cy + extent_y / 2.0,
    }
    win_x_min = float(xy[..., 0].min())
    win_x_max = float(xy[..., 0].max())
    win_y_min = float(xy[..., 1].min())
    win_y_max = float(xy[..., 1].max())
    window = {"x_min": win_x_min, "x_max": win_x_max, "y_min": win_y_min, "y_max": win_y_max}
    mask = np.asarray(target) > 0.5
    if not bool(mask.any()):
        raise RuntimeError("目标掩膜为空")
    yy, xx = np.nonzero(mask)
    ink_x = xy[..., 0][yy, xx]
    ink_y = xy[..., 1][yy, xx]
    ink = {
        "x_min": float(ink_x.min()),
        "x_max": float(ink_x.max()),
        "y_min": float(ink_y.min()),
        "y_max": float(ink_y.max()),
    }
    ink["width_px"] = ink["x_max"] - ink["x_min"] + WINDOW_STRIDE_PX
    ink["height_px"] = ink["y_max"] - ink["y_min"] + WINDOW_STRIDE_PX

    zero_cx, zero_cy = (float(v) for v in zero.center_xy_ccd)
    dx = max(box["x_min"] - zero_cx, 0.0, zero_cx - box["x_max"])
    dy = max(box["y_min"] - zero_cy, 0.0, zero_cy - box["y_max"])
    centre_distance = float(np.hypot(dx, dy))
    clearance = centre_distance - LEGACY_ZERO_ORDER_RADIUS_PX
    zero_in_box = float(zero.pattern(xy, EXPOSURE_MS)[mask].max())

    legacy_cfg = json.loads(FROZEN_CONFIG_JSON.read_text(encoding="utf-8"))
    legacy_geom = legacy_cfg["geometry"]
    legacy_zero = [float(v) for v in legacy_geom["zero_order_centre_xy"]]

    fft_ok = True
    fft_error = None
    try:
        assert_target_within_fft_window(forward, (cx, cy), side, shape, aspect_ratio=aspect_ratio)
    except Exception as exc:  # 明确阻断，不缩放目标
        fft_ok = False
        fft_error = f"{type(exc).__name__}: {exc}"

    checks = {
        "target_side_ge_600_px": bool(side >= TARGET_SIDE_PX),
        "declared_extent_ge_600_px": bool(extent_x >= 600.0 and extent_y >= 600.0),
        "ink_extent_ge_600_px": bool(ink["width_px"] >= 600.0 and ink["height_px"] >= 600.0),
        "target_box_inside_window": bool(
            box["x_min"] >= win_x_min
            and box["x_max"] <= win_x_max
            and box["y_min"] >= win_y_min
            and box["y_max"] <= win_y_max
        ),
        "ink_inside_window": bool(
            ink["x_min"] >= win_x_min
            and ink["x_max"] <= win_x_max
            and ink["y_min"] >= win_y_min
            and ink["y_max"] <= win_y_max
        ),
        "window_inside_full_ccd": bool(
            win_x_min >= 0.0
            and win_x_max <= FULL_CCD_SHAPE_HW[1] - 1
            and win_y_min >= 0.0
            and win_y_max <= FULL_CCD_SHAPE_HW[0] - 1
        ),
        "target_box_inside_full_ccd": bool(
            box["x_min"] >= 0.0
            and box["x_max"] <= FULL_CCD_SHAPE_HW[1] - 1
            and box["y_min"] >= 0.0
            and box["y_max"] <= FULL_CCD_SHAPE_HW[0] - 1
        ),
        "zero_order_disc_clearance_px": bool(clearance > 0.0),
        "target_inside_fft_window": bool(fft_ok),
    }
    report = {
        "shape": shape,
        "target_side_px": side,
        "declared_box_ccd_px": box,
        "declared_extent_px": {"width": extent_x, "height": extent_y},
        "ink_bbox_ccd_px": ink,
        "ink_area_cells": int(mask.sum()),
        "window_bounds_ccd_px": window,
        "window_shape_hw": list(xy.shape[:2]),
        "window_span_px": WINDOW_SPAN_PX,
        "window_stride_px": WINDOW_STRIDE_PX,
        "full_ccd_shape_hw": list(FULL_CCD_SHAPE_HW),
        "zero_order_frozen_centre_xy": [zero_cx, zero_cy],
        "zero_order_legacy_centre_xy": legacy_zero,
        "zero_order_radius_px": LEGACY_ZERO_ORDER_RADIUS_PX,
        "zero_centre_to_target_box_distance_px": centre_distance,
        "target_box_to_zero_disc_clearance_px": clearance,
        "zero_order_max_in_target_box_counts": zero_in_box,
        "fft_window_error": fft_error,
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
    }
    return report


def mode_verify(device: str, out_dir: Path) -> dict[str, Any]:
    """复算 bench_gate_psf 对冻结 cross/star 相位盘的预测并对照 validation.json。

    指标口径直接复用 ``scripts/slm/forward_model_validation_20261228.py`` 的
    :func:`sampled_metrics` 与冻结分母，逐项对照 8 个参考字段。
    """
    forward, zero, xy, meta, affine = build_chain(device)
    validation = json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))
    variant = validation["variants"]["bench_gate_psf"]
    vmeta = variant["meta"]
    frames = variant["frames"]
    analysis = json.loads(FROZEN_ANALYSIS_JSON.read_text(encoding="utf-8"))
    frozen = analysis["frozen_denominators"]
    ckpt_raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    meta_checks = {
        "gate_radius_px_matches": float(vmeta["gate_radius_px"]) == EXPECTED_GATE_RADIUS,
        "psf_sigma_matches": list(map(float, vmeta["psf_sigma_ccd_px"]))
        == list(EXPECTED_PSF_SIGMA),
        "zero_order_matches_checkpoint": all(
            np.allclose(
                np.asarray(vmeta["zero_order"][key], dtype=np.float64),
                np.asarray(ckpt_raw["zero_order"][key], dtype=np.float64),
                rtol=0.0,
                atol=1e-12,
            )
            for key in ("amplitude_counts", "center_xy_ccd", "sigma_ccd_px",
                        "exposure_ms", "gradient_counts_per_px")
        ),
    }
    result: dict[str, Any] = {
        "schema": "forward_inverse_ready/verify/1",
        "created_utc": _utc_now(),
        "device": str(device),
        "device_touched": False,
        "checkpoint_sha256": meta["sha256"],
        "checkpoint_matches_frozen_sha": meta["sha256"] == EXPECTED_CHECKPOINT_SHA256,
        "affine": affine,
        "psf_sigma_ccd_px": list(EXPECTED_PSF_SIGMA),
        "gate": {"centre_xy_px": list(EXPECTED_GATE_CENTRE), "radius_px": EXPECTED_GATE_RADIUS},
        "exposure_ms": EXPOSURE_MS,
        "validation_meta_checks": meta_checks,
        "metric_source": "scripts/slm/forward_model_validation_20261228.py:sampled_metrics",
        "tol": 1e-3,
        "shapes": {},
    }
    for shape in ("cross", "star"):
        baseline = load_frozen_baseline(shape)
        plate = np.load(PLATES_DIR / f"{shape}_transfer_phase_rad.npy")
        grid = panel_grid(np.asarray(plate, dtype=np.float64), EXPECTED_GRID_SIZE)
        cal_t, raw_t = predict_calibrated(forward, zero, affine, grid, xy)
        cal = cal_t.detach().cpu().numpy().astype(np.float64)
        raw = raw_t.detach().cpu().numpy().astype(np.float64)
        ref_row = next(row for row in frames if row["shape"] == shape)
        ref_raw = ref_row["predicted_metrics_raw"]
        ref_cal = ref_row["predicted_metrics_calibrated"]
        ours_raw = sampled_metrics(raw, baseline.objective, frozen, shape)
        ours_cal = sampled_metrics(cal, baseline.objective, frozen, shape)
        comparisons: dict[str, dict[str, float]] = {}
        for label, ours, ref in (("raw", ours_raw, ref_raw), ("cal", ours_cal, ref_cal)):
            for key in ref:
                ref_value = float(ref[key])
                ours_value = float(ours[key])
                comparisons[f"{label}_{key}"] = {
                    "ours": ours_value,
                    "ref": ref_value,
                    "abs_error": abs(ours_value - ref_value),
                    "rel_error": abs(ours_value - ref_value)
                    / max(abs(ref_value), 1e-12),
                }
        max_rel = max(item["rel_error"] for item in comparisons.values())
        result["shapes"][shape] = {
            "plate_path": str(PLATES_DIR / f"{shape}_transfer_phase_rad.npy"),
            "plate_sha256": _sha256_file(PLATES_DIR / f"{shape}_transfer_phase_rad.npy"),
            "grid_sha256": _sha256_array(grid),
            "visible_rows": _visible_rows_for(EXPECTED_GRID_SIZE),
            "zero_rows": EXPECTED_GRID_SIZE - _visible_rows_for(EXPECTED_GRID_SIZE),
            "comparisons": comparisons,
            "max_rel_error": max_rel,
            "within_tolerance_1e-3": bool(max_rel <= 1e-3),
            "ours_raw_metrics": ours_raw,
            "ours_cal_metrics": ours_cal,
        }
    result["all_meta_checks_pass"] = bool(all(meta_checks.values()))
    result["all_within_tolerance"] = bool(
        all(v["within_tolerance_1e-3"] for v in result["shapes"].values())
    )
    result["pass"] = bool(
        result["checkpoint_matches_frozen_sha"]
        and result["all_meta_checks_pass"]
        and result["all_within_tolerance"]
    )
    _write_json(out_dir / "evidence" / "forward_reproduction.json", result)
    return result


def _loss_tensor(
    forward: FrozenDefocusForward,
    zero: ZeroOrderLayer,
    affine: dict[str, float],
    xy: np.ndarray,
    theta: torch.Tensor,
    target_t: torch.Tensor,
    visible: int,
) -> torch.Tensor:
    grid_size = int(forward.params.grid_size)
    zeros = torch.zeros((grid_size - visible, grid_size), dtype=torch.float32, device=theta.device)
    grid = torch.cat([theta, zeros], dim=0)
    cal, _ = predict_calibrated(forward, zero, affine, grid, xy)
    return inversion_loss(cal, target_t)


def _synthetic_setup(
    forward: FrozenDefocusForward,
    zero: ZeroOrderLayer,
    affine: dict[str, float],
    xy: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, int]:
    """合成输入：合成目标（square side=600）+ 固定种子随机初相位。"""
    target = np.asarray(
        target_at(xy, "square", TARGET_CENTRE, TARGET_SIDE_PX), dtype=np.float32
    )
    grid_size = int(forward.params.grid_size)
    visible = _visible_rows_for(grid_size)
    rng = np.random.default_rng(20261228)
    theta0 = rng.normal(0.0, 0.25, size=(visible, grid_size)).astype(np.float32)
    theta = torch.tensor(theta0, dtype=torch.float32, device=device, requires_grad=True)
    target_t = torch.as_tensor(target, device=device)
    return target, theta0, target_t, visible


def mode_gradcheck(device: str, out_dir: Path) -> dict[str, Any]:
    forward, zero, xy, meta, affine = build_chain(device)
    target, theta0, target_t, visible = _synthetic_setup(forward, zero, affine, xy, device)
    target_np = target.cpu().numpy() if torch.is_tensor(target) else np.asarray(target)
    theta = torch.tensor(theta0, dtype=torch.float32, device=device, requires_grad=True)
    loss = _loss_tensor(forward, zero, affine, xy, theta, target_t, visible)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("合成输入损失非有限")
    loss.backward()
    grad = theta.grad
    if grad is None:
        raise RuntimeError("反向传播未产生梯度")
    grad_np = grad.detach().cpu().numpy().astype(np.float64)
    grad_finite = bool(np.isfinite(grad_np).all())
    grad_norm = float(np.linalg.norm(grad_np))

    # 前向为 float32：步长须保证中心差分的损失变化高于 float32 分辨率。
    # 方向从梯度子空间构造（全局梯度 / 前 10% 幅值 / 其余 90% / 随机前 20%），
    # 覆盖不同坐标子集，避免随机方向与梯度近乎正交导致差分被量化吞掉。
    eps = 2e-2
    abs_grad = np.abs(grad_np).ravel()
    threshold_top10 = float(np.quantile(abs_grad, 0.9))
    threshold_top20 = float(np.quantile(abs_grad, 0.8))
    rng = np.random.default_rng(20261228)
    directions: list[tuple[str, np.ndarray]] = [
        ("full_gradient", grad_np / grad_norm),
        (
            "top_decile_gradient",
            np.where(np.abs(grad_np) >= threshold_top10, grad_np, 0.0),
        ),
        (
            "tail_ninety_gradient",
            np.where(np.abs(grad_np) < threshold_top10, grad_np, 0.0),
        ),
        (
            "random_mask_top_fifth",
            np.where(
                np.abs(grad_np) >= threshold_top20,
                rng.normal(size=grad_np.shape),
                0.0,
            ),
        ),
    ]
    directional = []
    for k, (name, raw_direction) in enumerate(directions):
        norm = float(np.linalg.norm(raw_direction))
        if norm <= 0.0:
            raise RuntimeError(f"方向 {name} 退化为零")
        direction = (raw_direction / norm).astype(np.float32)
        dir_t = torch.as_tensor(direction, device=device)
        with torch.no_grad():
            lp = _loss_tensor(
                forward, zero, affine, xy,
                torch.as_tensor(theta0 + eps * direction, device=device),
                target_t, visible,
            )
            lm = _loss_tensor(
                forward, zero, affine, xy,
                torch.as_tensor(theta0 - eps * direction, device=device),
                target_t, visible,
            )
        fd = float((lp - lm) / (2.0 * eps))
        auto = float((grad * dir_t).sum().detach().cpu())
        rel = abs(fd - auto) / max(abs(auto), abs(fd), 1e-12)
        directional.append(
            {
                "k": k,
                "name": name,
                "autograd": auto,
                "finite_diff": fd,
                "abs_error": abs(fd - auto),
                "rel_error": rel,
            }
        )

    # 逐元素抽检 4 个梯度幅值最大的位置
    flat_idx = np.argsort(np.abs(grad_np).ravel())[-4:]
    elements = []
    for idx in flat_idx:
        r, c = divmod(int(idx), theta0.shape[1])
        with torch.no_grad():
            lp = _loss_tensor(
                forward, zero, affine, xy,
                torch.as_tensor(theta0 + _onehot(theta0.shape, r, c, eps), device=device),
                target_t, visible,
            )
            lm = _loss_tensor(
                forward, zero, affine, xy,
                torch.as_tensor(theta0 - _onehot(theta0.shape, r, c, eps), device=device),
                target_t, visible,
            )
        fd = float((lp - lm) / (2.0 * eps))
        auto = float(grad_np[r, c])
        elements.append(
            {
                "row": r,
                "col": c,
                "autograd": auto,
                "finite_diff": fd,
                "abs_error": abs(fd - auto),
                "rel_error": abs(fd - auto) / max(abs(auto), abs(fd), 1e-12),
            }
        )
    result = {
        "schema": "forward_inverse_ready/gradcheck/1",
        "created_utc": _utc_now(),
        "device": str(device),
        "device_touched": False,
        "checkpoint_sha256": meta["sha256"],
        "affine": affine,
        "synthetic_input": {
            "target_shape": "square",
            "target_side_px": TARGET_SIDE_PX,
            "target_cells": int(target_np.sum()),
            "theta_shape": list(theta0.shape),
            "theta_seed": 20261228,
            "theta_std": float(theta0.std()),
        },
        "loss": float(loss.detach().cpu()),
        "grad_finite": grad_finite,
        "grad_nonzero": bool(grad_norm > 0.0),
        "grad_l2_norm": grad_norm,
        "grad_max_abs": float(np.abs(grad_np).max()),
        "directional_step": eps,
        "directional_checks": directional,
        "directional_max_rel_error": float(max(d["rel_error"] for d in directional)),
        "element_checks": elements,
        "element_max_rel_error": float(max(d["rel_error"] for d in elements)),
        "pass": bool(
            grad_finite
            and grad_norm > 0.0
            and all(d["rel_error"] < 5e-2 for d in directional)
            and all(d["rel_error"] < 5e-2 for d in elements)
        ),
    }
    _write_json(out_dir / "evidence" / "gradient_check.json", result)
    return result


def _onehot(shape: tuple[int, int], r: int, c: int, value: float) -> np.ndarray:
    arr = np.zeros(shape, dtype=np.float32)
    arr[r, c] = value
    return arr


def mode_synthetic(device: str, out_dir: Path) -> dict[str, Any]:
    """合成输入冒烟：固定预算 25 步优化，检查有限性与损失下降。"""
    forward, zero, xy, meta, affine = build_chain(device)
    target, theta0, target_t, visible = _synthetic_setup(forward, zero, affine, xy, device)
    target_np = target.cpu().numpy() if torch.is_tensor(target) else np.asarray(target)
    steps = 25
    theta = torch.tensor(theta0, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=INVERSION_LR)
    losses: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = _loss_tensor(forward, zero, affine, xy, theta, target_t, visible)
        loss.backward()
        if theta.grad is None or not bool(torch.isfinite(theta.grad).all()):
            raise FloatingPointError("合成输入冒烟梯度非有限")
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    with torch.no_grad():
        final_loss = float(_loss_tensor(forward, zero, affine, xy, theta, target_t, visible).detach().cpu())
        grid = torch.cat(
            [
                theta,
                torch.zeros(
                    (EXPECTED_GRID_SIZE - visible, EXPECTED_GRID_SIZE),
                    dtype=torch.float32,
                    device=device,
                ),
            ],
            dim=0,
        )
        cal, raw = predict_calibrated(forward, zero, affine, grid, xy)
    cal_np = cal.detach().cpu().numpy().astype(np.float64)
    raw_np = raw.detach().cpu().numpy().astype(np.float64)
    result = {
        "schema": "forward_inverse_ready/synthetic/1",
        "created_utc": _utc_now(),
        "device": str(device),
        "device_touched": False,
        "checkpoint_sha256": meta["sha256"],
        "affine": affine,
        "steps": steps,
        "lr": INVERSION_LR,
        "loss_initial": losses[0],
        "loss_final": final_loss,
        "loss_decreased": bool(final_loss < losses[0]),
        "loss_history": losses,
        "output_finite": bool(np.isfinite(cal_np).all() and np.isfinite(raw_np).all()),
        "output_shape": list(cal_np.shape),
        "raw_min": float(raw_np.min()),
        "raw_max": float(raw_np.max()),
        "cal_min": float(cal_np.min()),
        "cal_max": float(cal_np.max()),
        "metrics_before": target_metrics(
            np.asarray(
                predict_calibrated(
                    forward, zero, affine,
                    np.vstack([theta0, np.zeros((EXPECTED_GRID_SIZE - visible, EXPECTED_GRID_SIZE), dtype=np.float32)]),
                    xy,
                )[0].detach().cpu(),
                dtype=np.float64,
            ),
            target_np,
        ),
        "metrics_after": target_metrics(cal_np, target_np),
    }
    result["pass"] = bool(
        result["output_finite"]
        and result["output_shape"] == [401, 401]
        and result["loss_decreased"]
    )
    _write_json(out_dir / "evidence" / "synthetic_validation.json", result)
    return result


def _write_phase_plate(
    out_dir: Path,
    name: str,
    control_grid: np.ndarray,
    target: np.ndarray,
) -> dict[str, Any]:
    """按冻结格式写出相位盘：弧度 float64（1200x1920）+ gray993 uint16 + 控制网格。"""
    grid_size = EXPECTED_GRID_SIZE
    visible = _visible_rows_for(grid_size)
    grid = np.asarray(control_grid, dtype=np.float64)
    if grid.shape != (grid_size, grid_size):
        raise ValueError(f"控制网格形状错误：{grid.shape}")
    wrapped_grid = np.remainder(grid, 2.0 * np.pi)
    wrapped_grid = np.where(wrapped_grid > np.pi, wrapped_grid - 2.0 * np.pi, wrapped_grid)
    wrapped_grid[visible:] = 0.0
    panel_rad = to_panel(wrapped_grid).astype(np.float64)
    gray = gray993(panel_rad)
    if int(gray.max()) > GRAY_SCALE:
        raise RuntimeError(f"gray993 超出范围：{int(gray.max())}")
    recovered = panel_grid(panel_rad, grid_size)
    roundtrip_error = float(
        np.max(np.abs(recovered[:visible] - wrapped_grid[:visible]))
    )
    if roundtrip_error > 1e-9:
        raise RuntimeError(f"相位盘往返误差过大：{roundtrip_error}")
    if not bool(np.all(np.abs(recovered[visible:]) < 1e-12)):
        raise RuntimeError("不可见控制行非零")

    phases_dir = out_dir / "phases"
    phases_dir.mkdir(parents=True, exist_ok=True)
    rad_path = phases_dir / f"{name}_inverted_phase_rad.npy"
    gray_path = phases_dir / f"{name}_inverted_gray993.npy"
    grid_path = phases_dir / f"{name}_inverted_grid.npy"
    target_path = phases_dir / f"{name}_target.npy"
    np.save(rad_path, panel_rad)
    np.save(gray_path, gray)
    np.save(grid_path, wrapped_grid)
    np.save(target_path, np.asarray(target, dtype=np.float32))
    # 落盘后按既有回放契约复核弧度盘与 gray993 的一致性
    reloaded_phase, reloaded_gray = load_plate(rad_path, gray_path)
    if not np.array_equal(reloaded_phase, panel_rad) or not np.array_equal(
        reloaded_gray, gray
    ):
        raise RuntimeError("落盘相位盘回读与内存对象不一致")
    return {
        "phase_rad": {
            "path": str(rad_path.relative_to(out_dir)),
            "sha256": _sha256_file(rad_path),
            "shape": list(panel_rad.shape),
            "dtype": str(panel_rad.dtype),
            "min": float(panel_rad.min()),
            "max": float(panel_rad.max()),
        },
        "gray993": {
            "path": str(gray_path.relative_to(out_dir)),
            "sha256": _sha256_file(gray_path),
            "shape": list(gray.shape),
            "dtype": str(gray.dtype),
            "min": int(gray.min()),
            "max": int(gray.max()),
        },
        "control_grid": {
            "path": str(grid_path.relative_to(out_dir)),
            "sha256": _sha256_file(grid_path),
            "sha256_contiguous_bytes": _sha256_array(wrapped_grid),
            "shape": list(wrapped_grid.shape),
            "visible_rows": visible,
            "zero_rows": grid_size - visible,
            "visible_nonzero_fraction": float(
                np.mean(np.abs(wrapped_grid[:visible]) > 1e-12)
            ),
            "roundtrip_max_abs_error": roundtrip_error,
        },
        "target": {
            "path": str(target_path.relative_to(out_dir)),
            "sha256": _sha256_file(target_path),
            "shape": list(np.asarray(target).shape),
            "sum": float(np.asarray(target).sum()),
        },
    }


def mode_invert(device: str, out_dir: Path, steps: int, lr: float) -> dict[str, Any]:
    forward, zero, xy, meta, affine = build_chain(device)
    validation = json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))
    config = json.loads(FROZEN_CONFIG_JSON.read_text(encoding="utf-8"))
    legacy = config["geometry"]
    targets_out: dict[str, Any] = {}
    for name, spec in TARGET_SPECS.items():
        target = sample_target_mask(xy, spec)
        geometry = geometry_report(xy, target, spec, zero, forward)
        if not geometry["all_checks_pass"]:
            _write_json(
                out_dir / "evidence" / f"blocked_{name}.json",
                {
                    "schema": "forward_inverse_ready/blocked/1",
                    "created_utc": _utc_now(),
                    "target": name,
                    "geometry": geometry,
                    "note": "几何或契约检查未通过，按指令阻断，未缩放/未伪造相位盘。",
                },
            )
            raise RuntimeError(f"目标 {name} 几何契约检查失败，已阻断：{geometry['checks']}")
        started = time.time()
        control_grid, history = invert_control_grid(
            forward, zero, affine, xy, target, steps=steps, lr=lr
        )
        elapsed = time.time() - started
        files = _write_phase_plate(out_dir, name, control_grid, target)
        # 用落盘的相位盘重建控制网格后再前向，避免内存对象与磁盘不一致
        reloaded_panel = np.load(out_dir / files["phase_rad"]["path"])
        reloaded_grid = panel_grid(np.asarray(reloaded_panel, dtype=np.float64), EXPECTED_GRID_SIZE)
        cal_t, raw_t = predict_calibrated(forward, zero, affine, reloaded_grid, xy)
        cal = cal_t.detach().cpu().numpy().astype(np.float64)
        raw = raw_t.detach().cpu().numpy().astype(np.float64)
        metrics_cal = target_metrics(cal, target)
        metrics_raw = target_metrics(raw, target)
        init_metrics = target_metrics(
            np.asarray(
                predict_calibrated(
                    forward,
                    zero,
                    affine,
                    np.zeros((EXPECTED_GRID_SIZE, EXPECTED_GRID_SIZE), dtype=np.float32),
                    xy,
                )[0]
                .detach()
                .cpu(),
                dtype=np.float64,
            ),
            target,
        )
        targets_out[name] = {
            "spec": spec,
            "geometry": geometry,
            "inversion": {
                "init": "zeros_visible_rows",
                "optimizer": "Adam",
                "lr": float(lr),
                "steps": int(steps),
                "elapsed_seconds": float(elapsed),
                "loss_initial": history[0]["loss"],
                "loss_final": float(inversion_loss(
                    torch.as_tensor(cal, device=device),
                    torch.as_tensor(target, device=device),
                ).detach().cpu()),
                "loss_history": history,
            },
            "metrics_zero_phase_calibrated": init_metrics,
            "metrics_inverted_calibrated": metrics_cal,
            "metrics_inverted_raw": metrics_raw,
            "files": files,
            "note": (
                "诊断指标（target_pearson / ee_roi / core_cv）仅用于离线烟测记录，"
                "不构成冻结门禁判定，也未在 8 张留出帧上选参。"
            ),
        }
    manifest = {
        "schema": "forward_inverse_ready/phases/1",
        "created_utc": _utc_now(),
        "device": str(device),
        "device_touched": False,
        "checkpoint": {
            "path": str(CHECKPOINT.relative_to(ROOT)),
            "sha256": meta["sha256"],
            "expected_sha256": EXPECTED_CHECKPOINT_SHA256,
            "matches_expected": meta["sha256"] == EXPECTED_CHECKPOINT_SHA256,
        },
        "validation_source": {
            "path": str(VALIDATION_JSON.relative_to(ROOT)),
            "affine_section": "variants.bench_gate_psf.nuisance_affine",
            "affine": affine,
        },
        "forward_contract": {
            "variant": "bench_gate_psf",
            "pupil_gate_centre_xy_px": list(EXPECTED_GATE_CENTRE),
            "pupil_gate_radius_px": EXPECTED_GATE_RADIUS,
            "psf_sigma_ccd_px": list(EXPECTED_PSF_SIGMA),
            "exposure_ms": EXPOSURE_MS,
            "grid_size": EXPECTED_GRID_SIZE,
            "fft_size": EXPECTED_FFT_SIZE,
            "single_fft_reused": True,
            "zero_order": {
                "amplitude_counts": zero.amplitude_counts,
                "center_xy_ccd": list(zero.center_xy_ccd),
                "sigma_ccd_px": list(zero.sigma_ccd_px),
                "exposure_ms": zero.exposure_ms,
                "gradient_counts_per_px": list(zero.gradient_counts_per_px),
            },
        },
        "window": {
            "camera_window_centre_xy": list(TARGET_CENTRE),
            "span_px": WINDOW_SPAN_PX,
            "stride_px": WINDOW_STRIDE_PX,
            "shape_hw": list(xy.shape[:2]),
            "bounds_ccd_px": {
                "x_min": float(xy[..., 0].min()),
                "x_max": float(xy[..., 0].max()),
                "y_min": float(xy[..., 1].min()),
                "y_max": float(xy[..., 1].max()),
            },
            "camera_xy_sha256": _sha256_array(xy),
            "camera_xy_matches_frozen_file": True,
        },
        "panel": {
            "shape_hw": list(PANEL_SHAPE),
            "grid_size": EXPECTED_GRID_SIZE,
            "pitch_px": PANEL_SHAPE[1] // EXPECTED_GRID_SIZE,
            "visible_rows": _visible_rows_for(EXPECTED_GRID_SIZE),
            "zero_rows": EXPECTED_GRID_SIZE - _visible_rows_for(EXPECTED_GRID_SIZE),
            "gray993_two_pi_scale": GRAY_SCALE,
            "disclosure": (
                "1200 行面板按 pitch=5 对应 384 控制网格的前 240 行；"
                "第 240..383 行在控制网格中恒为 0（清单与盘文件均披露）。"
            ),
        },
        "frozen_denominators_ref": {
            "path": str(
                (
                    ROOT
                    / "data/debug/target_phase_net_machine_20261214/comparison_v4/"
                    "formal_capture/frozen_config.json"
                ).relative_to(ROOT)
            ),
            "geometry": legacy,
            "note": "仅作既有几何口径对照；零级避让按冻结零级层中心复算。",
        },
        "pixel_size_um": PIXEL_SIZE_UM,
        "targets": targets_out,
        "unseen_rationale": (
            "拟合法使用 fit_shapes=square/triangle/circle；留出/探索使用 "
            "holdout_shapes=cross/star；本目录 rectangle/annular/pentagon 均未出现在上述清单。"
        ),
        "notes": [
            "全程离线，未打开/枚举任何设备（SLM-300 未使用）。",
            "未在 8 张留出帧上拟合、选参或调参；仿射系数直接取自 validation.json。",
            "相位盘与目标文件写在 data/debug/forward_inverse_ready_20261228/phases/，"
            "可运行脚本复现；本清单记录每个文件的 SHA256。",
        ],
    }
    phases_dir = out_dir / "phases"
    phases_dir.mkdir(parents=True, exist_ok=True)
    _write_json(phases_dir / "manifest.json", manifest)
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("verify", "gradcheck", "synthetic", "invert", "all"),
        default="all",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--steps", type=int, default=INVERSION_STEPS)
    parser.add_argument("--lr", type=float, default=INVERSION_LR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir: Path = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evidence").mkdir(parents=True, exist_ok=True)
    started = time.time()
    summary: dict[str, Any] = {}
    if args.mode in ("verify", "all"):
        res = mode_verify(args.device, out_dir)
        print(
            f"verify: pass={res['pass']} all_within_tolerance={res['all_within_tolerance']} "
            f"all_meta_checks_pass={res['all_meta_checks_pass']}"
        )
        summary["verify"] = res["pass"]
    if args.mode in ("gradcheck", "all"):
        res = mode_gradcheck(args.device, out_dir)
        print(
            f"gradcheck: pass={res['pass']} grad_norm={res['grad_l2_norm']:.6g} "
            f"max_rel={max(res['directional_max_rel_error'], res['element_max_rel_error']):.3e}"
        )
        summary["gradcheck"] = res["pass"]
    if args.mode in ("synthetic", "all"):
        res = mode_synthetic(args.device, out_dir)
        print(
            f"synthetic: pass={res['pass']} loss {res['loss_initial']:.6f} -> {res['loss_final']:.6f}"
        )
        summary["synthetic"] = res["pass"]
    if args.mode in ("invert", "all"):
        manifest = mode_invert(args.device, out_dir, args.steps, args.lr)
        for name, row in manifest["targets"].items():
            m = row["metrics_inverted_calibrated"]
            print(
                f"invert[{name}]: pearson={m['target_pearson']:.4f} ee_roi={m['ee_roi']:.4f} "
                f"loss={row['inversion']['loss_initial']:.4f}->{row['inversion']['loss_final']:.4f}"
            )
        summary["invert_targets"] = list(manifest["targets"])
        summary["invert"] = bool(
            all(row["geometry"]["all_checks_pass"] for row in manifest["targets"].values())
        )
    summary["elapsed_seconds"] = time.time() - started
    summary["created_utc"] = _utc_now()
    summary["mode"] = args.mode
    summary["device"] = args.device
    summary["device_touched"] = False
    check_keys = ("verify", "gradcheck", "synthetic", "invert")
    summary["all_pass"] = bool(
        all(bool(summary[k]) for k in check_keys if k in summary)
    )
    # 分模式汇总各自落盘，避免后一次运行覆盖前一次证据；all 模式另写总表。
    _write_json(out_dir / "evidence" / f"run_summary_{args.mode}.json", summary)
    if args.mode == "all":
        _write_json(out_dir / "evidence" / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
