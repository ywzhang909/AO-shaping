#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""上机采集：核心区模型精度上限 + 固定背景伪影物理来源验证 + 侧车产出。

复用 ``stage3_multishape_capture_20261210.py`` 的采集框架（S2B helper 设备控制、
平场/闪耀参考、持锁采集），在此之上增加三类针对性采集：

1. **重复帧稳定性**：对 square/triangle/circle @ A=1.0 各采集 3 次，
   验证外围 r>100px 的低相关是否来自**稳定固定背景**（重复帧间应高度相关）。
2. **曝光扫描**：对 square @ A=1.0 用基准曝光 ×{0.5, 1.0, 2.0} 采集，
   验证背景与曝光的关系（固定背景应随曝光线性增长，形状信号非线性）。
3. **侧车产出**：保存 square @ A=1.0 首次帧的 phase_grid + 实测帧 + 模型预测，
   供热启动「实测帧参照」在真机验证（``save_best_phase_frame`` 格式）。

模型预测在采集完成后（设备仍持锁、但模型计算不碰硬件）用主检查点
``FrozenDefocusForward`` 离线计算，写入侧车。

设备纪律：
- 占用 SLM#1 + CCD#0 + 激光；开始/结束在回复中明确报告。
- ``--post-acquire-delay-s 210`` 排队保护（SLM open 间隔 <200s 会打挂驱动板）。
- ``SantecError -10002`` 不重试 open()，停手报用户。
- 12bit：``cam.set_bit_depth(12)`` 在 ``reset_window`` 前调用。
- 本机只有一台大恒相机，``--cam-id`` 必须为 0。

用法示例::

    .\.venv\Scripts\python.exe scripts\slm\hw_verify_core_sidecar_20261211.py \\
        --out data/capture/core_sidecar_20261211 \\
        --slm-number 1 --cam-id 0 --cam-type daheng \\
        --slm-wavelength 1064 \\
        --checkpoint data/slm_models/22030108/latest \\
        --wait-until-idle 600 --post-acquire-delay-s 210
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- #
# 复用 S2B helper（设备控制 / 采集 / 锁 / 写盘）
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "s2b_stage3_helpers",
    REPO_ROOT / "scripts" / "slm" / "hwverify_s2b_illumination_map_20261210.py",
)
S2B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S2B)

PANEL_H, PANEL_W = S2B.PANEL_H, S2B.PANEL_W
FULL_SCALE = S2B.FULL_SCALE
BLAZE_PERIOD = S2B.BLAZE_PERIOD
DWELL_S = S2B.DWELL_S
FIRST_ORDER_HALF = S2B.FIRST_ORDER_HALF

_logger = S2B.logger
_iso = S2B._iso
_git_head = S2B._git_head
_write_json = S2B._write_json
_save_npy = S2B._save_npy
_frame_stats = S2B._frame_stats
_peak_xy = S2B._peak_xy
_display = S2B._display
_grab_with_retake = S2B._grab_with_retake
_tune_exposure = S2B._tune_exposure
_first_order_peak = S2B._first_order_peak
_release_lock = S2B._release_lock
_device_unavailable = S2B._device_unavailable
_utc_now = S2B._utc_now

# --------------------------------------------------------------------------- #
# 固定配置
# --------------------------------------------------------------------------- #
SCHEMA = "core-sidecar/1"

#: 重复帧形状与幅度（覆盖三种典型形状，验证背景跨形状共享性）。
REPEAT_SHAPES = ("square", "triangle", "circle")
REPEAT_AMP_RAD = 1.0
REPEAT_COUNT = 3

#: 曝光扫描形状与倍数（相对基准曝光）。
EXPOSURE_SHAPE = "square"
EXPOSURE_AMP_RAD = 1.0
EXPOSURE_MULTIPLIERS = (0.5, 1.0, 2.0)

SHAPE_SIZE_PX = 400.0
SHAPE_CENTER_PANEL = (1050.0, 712.5)

MAX_FRAME_RETAKES = 3

PHASE_ENCODING_FORMULA = "phase_rad = A_rad * shape_mask"

DEFAULT_CHECKPOINT = REPO_ROOT / "data" / "slm_models" / "22030108" / "latest"


# --------------------------------------------------------------------------- #
# 掩膜 / 相位（纯数组，无硬件；复用 stage3 逻辑）
# --------------------------------------------------------------------------- #
def build_shape_mask(
    shape: str,
    centre: tuple[float, float] = SHAPE_CENTER_PANEL,
    size_px: float = SHAPE_SIZE_PX,
) -> np.ndarray:
    """0/1 硬边掩膜（float64, 面板形状 (PANEL_H, PANEL_W)）。"""
    from ao_shaping.utils.image.target.patterns import create_target_shape

    kwargs: dict[str, Any] = {}
    if shape == "annular":
        kwargs["inner_ratio"] = 0.6
    elif shape == "cross":
        kwargs["arm_width_frac"] = 0.2
    raster = create_target_shape(
        shape,  # type: ignore[arg-type]
        (PANEL_H, PANEL_W),
        center=(float(centre[0]), float(centre[1])),
        **kwargs,
    )
    mask = (np.asarray(raster) > 0).astype(np.float64)
    if not mask.any():
        raise ValueError(f"{shape} 掩膜为空（centre={centre}, size={size_px}）")
    return mask


def build_phase(mask: np.ndarray, amplitude_rad: float) -> np.ndarray:
    """``phase_rad = A * mask``（float64 弧度）。"""
    return np.asarray(mask, dtype=np.float64) * np.float64(amplitude_rad)


def array_sha256(array: np.ndarray) -> str:
    """面板数组 C 序原始字节的 sha256。"""
    from ao_shaping.tools.slm.transfer.capture import panel_array_sha256

    return panel_array_sha256(array)


def ramp_panel(period: int, axis: int, panel_shape: tuple[int, int]) -> np.ndarray:
    """闪耀光栅斜坡面板（复用 S2B 逻辑）。"""
    return S2B.ramp_panel(period, axis, panel_shape)


# --------------------------------------------------------------------------- #
# 模型预测 / 检查点（复用 eval_forward_prediction_baseline 逻辑）
# --------------------------------------------------------------------------- #
def _control_grid(panel_phase: np.ndarray, grid_size: int) -> np.ndarray:
    """面板命令 → 控制网格：1920×1920 铺满，双线性采样。"""
    from scipy.ndimage import map_coordinates

    panel = np.asarray(panel_phase, dtype=np.float32)
    padded = np.zeros((1920, 1920), dtype=np.float32)
    h, w = panel.shape
    padded[: min(h, 1920), : min(w, 1920)] = panel[: min(h, 1920), : min(w, 1920)]
    coords_y, coords_x = np.mgrid[:grid_size, :grid_size] * (1920.0 / grid_size)
    return map_coordinates(padded, [coords_y, coords_x], order=1).astype(np.float32)


def _resolve_checkpoint(path: Path) -> Any:
    """加载冻结前向参数。"""
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        load_frozen_parameters,
    )

    return load_frozen_parameters(path)


def _build_camera_xy(h: int, w: int) -> np.ndarray:
    """构建全窗相机采样网格 ``(h, w, 2)``，坐标为绝对相机像素 (x, y)。"""
    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack((gx, gy), axis=-1)


def _predict(
    params: Any,
    panel_phase: np.ndarray,
    frame_shape: tuple[int, int],
    exposure_ms: float,
    device: str = "cpu",
) -> np.ndarray:
    """用 FrozenDefocusForward 对面板相位做预测，输出与帧同形。

    Args:
        frame_shape: ``(h, w)``，预测输出形状与实测帧一致，便于侧车对比。
    """
    import torch

    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
    )

    h, w = int(frame_shape[0]), int(frame_shape[1])
    xy = _build_camera_xy(h, w)
    torch.set_num_threads(4)
    forward = FrozenDefocusForward(params, xy, device=device)
    control = _control_grid(panel_phase, int(params.grid_size))
    with torch.no_grad():
        out = forward.predict(torch.as_tensor(control[None]), exposure_ms=float(exposure_ms))
    return out[0].detach().cpu().numpy().astype(np.float64)


def _save_sidecar(
    out_root: Path,
    panel_phase: np.ndarray,
    frame: np.ndarray,
    prediction: np.ndarray,
    exposure_ms: float,
    zero_xy: tuple[float, float],
    params: Any,
) -> str | None:
    """保存侧车（``_optical_probe_best.npz``），供热启动「实测帧参照」复用。

    格式与 ``save_best_phase_frame`` 一致：phase_grid / frame / prediction /
    exposure_ms / zero_xy。
    """
    from ao_shaping.tools.slm.transfer.optical_probe import save_best_phase_frame

    control = _control_grid(panel_phase, int(params.grid_size))
    name = save_best_phase_frame(
        out_root,
        phase_grid=control,
        frame=frame,
        prediction=prediction,
        exposure_ms=exposure_ms,
        zero_xy=zero_xy,
    )
    return name


# --------------------------------------------------------------------------- #
# 采集计划
# --------------------------------------------------------------------------- #
def repeat_plan() -> list[dict[str, Any]]:
    """重复帧计划：3 形状 × 3 次。"""
    plan: list[dict[str, Any]] = []
    for shape in REPEAT_SHAPES:
        for rep in range(1, REPEAT_COUNT + 1):
            plan.append(
                {
                    "kind": "repeat",
                    "shape": shape,
                    "A_rad": REPEAT_AMP_RAD,
                    "rep": rep,
                    "stem": f"{shape}__A01_rep{rep:02d}",
                }
            )
    return plan


def exposure_plan(base_exposure_ms: float) -> list[dict[str, Any]]:
    """曝光扫描计划：square @ A=1.0 × 3 曝光倍数。"""
    plan: list[dict[str, Any]] = []
    for idx, mult in enumerate(EXPOSURE_MULTIPLIERS, start=1):
        plan.append(
            {
                "kind": "exposure",
                "shape": EXPOSURE_SHAPE,
                "A_rad": EXPOSURE_AMP_RAD,
                "multiplier": mult,
                "exposure_ms": base_exposure_ms * mult,
                "stem": f"{EXPOSURE_SHAPE}__A01_exp{idx:02d}",
            }
        )
    return plan


def plan_summary(repeat: list[dict[str, Any]], exposure: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "repeat_frames": len(repeat),
        "repeat_shapes": list(REPEAT_SHAPES),
        "repeat_amp_rad": REPEAT_AMP_RAD,
        "repeat_count_per_shape": REPEAT_COUNT,
        "exposure_frames": len(exposure),
        "exposure_shape": EXPOSURE_SHAPE,
        "exposure_amp_rad": EXPOSURE_AMP_RAD,
        "exposure_multipliers": list(EXPOSURE_MULTIPLIERS),
        "total_frames": len(repeat) + len(exposure),
        "sidecar": "square__A01_rep01 (首次帧) + 模型预测",
    }


# --------------------------------------------------------------------------- #
# 主采集
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="核心区验证 + 背景稳定性 + 侧车上机采集")
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--cam-id", type=int, default=0, help="本机只有一台大恒相机，必须为 0")
    parser.add_argument("--cam-type", type=str, default="daheng")
    parser.add_argument("--slm-wavelength", type=int, default=1064)
    parser.add_argument("--exposure-ms", type=float, default=0.2, help="基准曝光（ms）")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="冻结前向检查点（用于侧车模型预测）")
    parser.add_argument("--centre-panel", type=float, nargs=2, default=list(SHAPE_CENTER_PANEL),
                        help="掩膜中心（面板 px）")
    parser.add_argument("--wait-until-idle", type=float, default=600.0)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    parser.add_argument("--skip-sidecar", action="store_true",
                        help="跳过侧车模型预测（仅采集，不产出侧车）")
    return parser


def run(args: argparse.Namespace) -> int:
    out_root: Path = args.out
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "core_sidecar_manifest.json"

    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec.driver import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "started": _iso(),
        "git_head": _git_head(),
        "argv": sys.argv[1:],
        "phase_encoding": {
            "formula": PHASE_ENCODING_FORMULA,
            "unit": "rad",
            "phase_dtype": "float64",
            "panel_wh": [PANEL_W, PANEL_H],
        },
        "plan": {},
        "frames": [],
        "references": {},
        "sidecar": None,
        "device_unavailable": None,
    }

    centre = (float(args.centre_panel[0]), float(args.centre_panel[1]))
    masks = {shape: build_shape_mask(shape, centre) for shape in REPEAT_SHAPES + (EXPOSURE_SHAPE,)}
    for shape in masks:
        _save_npy(out_root / "masks" / f"{shape}.npy", masks[shape])

    repeat = repeat_plan()
    # 曝光扫描计划依赖基准曝光，先占位，采集平场后再填
    exposure_stub = [
        {
            "kind": "exposure",
            "shape": EXPOSURE_SHAPE,
            "A_rad": EXPOSURE_AMP_RAD,
            "multiplier": m,
            "stem": f"{EXPOSURE_SHAPE}__A01_exp{i:02d}",
        }
        for i, m in enumerate(EXPOSURE_MULTIPLIERS, start=1)
    ]
    payload["plan"] = plan_summary(repeat, exposure_stub)
    _write_json(manifest_path, payload)

    # ---- 设备锁 ----
    verdict = wait_until_idle(
        args.wait_until_idle,
        lock=DeviceLock.default(),
        own_paths=[Path(__file__).resolve()],
        slm_number=int(args.slm_number),
        cam_id=int(args.cam_id),
        cam_type=str(args.cam_type),
        exposure_ms=float(args.exposure_ms),
    )
    if not verdict.ok or verdict.lock is None:
        raise RuntimeError(f"设备未空闲: {verdict.headline()}")
    lock = verdict.lock
    lock_record: dict[str, Any] = {
        "acquired_utc": _utc_now(),
        "path": str(getattr(lock, "path", "")),
        "wait_until_idle_s": float(args.wait_until_idle),
        "post_acquire_delay_s": float(args.post_acquire_delay_s),
        "released": None,
        "released_utc": None,
    }
    payload["lock"] = lock_record
    _write_json(manifest_path, payload)

    if args.post_acquire_delay_s > 0:
        _logger.info("持锁空等 {:.0f}s（避免 SLM open 间隔 <200s）", args.post_acquire_delay_s)
        time.sleep(float(args.post_acquire_delay_s))

    slm = None
    cam = None
    exit_code = 0
    try:
        # ---- 相机 / SLM 打开 ----
        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=float(args.exposure_ms),
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        try:
            slm = Santec(
                slm_number=int(args.slm_number),
                wavelength=int(args.slm_wavelength),
                video_mode=0,
            )
            slm.open()
        except Exception as exc:
            diag = _device_unavailable(exc)
            payload["device_unavailable"] = diag
            _write_json(manifest_path, payload)
            _logger.error("SLM 打开失败，按纪律停手（不重试 open）: {}", diag)
            raise RuntimeError("SLM open failed; stop per hardware discipline") from exc

        try:
            cam.reset_window(center=(0, 0), size=(0, 0))
        except Exception as exc:
            _logger.warning("reset_window 失败: {}", exc)
        (win_w, win_h), (win_cx, win_cy) = cam.get_window()
        exp_range = [float(v) for v in cam.get_exposure_range()]
        scale = int(slm.encoding_max_grayscale())
        phys_2pi = S2B._slm_readback(slm)
        enc_scale = scale

        payload["devices"] = {
            "camera": {
                "cam_id": int(args.cam_id),
                "cam_type": str(args.cam_type),
                "serial_number": str(getattr(cam, "serial_number", "")),
                "window_wh": [win_w, win_h],
                "window_center": [win_cx, win_cy],
                "exposure_range_ms": exp_range,
                "bit_depth": 12,
                "full_scale": FULL_SCALE,
            },
            "slm": {
                "slm_number": int(args.slm_number),
                "serial_number": str(getattr(slm, "serial_number", "")),
                "wavelength_nm": int(args.slm_wavelength),
                "encoding_max_grayscale": scale,
                "encoding_scale_used": enc_scale,
                "readback_after_open": phys_2pi,
            },
        }
        _write_json(manifest_path, payload)
        _logger.info(
            "设备就绪: cam serial={} win={}x{}; SLM 2pi 灰度={} (物理 {})",
            payload["devices"]["camera"]["serial_number"], win_w, win_h, enc_scale, phys_2pi,
        )

        # ---- 平场参考 ----
        flat0 = np.zeros((PANEL_H, PANEL_W), dtype=np.float64)
        _display(slm, flat0, enc_scale)
        time.sleep(DWELL_S)
        exp_ms, flat_start, tune = _tune_exposure(cam, float(args.exposure_ms))
        flat_peak = _peak_xy(flat_start)
        flat_stats = _frame_stats(flat_start, FULL_SCALE)
        payload["references"]["flat_start"] = {
            "frame": "references/flat_start.npy",
            "peak_xy_cam": [flat_peak[0], flat_peak[1]],
            "peak": flat_peak[2],
            "exposure_ms": exp_ms,
            **flat_stats,
        }
        _save_npy(out_root / "references" / "flat_start.npy", flat_start.astype(np.uint16))
        _write_json(manifest_path, payload)
        _logger.info("曝光 {:.4f} ms; 平场峰 {:.0f} @ ({:.0f},{:.0f})",
                     exp_ms, flat_peak[2], flat_peak[0], flat_peak[1])

        # 曝光扫描计划补全曝光值
        exposure = exposure_plan(exp_ms)
        payload["plan"] = plan_summary(repeat, exposure)
        _write_json(manifest_path, payload)

        # ---- 闪耀参考 ----
        blaze = ramp_panel(BLAZE_PERIOD, axis=1, panel_shape=(PANEL_H, PANEL_W))
        blaze_start, exp_ms, retakes_blz = _grab_with_retake(cam, slm, blaze, enc_scale, exp_ms)
        fo = _first_order_peak(blaze_start, (flat_peak[0], flat_peak[1]))
        payload["references"]["blaze_start"] = {
            "frame": "references/blaze_start.npy",
            "exposure_ms": exp_ms,
            "retakes": retakes_blz,
            "first_order": fo,
            "first_order_window": {
                "cam_xy": [int(round(fo["peak_cam"][0])), int(round(fo["peak_cam"][1]))],
                "half": FIRST_ORDER_HALF,
            },
            **_frame_stats(blaze_start, FULL_SCALE),
        }
        _save_npy(out_root / "references" / "blaze_start.npy", blaze_start.astype(np.uint16))
        _write_json(manifest_path, payload)
        _logger.info("一级窗 @ ({:.0f},{:.0f})，位移 {:.1f} px（预期 {:.1f}）",
                     fo["peak_cam"][0], fo["peak_cam"][1],
                     fo["shift_from_zero_cam"], fo["expected_shift_cam"])

        # ---- 重复帧采集 ----
        sidecar_saved = False
        for item in repeat:
            mask = masks[item["shape"]]
            phase = build_phase(mask, item["A_rad"])
            phase_sha = array_sha256(phase)
            frame, exp_ms, retakes = _grab_with_retake(
                cam, slm, phase, enc_scale, exp_ms, max_retakes=MAX_FRAME_RETAKES
            )
            stats = _frame_stats(frame, FULL_SCALE)
            _save_npy(out_root / "frames" / f"{item['stem']}.npy", frame.astype(np.uint16))
            _save_npy(out_root / "phases" / f"{item['stem']}.npy", phase)
            record: dict[str, Any] = {
                "index": len(payload["frames"]) + 1,
                "kind": "repeat",
                "stem": item["stem"],
                "shape": item["shape"],
                "A_rad": item["A_rad"],
                "rep": item["rep"],
                "frame": f"frames/{item['stem']}.npy",
                "phase": f"phases/{item['stem']}.npy",
                "phase_sha256": phase_sha,
                "exposure_ms": exp_ms,
                "retakes": len(retakes),
                **stats,
            }
            payload["frames"].append(record)
            _write_json(manifest_path, payload)
            _logger.info("[{}] 峰 {:.0f} @ ({:.0f},{:.0f})，饱和 {:.0f} px",
                         item["stem"], stats["peak"], stats["peak_x"], stats["peak_y"],
                         stats.get("saturated_px", 0))

            # 首次 square 帧作为侧车候选（采集后立即保存，避免后续帧覆盖）
            if (
                not sidecar_saved
                and item["shape"] == "square"
                and item["rep"] == 1
                and not args.skip_sidecar
            ):
                try:
                    params = _resolve_checkpoint(args.checkpoint)
                    zero_xy = (float(flat_peak[0]), float(flat_peak[1]))
                    prediction = _predict(params, phase, frame.shape, exp_ms)
                    sidecar_name = _save_sidecar(
                        out_root, phase, frame, prediction, exp_ms, zero_xy, params
                    )
                    payload["sidecar"] = {
                        "file": sidecar_name,
                        "stem": item["stem"],
                        "shape": item["shape"],
                        "A_rad": item["A_rad"],
                        "exposure_ms": exp_ms,
                        "zero_xy": zero_xy,
                        "checkpoint": str(args.checkpoint),
                        "grid_size": int(params.grid_size),
                        "saved_utc": _utc_now(),
                    }
                    _write_json(manifest_path, payload)
                    sidecar_saved = True
                    _logger.info("侧车已保存: {}（grid_size={}）", sidecar_name, params.grid_size)
                except Exception as exc:
                    payload["sidecar"] = {"error": str(exc), "saved": False}
                    _write_json(manifest_path, payload)
                    _logger.warning("侧车保存失败（不阻断采集）: {}", exc)

        # ---- 曝光扫描采集 ----
        for item in exposure:
            mask = masks[item["shape"]]
            phase = build_phase(mask, item["A_rad"])
            phase_sha = array_sha256(phase)
            cam.set_exposure_ms(float(item["exposure_ms"]))
            time.sleep(DWELL_S)
            frame, exp_ms_used, retakes = _grab_with_retake(
                cam, slm, phase, enc_scale, exp_ms, max_retakes=MAX_FRAME_RETAKES
            )
            stats = _frame_stats(frame, FULL_SCALE)
            _save_npy(out_root / "frames" / f"{item['stem']}.npy", frame.astype(np.uint16))
            _save_npy(out_root / "phases" / f"{item['stem']}.npy", phase)
            record: dict[str, Any] = {
                "index": len(payload["frames"]) + 1,
                "kind": "exposure",
                "stem": item["stem"],
                "shape": item["shape"],
                "A_rad": item["A_rad"],
                "multiplier": item["multiplier"],
                "frame": f"frames/{item['stem']}.npy",
                "phase": f"phases/{item['stem']}.npy",
                "phase_sha256": phase_sha,
                "exposure_ms_requested": float(item["exposure_ms"]),
                "exposure_ms_used": exp_ms_used,
                "retakes": len(retakes),
                **stats,
            }
            payload["frames"].append(record)
            _write_json(manifest_path, payload)
            _logger.info("[{}] 曝光 {:.4f} ms，峰 {:.0f}",
                         item["stem"], exp_ms_used, stats["peak"])

        # ---- 尾参考（漂移对照）----
        blaze_end, exp_ms_end, _ = _grab_with_retake(cam, slm, blaze, enc_scale, exp_ms)
        payload["references"]["blaze_end"] = {
            "frame": "references/blaze_end.npy",
            "exposure_ms": exp_ms_end,
            **_frame_stats(blaze_end, FULL_SCALE),
        }
        _save_npy(out_root / "references" / "blaze_end.npy", blaze_end.astype(np.uint16))

        flat_end = np.zeros((PANEL_H, PANEL_W), dtype=np.float64)
        _display(slm, flat_end, enc_scale)
        time.sleep(DWELL_S)
        flat_end_frame, exp_ms_end2, _ = _grab_with_retake(cam, slm, flat_end, enc_scale, exp_ms)
        payload["references"]["flat_end"] = {
            "frame": "references/flat_end.npy",
            "exposure_ms": exp_ms_end2,
            **_frame_stats(flat_end_frame, FULL_SCALE),
        }
        _save_npy(out_root / "references" / "flat_end.npy", flat_end_frame.astype(np.uint16))
        _write_json(manifest_path, payload)

        _logger.info("采集完成：{} 帧 + 侧车{}",
                     len(payload["frames"]),
                     "已保存" if sidecar_saved or payload["sidecar"] else "未保存")

    except Exception as exc:
        payload["error"] = str(exc)
        _write_json(manifest_path, payload)
        _logger.error("采集失败: {}", exc)
        exit_code = 1
    finally:
        # ---- 释放设备 ----
        if slm is not None:
            try:
                slm.close()
            except Exception as exc:
                _logger.warning("SLM close 异常: {}", exc)
        if cam is not None:
            try:
                cam.close()
            except Exception as exc:
                _logger.warning("cam close 异常: {}", exc)
        _release_lock(lock, lock_record)
        lock_record["released"] = True
        lock_record["released_utc"] = _utc_now()
        payload["lock"] = lock_record
        payload["finished"] = _iso()
        _write_json(manifest_path, payload)
        _logger.info("设备已释放: SLM#{} cam{} 激光", args.slm_number, args.cam_id)

    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
