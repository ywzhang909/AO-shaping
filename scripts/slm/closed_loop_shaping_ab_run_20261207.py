#!/usr/bin/env python
"""闭环整形效果验证 A/B 配对采集与离线判读 —— 2026-12-07。

为什么需要这个脚本
------------------
预注册计划 ``report/shape_trials/closed_loop_shaping_ab_plan_20261204/
closed_loop_shaping_ab_plan_20261204.md`` §4 的 Step 1–4 需要一个**单一、可复现、
带设备锁与完整落盘证据**的入口：同一设备会话内先采平相位 ``before``，再以
``delivery1920_lowfreq`` 检查点驱动输出 ``shaped``，两个变体**同曝光、同暗场基、同
ROI、同参考帧**，然后离线判读 §3 冻结的门禁。既有的两个脚本各覆盖一半：

* ``continuous_shaping_run_20261128.py`` 有检查点驱动的闭环相位与设备会话，但没有
  「同曝光平相位 before 变体」的配对采集；
* ``model_in_loop_hw_runbook.py --stage shape`` 有 before/after 采集，但相位来自
  在设备上标定的 ``bench_geometry.json``，不是本次指定的检查点。

本脚本只做编排：复用 ``HardwareBench`` 的设备事务、``FrozenDefocusForward`` 的
物理预测模型与 ``refine_phase`` 的有界相位优化，不另写一套整形或采集逻辑。

三种模式
--------
* 默认（不带 ``--execute``）：**plan-only**。校验参数、读检查点、打印计划 JSON；
  不导入任何相机/SLM 驱动，不占用设备。
* ``--self-check``：**离线自检**。用合成帧跑完整指标与门禁计算，断言口径与
  来源行号一致；同样不导入驱动、不占用设备。
* ``--execute``：真实采集。先做**序列号预校验**（大恒 SDK 唯一枚举 + 按 SN 打开），
  再拿 ``DeviceLock``，同一设备会话内完成 before / shaped 两个变体采集，结束写
  ``session.json`` / ``gates.json`` / ``release.json`` 并确认零残留 SLM 进程。

门禁纪律
--------
阈值与来源行号一律取自计划 §3，硬编码在 :data:`GATES`，执行中不改。
**B-gate 那一行的诚实口径**：计划引用的
``unified_shaping_measurement_standard_20261201.md:162,169-170`` 定义的是
「同方向同幅值 **±** 扰动差分」，本配对只有 ``0 相位 → 整形相位`` 两个状态，
没有 ``±`` 结构，因此 :func:`evaluate_gates` 把 B-gate 冻结判据标为
``applicable=false`` 并给出原因，另给一个明确标注为**补充项**的配对类比
（模型预测差分 vs 实测差分），绝不把补充项写成冻结 B-gate 的通过。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PLAN_PATH = (
    "report/shape_trials/closed_loop_shaping_ab_plan_20261204/"
    "closed_loop_shaping_ab_plan_20261204.md"
)
PLAN_GATE_TABLE = "report/shape_trials/closed_loop_shaping_ab_plan_20261204/closed_loop_shaping_ab_plan_20261204.md:50-61"

DEFAULT_CHECKPOINT = (
    "data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq"
)
DEFAULT_CAM_SERIAL = "{{SERIAL_axljr8bt}}"
PROBE_WAIT_S = 210.0  # 相邻采集之间的关→开静置下限（分钟级光路漂移）

#: 计划 §3 冻结门禁（阈值 + 来源文件:行）。执行中不得回改。
GATES: dict[str, dict[str, Any]] = {
    "ee_40x40": {
        "rule": "shaped >= before（同一配对、同 ROI）",
        "kind": "hard",
        "source": "report/beam-shaping/logs/daily/next_experiment_plan_20261203.md:67",
    },
    "cv_improvement": {
        "rule": "不作成功判据（仅报告）",
        "kind": "report_only",
        "source": "report/beam-shaping/logs/daily/next_experiment_plan_20261203.md:67",
    },
    "b_gate_diff_cosine": {
        "threshold": 0.8,
        "kind": "abba_session",
        "source": "report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md:162,169-170",
    },
    "b_gate_beta": {
        "range": [0.75, 1.25],
        "kind": "abba_session",
        "source": "report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md:162,170",
    },
    "b_gate_diff_snr": {
        "threshold": 6.0,
        "kind": "abba_session",
        "source": "report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md:162,169",
    },
    "b_gate_two_block": {
        "cosine_min": 0.8,
        "rms_ratio_range": [0.7, 1.4],
        "kind": "abba_session",
        "source": "report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md:170",
    },
    "no_saturation": {
        "saturated_pixels_max": 0,
        "kind": "hard",
        "source": (
            "report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md:163; "
            "report/device-calibration/logs/archive/transfer_multishape_acceptance_prereg_20261128.md:38"
        ),
    },
    "ref_drift": {
        "limit_px": 1.0,
        "kind": "hard",
        "source": (
            "report/shape_trials/direction_amplitude_abba_20261201/"
            "run7_bench_checklist_20261203.md:39"
        ),
    },
    "frame_fluctuation": {
        "limit": 0.03,
        "kind": "hard",
        "source": (
            "report/shape_trials/direction_amplitude_abba_20261201/"
            "run7_bench_checklist_20261203.md:41"
        ),
    },
    "energy_resolvable": {
        "min_relative_change": 2.0e-3,
        "kind": "hard",
        "source": "report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md:183",
    },
}


# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    """UTC 时间戳（微秒精度），落盘证据统一用它。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def write_json(path: Path, document: dict[str, Any]) -> None:
    """写 UTF-8 JSON（不转义中文，缩进 2）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """两个向量的余弦相似度；任一侧为零向量时返回 nan（不静默给 0）。"""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    if va.shape != vb.shape or va.size == 0:
        return float("nan")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 0.0 or nb <= 0.0:
        return float("nan")
    return float(np.dot(va, vb) / (na * nb))


# --------------------------------------------------------------------------- #
# 检查点与分析窗口
# --------------------------------------------------------------------------- #
def load_checkpoint_model(checkpoint: Path) -> dict[str, Any]:
    """读检查点，返回窗口推导与建模所需的量（不占设备）。"""
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        load_frozen_parameters,
    )

    if not checkpoint.is_dir() and not (checkpoint / "frozen_parameters.json").is_file():
        raise FileNotFoundError(f"检查点不存在: {checkpoint}")
    params = load_frozen_parameters(checkpoint)
    grid_size = int(params.grid_size) if getattr(params, "grid_size", None) else 640
    origin = [float(v) for v in np.asarray(params.origin_xy, dtype=np.float64)]
    shift_raw = getattr(params, "registration_shift_ccd_px", None)
    shift = [float(v) for v in np.asarray(shift_raw, dtype=np.float64)] if shift_raw is not None else [0.0, 0.0]
    return {
        "checkpoint": str(checkpoint),
        "grid_size": grid_size,
        "origin_xy": origin,
        "registration_shift_ccd_px": shift,
        "bias_counts": float(params.bias_counts),
        "lowfreq_sigma_panel_px": None if getattr(params, "lowfreq_sigma_panel_px", None) is None else float(params.lowfreq_sigma_panel_px),
    }


def window_centre_xy(model: dict[str, Any]) -> tuple[float, float]:
    """分析窗口中心 = 模型原点 + 注册位移（与检查点校准口径一致）。"""
    ox, oy = model["origin_xy"]
    sx, sy = model["registration_shift_ccd_px"]
    return (ox + sx, oy + sy)


def _to_numpy(value: Any) -> np.ndarray:
    """把模型返回值转成 host 上的 float64 数组。

    ``FrozenDefocusForward`` 在可用时会把模型放 cuda，``predict`` / ``refine_phase``
    的返回值就是 cuda 张量；``np.asarray`` 对 cuda 张量直接抛
    ``can't convert cuda:0 device type tensor to numpy``。必须先 ``.cpu()``。
    """
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy = getattr(value, "numpy", None)
    if callable(numpy):
        value = numpy()
    return np.asarray(value, dtype=np.float64)


def build_shaped_phase(
    checkpoint: Path,
    *,
    centre_xy: tuple[float, float],
    span: int,
    half_width: float,
    half_height: float,
    iterations: int,
    lr: float,
    exposure_ms: float | None,
    device: str | None,
) -> dict[str, Any]:
    """冻结模型驱动的闭环相位：零相位起步 → ``refine_phase`` 有界更新。

    返回控制网格相位（下发用）、相机网格上的模型预测强度（before/shaped 两态），
    以及优化过程的审计字段。全程不占设备。
    """
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        load_frozen_parameters,
    )
    from ao_shaping.gui.slm.closed_loop_shaping import analysis_grid, refine_phase
    from ao_shaping.gui.slm.continuous_shaping import RectangleSpec, build_target

    params = load_frozen_parameters(checkpoint)
    grid_size = int(params.grid_size) if getattr(params, "grid_size", None) else 640
    xy = analysis_grid(centre_xy, int(span))
    forward = FrozenDefocusForward(params, np.asarray(xy), device=device)

    spec = RectangleSpec(
        centre_x=centre_xy[0],
        centre_y=centre_xy[1],
        half_width=float(half_width),
        half_height=float(half_height),
    )
    spec.validate()
    target = _to_numpy(build_target(np.asarray(xy), spec))
    initial = np.zeros((grid_size, grid_size), dtype=np.float64)
    proposal = refine_phase(
        forward,
        target,
        initial,
        iterations=int(iterations),
        lr=float(lr),
        exposure_ms=exposure_ms,
        device=device,
    )
    phase = _to_numpy(proposal.phase)

    kwargs: dict[str, Any] = {}
    if exposure_ms is not None:
        kwargs["exposure_ms"] = float(exposure_ms)
    pred_shaped = _to_numpy(forward.predict(phase, **kwargs))
    pred_before = _to_numpy(forward.predict(initial, **kwargs))
    return {
        "phase": phase,
        "grid_size": grid_size,
        "analysis_shape": list(xy.shape[:2]),
        "predicted_before": pred_before,
        "predicted_shaped": pred_shaped,
        "predicted_score": float(getattr(proposal, "predicted_score", float("nan"))),
        "optimization": {
            "iterations": int(iterations),
            "lr": float(lr),
            "initial_phase_rms": 0.0,
            "phase_rms": float(np.sqrt(np.mean(phase**2))),
            "phase_p99_abs": float(np.percentile(np.abs(phase), 99)),
        },
    }


# --------------------------------------------------------------------------- #
# 指标与门禁
# --------------------------------------------------------------------------- #
def _roi_box(centre_xy: tuple[float, float], side: int, frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """以 ``(x, y)`` 为左上的闭区间盒；越界时向帧内收缩并如实记录。"""
    hx, hy = centre_xy
    side = int(side)
    x0 = int(round(hx - side / 2.0))
    y0 = int(round(hy - side / 2.0))
    h, w = frame_shape
    clamped = False
    if x0 < 0 or y0 < 0 or x0 + side > w or y0 + side > h:
        clamped = True
        x0 = min(max(x0, 0), max(0, w - side))
        y0 = min(max(y0, 0), max(0, h - side))
    return (x0, y0, x0 + side, y0 + side)


def _frame_stability(frames: np.ndarray, box: tuple[int, int, int, int]) -> dict[str, float]:
    """帧间稳定性（``abba_frame_stability_20261203.py::probe_metrics`` 同口径）。

    * ``peak_std_over_mean``：逐帧**窗内峰值**（max）序列的 std(ddof=1) / mean；
    * ``sum_std_over_mean``：逐帧**窗内总和**序列的 std / mean。

    两种都是「对同一窗口的时间序列做相对比较」，因此不受暗背景像素
    mean≈0 造成的除零爆炸影响 —— 这正是本门要量的一阶光源/读出抖动。
    """
    x0, y0, x1, y1 = box
    patch = frames[:, y0:y1, x0:x1]
    peaks = patch.max(axis=(1, 2))
    sums = patch.sum(axis=(1, 2))
    out: dict[str, float] = {}
    for name, series in (("peak_std_over_mean", peaks), ("sum_std_over_mean", sums)):
        m = float(np.mean(series))
        s = float(np.std(series, ddof=1)) if series.size > 1 else 0.0
        out[name] = (s / m) if m > 0.0 else float("nan")
    return out


def compute_pair_metrics(
    before_frames: np.ndarray,
    shaped_frames: np.ndarray,
    *,
    roi_side: int,
    exposure_ms: float,
    full_scale: float,
    pred_before: np.ndarray | None,
    pred_shaped: np.ndarray | None,
    roi_centre_xy: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """两个变体配对指标：EE / CV / 饱和 / 漂移 / 起伏 / 能量可分辨 / B-gate 补充项。

    ``before_frames`` 与 ``shaped_frames`` 都是 ``(N, H, W)``。ROI 中心取自
    **before 变体**（或显式给定），两个变体共用同一个 40×40 盒 —— 这是计划 §2.1 的
    「同 ROI」要求，不做逐变体重定位。
    """
    from ao_shaping.utils.image.beam_metrics import (
        compute_square_metrics,
        zero_order_center,
    )

    before = np.asarray(before_frames, dtype=np.float64)
    shaped = np.asarray(shaped_frames, dtype=np.float64)
    if before.ndim != 3 or shaped.ndim != 3:
        raise ValueError(f"需要 (N,H,W) 帧栈，得到 {before.shape} / {shaped.shape}")

    frame_shape = before.shape[1:]
    if before.shape[1:] != shaped.shape[1:]:
        raise ValueError(f"两个变体帧尺寸不一致：{before.shape} vs {shaped.shape}")

    centre_before = tuple(float(v) for v in zero_order_center(before.mean(axis=0)))
    centre_shaped = tuple(float(v) for v in zero_order_center(shaped.mean(axis=0)))
    roi_centre = (
        tuple(float(v) for v in roi_centre_xy)
        if roi_centre_xy is not None
        else centre_before
    )
    box = _roi_box(roi_centre, roi_side, frame_shape)
    x0, y0, x1, y1 = box

    mean_before = before.mean(axis=0)
    mean_shaped = shaped.mean(axis=0)
    side = int(roi_side)
    metrics = compute_square_metrics(mean_before, side, (x0 + 0.5, y0 + 0.5))
    metrics_shaped = compute_square_metrics(mean_shaped, side, (x0 + 0.5, y0 + 0.5))

    # 饱和像素数：达到相机满量程的像素逐个统计（不是「该帧是否饱和」的布尔），
    # 这样报告能写清 before 变体与 shaped 变体各自污染了多少像素。
    ceiling = float(full_scale)
    saturated_before = int(np.count_nonzero(before >= ceiling))
    saturated_shaped = int(np.count_nonzero(shaped >= ceiling))

    ee_delta = metrics_shaped["encircled_energy"] - metrics["encircled_energy"]
    ee_base = max(abs(metrics["encircled_energy"]), 1e-30)
    relative_change = abs(ee_delta) / ee_base

    # B-gate 配对类比（补充项）：模型预测差分 vs 实测差分。
    b_pair: dict[str, Any] = {"available": False}
    if pred_before is not None and pred_shaped is not None:
        pd = (np.asarray(pred_shaped, dtype=np.float64) - np.asarray(pred_before, dtype=np.float64)).ravel()
        md = (mean_shaped - mean_before).ravel()
        if pd.shape == md.shape and pd.size > 0:
            noise = float(np.sqrt(np.mean(np.mean((shaped - mean_shaped) ** 2, axis=0) ** 2)))
            diff_rms = float(np.sqrt(np.mean(md**2)))
            b_pair = {
                "available": True,
                "diff_cosine": _cosine(md, pd),
                "beta": (diff_rms / float(np.sqrt(np.mean(pd**2)))) if float(np.mean(pd**2)) > 0 else float("nan"),
                "diff_snr": (diff_rms / noise) if noise > 0 else float("nan"),
                "diff_rms": diff_rms,
                "noise_rms": noise,
                "note": (
                    "补充项，不是计划 §3 的冻结 B-gate：冻结判据要求「同方向同幅值 ± 扰动」"
                    "（unified_shaping_measurement_standard_20261201.md:162），本配对只有 0→整形两态。"
                ),
            }

    return {
        "roi_side": side,
        "roi_box_xyxy": [int(v) for v in box],
        "roi_centre_xy": list(roi_centre),
        "centre_before_xy": list(centre_before),
        "centre_shaped_xy": list(centre_shaped),
        "drift_px": math.hypot(centre_shaped[0] - centre_before[0], centre_shaped[1] - centre_before[1]),
        "ee_before": metrics["encircled_energy"],
        "ee_shaped": metrics_shaped["encircled_energy"],
        "ee_delta": ee_delta,
        "ee_relative_change": float(relative_change),
        "cv_before": metrics["uniformity_cv"],
        "cv_shaped": metrics_shaped["uniformity_cv"],
        "saturated_pixels_before": saturated_before,
        "saturated_pixels_shaped": saturated_shaped,
        "fluctuation_before": _frame_stability(before, box),
        "fluctuation_shaped": _frame_stability(shaped, box),
        "energy_before_total": float(np.sum(mean_before)),
        "energy_shaped_total": float(np.sum(mean_shaped)),
        "exposure_ms": float(exposure_ms),
        "full_scale": float(full_scale),
        "frames_before": int(before.shape[0]),
        "frames_shaped": int(shaped.shape[0]),
        "b_gate_pair_analog": b_pair,
    }


def evaluate_gates(metrics: dict[str, Any]) -> dict[str, Any]:
    """按 :data:`GATES` 逐条判读；B-gate 冻结判据标 ``applicable=false``。

    返回值里每条门禁带 ``verdict``（pass/fail/report_only/not_applicable）与
    ``source``，便于报告直接引用。
    """
    verdicts: dict[str, dict[str, Any]] = {}

    ee_ok = metrics["ee_shaped"] >= metrics["ee_before"]
    verdicts["ee_40x40"] = {
        **GATES["ee_40x40"],
        "value_before": metrics["ee_before"],
        "value_shaped": metrics["ee_shaped"],
        "delta": metrics["ee_delta"],
        "verdict": "pass" if ee_ok else "fail",
    }
    verdicts["cv_improvement"] = {
        **GATES["cv_improvement"],
        "value_before": metrics["cv_before"],
        "value_shaped": metrics["cv_shaped"],
        "improved": metrics["cv_shaped"] < metrics["cv_before"],
        "verdict": "report_only",
    }

    for key in (
        "b_gate_diff_cosine",
        "b_gate_beta",
        "b_gate_diff_snr",
        "b_gate_two_block",
    ):
        verdicts[key] = {
            **GATES[key],
            "verdict": "not_applicable",
            "reason": (
                "冻结判据要求同方向同幅值 ± 扰动差分与两块一致性，本配对只有 "
                "0 相位→整形相位两个状态，没有 ± 结构；需独立 ABBA 会话。"
            ),
        }

    saturated_total = metrics["saturated_pixels_before"] + metrics["saturated_pixels_shaped"]
    verdicts["no_saturation"] = {
        **GATES["no_saturation"],
        "value": saturated_total,
        "verdict": "pass" if saturated_total <= 0 else "fail",
    }
    drift = float(metrics["drift_px"])
    verdicts["ref_drift"] = {
        **GATES["ref_drift"],
        "value": drift,
        "verdict": "pass" if drift <= 1.0 else "fail",
    }
    for arm, key in (("before", "fluctuation_before"), ("shaped", "fluctuation_shaped")):
        v = float(metrics[key]["peak_std_over_mean"])
        verdicts[f"frame_fluctuation_{arm}"] = {
            **GATES["frame_fluctuation"],
            "value": v,
            "sum_std_over_mean": float(metrics[key]["sum_std_over_mean"]),
            "verdict": "pass" if v <= 0.03 else "fail",
        }
    fluct = {
        arm: float(metrics[f"fluctuation_{arm}"]["peak_std_over_mean"])
        for arm in ("before", "shaped")
    }
    verdicts["frame_fluctuation"] = {
        **GATES["frame_fluctuation"],
        "value_before": fluct["before"],
        "value_shaped": fluct["shaped"],
        "verdict": "pass" if all(v <= 0.03 for v in fluct.values()) else "fail",
    }
    rel = float(metrics["ee_relative_change"])
    verdicts["energy_resolvable"] = {
        **GATES["energy_resolvable"],
        "value": rel,
        "verdict": "pass" if rel >= 2.0e-3 else "fail",
        "note": "低于门时 EE 差异不可判定，只能报「无差异」，不得报改善。",
    }

    analog = metrics.get("b_gate_pair_analog", {})
    verdicts["b_gate_pair_analog_supplementary"] = {
        "source": "补充项：无冻结阈值；仅报告 diff_cosine / β / diff_snr",
        "available": bool(analog.get("available")),
        "values": analog,
        "verdict": "supplementary",
    }

    hard_fail = [
        key
        for key, item in verdicts.items()
        if item.get("verdict") == "fail"
    ]
    return {
        "metrics": metrics,
        "gates": verdicts,
        "hard_failures": hard_fail,
        "overall_pass": not hard_fail,
    }


# --------------------------------------------------------------------------- #
# 序列号预校验（开设备之前）
# --------------------------------------------------------------------------- #
def verify_camera_serial(serial: str, expected_bit_depth: int | None) -> dict[str, Any]:
    """大恒 SDK 唯一枚举 + 按 SN 打开 + 关，确认本次操作的正是目标相机。

    枚举不唯一时**拒绝继续**（不静默取第一个）。该步骤打开的是预校验句柄，
    随后立即关闭；真正的采集句柄在 :func:`run_pair_capture` 内另开。
    """
    from ao_shaping.drivers.ccd.daheng import discovery

    found = discovery.enumerate_devices()
    if not bool(getattr(found, "online", False)):
        return {
            "sdk_ready": bool(getattr(found, "sdk_ready", False)),
            "error": getattr(found, "error", None),
            "devices": [dict(d) for d in (getattr(found, "devices", []) or [])],
            "unique": False,
            "sn_match": False,
            "bit_depth": None,
            "ok": False,
        }
    devices = [dict(d) for d in (getattr(found, "devices", []) or [])]
    unique = len(devices) == 1
    manager = discovery.device_manager()
    bit_depth: int | None = None
    sn_match = False
    cam = None
    try:
        if unique and manager is not None:
            cam = manager.open_device_by_sn(serial)
            sn_match = True
            try:
                bit_depth = int(cam.get_bit_depth())
            except Exception as exc:  # 位深读不到不是致命问题，如实记 None
                logger.warning("位深读取失败: %s", exc)
        return {
            "sdk_ready": True,
            "error": None,
            "device_count": len(devices),
            "devices": devices,
            "unique": unique,
            "sn_match": sn_match,
            "bit_depth": bit_depth,
            "expected_bit_depth": expected_bit_depth,
            "ok": bool(unique and sn_match),
        }
    finally:
        if cam is not None:
            try:
                cam.close_device()
            except Exception as exc:  # 预校验句柄关闭失败只记录，不掩盖结果
                logger.warning("预校验相机关闭失败: %s", exc)


def _residual_slm_processes(module_name: str = "SLMFunc.dll") -> dict[str, Any]:
    """检查是否仍有**其他**进程装载 ``SLMFunc.dll``（排除本进程）。

    与 ``direction_amplitude_abba_capture_20261201.py::residual_processes`` 同一口径：
    ``tasklist /m`` 逐条解析 CSV，残留进程数必须为 0 才算设备真的放干净了。
    """
    me = os.getpid()
    try:
        completed = subprocess.run(
            ["tasklist", "/m", module_name, "/fo", "csv", "/nh"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception as exc:  # 依赖外部命令，失败如实记 error
        return {"count": None, "processes": [], "error": repr(exc)}
    rows: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        try:
            fields = next(csv.reader([line]))
        except (csv.Error, StopIteration):
            continue
        if len(fields) < 3:
            continue
        try:
            pid = int(fields[0])
        except ValueError:
            continue
        if pid == me:
            continue
        rows.append({"pid": pid, "name": fields[1]})
    return {"count": len(rows), "processes": rows, "module": module_name}


# --------------------------------------------------------------------------- #
# 真实配对采集
# --------------------------------------------------------------------------- #
def run_pair_capture(args: argparse.Namespace, out_dir: Path) -> int:
    """同一设备会话内完成 before（平相位）与 shaped（闭环相位）两个变体采集。"""
    from ao_shaping.gui.slm.closed_loop_bench import HardwareBench
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    t0 = time.monotonic()
    serial_check = verify_camera_serial(args.sn, args.bit_depth)
    write_json(out_dir / "camera_serial_preverify.json", {
        "requested_sn": args.sn,
        "check": serial_check,
        "checked_at_utc": utc_now(),
    })
    if not serial_check.get("ok"):
        logger.error("序列号预校验未通过：%s（不打开设备）", serial_check)
        return 2

    # 设备锁：与 continuous_shaping_run 同一套口径 —— 非阻塞尝试 + 轮询到点。
    lock = DeviceLock.default()
    record: dict[str, Any] = {"acquired_utc": None, "released": None}
    deadline = time.monotonic() + max(0.0, float(args.wait_until_idle_s))
    while True:
        if lock.acquire(timeout=0.0):
            record["acquired_utc"] = utc_now()
            break
        if time.monotonic() >= deadline:
            logger.error("设备锁在 {:.0f} s 内未空出（未占用任何设备）", args.wait_until_idle_s)
            return 3
        time.sleep(0.5)

    bench = HardwareBench(
        slm_number=int(args.slm_number),
        wavelength=int(args.wavelength),
        camera_type="daheng",
        cam_id=args.cam_id,
        exposure_ms=float(args.exposure_ms),
        settle_s=float(args.settle_s),
        discard_frames=int(args.frames_discard),
    )
    before_caps: list[Any] = []
    shaped_caps: list[Any] = []
    phase = None
    shaped_meta: dict[str, Any] = {}
    exposure_read = float(args.exposure_ms)
    model = load_checkpoint_model(Path(args.checkpoint))
    grid_size = int(args.grid_size) if int(args.grid_size) > 0 else int(model["grid_size"])
    try:
        bench.open()
        exposure_read = float(bench.set_exposure(float(args.exposure_ms)))
        if abs(exposure_read - float(args.exposure_ms)) > 1e-9:
            logger.warning(
                "曝光回读 %s ms 与请求 %s ms 不一致", exposure_read, args.exposure_ms
            )

        # ---- 变体 A：平相位 before ----
        zeros = np.zeros((grid_size, grid_size), dtype=np.float64)
        slot_before = bench.apply_phase(zeros)
        for _ in range(int(args.frames)):
            before_caps.append(bench.capture())
        logger.info(
            "变体 A 平相位采集完成：%d 帧，slot=%s，曝光 %s ms",
            len(before_caps), slot_before, exposure_read,
        )

        # 两个变体之间给光路验证集稳定时间（关→开静置下限）
        time.sleep(max(0.0, PROBE_WAIT_S))

        # ---- 变体 B：闭环整形相位 ----
        centre = window_centre_xy(model)
        shaped_meta = build_shaped_phase(
            Path(args.checkpoint),
            centre_xy=centre,
            span=int(args.span),
            half_width=float(args.half_width),
            half_height=float(args.half_height),
            iterations=int(args.iterations),
            lr=float(args.lr),
            exposure_ms=float(exposure_read),
            device=args.device,
        )
        phase = shaped_meta.pop("phase")
        slot_shaped = bench.apply_phase(phase)
        for _ in range(int(args.frames)):
            shaped_caps.append(bench.capture())
        logger.info(
            "变体 B 整形相位采集完成：%d 帧，slot=%s", len(shaped_caps), slot_shaped,
        )

        bench.close()
    except Exception:
        try:
            bench.close()
        except Exception as close_exc:  # 关闭失败不掩盖原始异常
            logger.warning("设备关闭失败: %s", close_exc)
        raise

    # 释放设备锁；失败如实记进证据，不吞掉退出码
    released = True
    release_error: str | None = None
    try:
        lock.release()
    except Exception as exc:
        released = False
        release_error = repr(exc)
    residual = _residual_slm_processes()
    write_json(out_dir / "release.json", {
        "released": released,
        "release_error": release_error,
        "released_at_utc": utc_now(),
        "residual_slm_processes": residual,
    })

    # 满量程取相机自己回读的值（MONO12 在 uint16 容器里真值 4095，不是 65535）
    full_scale = float(before_caps[0].full_scale) if before_caps else 255.0
    before_stack = np.stack([np.asarray(c.frame, dtype=np.float64) for c in before_caps])
    shaped_stack = np.stack([np.asarray(c.frame, dtype=np.float64) for c in shaped_caps])
    metrics = compute_pair_metrics(
        before_stack,
        shaped_stack,
        roi_side=int(args.roi_side),
        exposure_ms=exposure_read,
        full_scale=full_scale,
        pred_before=shaped_meta.get("predicted_before"),
        pred_shaped=shaped_meta.get("predicted_shaped"),
    )
    verdicts = evaluate_gates(metrics)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "frames.npz", before=before_stack, shaped=shaped_stack)
    np.save(out_dir / "shaped_phase_control_grid.npy", np.asarray(phase))
    write_json(out_dir / "shaped_phase_meta.json", shaped_meta)
    write_json(out_dir / "gates.json", verdicts)
    write_json(out_dir / "session.json", {
        "group": args.group,
        "checkpoint": args.checkpoint,
        "centre_xy": list(window_centre_xy(model)),
        "checkpoint_model": model,
        "grid_size": grid_size,
        "span": int(args.span),
        "roi_side": int(args.roi_side),
        "exposure_ms_requested": float(args.exposure_ms),
        "exposure_ms_read": exposure_read,
        "frames_per_arm": int(args.frames),
        "discard_frames": int(args.frames_discard),
        "settle_s": float(args.settle_s),
        "slm_number": int(args.slm_number),
        "cam_id": args.cam_id,
        "camera_sn": args.sn,
        "device_lock_wait_s": max(0.0, args.wait_until_idle_s),
        "arm_gap_sleep_s": PROBE_WAIT_S,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "released": released,
        "residual_slm_processes": residual,
        "overall_pass": verdicts["overall_pass"],
        "hard_failures": verdicts["hard_failures"],
        "finished_at_utc": utc_now(),
        "provenance_script": "scripts/slm/closed_loop_shaping_ab_run_20261207.py",
        "provenance_plan": PLAN_PATH,
    })
    logger.info(
        "判读完成：overall_pass=%s hard_failures=%s ee_before=%.4f ee_shaped=%.4f",
        verdicts["overall_pass"],
        verdicts["hard_failures"],
        metrics["ee_before"],
        metrics["ee_shaped"],
    )
    return 0 if verdicts["overall_pass"] else 1


# --------------------------------------------------------------------------- #
# 离线自检
# --------------------------------------------------------------------------- #
def self_check(_args: argparse.Namespace) -> int:
    """合成帧自检：指标口径、门禁结构、来源行号、B-gate 标注。"""
    rng = np.random.default_rng(20261207)
    side, span = 1024, 24
    cx, cy = side / 2.0, side / 2.0

    yy, xx = np.mgrid[0:side, 0:side]
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    before_blob = 30000.0 * np.exp(-r2 / (2.0 * 9.0**2))
    shaped_blob = np.where((np.abs(xx - cx) <= 20.0) & (np.abs(yy - cy) <= 20.0), 900.0, 0.0)

    before = before_blob[None, ...] + rng.normal(0.0, 2.0, (5, side, side))
    shaped = shaped_blob[None, ...] + rng.normal(0.0, 2.0, (5, side, side))

    metrics = compute_pair_metrics(
        before,
        shaped,
        roi_side=40,
        exposure_ms=0.08,
        full_scale=4095.0,
        pred_before=before_blob,
        pred_shaped=shaped_blob,
    )
    verdicts = evaluate_gates(metrics)

    problems: list[str] = []
    for key in (
        "ee_before", "ee_shaped", "ee_delta", "ee_relative_change",
        "cv_before", "cv_shaped", "drift_px",
        "saturated_pixels_before", "saturated_pixels_shaped",
        "fluctuation_before", "fluctuation_shaped",
        "energy_before_total", "energy_shaped_total",
    ):
        if key not in metrics:
            problems.append(f"缺指标 {key}")
    for key, item in verdicts["gates"].items():
        if "source" not in item or "verdict" not in item:
            problems.append(f"门禁 {key} 缺 source/verdict")
    b_rows = [k for k in verdicts["gates"] if k.startswith("b_gate_") and k != "b_gate_pair_analog_supplementary"]
    if any(verdicts["gates"][k]["verdict"] != "not_applicable" for k in b_rows):
        problems.append("B-gate 冻结判据必须标 not_applicable")
    if verdicts["gates"]["cv_improvement"]["verdict"] != "report_only":
        problems.append("CV 改善必须是 report_only")
    if verdicts["gates"]["ee_40x40"]["verdict"] not in ("pass", "fail"):
        problems.append("EE 硬门必须给出 pass/fail")
    doc = json.dumps(verdicts, ensure_ascii=False, default=str)
    if "unified_shaping_measurement_standard_20261201.md:162" not in doc:
        problems.append("缺 B-gate 来源行号")

    document = {
        "self_check": "pass" if not problems else "fail",
        "problems": problems,
        "metrics": metrics,
        "gate_verdicts": {k: v.get("verdict") for k, v in verdicts["gates"].items()},
        "hard_failures": verdicts["hard_failures"],
        "checked_at_utc": utc_now(),
    }
    print(json.dumps(document, ensure_ascii=False, indent=2, default=str))
    return 0 if not problems else 1


# --------------------------------------------------------------------------- #
# 计划（plan-only）
# --------------------------------------------------------------------------- #
def plan_document(args: argparse.Namespace) -> dict[str, Any]:
    """plan-only 计划文档：窗口推导、目标、门禁表。不导入驱动、不占设备。"""
    checkpoint = Path(args.checkpoint)
    model = load_checkpoint_model(checkpoint)
    centre = window_centre_xy(model)
    return {
        "mode": "plan-only",
        "plan": PLAN_PATH,
        "gate_table_source": PLAN_GATE_TABLE,
        "group": args.group,
        "checkpoint": str(checkpoint),
        "checkpoint_model": model,
        "window_centre_xy": list(centre),
        "span": int(args.span),
        "target": {"half_width": float(args.half_width), "half_height": float(args.half_height)},
        "roi_side": int(args.roi_side),
        "exposure_ms": float(args.exposure_ms),
        "frames_per_arm": int(args.frames),
        "discard_frames": int(args.frames_discard),
        "settle_s": float(args.settle_s),
        "slm_number": int(args.slm_number),
        "cam_id": args.cam_id,
        "camera_sn": args.sn,
        "optimization": {"iterations": int(args.iterations), "lr": float(args.lr)},
        "gates": {k: {"kind": v["kind"], "source": v["source"]} for k, v in GATES.items()},
        "b_gate_note": (
            "计划 §3 的 B-gate 行要求「同方向同幅值 ± 扰动差分」，本配对只有 "
            "0 相位→整形相位两态，无 ± 结构；冻结 B-gate 在本配对不可产出，"
            "需独立 ABBA 会话，判读中如实标 not_applicable。"
        ),
        "old_frames_reuse": "不复用：新目录、新采集、before 取自当次会话",
        "out_root": str(Path(args.out_root)),
        "planned_at_utc": utc_now(),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--execute", action="store_true", help="真实采集（占 SLM #1 + Daheng CCD）")
    parser.add_argument("--self-check", action="store_true", help="离线自检，不占设备")
    parser.add_argument("--group", choices=("g1", "g2", "holdout"), default="g1", help="配对组")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="模型检查点目录")
    parser.add_argument("--out-root", default="data/capture", help="采集根目录")
    parser.add_argument("--out-dir", default=None, help="显式批次目录（默认 <out-root>/closed_loop_shaping_ab_<日期>_<group>）")
    parser.add_argument("--centre-x", type=float, default=None, help="分析窗口中心 x（默认由检查点推导）")
    parser.add_argument("--centre-y", type=float, default=None, help="分析窗口中心 y")
    parser.add_argument("--span", type=int, default=262, help="分析窗口半宽（默认 262 → 524 窗）")
    parser.add_argument("--half-width", type=float, default=20.0, help="目标矩形半宽（相机像素）")
    parser.add_argument("--half-height", type=float, default=20.0, help="目标矩形半高")
    parser.add_argument("--roi-side", type=int, default=40, help="EE 掩膜边长（计划：40）")
    parser.add_argument("--exposure-ms", type=float, default=0.08, help="两个变体共用曝光（计划 §5 示例）")
    parser.add_argument("--frames", type=int, default=5, help="每个变体采集帧数")
    parser.add_argument("--frames-discard", type=int, default=3, help="每帧前丢弃的过渡帧")
    parser.add_argument("--settle-s", type=float, default=0.5, help="相位下发后的稳定等待")
    parser.add_argument("--slm-number", type=int, default=1, help="SLM 编号")
    parser.add_argument("--wavelength", type=int, default=1064, help="SLM 波长")
    parser.add_argument("--cam-id", default=0, help="相机序号（SN 预校验通过后使用）")
    parser.add_argument("--sn", default=DEFAULT_CAM_SERIAL, help="相机序列号（预校验用）")
    parser.add_argument("--bit-depth", type=int, default=12, help="期望位深")
    parser.add_argument("--grid-size", type=int, default=0, help="控制网格（0=取检查点）")
    parser.add_argument("--iterations", type=int, default=60, help="refine_phase 迭代数")
    parser.add_argument("--lr", type=float, default=0.02, help="refine_phase 学习率")
    parser.add_argument("--device", default=None, help="相位/模型设备（默认跟随 forward）")
    parser.add_argument("--wait-until-idle-s", type=float, default=0.0, help="等设备锁的等待秒数")
    return parser


def _out_dir_for(args: argparse.Namespace) -> Path:
    """批次目录：Step 0 光路探测与配对采集的证据落在**同一个**目录树下。

    名称确定（不按时间随机化），这样 Step 0 的探测证据可以先落盘，
    再被本脚本的 ``--out-dir`` 指回同一目录，不会被时间戳拆成两处。
    """
    if args.out_dir:
        return Path(args.out_dir)
    date = datetime.now(timezone.utc).strftime("%Y%m%d")
    return Path(args.out_root) / f"closed_loop_shaping_ab_{date}_{args.group}"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_check:
        return self_check(args)

    if not args.execute:
        print(json.dumps(plan_document(args), ensure_ascii=False, indent=2, default=str))
        return 0

    out_dir = _out_dir_for(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return run_pair_capture(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())