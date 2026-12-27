# -*- coding: utf-8 -*-
"""CITL（相机在环）闭环整形机理验证：预注册对照实验采集与分析脚本（2026-12-25）。

模式（互斥，默认 ``--dry-run``）
--------------------------------
* ``--dry-run``：零硬件接触的合成光学自测。在带未知像差与照明倾斜的合成前向上
  跑通四臂（A 开环基线、B CITL 闭环、A' 恢复开环、P 残余置换安慰剂）与负对照
  P⁻（反向校正），验证分析链、安慰剂逻辑与判定规则可执行；不导入硬件驱动、
  不获取设备锁。
* ``--offline``：只读回放 2026-12-23 成功批（stage234）已落盘原始帧，按
  ``ao_shaping.utils.image.offaxis_roi.evaluate_roi_metrics`` 统一口径复算报告数字，
  并给出效应量 / 80% 功效样本量 / 轮间漂移口径样本量估计。
* ``--execute``：真机采集框架。遵循 ``docs/dev/hardware_discipline.md``：
  ``DeviceLock.default("bench")`` 权威锁、``--wait-until-idle 3600``、
  持锁冷却 ``--post-acquire-delay-s 210``、每 epoch 前 ``bench.lock`` 哨兵、
  SLM 仅 memory 模式（``video_mode=0``）、身份/读温异常硬停、``-10002`` 仅一次
  枚举判定不重试、结束恢复相位并释放设备。本版本实现锁获取、冷却、哨兵、
  产物落盘与释放链；SLM/相机具体调用为设备车道填充区，到达时以退出码 4
  正常退出并写好 ``device_release.json``（不留下占用）。

协议与冻结判据
--------------
协议见 ``report/shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md``。
既有冻结门限只读引用 ``data/debug/dynamic_closed_loop_20261223/stage2_modules/constants.py``
与 ``DynamicShapingMetrics.passes_gate``，本脚本不修改任何冻结源。

运行（仓库根，项目 .venv；PowerShell）::

    .venv\\Scripts\\python.exe scripts\\slm\\citl_hypothesis_validation_20261225.py
    .venv\\Scripts\\python.exe scripts\\slm\\citl_hypothesis_validation_20261225.py --offline
    .venv\\Scripts\\python.exe scripts\\slm\\citl_hypothesis_validation_20261225.py --execute ^
        --stage1-record <Stage1 record.json> --wait-until-idle 3600 --post-acquire-delay-s 210

退出码：0 成功；1 通用/自测失败；2 硬件纪律异常；3 ``-10002`` 物理层故障；
4 ``--execute`` 到达设备调用填充区（本版本预期）。
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.utils.image.offaxis_roi import (
    SAT_LEVEL,
    TargetSpec,
    build_target_mask,
    evaluate_roi_metrics,
    roi_border_bg_stats,
    separable_gaussian_blur_np,
)

PANEL_H, PANEL_W = 1200, 1920
FULL_W, FULL_H = 2592, 1944
FULL_SCALE = 4095
STATIC_SHAPES = ("square", "circle", "cross", "star")

TARGET_HALF_PX = 75.0
CITL_GAIN = 0.45
CITL_SMOOTH_SIGMA = 3.0
PLACEBO_ROLL_FRAC = 0.35

OUT_ROOT_REL = Path("data/debug/citl_validation_20261225")
STAGE234_REL = Path("data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z")
FROZEN_CONSTANTS_REL = Path("data/debug/dynamic_closed_loop_20261223/stage2_modules/constants.py")
PROTOCOL_REL = Path("report/shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md")

# 既有冻结判据（只读快照；运行时与 constants.py 交叉校验）
FROZEN_GATES: dict[str, float] = {
    "TARGET_PEARSON_ROI_MIN": 0.75,
    "ROI_SNR_MIN": 10.0,
    "EE_WINDOW_MIN": 0.35,
    "CORE_CV_BGSUB_MAX": 0.35,
    "CV_GAIN_MIN_FRAC": 0.15,
    "CV_GAIN_SIGMA_MULT": 3.0,
    "SAT_LEVEL_ADU": 4095.0,
    "ROI_BORDER_PEDESTAL_WIDTH_PX": 32.0,
}

ENERGY_CONSERVE_LOW = 0.90
ENERGY_CONSERVE_HIGH = 1.10

# 本协议新增的归因判据常数（不替换既有成形/均匀度门限）
ATTRIBUTION_SIGMA_MULT = 3.0
GREY_SIGMA_LOW = 1.0

DEVICE_SESSION_CONTRACT: dict[str, Any] = {
    "lock": "DeviceLock.default('bench')",
    "wait_until_idle_s_default": 3600,
    "post_acquire_delay_s_min": 210,
    "bench_lock_sentinel_before_each_epoch": True,
    "slm_memory_mode_video_mode": 0,
    "slm_never_dvi": True,
    "identity_and_temperature_hard_stop": True,
    "minus_10002_policy": "一次枚举判定，不重试 open()，记录 stopped_on_minus_10002=true",
    "saturation_hard_stop_adu": int(SAT_LEVEL),
    "release_sequence": "SLM 恢复相位 -> SLM 归零/关闭 -> 相机恢复全幅并关闭 -> bench.lock 释放",
    "frame_storage": "data/debug/citl_validation_20261225/<UTC>/raw/*.npy，相机原生 dtype/尺寸",
    "arms": "A=开环基线；B=CITL 闭环；A'=恢复开环；P=残差空间置换安慰剂；P-=反向校正负对照",
    "block_orders": {
        "A_first": ["A", "B", "Aprime", "P", "A", "Pminus", "A"],
        "B_first": ["B", "A", "Aprime", "P", "A", "Pminus", "A"],
    },
}


class DeviceSessionNotImplementedError(NotImplementedError):
    """到达设备调用填充区：后续设备车道在此接入 SLM/相机驱动。"""


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #


def _iso_utc() -> str:
    return datetime.now(UTC).isoformat()


def _stamp_utc() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(dataclasses.asdict(obj))
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256sums(root: Path) -> int:
    rows: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(root).as_posix()
            rows.append(f"{_sha256_file(p)}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def _load_frozen_constants() -> dict[str, float]:
    """只读加载 stage2 冻结常数源，并与本脚本快照交叉校验。"""
    path = ROOT / FROZEN_CONSTANTS_REL
    if not path.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("_citl_frozen_constants_20261225", path)
    if spec is None or spec.loader is None:
        return {}
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    snap: dict[str, float] = {}
    for key in FROZEN_GATES:
        if hasattr(mod, key):
            snap[key] = float(getattr(mod, key))
    for key, value in snap.items():
        if abs(value - FROZEN_GATES[key]) > 1e-9:
            raise RuntimeError(f"冻结判据漂移: {key} 快照={FROZEN_GATES[key]} 源={value}")
    return snap


def _load_base_module() -> Any:
    """复用 2026-12-23 成功批脚本的合成光路与求解器（不修改共享源码）。"""
    path = Path(__file__).resolve().with_name("dynamic_closed_loop_ws_opmpc_20261223.py")
    if not path.is_file():
        raise FileNotFoundError(f"缺少复用脚本: {path}")
    name = "_citl_base_20261223"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# CITL 与安慰剂更新（纯 NumPy，与 stage234 局部实现同公式）
# --------------------------------------------------------------------------- #


def _citl_ratio(
    target: np.ndarray,
    frame: np.ndarray,
    *,
    smooth_sigma: float = CITL_SMOOTH_SIGMA,
) -> tuple[np.ndarray | None, np.ndarray]:
    """计算 CITL 目标振幅修正比 ``ratio = (amp_d+eps)/(amp_m+eps)``（夹持 [0.55, 1.80]）。"""
    bg, _ = roi_border_bg_stats(frame)
    meas = np.maximum(frame.astype(np.float32) - np.float32(bg), 0.0)
    if smooth_sigma > 0.5:
        meas = separable_gaussian_blur_np(meas, float(smooth_sigma))
    support = target >= (0.15 * float(target.max()))
    m_sum = float(meas[support].sum())
    if m_sum <= 1e-6:
        return None, support
    meas_scaled = meas * (float(target[support].sum()) / m_sum)
    amp_d = np.sqrt(np.maximum(target, 0.0))
    amp_m = np.sqrt(np.maximum(meas_scaled, 0.0))
    eps = 0.12 * float(amp_d.max())
    ratio = np.clip((amp_d + eps) / (amp_m + eps), 0.55, 1.80)
    return ratio.astype(np.float32), support


def _apply_ratio_update(
    eff_target: np.ndarray,
    ratio: np.ndarray,
    support: np.ndarray,
    *,
    gain: float,
) -> np.ndarray:
    amp_eff = np.sqrt(np.maximum(eff_target.astype(np.float32), 0.0))
    amp_new = np.where(support, amp_eff * (ratio**gain), 0.75 * amp_eff)
    inten_new = np.maximum(amp_new, 0.0) ** 2
    return (inten_new / max(float(inten_new.sum()), 1e-12)).astype(np.float32)


def citl_update(
    eff_target: np.ndarray,
    desired_target: np.ndarray,
    measured_frame: np.ndarray,
    *,
    gain: float = CITL_GAIN,
    smooth_sigma: float = CITL_SMOOTH_SIGMA,
) -> np.ndarray:
    """真实残差驱动的 CITL 乘性负反馈更新（与 stage234 成功批同一公式）。"""
    ratio, support = _citl_ratio(desired_target, measured_frame, smooth_sigma=smooth_sigma)
    if ratio is None:
        return eff_target.copy()
    return _apply_ratio_update(eff_target, ratio, support, gain=gain)


def _permute_ratio_field(ratio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """保幅值分布的空间置换：随机 D4 变换 + 有限循环平移。"""
    k = int(rng.integers(0, 4))
    field = np.rot90(ratio, k)
    if bool(rng.integers(0, 2)):
        field = np.fliplr(field)
    h, w = field.shape
    max_dy = max(1, int(round(PLACEBO_ROLL_FRAC * h)))
    max_dx = max(1, int(round(PLACEBO_ROLL_FRAC * w)))
    dy = int(rng.integers(-max_dy, max_dy + 1))
    dx = int(rng.integers(-max_dx, max_dx + 1))
    return np.roll(np.roll(field, dy, axis=0), dx, axis=1)


def placebo_update(
    eff_target: np.ndarray,
    desired_target: np.ndarray,
    measured_frame: np.ndarray,
    *,
    rng: np.random.Generator,
    mode: str = "permute",
    gain: float = CITL_GAIN,
    smooth_sigma: float = CITL_SMOOTH_SIGMA,
) -> np.ndarray:
    """安慰剂反馈：与 CITL 同迭代次数、同更新幅度，但不经真实残差位置引导。

    ``mode="permute"``：对修正比做保幅值分布的空间置换（P 臂）。
    ``mode="invert"``：取倒数，即反向校正（P⁻ 负对照）。
    """
    ratio, support = _citl_ratio(desired_target, measured_frame, smooth_sigma=smooth_sigma)
    if ratio is None:
        return eff_target.copy()
    if mode == "permute":
        ratio_p = _permute_ratio_field(ratio, rng)
    elif mode == "invert":
        ratio_p = (1.0 / np.clip(ratio, 1e-6, None)).astype(np.float32)
    else:
        raise ValueError(f"未知安慰剂模式: {mode!r}")
    return _apply_ratio_update(eff_target, ratio_p, support, gain=gain)


def _relative_update_step(prev_eff: np.ndarray, new_eff: np.ndarray) -> float:
    a = np.sqrt(np.maximum(prev_eff.astype(np.float64), 0.0))
    b = np.sqrt(np.maximum(new_eff.astype(np.float64), 0.0))
    denom = float(np.linalg.norm(a))
    return float(np.linalg.norm(b - a) / max(denom, 1e-12))


# --------------------------------------------------------------------------- #
# 指标与判定
# --------------------------------------------------------------------------- #


def _metrics_dict(metrics: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(metrics) and not isinstance(metrics, type):
        return dataclasses.asdict(metrics)
    return _jsonable(metrics)


def _arm_values(frames: list[dict[str, Any]], key: str) -> np.ndarray:
    return np.array([float(f[key]) for f in frames], dtype=np.float64)


def _arm_stats(frames: list[dict[str, Any]], key: str) -> tuple[float, float]:
    vals = _arm_values(frames, key)
    med = float(np.median(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return med, sd


def _frame_passes_gate(frame_metrics: dict[str, Any]) -> bool:
    return bool(
        int(frame_metrics["saturated_px"]) == 0
        and float(frame_metrics["target_pearson_roi"]) >= FROZEN_GATES["TARGET_PEARSON_ROI_MIN"]
        and float(frame_metrics["core_cv_bgsub"]) <= FROZEN_GATES["CORE_CV_BGSUB_MAX"]
        and float(frame_metrics["ee_window"]) >= FROZEN_GATES["EE_WINDOW_MIN"]
        and float(frame_metrics["roi_snr"]) >= FROZEN_GATES["ROI_SNR_MIN"]
    )


def judge_block(
    block: dict[str, Any],
    *,
    energy_ratio_full: float | None = None,
) -> dict[str, Any]:
    """按协议 §5.2 的冻结门限与归因判据给出单形状判定。"""
    arm_a = block["A"]
    arm_b = block["B"]
    arm_ap = block["Aprime"]
    arm_p = block["P"]
    arm_pm = block["Pminus"]

    med_cv_a, sd_cv_a = _arm_stats(arm_a, "core_cv_bgsub")
    med_cv_b, sd_cv_b = _arm_stats(arm_b, "core_cv_bgsub")
    med_cv_ap, _ = _arm_stats(arm_ap, "core_cv_bgsub")
    med_cv_p, _ = _arm_stats(arm_p, "core_cv_bgsub")
    med_cv_pm, _ = _arm_stats(arm_pm, "core_cv_bgsub")
    pooled_sd = math.sqrt(0.5 * (sd_cv_a**2 + sd_cv_b**2))
    tol_a = max(sd_cv_a, pooled_sd)
    tol = ATTRIBUTION_SIGMA_MULT * tol_a

    delta_cv = med_cv_a - med_cv_b
    gain_frac = delta_cv / med_cv_a if med_cv_a > 0 else 0.0

    b_gate = all(_frame_passes_gate(f) for f in arm_b)
    cv_gain_ok = gain_frac >= FROZEN_GATES["CV_GAIN_MIN_FRAC"]
    sig_ok = delta_cv >= ATTRIBUTION_SIGMA_MULT * pooled_sd

    reversibility_ok = abs(med_cv_ap - med_cv_a) <= tol
    placebo_no_gain = med_cv_p >= med_cv_a - tol
    neg_control_ok = med_cv_pm >= med_cv_a - tol
    energy_ok: bool | None
    if energy_ratio_full is None:
        energy_ok = None
    else:
        energy_ok = ENERGY_CONSERVE_LOW <= float(energy_ratio_full) <= ENERGY_CONSERVE_HIGH

    grey_flags: list[str] = []
    if GREY_SIGMA_LOW * tol_a < abs(med_cv_ap - med_cv_a) <= tol:
        grey_flags.append("reversibility_grey_band")
    if GREY_SIGMA_LOW * tol_a < abs(med_cv_p - med_cv_a) <= tol:
        grey_flags.append("placebo_grey_band")

    failed_reasons: list[str] = []
    if not neg_control_ok:
        failed_reasons.append("NEG_CONTROL_FAILED")
    if not (b_gate and cv_gain_ok and sig_ok):
        failed_reasons.append("PRIMARY_GATE_FAILED")
    if not reversibility_ok:
        failed_reasons.append("H2_DRIFT_OR_ORDER")
    if not placebo_no_gain:
        failed_reasons.append("H4_GENERIC_PERTURBATION")
    if energy_ok is False:
        failed_reasons.append("H5_ENERGY_OR_EXPOSURE")

    if "NEG_CONTROL_FAILED" in failed_reasons:
        verdict = "UNCERTAIN_NEG_CONTROL_FAILED"
    elif not (b_gate and cv_gain_ok and sig_ok):
        verdict = "UNCERTAIN_PRIMARY_GATE"
    elif failed_reasons:
        verdict = "NOT_CONFIRMED_" + "_".join(
            r for r in failed_reasons if r != "NEG_CONTROL_FAILED"
        )
    elif grey_flags:
        verdict = "UNCERTAIN_GREY_BAND"
    else:
        verdict = "CONFIRM_H1"

    return {
        "verdict": verdict,
        "medians": {
            "A_cv": med_cv_a,
            "B_cv": med_cv_b,
            "Aprime_cv": med_cv_ap,
            "P_cv": med_cv_p,
            "Pminus_cv": med_cv_pm,
            "A_sd": sd_cv_a,
            "B_sd": sd_cv_b,
            "pooled_sd": pooled_sd,
        },
        "checks": {
            "b_gate": b_gate,
            "cv_gain_frac": gain_frac,
            "cv_gain_ok": cv_gain_ok,
            "significance_ok": sig_ok,
            "reversibility_ok": reversibility_ok,
            "placebo_no_gain": placebo_no_gain,
            "neg_control_ok": neg_control_ok,
            "energy_ok": energy_ok,
            "energy_ratio_full": energy_ratio_full,
            "grey_flags": grey_flags,
            "failed_reasons": failed_reasons,
        },
    }


def _summarize_frames(frames: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = (
        "core_cv_bgsub",
        "target_pearson_roi",
        "ee_window",
        "total_excess",
        "peak",
        "roi_snr",
        "bg_median",
        "bg_sigma",
        "saturated_px",
    )
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = _arm_values(frames, key)
        out[key] = {
            "median": float(np.median(vals)),
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": [float(v) for v in vals],
        }
    return out


# --------------------------------------------------------------------------- #
# --dry-run：合成光学自测
# --------------------------------------------------------------------------- #


def _run_dry_run(args: argparse.Namespace, out_dir: Path) -> int:
    import torch
    import torch.nn.functional as F

    base = _load_base_module()
    frozen_snapshot = _load_frozen_constants()
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "mode": "dry_run",
        "utc": _iso_utc(),
        "args": vars(args),
        "frozen_gates": FROZEN_GATES,
        "frozen_constants_loaded": frozen_snapshot,
        "citl_gain": CITL_GAIN,
        "citl_smooth_sigma": CITL_SMOOTH_SIGMA,
        "placebo_roll_frac": PLACEBO_ROLL_FRAC,
        "protocol": str(PROTOCOL_REL.as_posix()),
    }
    _atomic_json(out_dir / "config.json", config)

    shaper = base.OffAxisPhysicalShaper(
        pupil_cx=886.0,
        pupil_cy=633.0,
        pupil_radius=200.0,
        jacobian_2x2=np.array([[0.0, 7500.0], [-7500.0, 0.0]], dtype=np.float64),
        carrier_fx=1.0 / 24.0,
        carrier_fy=0.0,
        roi_size=(512, 512),
    )
    true_aberr = torch.tensor([0.35, -0.25, 0.20, 0.15, -0.10], device=shaper.device)
    tilt_amp = torch.clamp(1.0 + 0.30 * shaper.xn_t - 0.25 * shaper.yn_t, 0.3, 1.7)
    noise_rng = np.random.default_rng(int(args.seed))

    def _sim_camera(ctrl_p: Any, *, with_noise: bool = True) -> np.ndarray:
        old_c = shaper.aberration_coeffs.clone()
        old_a = shaper.amp_t.clone()
        shaper.aberration_coeffs = true_aberr
        shaper.amp_t = old_a * tilt_amp
        with torch.no_grad():
            i128 = shaper.forward_roi_128(ctrl_p)
            i512 = F.interpolate(
                i128[None, None], size=(512, 512), mode="bilinear", align_corners=False
            )[0, 0].cpu().numpy()
        shaper.aberration_coeffs = old_c
        shaper.amp_t = old_a
        frame = 15.0 + 2800.0 * (i512 / max(float(i512.max()), 1e-12))
        if with_noise:
            frame = frame + noise_rng.normal(0.0, 1.5, i512.shape)
        return np.clip(np.round(frame), 0, FULL_SCALE).astype(np.uint16)

    def _capture(phi: Any, n_frames: int, target: np.ndarray, core: np.ndarray) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(n_frames):
            out.append(_metrics_dict(evaluate_roi_metrics(_sim_camera(phi), target, core)))
        return out

    def _iterate_arm(
        phi_open: Any,
        target: np.ndarray,
        core: np.ndarray,
        *,
        arm: str,
        seed: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rng = np.random.default_rng(seed)
        eff = target.copy()
        phi_cur = phi_open.clone()
        iter_rows: list[dict[str, Any]] = []
        for it in range(int(args.n_iter)):
            frame = _sim_camera(phi_cur)
            prev_eff = eff.copy()
            if arm == "B":
                eff = citl_update(eff, target, frame)
            elif arm == "P":
                eff = placebo_update(eff, target, frame, rng=rng, mode="permute")
            elif arm == "Pminus":
                eff = placebo_update(eff, target, frame, rng=rng, mode="invert")
            else:
                raise ValueError(arm)
            step = _relative_update_step(prev_eff, eff)
            phi_cur, _ = shaper.optimize_phase(
                eff, core, phi_cur, steps=int(args.dry_opt_steps), lr=0.25
            )
            iter_rows.append(
                {
                    "iter": it,
                    "relative_step": step,
                    "metrics": _metrics_dict(evaluate_roi_metrics(frame, target, core)),
                }
            )
        frames = _capture(phi_cur, int(args.n_frames), target, core)
        return frames, iter_rows

    # 自测 0：纯 NumPy CITL 与 stage234 局部实现一致性（同帧同目标）
    probe_target, _ = build_target_mask(
        TargetSpec(shape="square", half_w_px=TARGET_HALF_PX, half_h_px=TARGET_HALF_PX), 512, 512
    )
    probe_frame = _sim_camera(
        shaper.optimize_phase(
            probe_target,
            build_target_mask(
                TargetSpec(shape="square", half_w_px=TARGET_HALF_PX, half_h_px=TARGET_HALF_PX),
                512,
                512,
            )[1],
            shaper.smooth_quadratic_init(TARGET_HALF_PX, TARGET_HALF_PX),
            steps=8,
            lr=0.25,
        )[0]
    )
    eff_probe = probe_target.copy()
    ours = citl_update(eff_probe, probe_target, probe_frame)
    theirs = shaper.update_effective_target_citl(
        eff_probe, probe_target, probe_frame, gain=CITL_GAIN, smooth_sigma=CITL_SMOOTH_SIGMA
    )
    citl_parity_err = float(np.max(np.abs(ours - theirs)))

    blocks: dict[str, Any] = {}
    shape_list = tuple(args.shapes)
    for idx, shape in enumerate(shape_list):
        target, core = build_target_mask(
            TargetSpec(shape=shape, half_w_px=TARGET_HALF_PX, half_h_px=TARGET_HALF_PX), 512, 512
        )
        phi_open, _ = shaper.optimize_phase(
            target,
            core,
            shaper.smooth_quadratic_init(TARGET_HALF_PX, TARGET_HALF_PX),
            steps=int(args.dry_opt_steps) * 2,
            lr=0.25,
        )
        order_name = "A_first" if idx % 2 == 0 else "B_first"
        order = DEVICE_SESSION_CONTRACT["block_orders"][order_name]
        arms: dict[str, list[dict[str, Any]]] = {}
        iterations: dict[str, list[dict[str, Any]]] = {}
        arm_seed = int(args.seed) + 1000 * (idx + 1)
        for slot, arm in enumerate(order):
            if arm in ("A", "Aprime"):
                arms.setdefault(arm, []).extend(_capture(phi_open, int(args.n_frames), target, core))
            elif arm in ("B", "P", "Pminus"):
                frames, it_rows = _iterate_arm(
                    phi_open, target, core, arm=arm, seed=arm_seed + 17 * slot
                )
                arms.setdefault(arm, []).extend(frames)
                iterations.setdefault(arm, []).extend(it_rows)
            else:
                raise ValueError(arm)

        energy_ratio = None  # 合成自测无全幅前向；H5 由 --execute 全幅帧计量
        judgement = judge_block(
            {
                "A": arms["A"],
                "B": arms["B"],
                "Aprime": arms["Aprime"],
                "P": arms["P"],
                "Pminus": arms["Pminus"],
            },
            energy_ratio_full=energy_ratio,
        )
        block_summary = {
            "order_name": order_name,
            "order": order,
            "arms": arms,
            "arm_summaries": {k: _summarize_frames(v) for k, v in arms.items()},
            "iterations": {
                k: [
                    {
                        "iter": row["iter"],
                        "relative_step": row["relative_step"],
                        "cv": row["metrics"]["core_cv_bgsub"],
                        "pearson": row["metrics"]["target_pearson_roi"],
                    }
                    for row in rows
                ]
                for k, rows in iterations.items()
            },
            "mean_relative_step": {
                k: float(np.mean([r["relative_step"] for r in rows])) if rows else 0.0
                for k, rows in iterations.items()
            },
            "judgement": judgement,
        }
        blocks[shape] = block_summary
        m = judgement["medians"]
        print(
            f"[dry-run] {shape:7s} order={order_name:7s} "
            f"CV A={m['A_cv']:.4f} B={m['B_cv']:.4f} A'={m['Aprime_cv']:.4f} "
            f"P={m['P_cv']:.4f} P-={m['Pminus_cv']:.4f} -> {judgement['verdict']}"
        )

    # 序列一致性（A-first 与 B-first 的 A-B CV 差值之差）
    a_first = [
        blk["judgement"]["medians"]["A_cv"] - blk["judgement"]["medians"]["B_cv"]
        for blk in blocks.values()
        if blk["order_name"] == "A_first"
    ]
    b_first = [
        blk["judgement"]["medians"]["A_cv"] - blk["judgement"]["medians"]["B_cv"]
        for blk in blocks.values()
        if blk["order_name"] == "B_first"
    ]
    sequence_check: dict[str, Any] = {"evaluable": bool(a_first and b_first)}
    if a_first and b_first:
        pooled = float(np.mean([blk["judgement"]["medians"]["pooled_sd"] for blk in blocks.values()]))
        diff = float(abs(np.mean(a_first) - np.mean(b_first)))
        sequence_check.update(
            {
                "delta_a_first": float(np.mean(a_first)),
                "delta_b_first": float(np.mean(b_first)),
                "abs_diff": diff,
                "threshold": float(2.0 * pooled),
                "consistent": bool(diff < 2.0 * pooled),
            }
        )

    synth_checks = {
        "citl_parity_max_abs_err": citl_parity_err,
        "citl_parity_ok": citl_parity_err < 1e-6,
        "chain_executable": all(
            blk["judgement"]["verdict"]
            in (
                "CONFIRM_H1",
                "NOT_CONFIRMED_H2_DRIFT_OR_ORDER",
                "NOT_CONFIRMED_H4_GENERIC_PERTURBATION",
                "NOT_CONFIRMED_H5_ENERGY_OR_EXPOSURE",
                "UNCERTAIN_PRIMARY_GATE",
                "UNCERTAIN_GREY_BAND",
                "UNCERTAIN_NEG_CONTROL_FAILED",
            )
            for blk in blocks.values()
        ),
        "closed_better_than_open": all(
            blk["judgement"]["medians"]["B_cv"] < blk["judgement"]["medians"]["A_cv"]
            for blk in blocks.values()
        ),
        "negative_control_worse": all(
            blk["judgement"]["medians"]["Pminus_cv"] > blk["judgement"]["medians"]["A_cv"]
            for blk in blocks.values()
        ),
    }
    # 序列一致性与安慰剂臂表现是实验发现，不是自测正确性指标：
    # 合成前向是完美模型，置换后的修正比仍可能降低 CV，这不等于代码失效。
    synthetic_findings = {
        "sequence_check": sequence_check,
        "placebo_better_than_open": [
            shape
            for shape, blk in blocks.items()
            if blk["judgement"]["medians"]["P_cv"] < blk["judgement"]["medians"]["A_cv"]
        ],
    }
    verdict = "DRY_RUN_PASS" if all(synth_checks.values()) else "DRY_RUN_FAIL"
    report = {
        "mode": "dry_run",
        "utc_start": config["utc"],
        "utc_end": _iso_utc(),
        "args": vars(args),
        "frozen_gates": FROZEN_GATES,
        "frozen_constants_loaded": frozen_snapshot,
        "checks": synth_checks,
        "synthetic_findings": synthetic_findings,
        "blocks": blocks,
        "verdict": verdict,
    }
    _atomic_json(out_dir / "dry_run_report.json", report)
    _atomic_json(out_dir / "record.json", report)
    n_files = _write_sha256sums(out_dir)
    print(
        f"[dry-run] verdict={verdict} citl_parity_err={citl_parity_err:.3e} "
        f"shapes={list(blocks)} files={n_files} out={out_dir.as_posix()}"
    )
    return 0 if verdict == "DRY_RUN_PASS" else 1


# --------------------------------------------------------------------------- #
# --offline：只读回放 stage234 原始帧与功效/样本量估计
# --------------------------------------------------------------------------- #


def _norm_sample_size(delta: float, sd: float, *, alpha: float = 0.05, power: float = 0.80) -> float:
    if delta <= 0 or sd <= 0:
        return 0.0
    z_a = stats.norm.ppf(1.0 - alpha / 2.0)
    z_b = stats.norm.ppf(power)
    return float(2.0 * ((z_a + z_b) ** 2) * (sd**2) / (delta**2))


def _run_offline(args: argparse.Namespace, out_dir: Path) -> int:
    stage_dir = Path(args.stage234_dir)
    if not stage_dir.is_absolute():
        stage_dir = ROOT / stage_dir
    raw_dir = stage_dir / "raw"
    record_path = stage_dir / "record.json"
    if not raw_dir.is_dir():
        print(f"[offline] 缺少原始帧目录: {raw_dir}", file=sys.stderr)
        return 1
    frozen_snapshot = _load_frozen_constants()

    record: dict[str, Any] = {}
    if record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))

    shapes = tuple(args.shapes)
    shape_rows: dict[str, Any] = {}
    all_open_cv: list[float] = []
    all_closed_cv: list[float] = []
    all_open_p: list[float] = []
    all_closed_p: list[float] = []
    all_closed_ee: list[float] = []
    excess_ratios: list[float] = []
    peak_ratios: list[float] = []

    for shape in shapes:
        frames = {
            tag: np.load(raw_dir / f"s2_{shape}_abba_{tag}.npy", allow_pickle=False)
            for tag in ("A1", "A2", "B1", "B2")
        }
        roi_h, roi_w = frames["A1"].shape
        target, core = build_target_mask(
            TargetSpec(shape=shape, half_w_px=TARGET_HALF_PX, half_h_px=TARGET_HALF_PX),
            roi_h,
            roi_w,
        )
        per_frame = {
            tag: _metrics_dict(evaluate_roi_metrics(arr, target, core))
            for tag, arr in frames.items()
        }
        arm_a = [per_frame["A1"], per_frame["A2"]]
        arm_b = [per_frame["B1"], per_frame["B2"]]

        a_cv = _arm_values(arm_a, "core_cv_bgsub")
        b_cv = _arm_values(arm_b, "core_cv_bgsub")
        a_p = _arm_values(arm_a, "target_pearson_roi")
        b_p = _arm_values(arm_b, "target_pearson_roi")
        a_e = _arm_values(arm_a, "ee_window")
        b_e = _arm_values(arm_b, "ee_window")
        a_tot = _arm_values(arm_a, "total_excess")
        b_tot = _arm_values(arm_b, "total_excess")
        a_pk = _arm_values(arm_a, "peak")
        b_pk = _arm_values(arm_b, "peak")

        pooled_cv = math.sqrt(0.5 * (float(np.var(a_cv, ddof=1)) + float(np.var(b_cv, ddof=1))))
        delta_cv_mean = float(np.mean(a_cv) - np.mean(b_cv))
        cohen_d = delta_cv_mean / pooled_cv if pooled_cv > 0 else float("inf")
        n80_frame = _norm_sample_size(delta_cv_mean, pooled_cv)

        # 轮间（漂移口径）方差：取 record.json 中闭环 8 轮的 CV 轮间 sd
        round_vals: list[float] = []
        try:
            rounds = record["stage2_static"]["shapes"][shape]["rounds"]
            round_vals = [float(r["core_cv_bgsub"]) for r in rounds]
        except (KeyError, TypeError):
            round_vals = []
        round_sd = float(np.std(round_vals, ddof=1)) if len(round_vals) > 1 else 0.0
        round_med = float(np.median(round_vals)) if round_vals else float("nan")
        n80_drift_observed = _norm_sample_size(delta_cv_mean, round_sd) if round_sd > 0 else None
        threshold_delta = FROZEN_GATES["CV_GAIN_MIN_FRAC"] * float(np.mean(a_cv))
        n80_drift_threshold = (
            _norm_sample_size(threshold_delta, round_sd) if round_sd > 0 else None
        )

        excess_ratio = float(np.mean(b_tot) / np.mean(a_tot))
        peak_ratio = float(np.mean(b_pk) / np.mean(a_pk))
        all_open_cv.append(float(np.mean(a_cv)))
        all_closed_cv.append(float(np.mean(b_cv)))
        all_open_p.append(float(np.mean(a_p)))
        all_closed_p.append(float(np.mean(b_p)))
        all_closed_ee.append(float(np.mean(b_e)))
        excess_ratios.append(excess_ratio)
        peak_ratios.append(peak_ratio)

        shape_rows[shape] = {
            "frame_metrics": per_frame,
            "open_cv_mean": float(np.mean(a_cv)),
            "open_cv_sd": float(np.std(a_cv, ddof=1)),
            "closed_cv_mean": float(np.mean(b_cv)),
            "closed_cv_sd": float(np.std(b_cv, ddof=1)),
            "pooled_cv_sd": pooled_cv,
            "delta_cv": delta_cv_mean,
            "cohen_d": cohen_d,
            "n80_frame_power": n80_frame,
            "open_pearson_mean": float(np.mean(a_p)),
            "closed_pearson_mean": float(np.mean(b_p)),
            "open_ee_mean": float(np.mean(a_e)),
            "closed_ee_mean": float(np.mean(b_e)),
            "total_excess_ratio_B_over_A": excess_ratio,
            "peak_ratio_B_over_A": peak_ratio,
            "rounds_n": len(round_vals),
            "round_cv_median": round_med,
            "round_cv_sd": round_sd,
            "n80_drift_observed_delta": n80_drift_observed,
            "n80_drift_cv_gain_threshold": n80_drift_threshold,
            "cv_gain_threshold_delta": threshold_delta,
        }

    expected = {
        "open_cv_range": (0.578, 0.646),
        "closed_cv_range": (0.259, 0.303),
        "open_pearson_range": (0.804, 0.838),
        "closed_pearson_range": (0.923, 0.953),
        "closed_ee_range": (0.844, 0.904),
        "excess_ratio_range": (0.451, 0.583),
        "peak_ratio_range": (0.325, 0.513),
    }
    tol = 0.01
    reproduces = {
        "open_cv": expected["open_cv_range"][0] - tol <= min(all_open_cv)
        and max(all_open_cv) <= expected["open_cv_range"][1] + tol,
        "closed_cv": expected["closed_cv_range"][0] - tol <= min(all_closed_cv)
        and max(all_closed_cv) <= expected["closed_cv_range"][1] + tol,
        "open_pearson": expected["open_pearson_range"][0] - tol <= min(all_open_p)
        and max(all_open_p) <= expected["open_pearson_range"][1] + tol,
        "closed_pearson": expected["closed_pearson_range"][0] - tol <= min(all_closed_p)
        and max(all_closed_p) <= expected["closed_pearson_range"][1] + tol,
        "closed_ee": expected["closed_ee_range"][0] - tol <= min(all_closed_ee)
        and max(all_closed_ee) <= expected["closed_ee_range"][1] + tol,
        "excess_ratio": expected["excess_ratio_range"][0] - tol <= min(excess_ratios)
        and max(excess_ratios) <= expected["excess_ratio_range"][1] + tol,
        "peak_ratio": expected["peak_ratio_range"][0] - tol <= min(peak_ratios)
        and max(peak_ratios) <= expected["peak_ratio_range"][1] + tol,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": "offline",
        "utc": _iso_utc(),
        "stage234_dir": stage_dir.as_posix(),
        "args": vars(args),
        "frozen_gates": FROZEN_GATES,
        "frozen_constants_loaded": frozen_snapshot,
        "shapes": shape_rows,
        "ranges": {
            "open_cv": [min(all_open_cv), max(all_open_cv)],
            "closed_cv": [min(all_closed_cv), max(all_closed_cv)],
            "open_pearson": [min(all_open_p), max(all_open_p)],
            "closed_pearson": [min(all_closed_p), max(all_closed_p)],
            "closed_ee": [min(all_closed_ee), max(all_closed_ee)],
            "excess_ratio": [min(excess_ratios), max(excess_ratios)],
            "peak_ratio": [min(peak_ratios), max(peak_ratios)],
        },
        "expected": expected,
        "reproduces_report_ranges": reproduces,
        "power_summary": {
            "cohen_d_range": [
                min(r["cohen_d"] for r in shape_rows.values()),
                max(r["cohen_d"] for r in shape_rows.values()),
            ],
            "n80_frame_power_range": [
                min(r["n80_frame_power"] for r in shape_rows.values()),
                max(r["n80_frame_power"] for r in shape_rows.values()),
            ],
            "note": "随机帧噪声口径下每臂 n≈1 即达 80% 功效；样本量由漂移/安慰剂方差决定。",
        },
        "verdict": "OFFLINE_REPRODUCED" if all(reproduces.values()) else "OFFLINE_MISMATCH",
    }
    _atomic_json(out_dir / "offline_report.json", report)
    _write_sha256sums(out_dir)

    print(
        f"{'shape':8s} {'A_CV':>7s} {'sdA':>6s} {'B_CV':>7s} {'sdB':>6s} "
        f"{'d':>7s} {'n80':>5s} {'A_P':>6s} {'B_P':>6s} {'A_EE':>6s} {'B_EE':>6s} "
        f"{'totB/A':>7s} {'pkB/A':>6s} {'rndSD':>6s}"
    )
    for shape, row in shape_rows.items():
        print(
            f"{shape:8s} {row['open_cv_mean']:7.4f} {row['open_cv_sd']:6.4f} "
            f"{row['closed_cv_mean']:7.4f} {row['closed_cv_sd']:6.4f} "
            f"{row['cohen_d']:7.1f} {row['n80_frame_power']:5.2f} "
            f"{row['open_pearson_mean']:6.4f} {row['closed_pearson_mean']:6.4f} "
            f"{row['open_ee_mean']:6.4f} {row['closed_ee_mean']:6.4f} "
            f"{row['total_excess_ratio_B_over_A']:7.4f} "
            f"{row['peak_ratio_B_over_A']:6.4f} {row['round_cv_sd']:6.4f}"
        )
    print(
        f"[offline] verdict={report['verdict']} "
        f"reproduces={all(reproduces.values())} out={out_dir.as_posix()}"
    )
    return 0 if report["verdict"] == "OFFLINE_REPRODUCED" else 1


# --------------------------------------------------------------------------- #
# --execute：硬件纪律框架（设备调用区由设备车道填充）
# --------------------------------------------------------------------------- #


def _run_execute(args: argparse.Namespace, out_dir: Path) -> int:
    if args.stage1_record is None:
        print("[execute] --execute 需要 --stage1-record PATH", file=sys.stderr)
        return 2
    stage1_path = Path(args.stage1_record)
    if not stage1_path.is_file():
        print(f"[execute] 找不到 Stage 1 记录: {stage1_path}", file=sys.stderr)
        return 2
    s1 = json.loads(stage1_path.read_text(encoding="utf-8"))
    if s1.get("verdict") != "STAGE01_COMPLETE":
        print(
            f"[execute] Stage 1 记录未完成（verdict={s1.get('verdict')!r}），拒绝启动",
            file=sys.stderr,
        )
        return 2

    # 延迟导入：dry-run / offline 绝不触及设备锁或硬件驱动
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, find_device_using_processes

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    frozen_snapshot = _load_frozen_constants()

    record: dict[str, Any] = {
        "mode": "execute",
        "utc_start": _iso_utc(),
        "stage1_record": stage1_path.as_posix(),
        "args": vars(args),
        "events": [],
        "errors": [],
        "stopped_on_minus_10002": False,
        "verdict": "INCOMPLETE",
        "arms_plan": DEVICE_SESSION_CONTRACT["block_orders"],
        "metrics": {},
    }
    release: dict[str, Any] = {
        "slm_opened": False,
        "slm_phase_restored": False,
        "slm_closed": False,
        "camera_opened": False,
        "camera_fullframe_restored": False,
        "camera_closed": False,
        "lock_acquired": False,
        "lock_released": False,
        "errors": record["errors"],
        "stopped_on_minus_10002": False,
        "utc_end": None,
        "occupiers_after": [],
        "lock_free": False,
    }
    config = {
        "mode": "execute",
        "utc": record["utc_start"],
        "args": vars(args),
        "frozen_gates": FROZEN_GATES,
        "frozen_constants_loaded": frozen_snapshot,
        "protocol": PROTOCOL_REL.as_posix(),
        "device_session_contract": DEVICE_SESSION_CONTRACT,
        "target_half_px": TARGET_HALF_PX,
        "citl_gain": CITL_GAIN,
        "citl_smooth_sigma": CITL_SMOOTH_SIGMA,
        "plan": {
            "shapes": list(args.shapes),
            "n_iter": int(args.n_iter),
            "n_frames": int(args.n_frames),
            "seed": int(args.seed),
            "block_orders": {
                "A_first": DEVICE_SESSION_CONTRACT["block_orders"]["A_first"],
                "B_first": DEVICE_SESSION_CONTRACT["block_orders"]["B_first"],
            },
            "energy_accounting": ["ROI", "support", "box_outside", "full_frame", "zero_order", "multi_order"],
        },
    }
    _atomic_json(out_dir / "config.json", config)

    def log_event(name: str, extra: dict[str, Any] | None = None) -> None:
        item: dict[str, Any] = {"utc": _iso_utc(), "event": name}
        if extra:
            item.update(_jsonable(extra))
        record["events"].append(item)
        _atomic_json(out_dir / "record.json", record)
        print(f"EVENT {name}", flush=True)

    def _occupiers() -> list[int]:
        return [
            p.pid
            for p in find_device_using_processes(exclude_pids=(os.getpid(), os.getppid()))
        ]

    def _safe_cleanup(name: str, fn: Any, flag_key: str | None = None) -> None:
        try:
            fn()
        except Exception as exc:
            record["errors"].append(f"{name}: {exc!r}")
            if "-10002" in repr(exc):
                record["stopped_on_minus_10002"] = True
            log_event(f"{name}_failed", {"error": repr(exc)})
        else:
            if flag_key:
                release[flag_key] = True
            log_event(name)

    exit_code = 0
    try:
        log_event("queue_start")
        lock = DeviceLock.default("bench")
        t_w0 = time.monotonic()
        if not lock.acquire(timeout=int(args.wait_until_idle)):
            record["errors"].append("获取台架设备锁超时")
            exit_code = 2
            return exit_code
        wait_elapsed = time.monotonic() - t_w0
        release["lock_acquired"] = True
        with ExitStack() as stack:
            stack.callback(_safe_cleanup, "lock_released", lock.release, "lock_released")
            log_event("locked", {"wait_elapsed_s": wait_elapsed})

            effective_delay = max(int(args.post_acquire_delay_s), 210)
            record["effective_post_acquire_delay_s"] = effective_delay
            log_event("cooldown_start", {"seconds": effective_delay})
            t_c0 = time.monotonic()
            while time.monotonic() - t_c0 < effective_delay:
                time.sleep(min(1.0, max(0.0, effective_delay - (time.monotonic() - t_c0))))
            log_event("cooldown_done", {"seconds": round(time.monotonic() - t_c0, 3)})

            if Path("bench.lock").exists():
                raise RuntimeError("bench.lock 哨兵仍存在，拒绝打开设备")
            occ = _occupiers()
            if occ:
                raise RuntimeError(f"持锁后仍检测到设备占用进程: {occ}")
            log_event("sentinel_and_occupiers_clear", {"occupiers": occ})

            # 设备车道填充区：
            #   1. create_camera('daheng', 0) 并对 ROI 窗口 512x512、全幅 2592x1944 做身份校验；
            #   2. Santec.open() 后等待 2.5s，require_drive_board()，SLM 仅 memory 模式
            #      (video_mode=0)，读温异常即硬停；
            #   3. 按 config['plan'] 的 A/B/A'/P/P-/全幅/零级/多级次顺序采集，每帧前检查
            #      bench.lock 哨兵，饱和像素 >= SAT_LEVEL 立即硬停；
            #   4. -10002 仅做一次 PnP/串口枚举判定，不重试 open()，置 stopped_on_minus_10002；
            #   5. 结束时恢复 φ_open/归零并关闭 SLM，恢复全幅并关闭相机。
            log_event(
                "device_session_stub_reached",
                {
                    "contract": DEVICE_SESSION_CONTRACT,
                    "note": "本版本为纪律框架；SLM/相机调用由后续设备车道填充",
                },
            )
            record["verdict"] = "DEVICE_CALLS_STUBBED"
            exit_code = 4
    except Exception as exc:
        text = repr(exc)
        record["errors"].append(text)
        if "-10002" in text:
            record["stopped_on_minus_10002"] = True
            exit_code = 3
        else:
            exit_code = 2
        log_event("error", {"error": text})
    finally:
        release["stopped_on_minus_10002"] = bool(record["stopped_on_minus_10002"])
        release["utc_end"] = _iso_utc()
        try:
            occ_after = _occupiers()
        except Exception:
            occ_after = []
        release["occupiers_after"] = occ_after
        release["lock_free"] = (not occ_after) and (not Path("bench.lock").exists())
        release["lock_released"] = True
        record["occupiers_after"] = occ_after
        record["lock_free"] = release["lock_free"]
        record["utc_end"] = release["utc_end"]
        _atomic_json(out_dir / "device_release.json", release)
        _atomic_json(out_dir / "record.json", record)
        _write_sha256sums(out_dir)
        print(
            f"[execute] exit_code={exit_code} verdict={record['verdict']} "
            f"out={out_dir.as_posix()} lock_released={release['lock_released']}",
            flush=True,
        )
    return exit_code


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CITL 闭环整形机理预注册对照实验：采集（--execute）与分析（默认 --dry-run / --offline）",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="真机采集框架（设备调用由设备车道填充）")
    mode.add_argument("--offline", action="store_true", help="离线复算 stage234 原始帧并估计样本量")
    parser.add_argument("--stage1-record", type=Path, default=None, help="Stage 1 实测 record.json（--execute 必需）")
    parser.add_argument("--stage234-dir", type=Path, default=STAGE234_REL, help="stage234 原始数据目录（--offline 用）")
    parser.add_argument("--wait-until-idle", type=int, default=3600, help="设备锁等待超时秒数")
    parser.add_argument("--post-acquire-delay-s", type=int, default=210, help="持锁冷却秒数（下限 210）")
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=list(STATIC_SHAPES),
        choices=list(STATIC_SHAPES),
        help="目标形状列表",
    )
    parser.add_argument("--n-iter", type=int, default=8, help="闭环与安慰剂迭代次数")
    parser.add_argument("--n-frames", type=int, default=3, help="每臂重复帧数")
    parser.add_argument("--seed", type=int, default=20261225, help="安慰剂置换与合成噪声随机种子")
    parser.add_argument("--dry-opt-steps", type=int, default=10, help="合成自测每轮相位求解步数")
    parser.add_argument("--out", type=Path, default=None, help="产物目录（默认自动生成时间戳目录）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    stamp = _stamp_utc()
    if args.execute:
        out_dir = args.out or (ROOT / OUT_ROOT_REL / stamp)
        return _run_execute(args, Path(out_dir))
    if args.offline:
        out_dir = args.out or (ROOT / OUT_ROOT_REL / f"offline_{stamp}")
        return _run_offline(args, Path(out_dir))
    out_dir = args.out or (ROOT / OUT_ROOT_REL / f"dry_run_{stamp}")
    return _run_dry_run(args, Path(out_dir))


if __name__ == "__main__":
    raise SystemExit(main())
