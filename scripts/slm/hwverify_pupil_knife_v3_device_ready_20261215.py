"""旋转后光瞳中心刀口复测 v3 的设备就绪包装脚本（2026-12-15）。

默认安全模式 ``--dry-run``：纯离线，绝不导入/打开/占用 SLM、CCD、激光，
输出下次可上机命令、前置检查清单、冻结常量与 ``config.json`` 预演，落盘到
``data/debug/target_phase_next_capture_20261215/knife_v3_device_ready_dryrun.json``。

``--verify``：离线核对冻结预注册与既有 v3 脚本的 ``simulate`` / ``offline-run``
路径，记录冻结计划偏差与取证结果，落盘到
``data/debug/target_phase_next_capture_20261215/knife_v3_verify.md``。

``--device``：显式设备采集（须用户手动释放设备后执行）。纪律：
  * 采前写 ``config.json`` 冻结 HALVES、扫描、曝光、几何、零级测量方案、
    判据版本与来源 SHA；
  * ``DeviceLock`` + ``wait_until_idle``（默认 900 s）+ 持锁空等
    ``--post-acquire-delay-s``（默认 210 s）后才开设备；
  * ``require_drive_board_entry``，且全程只有一次 ``Santec.open``
    （wavelength=1064），不在板卡入口前额外探针打开；
  * 曝光真传给 ``create_camera``；默认保留原平场调曝光与
    ``_grab_with_retake`` 收帧路径；显式 ``--pre-tune-exposure`` 时，先在平场及
    X/Y 首点参考相位上调到共同不饱和曝光，随后扫描软件锁定曝光、禁止 retake；
  * 本次采集内用同曝光平场帧实测零级泄漏，按半宽/轴归一化后显式扣除，
    绝不沿用 r1 常量；
  * 输出目录必须为新目录/空目录，非空（含 r1）拒绝，防止覆盖；
  * ``finally`` 关闭 SLM、关闭 CCD、释放锁，写正向
    ``device_release.json``（slm_closed / camera_closed / lock_released 三 true）
    与 manifest cleanup；
  * 判据顺序：先 G1–G6 设计门，门过才判 V1–V8；未过不得标通过。

实现只复用既有 v3/v2/edge/S1b/S2b1 的常数与纯函数；本脚本不新增 FFT，不使用
disk blaze，也不把任何 blaze 当 transfer 基线。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

WRAPPER_PATH = Path(__file__).resolve()
V3_SCRIPT_REL = Path("scripts") / "slm" / "hwverify_pupil_knife_v3_20261215.py"
V3_SCRIPT = REPO_ROOT / V3_SCRIPT_REL
PREREG_REL = Path("docs") / "dev" / "plans" / "pupil_centre_knife_recheck_prereg_v3_20261215.md"
PREREG_PATH = REPO_ROOT / PREREG_REL
EXPOSURE_ADDENDUM_REL = (
    Path("docs")
    / "dev"
    / "plans"
    / "pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md"
)
EXPOSURE_ADDENDUM_PATH = REPO_ROOT / EXPOSURE_ADDENDUM_REL
R1_DIR = REPO_ROOT / "data" / "capture" / "pupil_geom_rotation_20261214" / "knife_recheck_r1"
DEBUG_DIR = REPO_ROOT / "data" / "debug" / "target_phase_next_capture_20261215"
DRYRUN_JSON = DEBUG_DIR / "knife_v3_device_ready_dryrun.json"
VERIFY_MD = DEBUG_DIR / "knife_v3_verify.md"
DEFAULT_DEVICE_OUT = "data/capture/pupil_knife_v3_20261215"

ENC_SCALE = 993  # 1064 nm 下 2*pi 对应灰度，与 v2/edge 设备脚本一致
SLM_WAVELENGTH_NM = 1064


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# 复用既有 v3 的常数与纯函数（禁止复制实现）
KV3 = _load_module("knife_v3_device_ready_target", V3_SCRIPT)

# 冻结计划要求的常量期望值（用于核对，不是替代 v3 常数）
EXPECTED_FROZEN_CONSTANTS: dict[str, Any] = {
    "HALVES": [32, 64, 96],
    "PRIMARY_HALF": 64,
    "R_PRIOR": 262.0,
    "S_PRIOR": 40.0,
    "W_DESIGN": 250.0,
    "SWEEP_STEP": 8.0,
    "MARGIN": 1172.0,
    "SAMPLES_PER_W_MIN": 25.0,
    "PLATEAU_MIN_W": 3.0,
    "CORR_GATE": 0.95,
    "SE_R_GATE": 300.0,
    "S_ENVELOPE": [5.0, 70.0],
    "CENTRE_PRIOR": [1050.0, 712.5],
    "CENTRE_PRIOR_TOL": 80.0,
    "FIRST_ORDER_HALF": 64,
    "PERIOD": 32,
    "EXPECTED_SHIFT_CAM": 231.25,
    "MIN_SHIFT_CAM": 150.0,
    "SIGNAL_MIN_RANGE": 500.0,
    "SIGNAL_MIN_SNR": 20.0,
    "FIT_MAX_RESID": 0.05,
    "MONO_MAX_REVERSAL": 0.10,
    "MONO_END_MAX": 0.05,
    "SMOOTH_K": 3,
    "V6_CENTRE_TOL": 15.0,
    "V8_W_TOL": 0.10,
    "PLATEAU_FRAC": 0.10,
    "LEVELS_P": [0.25, 0.5, 0.75],
    "R_MIN": 50.0,
    "R_MAX": 700.0,
    "S_MIN": 0.0,
    "S_MAX": 250.0,
}

G1_TO_G6 = [
    "G1_sweep_plateau",
    "G2_samples_per_W",
    "G3_multi_half",
    "G4_zero_leak_subtracted",
    "G5_same_window_exposure_frames",
    "G6_R_s_separable",
]
V1_TO_V8 = ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"]


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _iso() -> str:
    return KV3._iso()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _read_text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _python_exe_str() -> str:
    venv = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    return str(venv) if venv.exists() else sys.executable


def _const_get(name: str) -> Any:
    if hasattr(KV3, name):
        return getattr(KV3, name)
    v2 = getattr(KV3, "KV2", None)
    if v2 is not None and hasattr(v2, name):
        return getattr(v2, name)
    raise AttributeError(name)


def frozen_constants_snapshot() -> dict[str, Any]:
    """从既有 v3 脚本读取冻结常数，包装脚本不做任何覆盖。"""
    snap: dict[str, Any] = {}
    for key in EXPECTED_FROZEN_CONSTANTS:
        val = _const_get(key)
        if key in ("HALVES", "S_ENVELOPE", "CENTRE_PRIOR", "LEVELS_P"):
            snap[key] = list(val)
        elif key in ("PRIMARY_HALF", "FIRST_ORDER_HALF", "PERIOD", "SMOOTH_K"):
            snap[key] = int(val)
        else:
            snap[key] = float(val)
    return snap


def _values_match(expected: Any, actual: Any) -> bool:
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(_values_match(e, a) for e, a in zip(expected, actual))
        )
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(expected) - float(actual)) <= 1e-6
    return expected == actual


def check_frozen_constants() -> dict[str, Any]:
    snap = frozen_constants_snapshot()
    rows: list[dict[str, Any]] = []
    ok = True
    for key, expected in EXPECTED_FROZEN_CONSTANTS.items():
        actual = snap.get(key)
        matched = _values_match(expected, actual)
        ok = ok and matched
        rows.append(
            {"name": key, "expected": expected, "actual": actual, "ok": bool(matched)}
        )
    return {"ok": bool(ok), "rows": rows, "snapshot": snap}


def source_metadata() -> dict[str, Any]:
    git_head = "unknown"
    try:
        git_head = KV3.S1B._git_head()
    except Exception:
        pass
    return {
        "prereg": {
            "path": PREREG_REL.as_posix(),
            "sha256": _sha256_file(PREREG_PATH) if PREREG_PATH.is_file() else None,
            "exists": PREREG_PATH.is_file(),
        },
        "v3_script": {
            "path": V3_SCRIPT_REL.as_posix(),
            "sha256": _sha256_file(V3_SCRIPT) if V3_SCRIPT.is_file() else None,
        },
        "wrapper": {
            "path": WRAPPER_PATH.relative_to(REPO_ROOT).as_posix()
            if REPO_ROOT in WRAPPER_PATH.parents
            else str(WRAPPER_PATH),
            "sha256": _sha256_file(WRAPPER_PATH),
        },
        "exposure_addendum": {
            "path": EXPOSURE_ADDENDUM_REL.as_posix(),
            "sha256": (
                _sha256_file(EXPOSURE_ADDENDUM_PATH)
                if EXPOSURE_ADDENDUM_PATH.is_file()
                else None
            ),
            "exists": EXPOSURE_ADDENDUM_PATH.is_file(),
        },
        "git_head": git_head,
    }


def sweep_design() -> dict[str, Any]:
    cx, cy = [float(v) for v in KV3.CENTRE_PRIOR]
    xs_x = KV3.sweep_edges(cx)
    xs_y = KV3.sweep_edges(cy)

    def _axis(centre: float, xs: np.ndarray) -> dict[str, Any]:
        return {
            "centre_prior": centre,
            "start": float(xs[0]),
            "stop": float(xs[-1]),
            "step": float(KV3.SWEEP_STEP),
            "margin": float(KV3.MARGIN),
            "n": int(xs.size),
        }

    return {"x": _axis(cx, xs_x), "y": _axis(cy, xs_y)}


# --------------------------------------------------------------------------- #
# 输出目录与 config.json 预冻结
# --------------------------------------------------------------------------- #
def validate_out_dir(out_root: Path) -> None:
    """新目录/空目录才允许采集；非空或 r1 目录一律拒绝（防覆盖）。"""
    p = Path(out_root)
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p.absolute()
    r1 = R1_DIR.resolve()
    if resolved == r1 or r1 in resolved.parents:
        raise ValueError(f"拒绝使用 r1 目录或其子目录：{p}")
    if p.exists():
        if not p.is_dir():
            raise ValueError(f"输出路径存在但不是目录：{p}")
        if any(p.iterdir()):
            raise ValueError(f"输出目录非空，拒绝覆盖：{p}")


def build_frozen_config(
    args: argparse.Namespace,
    *,
    frozen_utc: str | None = None,
    preview: bool = False,
) -> dict[str, Any]:
    meta = source_metadata()
    sweep = sweep_design()
    constants = frozen_constants_snapshot()
    return {
        "schema": "pupil-knife-v3-device-ready-config/1",
        "preview_only": bool(preview),
        "frozen_utc": frozen_utc if frozen_utc is not None else (None if preview else _iso()),
        "criteria_version": "pupil-centre-knife-recheck-v3-frozen-20261215",
        "criteria_order": {
            "first": list(G1_TO_G6),
            "then": list(V1_TO_V8),
            "gate_failed_verdict": KV3.VERDICT_GATE_FAILED,
            "consistent_verdict": KV3.VERDICT_CONSISTENT,
            "unconverged_verdict": KV3.VERDICT_UNCONVERGED,
        },
        "source": meta,
        "half_widths": list(KV3.HALVES),
        "sweep": sweep,
        "exposure": {
            "requested_ms": float(args.exposure_ms),
            "mode": (
                "two_axes_same_exposure_pre_tuned_on_reference_frames_then_locked"
                if getattr(args, "pre_tune_exposure", False)
                else "two_axes_same_exposure_tuned_on_flat_phase"
            ),
            "pre_tune_reference_frames": bool(
                getattr(args, "pre_tune_exposure", False)
            ),
            "scan_exposure_locked": bool(getattr(args, "pre_tune_exposure", False)),
            "scan_retake_policy": (
                "forbidden_single_read_hard_stop_on_saturation"
                if getattr(args, "pre_tune_exposure", False)
                else "legacy_retake_reject_on_exposure_change"
            ),
            "target_peak": float(KV3.S2B1.FLAT_TARGET_PEAK),
            "ok_range": [float(KV3.S2B1.FLAT_OK_LO), float(KV3.S2B1.FLAT_OK_HI)],
            "max_exposure_ms": float(KV3.S2B1.MAX_EXPOSURE_MS),
            "saturated_px_required": 0,
        },
        "geometry": {
            "panel_h": int(KV3.PANEL_H),
            "panel_w": int(KV3.PANEL_W),
            "pattern": "half_plane_tilt_kink_v3_no_disk_blaze",
            "period": int(KV3.PERIOD),
            "expected_shift_cam": float(KV3.EXPECTED_SHIFT_CAM),
            "first_order_half_cam": int(KV3.FIRST_ORDER_HALF),
            "enc_scale": int(ENC_SCALE),
            "slm_wavelength_nm": int(SLM_WAVELENGTH_NM),
            "centre_prior": list(KV3.CENTRE_PRIOR),
            "radius_prior": float(KV3.R_PRIOR),
            "s_prior": float(KV3.S_PRIOR),
            "w_design": float(KV3.W_DESIGN),
            "dwell_s": float(KV3.DWELL_S),
        },
        "zero_leak_plan": {
            "source": "this_capture_flat_frame_same_exposure",
            "method": (
                "同曝光平场帧 references/flat_zero.npy 在一级峰位置的窗能量"
                "（按轴/半宽）作为零级泄漏估计，按平场总光归一化后从每个"
                "扫描剖面显式扣除；不沿用 r1 常量"
            ),
            "r1_constants_used": False,
            "r1_values_policy": "design reference only; never used as deduction",
        },
        "frozen_constants": constants,
        "device_discipline": {
            "device_lock": "DeviceLock.default()",
            "wait_until_idle_s": float(args.wait_until_idle),
            "post_acquire_delay_s": float(args.post_acquire_delay_s),
            "single_santec_open": True,
            "slm_wavelength_nm": int(SLM_WAVELENGTH_NM),
            "require_drive_board_entry": True,
            "saturation_px_required": 0,
            "retake_helper": (
                None
                if getattr(args, "pre_tune_exposure", False)
                else "S2B1._grab_with_retake"
            ),
            "scan_exposure_locked": bool(getattr(args, "pre_tune_exposure", False)),
            "device_release_json_required": True,
        },
        "requested_cli": {
            "out": str(args.out),
            "slm_number": int(args.slm_number),
            "slm_wavelength": int(args.slm_wavelength),
            "cam_type": str(args.cam_type),
            "cam_id": int(args.cam_id),
            "exposure_ms": float(args.exposure_ms),
            "pre_tune_exposure": bool(getattr(args, "pre_tune_exposure", False)),
            "wait_until_idle": float(args.wait_until_idle),
            "post_acquire_delay_s": float(args.post_acquire_delay_s),
        },
    }


def freeze_config(out_root: Path, args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    config = build_frozen_config(args)
    path = Path(out_root) / "config.json"
    KV3._write_json(path, config)
    return config, _sha256_file(path)


# --------------------------------------------------------------------------- #
# 本次采集零级泄漏测量（同曝光平场帧）
# --------------------------------------------------------------------------- #
def raw_zero_leak(
    flat_frame: np.ndarray,
    fo_positions: dict[str, tuple[float, float]],
    halves: tuple[int, ...] = KV3.HALVES,
) -> dict[str, Any]:
    """从同曝光平场帧计算各轴/半宽一级窗口内的零级泄漏原始能量。"""
    flat = np.asarray(flat_frame, dtype=np.float64)
    bg = float(np.median(flat))
    flat_total = float(np.clip(flat - bg, 0.0, None).sum())
    axes: dict[str, Any] = {}
    for ax in ("x", "y"):
        pos = fo_positions[ax]
        per: dict[str, Any] = {}
        for h in halves:
            w = KV3.S2B1._window_energy(flat, float(pos[0]), float(pos[1]), int(h))
            per[str(int(h))] = {
                "raw_energy": float(w["E"]),
                "base": float(w["base"]),
                "window": [int(v) for v in w["window"]],
            }
        axes[ax] = per
    return {
        "source": "this_capture_flat_frame_same_exposure",
        "flat_bg": bg,
        "flat_total": flat_total,
        "axes": axes,
    }


def normalize_zero_leak(
    raw_leak: dict[str, Any],
    mean_total_by_axis: dict[str, float],
    halves: tuple[int, ...] = KV3.HALVES,
) -> dict[str, Any]:
    """把平场窗泄漏归一化到扫描剖面的总光尺度，得到每轴/半宽扣除量。"""
    flat_total = float(raw_leak.get("flat_total", 0.0))
    scale_total = flat_total if np.isfinite(flat_total) and flat_total > 0.0 else 1.0
    out: dict[str, Any] = {
        "source": raw_leak.get("source", "this_capture_flat_frame_same_exposure"),
        "flat_bg": float(raw_leak.get("flat_bg", 0.0)),
        "flat_total": float(raw_leak.get("flat_total", 0.0)),
        "axes": {},
    }
    for ax in ("x", "y"):
        mean_total = float(mean_total_by_axis.get(ax, 0.0))
        per_out: dict[str, Any] = {}
        for h in halves:
            src = raw_leak["axes"][ax][str(int(h))]
            raw_e = float(src["raw_energy"])
            leak_norm = raw_e * (mean_total / scale_total)
            per_out[str(int(h))] = {
                **src,
                "mean_sweep_total": mean_total,
                "leak_norm": float(leak_norm),
            }
        out["axes"][ax] = per_out
    return out


def subtract_zero_leak(E_norm: np.ndarray, leak_norm: float) -> np.ndarray:
    """能量归一化后显式扣除本次实测零级泄漏。"""
    return np.asarray(E_norm, dtype=np.float64) - float(leak_norm)


# --------------------------------------------------------------------------- #
# 帧采集与剖面构建（复用既有助手）
# --------------------------------------------------------------------------- #
def grab_sat_zero_frame(
    cam: Any,
    slm: Any,
    phase: np.ndarray,
    enc_scale: int,
    exp_ms: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """通过 S2B1._grab_with_retake 收帧；饱和像素必须为 0，且曝光不得漂移。"""
    frame, used_exp, retakes = KV3.S2B1._grab_with_retake(
        cam, slm, phase, int(enc_scale), float(exp_ms)
    )
    st = KV3.S1B._frame_stats(frame, KV3.FULL_SCALE)
    if int(st["saturated_px"]) != 0:
        raise RuntimeError(
            f"拒绝收帧：saturated_px={st['saturated_px']} > 0（冻结要求饱和=0）"
        )
    if float(used_exp) != float(exp_ms):
        raise RuntimeError(
            f"retake 改变了曝光（{exp_ms} -> {used_exp} ms），违反 G5 两轴同一曝光"
        )
    return np.asarray(frame), retakes


def tune_flat_exposure(
    cam: Any,
    slm: Any,
    initial_ms: float,
) -> tuple[float, np.ndarray, dict[str, Any], dict[str, Any]]:
    """平场相位下调曝光；返回的平场帧必须饱和像素为 0。"""
    flat_phase = np.zeros((KV3.PANEL_H, KV3.PANEL_W), dtype=np.float64)
    KV3.S2B1._display(slm, flat_phase, ENC_SCALE)
    time.sleep(KV3.DWELL_S)
    exp_ms, flat_frame, tune = KV3.S2B1._tune_exposure(cam, float(initial_ms))
    st = KV3.S1B._frame_stats(flat_frame, KV3.FULL_SCALE)
    if int(st["saturated_px"]) != 0:
        raise RuntimeError(
            f"平场调曝光后仍有饱和像素 saturated_px={st['saturated_px']}，禁止采集"
        )
    return float(exp_ms), np.asarray(flat_frame), tune, st


def pre_tune_reference_phases() -> list[tuple[str, np.ndarray]]:
    """返回扫描前的平场与 X/Y 首点参考相位，不接触设备。"""
    flat = np.zeros((KV3.PANEL_H, KV3.PANEL_W), dtype=np.float64)
    xs_x = KV3.sweep_edges(float(KV3.CENTRE_PRIOR[0]))
    xs_y = KV3.sweep_edges(float(KV3.CENTRE_PRIOR[1]))
    return [
        ("flat", flat),
        (
            "x_first",
            KV3.KE.build_halfplane_ramp(
                edge=float(xs_x[0]),
                axis=1,
                period=KV3.PERIOD,
                panel_shape=(KV3.PANEL_H, KV3.PANEL_W),
            ),
        ),
        (
            "y_first",
            KV3.KE.build_halfplane_ramp(
                edge=float(xs_y[0]),
                axis=0,
                period=KV3.PERIOD,
                panel_shape=(KV3.PANEL_H, KV3.PANEL_W),
            ),
        ),
    ]


def tune_reference_exposure(
    cam: Any,
    slm: Any,
    references: list[tuple[str, np.ndarray]],
    initial_ms: float,
) -> tuple[float, dict[str, np.ndarray], dict[str, Any]]:
    """用同一轮参考帧选择共同不饱和曝光；仅本阶段允许调整曝光。"""
    if not references:
        raise ValueError("至少需要一个曝光预调参考相位")
    exp_ms = float(initial_ms)
    rounds: list[dict[str, Any]] = []
    for _ in range(12):
        exp_ms = float(cam.reset_exposure_time(exp_ms))
        frames: dict[str, np.ndarray] = {}
        stats_by_name: dict[str, dict[str, Any]] = {}
        for name, phase in references:
            KV3.S2B1._display(slm, phase, ENC_SCALE)
            time.sleep(KV3.DWELL_S)
            frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
            frames[name] = frame
            stats_by_name[name] = KV3.S1B._frame_stats(frame, KV3.FULL_SCALE)
        rounds.append({"exposure_ms": exp_ms, "references": stats_by_name})
        saturated = {
            name: int(st["saturated_px"])
            for name, st in stats_by_name.items()
            if int(st["saturated_px"]) != 0
        }
        if not saturated:
            return exp_ms, frames, {
                "rounds": rounds,
                "final_exposure_ms": exp_ms,
                "reference_names": [name for name, _ in references],
                "saturated_px_final": {
                    name: int(st["saturated_px"])
                    for name, st in stats_by_name.items()
                },
            }
        peak = max(float(st["peak"]) for st in stats_by_name.values())
        next_exp = (
            float(
                np.clip(
                    exp_ms * float(KV3.S2B1.FLAT_TARGET_PEAK) / peak,
                    0.02,
                    float(KV3.S2B1.MAX_EXPOSURE_MS),
                )
            )
            if peak > 0.0
            else exp_ms * 0.7
        )
        if next_exp >= exp_ms:
            next_exp = max(0.02, exp_ms * 0.7)
        exp_ms = next_exp
    raise RuntimeError("参考帧预调曝光12轮后仍有饱和像素，禁止进入扫描")


def grab_locked_exposure_frame(
    cam: Any,
    slm: Any,
    phase: np.ndarray,
    enc_scale: int,
    exp_ms: float,
) -> np.ndarray:
    """锁曝光扫描只读一帧；饱和立即硬停，不调用曝光设置或 retake。"""
    del exp_ms  # 曝光值仅用于审计；扫描路径不得重新设置曝光。
    KV3.S2B1._display(slm, phase, int(enc_scale))
    time.sleep(KV3.DWELL_S)
    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
    st = KV3.S1B._frame_stats(frame, KV3.FULL_SCALE)
    if int(st["saturated_px"]) != 0:
        raise RuntimeError(
            "锁曝光扫描帧饱和："
            f"saturated_px={st['saturated_px']} > 0，禁止 retake/降曝光续采"
        )
    return frame


def _tilt_reference_phase(axis_i: int) -> np.ndarray:
    """全板倾斜参考相位（仅用于定位 +1 级窗口，与 v2/edge 一致；非 disk blaze）。"""
    n = KV3.PANEL_W if axis_i == 1 else KV3.PANEL_H
    tilt = 2.0 * np.pi * (np.arange(n, dtype=np.float64) % KV3.PERIOD) / KV3.PERIOD
    shape = (1, KV3.PANEL_W) if axis_i == 1 else (KV3.PANEL_H, 1)
    return np.broadcast_to(tilt.reshape(shape), (KV3.PANEL_H, KV3.PANEL_W)).copy()


def _profile_from_window_energies(
    E_raw: np.ndarray, tot: np.ndarray
) -> np.ndarray:
    """与 v2.profile_from_frames 同口径：E_norm = E_raw / tot * mean(tot)。"""
    tot_arr = np.asarray(tot, dtype=np.float64)
    tot_arr = np.where(np.isfinite(tot_arr) & (tot_arr > 0.0), tot_arr, 1.0)
    return np.asarray(E_raw, dtype=np.float64) / tot_arr * float(np.mean(tot_arr))


def judge_capture(
    windows_x: list[tuple[str, np.ndarray, np.ndarray]],
    windows_y: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    stats_x: list[dict[str, Any]],
    stats_y: list[dict[str, Any]],
    fo_x: dict[str, Any],
    fo_y: dict[str, Any],
    ref_x: dict[str, Any],
    ref_y: dict[str, Any],
    exposure_us_x: float,
    exposure_us_y: float,
    frame_count_x: int,
    frame_count_y: int,
    half_widths_x: tuple[int, ...],
    half_widths_y: tuple[int, ...],
    zero_leak_subtracted: bool,
) -> dict[str, Any]:
    """先 G1–G6 再 V1–V8：复用 v3.evaluate_v3，未过闸门不得标通过。"""
    res = KV3.evaluate_v3(
        windows_x,
        windows_y,
        stats_x=stats_x,
        stats_y=stats_y,
        fo_x=fo_x,
        fo_y=fo_y,
        ref_x=ref_x,
        ref_y=ref_y,
        exposure_us_x=float(exposure_us_x),
        exposure_us_y=float(exposure_us_y),
        frame_count_x=int(frame_count_x),
        frame_count_y=int(frame_count_y),
        half_widths_x=tuple(int(h) for h in half_widths_x),
        half_widths_y=tuple(int(h) for h in half_widths_y),
        zero_leak_subtracted=bool(zero_leak_subtracted),
    )
    out = dict(res)
    gates = out.get("gates") or {}
    out["gate_order"] = list(gates.keys())
    out["criteria_order"] = list(V1_TO_V8)
    out["passed"] = bool(
        out.get("verdict") == KV3.VERDICT_CONSISTENT
        and bool(out.get("criteria_judged", False))
    )
    return out


# --------------------------------------------------------------------------- #
# 设备采集（仅 --device；测试用 fake 依赖注入，不触碰真实设备）
# --------------------------------------------------------------------------- #
def _device_deps() -> dict[str, Any]:
    """延迟导入真实设备驱动；dry-run / verify 永不会调用本函数。"""
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    return {
        "create_camera": create_camera,
        "require_drive_board_entry": require_drive_board_entry,
        "Santec": Santec,
        "DeviceLock": DeviceLock,
        "wait_until_idle": wait_until_idle,
    }


def _link_or_copy(src: Path, dst: Path) -> None:
    """优先硬链接（同内容多命名不额外占盘）；失败时回退保存副本。"""
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    except OSError:
        KV3.S1B._save_npy(dst, np.load(src))


def write_manifest(out_root: Path, payload: dict[str, Any]) -> None:
    """同时写包装脚本 manifest 与 v3 offline-run 读取的 manifest 文件名。"""
    KV3._write_json(out_root / "pupil_knife_v3_manifest.json", payload)
    KV3._write_json(out_root / "pupil_knife_manifest.json", payload)


def _capture_axis_sweep(
    *,
    axis: str,
    axis_i: int,
    xs: np.ndarray,
    cam: Any,
    slm: Any,
    exp_ms: float,
    fo_pos: tuple[float, float],
    frames_dir: Path,
    lock_exposure: bool = False,
) -> dict[str, Any]:
    """沿一轴逐点采集半平面刀口帧；每点只采一帧，三半宽共用同一帧分析。"""
    halves = tuple(int(h) for h in KV3.HALVES)
    e_raw_by_h: dict[int, list[float]] = {h: [] for h in halves}
    tot_list: list[float] = []
    stats_list: list[dict[str, Any]] = []
    retake_log: list[dict[str, Any]] = []
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i, edge in enumerate(xs):
        phase = KV3.KE.build_halfplane_ramp(
            edge=float(edge),
            period=int(KV3.PERIOD),
            axis=int(axis_i),
            panel_shape=(int(KV3.PANEL_H), int(KV3.PANEL_W)),
        )
        if lock_exposure:
            frame = grab_locked_exposure_frame(cam, slm, phase, ENC_SCALE, exp_ms)
            retakes: list[dict[str, Any]] = []
        else:
            frame, retakes = grab_sat_zero_frame(cam, slm, phase, ENC_SCALE, exp_ms)
        st = KV3.S1B._frame_stats(frame, KV3.FULL_SCALE)
        if int(st["saturated_px"]) != 0:  # 双重门：辅助函数后仍必须为 0
            raise RuntimeError("饱和帧不得写入采集目录")
        base_frame_path = frames_dir / f"sweep_{axis}_{i:04d}.npy"
        KV3.S1B._save_npy(base_frame_path, frame.astype(np.uint16))
        # 与 v3 offline-run 帧命名兼容：同一帧按三个半宽链接别名（不重复占盘）
        for h in halves:
            _link_or_copy(
                base_frame_path,
                frames_dir / f"sweep_{axis}_h{h}_{i:04d}.npy",
            )
        if retakes:
            retake_log.append({"axis": axis, "index": i, "retakes": retakes})
        for h in halves:
            w = KV3.S2B1._window_energy(frame, float(fo_pos[0]), float(fo_pos[1]), h)
            e_raw_by_h[h].append(float(w["E"]))
        bg = float(np.median(frame))
        tot_list.append(float(np.clip(frame - bg, 0.0, None).sum()))
        stats_list.append(
            {
                "saturated_px": int(st["saturated_px"]),
                "peak": float(st["peak"]),
            }
        )
    return {
        "xs": xs,
        "e_raw_by_h": {h: np.asarray(v, dtype=np.float64) for h, v in e_raw_by_h.items()},
        "tot": np.asarray(tot_list, dtype=np.float64),
        "stats": stats_list,
        "retakes": retake_log,
        "frame_count": int(xs.size),
    }


def run_device(args: argparse.Namespace) -> int:
    """--device：设备采集；须用户手动释放设备后执行。"""
    out_root = Path(args.out)
    try:
        validate_out_dir(out_root)
    except ValueError as exc:
        print(f"拒绝采集：{exc}", file=sys.stderr)
        logger.error("拒绝采集：{}", exc)
        return 2
    if int(args.slm_wavelength) != SLM_WAVELENGTH_NM:
        print(
            f"拒绝采集：冻结配置只允许 wavelength={SLM_WAVELENGTH_NM} nm",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "pre_tune_exposure", False) and not EXPOSURE_ADDENDUM_PATH.is_file():
        print(
            f"拒绝采集：曝光锁定附文件不存在：{EXPOSURE_ADDENDUM_REL.as_posix()}",
            file=sys.stderr,
        )
        return 2

    out_root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "pupil_knife_v3_device_ready_run.log", level="INFO", enqueue=False)

    started = time.perf_counter()
    config, config_sha = freeze_config(out_root, args)
    payload: dict[str, Any] = {
        "schema": "hwverify-pupil-knife-v3/device-ready-1",
        "started": _iso(),
        "git_head": KV3.S1B._git_head(),
        "argv": sys.argv[1:],
        "config": {"file": "config.json", "sha256": config_sha},
        "method": {
            "pattern": "half_plane_tilt_kink_v3",
            "half_widths": [int(h) for h in KV3.HALVES],
            "sweep_x": None,
            "sweep_y": None,
            "exposure_us": None,
            "zero_leak_subtracted": False,
            "zero_leak": None,
            "zero_leak_source": "this_capture_flat_frame_same_exposure",
            "blaze_used": False,
            "modulation_precheck": "skipped_by_device_ready_wrapper",
            "frame_files_pattern": "frames/sweep_{axis}_{index:04d}.npy",
        },
        "bench_lock": {
            "acquired_utc": None,
            "released": False,
            "released_utc": None,
            "wait_until_idle_s": float(args.wait_until_idle),
            "post_acquire_delay_s": float(args.post_acquire_delay_s),
        },
        "cleanup": {
            "slm_closed": False,
            "camera_closed": False,
            "lock_released": False,
        },
    }
    write_manifest(out_root, payload)

    lock: Any = None
    cam: Any = None
    slm: Any = None
    lock_acquired = False
    slm_opened = False
    camera_opened = False
    try:
        deps = _device_deps()
        DeviceLock = deps["DeviceLock"]
        wait_until_idle = deps["wait_until_idle"]
        create_camera = deps["create_camera"]
        Santec = deps["Santec"]
        require_drive_board_entry = deps["require_drive_board_entry"]

        lock_obj = DeviceLock.default()
        verdict = wait_until_idle(
            float(args.wait_until_idle),
            lock=lock_obj,
            own_paths=[WRAPPER_PATH],
            slm_number=int(args.slm_number),
            cam_id=int(args.cam_id),
            cam_type=str(args.cam_type),
            exposure_ms=float(args.exposure_ms),
        )
        if not verdict.ok or verdict.lock is None:
            raise RuntimeError(f"设备未空闲/获取锁失败：{verdict}")
        lock = verdict.lock
        lock_acquired = True
        payload["bench_lock"]["acquired_utc"] = _iso()
        payload["bench_lock"]["path"] = str(getattr(lock, "path", ""))
        write_manifest(out_root, payload)

        if float(args.post_acquire_delay_s) > 0:
            logger.info(
                "持锁空等 {:.1f}s 再开设备（背对背 open/close 间隔纪律）",
                float(args.post_acquire_delay_s),
            )
            time.sleep(float(args.post_acquire_delay_s))

        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=float(args.exposure_ms),
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        camera_opened = True

        # 唯一一次 Santec.open，波长 1064；不在板卡入口前额外探针打开
        slm = Santec(
            slm_number=int(args.slm_number),
            wavelength=int(SLM_WAVELENGTH_NM),
            video_mode=0,
        )
        slm.open()
        slm_opened = True
        drive_board = require_drive_board_entry(slm)

        payload["devices"] = {
            "camera": {
                "type": str(args.cam_type),
                "cam_id": int(args.cam_id),
                "serial_number": str(getattr(cam, "serial_number", "")),
            },
            "slm": {
                "slm_number": int(args.slm_number),
                "wavelength_nm": int(SLM_WAVELENGTH_NM),
                "drive_board_serial": None if drive_board is None else str(drive_board),
                "serial_number": str(getattr(slm, "serial_number", "")),
            },
            "single_santec_open": True,
        }
        write_manifest(out_root, payload)

        # 默认保留原平场调曝光；附文件路径先以三类参考帧预调，再锁曝光。
        reference_frames: dict[str, np.ndarray] = {}
        if getattr(args, "pre_tune_exposure", False):
            exp_ms, reference_frames, tune = tune_reference_exposure(
                cam,
                slm,
                pre_tune_reference_phases(),
                float(args.exposure_ms),
            )
            flat_frame = reference_frames["flat"]
            flat_stats = KV3.S1B._frame_stats(flat_frame, KV3.FULL_SCALE)
        else:
            exp_ms, flat_frame, tune, flat_stats = tune_flat_exposure(
                cam, slm, float(args.exposure_ms)
            )
        try:
            cam.reset_exposure_time(float(exp_ms))
        except Exception:
            pass
        exposure_us = float(exp_ms) * 1000.0
        zero_peak = KV3.S1B._peak_xy(flat_frame)
        KV3.S1B._save_npy(
            out_root / "references" / "flat_zero.npy", flat_frame.astype(np.uint16)
        )
        _link_or_copy(
            out_root / "references" / "flat_zero.npy",
            out_root / "references" / "flat_start.npy",
        )
        for name in ("x_first", "y_first"):
            if name in reference_frames:
                KV3.S1B._save_npy(
                    out_root / "references" / f"pretune_{name}.npy",
                    reference_frames[name].astype(np.uint16),
                )
        flat_info = {
            "frame": "references/flat_zero.npy",
            "peak_xy_cam": [float(zero_peak[0]), float(zero_peak[1])],
            "peak": float(zero_peak[2]),
            **flat_stats,
        }
        payload["exposure"] = {
            "requested_ms": float(args.exposure_ms),
            "final_ms": float(exp_ms),
            "final_us": exposure_us,
            "tune": tune,
            "pre_tune_reference_frames": bool(
                getattr(args, "pre_tune_exposure", False)
            ),
            "scan_exposure_locked": bool(
                getattr(args, "pre_tune_exposure", False)
            ),
            "scan_retake_policy": (
                "forbidden_single_read_hard_stop_on_saturation"
                if getattr(args, "pre_tune_exposure", False)
                else "legacy_retake_reject_on_exposure_change"
            ),
            "saturated_px_final": int(flat_stats["saturated_px"]),
        }
        payload["references"] = {"flat_start": flat_info}
        for name in ("x_first", "y_first"):
            if name in reference_frames:
                stats = KV3.S1B._frame_stats(reference_frames[name], KV3.FULL_SCALE)
                payload["references"][f"pretune_{name}"] = {
                    "frame": f"references/pretune_{name}.npy",
                    **stats,
                }
        write_manifest(out_root, payload)
        logger.info(
            "平场调曝光：requested={:.3f}ms final={:.3f}ms peak={:.0f} sat={}",
            float(args.exposure_ms),
            float(exp_ms),
            float(flat_stats["peak"]),
            int(flat_stats["saturated_px"]),
        )

        # 全板倾斜参考帧（x、y）定位一级峰
        fo_positions: dict[str, tuple[float, float]] = {}
        for axis_i, ax, refkey in ((1, "x", "tilt_reference_x"), (0, "y", "tilt_reference_y")):
            if getattr(args, "pre_tune_exposure", False):
                ref_frame = grab_locked_exposure_frame(
                    cam, slm, _tilt_reference_phase(axis_i), ENC_SCALE, exp_ms
                )
                _ref_retakes: list[dict[str, Any]] = []
            else:
                ref_frame, _ref_retakes = grab_sat_zero_frame(
                    cam, slm, _tilt_reference_phase(axis_i), ENC_SCALE, exp_ms
                )
            KV3.S1B._save_npy(
                out_root / "references" / f"{refkey}.npy",
                ref_frame.astype(np.uint16),
            )
            fo = KV3.S2B1._first_order_peak(
                ref_frame, (float(zero_peak[0]), float(zero_peak[1]))
            )
            fo_positions[ax] = (float(fo["peak_cam"][0]), float(fo["peak_cam"][1]))
            payload["references"][refkey] = {
                "frame": f"references/{refkey}.npy",
                "first_order_peak_cam": [float(fo["peak_cam"][0]), float(fo["peak_cam"][1])],
                **{k: v for k, v in fo.items() if k != "base"},
            }
            write_manifest(out_root, payload)

        # 本次采集内实测零级泄漏（同曝光平场帧；绝不沿用 r1 常量）
        raw_leak = raw_zero_leak(flat_frame, fo_positions, KV3.HALVES)

        # 两轴扫描（同一曝光、同一帧数、同一窗口半宽）
        xs_x = KV3.sweep_edges(float(KV3.CENTRE_PRIOR[0]))
        xs_y = KV3.sweep_edges(float(KV3.CENTRE_PRIOR[1]))
        payload["method"]["sweep_x"] = [
            float(xs_x[0]),
            float(xs_x[-1]),
            float(KV3.SWEEP_STEP),
        ]
        payload["method"]["sweep_y"] = [
            float(xs_y[0]),
            float(xs_y[-1]),
            float(KV3.SWEEP_STEP),
        ]
        payload["method"]["exposure_us"] = exposure_us
        frames_dir = out_root / "frames"
        prof_x = _capture_axis_sweep(
            axis="x",
            axis_i=1,
            xs=xs_x,
            cam=cam,
            slm=slm,
            exp_ms=exp_ms,
            fo_pos=fo_positions["x"],
            frames_dir=frames_dir,
            lock_exposure=bool(getattr(args, "pre_tune_exposure", False)),
        )
        prof_y = _capture_axis_sweep(
            axis="y",
            axis_i=0,
            xs=xs_y,
            cam=cam,
            slm=slm,
            exp_ms=exp_ms,
            fo_pos=fo_positions["y"],
            frames_dir=frames_dir,
            lock_exposure=bool(getattr(args, "pre_tune_exposure", False)),
        )

        mean_tot = {
            "x": float(np.mean(prof_x["tot"])),
            "y": float(np.mean(prof_y["tot"])),
        }
        zero_leak = normalize_zero_leak(raw_leak, mean_tot, KV3.HALVES)
        zero_leak["measured_this_capture"] = True
        payload["zero_leak_measurement"] = zero_leak

        windows_x: list[tuple[str, np.ndarray, np.ndarray]] = []
        windows_y: list[tuple[str, np.ndarray, np.ndarray]] = []
        profiles_dump: dict[str, Any] = {}
        for h in KV3.HALVES:
            hs = str(int(h))
            Ex_norm = _profile_from_window_energies(
                prof_x["e_raw_by_h"][int(h)], prof_x["tot"]
            )
            Ey_norm = _profile_from_window_energies(
                prof_y["e_raw_by_h"][int(h)], prof_y["tot"]
            )
            Ex_sub = subtract_zero_leak(
                Ex_norm, zero_leak["axes"]["x"][hs]["leak_norm"]
            )
            Ey_sub = subtract_zero_leak(
                Ey_norm, zero_leak["axes"]["y"][hs]["leak_norm"]
            )
            windows_x.append(("x", prof_x["xs"], Ex_sub))
            windows_y.append(("y", prof_y["xs"], Ey_sub))
            profiles_dump[hs] = {
                "x_E_norm": Ex_norm.tolist(),
                "x_E_sub": Ex_sub.tolist(),
                "y_E_norm": Ey_norm.tolist(),
                "y_E_sub": Ey_sub.tolist(),
            }
        KV3._write_json(
            out_root / "pupil_knife_v3_profiles.json",
            {
                "x_xs": prof_x["xs"].tolist(),
                "y_xs": prof_y["xs"].tolist(),
                "zero_leak": zero_leak,
                "halves": profiles_dump,
            },
        )

        zero_leak_measured = bool(zero_leak.get("measured_this_capture", False))
        payload["method"]["zero_leak"] = zero_leak
        payload["method"]["zero_leak_subtracted"] = zero_leak_measured
        payload["method"]["zero_leak_source"] = "this_capture_flat_frame_same_exposure"
        payload["method"]["frame_count_x"] = prof_x["frame_count"]
        payload["method"]["frame_count_y"] = prof_y["frame_count"]
        payload["method"]["retakes"] = {
            "x": prof_x["retakes"],
            "y": prof_y["retakes"],
        }
        write_manifest(out_root, payload)

        refs = payload["references"]
        res = judge_capture(
            windows_x,
            windows_y,
            stats_x=prof_x["stats"],
            stats_y=prof_y["stats"],
            fo_x={
                "shift_from_zero_cam": float(
                    refs["tilt_reference_x"].get("shift_from_zero_cam", 0.0)
                )
            },
            fo_y={
                "shift_from_zero_cam": float(
                    refs["tilt_reference_y"].get("shift_from_zero_cam", 0.0)
                )
            },
            ref_x={"zero_peak_counts": float(refs["flat_start"].get("peak", 0.0))},
            ref_y={"zero_peak_counts": float(refs["flat_start"].get("peak", 0.0))},
            exposure_us_x=exposure_us,
            exposure_us_y=exposure_us,
            frame_count_x=prof_x["frame_count"],
            frame_count_y=prof_y["frame_count"],
            half_widths_x=KV3.HALVES,
            half_widths_y=KV3.HALVES,
            zero_leak_subtracted=zero_leak_measured,
        )
        result_payload = {
            "schema": "hwverify-pupil-knife-v3/device-ready-result",
            "mode": "device",
            "generated": _iso(),
            "zero_leak_measurement": zero_leak,
            "exposure": payload["exposure"],
            **res,
        }
        KV3._write_json(out_root / "pupil_knife_v3_device_result.json", result_payload)
        payload["result_file"] = "pupil_knife_v3_device_result.json"
        payload["gates"] = res.get("gates")
        payload["criteria_judged"] = bool(res.get("criteria_judged", False))
        payload["verdict"] = res.get("verdict")
        payload["passed"] = bool(res.get("passed", False))
        payload["passes"] = res.get("passes")
        payload["fails"] = res.get("fails")
        payload["fit"] = res.get("fit")
        payload["design_x"] = res.get("design_x")
        payload["design_y"] = res.get("design_y")
        payload["finished"] = _iso()
        payload["elapsed_s"] = round(time.perf_counter() - started, 2)
        write_manifest(out_root, payload)
        passed = bool(res.get("passed", False))
        if passed:
            logger.info("设备采集判定通过：verdict={}", res.get("verdict"))
        else:
            logger.error(
                "设备采集判定未通过：verdict={} criteria_judged={} gates={}",
                res.get("verdict"),
                res.get("criteria_judged"),
                res.get("gates"),
            )
        return 0 if passed else 1
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        try:
            write_manifest(out_root, payload)
        except Exception:
            pass
        logger.error("设备采集失败：{}", exc)
        return 2
    finally:
        slm_closed = True
        if slm is not None:
            try:
                slm.close()
                slm_closed = True
            except Exception as exc:
                slm_closed = False
                logger.error("SLM 关闭失败: {}", exc)
            rel = getattr(slm, "release", None)
            if callable(rel):
                try:
                    rel()
                except Exception as exc:
                    logger.warning("SLM release 失败: {}", exc)
        camera_closed = True
        if cam is not None:
            try:
                cam.close()
                camera_closed = True
            except Exception as exc:
                camera_closed = False
                logger.error("CCD 关闭失败: {}", exc)
        lock_released = True
        if lock is not None:
            try:
                lock.release()
                lock_released = True
            except Exception as exc:
                lock_released = False
                logger.error("设备锁释放失败: {}", exc)
        payload["bench_lock"]["released"] = bool(lock_released and lock_acquired)
        payload["bench_lock"]["released_utc"] = _iso()
        payload["cleanup"] = {
            "slm_closed": bool(slm_closed),
            "camera_closed": bool(camera_closed),
            "lock_released": bool(lock_released),
            "slm_opened": bool(slm_opened),
            "camera_opened": bool(camera_opened),
            "lock_acquired": bool(lock_acquired),
        }
        try:
            write_manifest(out_root, payload)
        except Exception as exc:
            logger.error("manifest cleanup 写入失败: {}", exc)
        try:
            release_json = {
                "schema": "device-release/1",
                "released_utc": _iso(),
                "slm_closed": bool(slm_closed),
                "camera_closed": bool(camera_closed),
                "lock_released": bool(lock_released),
                "lock_path": str(getattr(lock, "path", "")),
                "run": str(out_root),
                "slm_opened": bool(slm_opened),
                "camera_opened": bool(camera_opened),
                "lock_acquired": bool(lock_acquired),
            }
            KV3._write_json(out_root / "device_release.json", release_json)
        except Exception as exc:
            logger.error("device_release.json 写入失败: {}", exc)


# --------------------------------------------------------------------------- #
# --dry-run
# --------------------------------------------------------------------------- #
def build_next_device_command(args: argparse.Namespace) -> str:
    py = _python_exe_str()
    cmd = [
        py,
        str(WRAPPER_PATH),
        "--device",
    ]
    if getattr(args, "pre_tune_exposure", False):
        cmd.append("--pre-tune-exposure")
    cmd.extend(
        [
            "--out",
            str(args.out),
            "--exposure-ms",
            f"{float(args.exposure_ms):g}",
            "--wait-until-idle",
            f"{float(args.wait_until_idle):g}",
            "--post-acquire-delay-s",
            f"{float(args.post_acquire_delay_s):g}",
        ]
    )
    return " ".join(cmd)


def build_precondition_checklist(args: argparse.Namespace) -> list[str]:
    return [
        "用户已明确手动释放激光/SLM/CCD 并允许本次设备采集；本函数本身不触碰设备。",
        "光路：光束 → SLM 面板 → 2f 透镜 → CCD 全通、无遮挡，激光已在位并处于用户确认状态。",
        "SLM 控制器模式感知只读门禁通过；video_mode=0 时 ReadDS=1 不具诊断力，不单独判失败。",
        "Windows 侧枚举确认 SLM/USB 在线（Get-PnpDevice 可见 Santec/SLM/FTDI；无 -10002 物理层故障）。",
        "无其他硬件车道占用：bench.lock 空闲或 --wait-until-idle 900 能等到空闲；排队时保持 --post-acquire-delay-s 210 持锁空等。",
        f"输出目录 {args.out} 为新目录或空目录，且不在 r1 目录 {R1_DIR.as_posix()} 内（脚本采前再次校验并拒绝非空目录）。",
        (
            f"相机 {args.cam_type}#{args.cam_id} 可用，12-bit 无 binning 问题；"
            + (
                "扫描前以平场及 X/Y 首点参考相位调到共同不饱和曝光，随后锁曝光，扫描帧饱和即硬停且禁止 retake。"
                if getattr(args, "pre_tune_exposure", False)
                else f"曝光将在平场相位自动调至峰值 [{float(KV3.S2B1.FLAT_OK_LO):.0f}, {float(KV3.S2B1.FLAT_OK_HI):.0f}] 且饱和像素=0。"
            )
        ),
        "采前 config.json 冻结 HALVES/扫描/曝光/几何/零级测量方案/判据版本与来源 SHA；采集后核对 manifest 与 device_release.json 三项 true。",
        "采集后先看 G1–G6 设计门再判 V1–V8；任一未过不得标通过，退出码非 0。",
    ]


def run_dry_run(args: argparse.Namespace) -> int:
    config_preview = build_frozen_config(args, preview=True)
    sweep = sweep_design()
    checklist = build_precondition_checklist(args)
    next_cmd = build_next_device_command(args)
    payload = {
        "schema": "pupil-knife-v3-device-ready-dryrun/1",
        "mode": "dry_run",
        "generated_utc": _iso(),
        "device_touched": False,
        "device_imports_loaded": False,
        "safety": "默认 --dry-run 不导入/打开/占用任何设备；仅显式 --device 才采集",
        "next_command": next_cmd,
        "precondition_checklist": checklist,
        "frozen_constants_check": check_frozen_constants(),
        "sweep": sweep,
        "config_json_preview": config_preview,
        "expected_outputs": {
            "capture_dir": str(args.out),
            "config_file": "config.json",
            "manifest": "pupil_knife_v3_manifest.json",
            "result": "pupil_knife_v3_device_result.json",
            "profiles": "pupil_knife_v3_profiles.json",
            "device_release": "device_release.json",
            "frames": f"frames/sweep_<axis>_<index:04d>.npy（每轴 {sweep['x']['n']} 帧，两轴 {sweep['x']['n'] + sweep['y']['n']} 帧）",
            "references": [
                "references/flat_zero.npy",
                "references/tilt_reference_x.npy",
                "references/tilt_reference_y.npy",
            ],
        },
        "r1_protected_dir": R1_DIR.as_posix(),
        "refuse_non_empty_out": True,
        "gates_order": list(G1_TO_G6),
        "criteria_order": list(V1_TO_V8),
        "device_release_required": {
            "slm_closed": True,
            "camera_closed": True,
            "lock_released": True,
        },
    }
    out_path = Path(args.dry_run_out)
    KV3._write_json(out_path, payload)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.info("dry-run 完成（未触碰设备）：{}", out_path)
    logger.info("下次上机命令：{}", next_cmd)
    return 0


# --------------------------------------------------------------------------- #
# --verify
# --------------------------------------------------------------------------- #
def inspect_v3_source(source: str) -> dict[str, Any]:
    """静态核对既有 v3 脚本（只读），列出已确认偏差。"""
    idx = source.find("def run_device")
    dev_src = source[idx:] if idx >= 0 else ""
    has_halfplane = "build_halfplane_ramp" in dev_src
    return {
        "hardcoded_r1_zero_leak": ("ZERO_LEAK_X, ZERO_LEAK_Y = 1.72, 0.74" in source),
        "creates_camera_without_exposure": ("create_camera(args.cam_type)" in dev_src),
        "no_pre_acquire_config_json": ("config.json" not in dev_src),
        "no_device_release_json": ("device_release.json" not in dev_src),
        "extra_open_before_drive_board_entry": bool(
            "precheck_no_10002(" in source
            and "require_drive_board_entry(slm)" in source
            and source.find("precheck_no_10002(")
            < source.find("require_drive_board_entry(slm)")
        ),
        "no_saturation_zero_gate_or_retake": bool(
            "_grab_with_retake" not in dev_src
            and "saturated_px == 0" not in dev_src
        ),
        "device_path_uses_full_panel_tilt_not_halfplane": not has_halfplane,
        "device_path_no_gate_or_criteria_judgement": ("evaluate_v3(" not in dev_src),
        "device_manifest_missing_references": ('"references"' not in dev_src),
        "offline_run_expects_h_suffix_frames": (
            'sweep_{ax}_h{h}_{i:04d}.npy' in source
        ),
        "r1_frames_use_no_h_suffix": (
            R1_DIR.is_dir()
            and (R1_DIR / "frames").is_dir()
            and not any((R1_DIR / "frames").glob("sweep_*_h*.npy"))
        ),
    }


def probe_v3_cli() -> list[dict[str, Any]]:
    """离线调用既有 v3 脚本的 simulate / offline-run 路径（不碰设备）。"""
    py = _python_exe_str()
    env = dict(os.environ)
    pp = [str(REPO_ROOT / "src"), str(REPO_ROOT / "libs"), str(REPO_ROOT / "libs" / "OOPAO")]
    env["PYTHONPATH"] = os.pathsep.join(pp + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="knife_v3_verify_") as td:
        tdir = Path(td)
        cases = [
            (
                "simulate_option_alias_form",
                ["--simulate", "--fast", "--out", str(tdir / "sim_alias")],
                "既有 --simulate 选项形式（期望识别）",
            ),
            (
                "simulate_positional_default",
                ["simulate", "--fast", "--out", str(tdir / "sim_default")],
                "simulate 子命令默认 s∈[5,70]",
            ),
            (
                "simulate_positional_three_s",
                [
                    "simulate",
                    "--fast",
                    "--s-values",
                    "10",
                    "30",
                    "60",
                    "--out",
                    str(tdir / "sim_three"),
                ],
                "simulate 子命令 s=10/30/60（报告复现口径）",
            ),
            (
                "offline_run_option_alias_form",
                [
                    "--offline-run",
                    str(R1_DIR),
                    "--out",
                    str(tdir / "off_alias"),
                ],
                "既有 --offline-run 选项形式",
            ),
            (
                "offline_run_subcommand_r1",
                [
                    "offline-run",
                    "--offline-run",
                    str(R1_DIR),
                    "--out",
                    str(tdir / "off_r1"),
                ],
                "offline-run 子命令读 r1",
            ),
        ]
        for name, argv, desc in cases:
            cp = subprocess.run(
                [py, str(V3_SCRIPT), *argv],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            entry: dict[str, Any] = {
                "name": name,
                "description": desc,
                "argv": argv,
                "exit_code": int(cp.returncode),
                "stderr_tail": "\n".join(cp.stderr.strip().splitlines()[-4:]),
                "stdout_tail": "\n".join(cp.stdout.strip().splitlines()[-4:]),
            }
            if name.startswith("simulate"):
                out_dir = tdir / ("sim_alias" if "alias" in name else "sim_default" if "default" in name else "sim_three")
                sim_json = out_dir / "pupil_knife_v3_sim.json"
                if sim_json.is_file():
                    data = json.loads(sim_json.read_text(encoding="utf-8"))
                    entry["sim_all_ok"] = bool(data.get("all_ok"))
                    entry["sim_results"] = {
                        k: {
                            "verdict": v.get("verdict"),
                            "gates": v.get("gates"),
                            "fit_s": v.get("fit_s"),
                            "corr_Rs": v.get("corr_Rs"),
                        }
                        for k, v in (data.get("results") or {}).items()
                    }
            if name.startswith("offline_run"):
                off_json = tdir / ("off_alias" if "alias" in name else "off_r1") / "pupil_knife_v3_offline.json"
                if off_json.is_file():
                    data = json.loads(off_json.read_text(encoding="utf-8"))
                    entry["offline_verdict"] = data.get("verdict")
                    entry["offline_gates"] = data.get("gates")
            results.append(entry)
    return results


def run_verify(args: argparse.Namespace) -> int:
    const_check = check_frozen_constants()
    meta = source_metadata()
    plan_text = _read_text(PREREG_PATH) if PREREG_PATH.is_file() else ""
    v3_text = _read_text(V3_SCRIPT) if V3_SCRIPT.is_file() else ""
    plan_checks = [
        ("pre_reg_frozen_marker", "已冻结" in plan_text),
        ("gate_G1_platform", "G1 平台覆盖" in plan_text),
        ("gate_G2_density", "G2 采样密度" in plan_text),
        ("gate_G3_multi_half", "G3 多窗半宽" in plan_text),
        ("gate_G4_zero_leak", "G4 零级扣除" in plan_text),
        ("gate_G5_same_condition", "G5 同一条件" in plan_text),
        ("gate_G6_separable", "G6 可分离性" in plan_text),
        ("halves_32_64_96", "h ∈ {32, 64, 96}" in plan_text),
        ("margin_1172", "margin = R + 4·s + 3·W = 1172 px" in plan_text),
        ("zero_leak_from_this_capture", "扣除量以本次设备采集中的零级测量为准" in plan_text),
        ("gates_before_v1v8", "先判 §4 闸门" in plan_text and "V1–V8" in plan_text),
        ("device_lock_and_release", "DeviceLock" in plan_text and "device_release" in plan_text),
    ]
    deviations = inspect_v3_source(v3_text)
    probe = probe_v3_cli() if not getattr(args, "verify_no_cli", False) else []
    expected_probe_ok = True
    for item in probe:
        name = item["name"]
        rc = item["exit_code"]
        if name in ("simulate_option_alias_form", "offline_run_option_alias_form"):
            expected_probe_ok = expected_probe_ok and rc == 2
        elif name == "simulate_positional_default":
            expected_probe_ok = expected_probe_ok and rc == 1
        elif name == "simulate_positional_three_s":
            expected_probe_ok = expected_probe_ok and rc == 0
        elif name == "offline_run_subcommand_r1":
            expected_probe_ok = expected_probe_ok and rc == 1
    ok = bool(
        meta["prereg"]["exists"]
        and const_check["ok"]
        and all(flag for _, flag in plan_checks)
        and expected_probe_ok
    )
    lines: list[str] = [
        "# 旋转后光瞳中心刀口复测 v3 设备就绪离线核对（2026-12-15）",
        "",
        f"- 生成时间：{_iso()}",
        "- 模式：`--verify`；离线只读核对既有 v3 脚本与冻结预注册，**未占用任何设备**。",
        f"- 结论：`{'VERIFY_OK_WITH_DOCUMENTED_DEVIATIONS' if ok else 'VERIFY_MISMATCH'}`",
        "",
        "## 1. 来源与 SHA256",
        "",
        "| 项 | 路径 | SHA256 |",
        "|---|---|---|",
        f"| 冻结预注册 | `{meta['prereg']['path']}` | `{meta['prereg']['sha256']}` |",
        f"| 既有 v3 脚本 | `{meta['v3_script']['path']}` | `{meta['v3_script']['sha256']}` |",
        f"| 包装脚本 | `{meta['wrapper']['path']}` | `{meta['wrapper']['sha256']}` |",
        (
            f"| 曝光/重取冻结附文件 | `{meta['exposure_addendum']['path']}` | "
            f"`{meta['exposure_addendum']['sha256']}`（exists={meta['exposure_addendum']['exists']}） |"
        ),
        f"| git HEAD | - | `{meta['git_head']}` |",
        "",
        "## 2. 冻结常量核对（包装脚本只读 v3 常数，不覆盖）",
        "",
        f"- 全部一致：`{const_check['ok']}`",
        "",
        "| 常量 | 冻结期望 | v3 实际 | 结果 |",
        "|---|---|---|---|",
    ]
    for row in const_check["rows"]:
        lines.append(
            f"| `{row['name']}` | `{row['expected']}` | `{row['actual']}` | {'OK' if row['ok'] else 'MISMATCH'} |"
        )
    lines += [
        "",
        "## 3. 冻结预注册条款核对",
        "",
        "| 条款 | 结果 |",
        "|---|---|",
    ]
    for name, present in plan_checks:
        lines.append(f"| `{name}` | {'OK' if present else 'MISSING'} |")
    lines += [
        "",
        "## 4. 既有 v3 脚本静态核对：已确认偏差（不改冻结脚本，由包装脚本补齐/规避）",
        "",
        "| 偏差检测项 | 命中 | 包装脚本处理 |",
        "|---|---|---|",
        f"| `hardcoded_r1_zero_leak` | 硬编码 r1 零级泄漏 1.72/0.74 | `{deviations['hardcoded_r1_zero_leak']}` | device 路径改为本次同曝光平场帧实测，不引用 r1 常量 |",
        f"| `creates_camera_without_exposure` | 未把曝光传给 create_camera | `{deviations['creates_camera_without_exposure']}` | 显式传 exposure_time_ms 并在平场相位 _tune_exposure |",
        f"| `no_pre_acquire_config_json` | 无采前 config.json 冻结 | `{deviations['no_pre_acquire_config_json']}` | 采前写 config.json 并记录 SHA256 进 manifest |",
        f"| `no_device_release_json` | 无 device_release.json | `{deviations['no_device_release_json']}` | finally 写三项 true 的正向释放记录 |",
        f"| `extra_open_before_drive_board_entry` | 板卡入口前额外 probe open | `{deviations['extra_open_before_drive_board_entry']}` | 删除 probe，require_drive_board_entry 后全程仅一次 Santec.open(1064) |",
        f"| `no_saturation_zero_gate_or_retake` | 无饱和=0 门 / retake | `{deviations['no_saturation_zero_gate_or_retake']}` | 复用 S2B1._grab_with_retake 并强制 saturated_px=0、曝光不变 |",
        f"| `device_path_uses_full_panel_tilt_not_halfplane` | device 路径用全板倾斜而非半平面刀口 | `{deviations['device_path_uses_full_panel_tilt_not_halfplane']}` | 复用 KS.build_halfplane_ramp 生成半平面刀口相位 |",
        f"| `device_path_no_gate_or_criteria_judgement` | device 路径未判 G1–G6 / V1–V8 | `{deviations['device_path_no_gate_or_criteria_judgement']}` | 采后调用 evaluate_v3 先门后判据，未过退出码 1 |",
        f"| `device_manifest_missing_references` | device manifest 缺 references | `{deviations['device_manifest_missing_references']}` | 写 flat_start 与 tilt_reference_x/y |",
        f"| `offline_run_expects_h_suffix_frames` | offline-run 帧命名与 r1 不兼容 | `{deviations['offline_run_expects_h_suffix_frames']}` / r1 无 h 后缀={deviations['r1_frames_use_no_h_suffix']} | 包装脚本使用单独 profiles.json + result.json，不依赖该路径 |",
        "",
        "## 5. 既有 v3 脚本 CLI 路径实测（离线子进程）",
        "",
    ]
    if not probe:
        lines.append("- 本次跳过 CLI 探针（verify_no_cli=True）。")
    else:
        lines += [
            "| 用例 | 命令参数 | EXIT | 观察 |",
            "|---|---|---|---|",
        ]
        for item in probe:
            obs = ""
            if "sim_all_ok" in item:
                obs = f"all_ok={item['sim_all_ok']} results={list((item.get('sim_results') or {}).keys())}"
                for k, v in (item.get("sim_results") or {}).items():
                    obs += f" {k}:{v.get('verdict')}"
            elif "offline_verdict" in item:
                obs = f"verdict={item['offline_verdict']} gates={item.get('offline_gates')}"
            else:
                tail = item.get("stderr_tail") or item.get("stdout_tail") or ""
                obs = tail.replace("\n", " ").replace("|", "/")[-300:]
            arg_s = " ".join(item["argv"])
            lines.append(
                f"| `{item['name']}` | `{arg_s}` | {item['exit_code']} | {obs.replace('|', '/')} |"
            )
    lines += [
        "",
        "## 6. 说明",
        "",
        "- 既有 v3 脚本按冻结要求未修改；上述偏差由新包装脚本 `scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py` 在 `--device` 路径补齐。",
        "- 包装脚本不新增 FFT，不使用 disk blaze，也不把 blaze 当 transfer 基线。",
        "- 本核对纯离线，未打开/占用 SLM、CCD、激光，未获取 bench.lock。",
        "",
    ]
    out_path = Path(args.verify_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.info("verify 完成（未触碰设备）：{}", out_path)
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="默认安全模式：纯离线，绝不接触设备"
    )
    mode.add_argument(
        "--device", action="store_true", help="显式设备采集（必须由用户手动释放设备）"
    )
    mode.add_argument(
        "--verify", action="store_true", help="离线核对既有 v3 脚本与冻结计划"
    )
    p.add_argument(
        "--pre-tune-exposure",
        action="store_true",
        help=(
            "扫描前以平场及X/Y首点参考相位预调共同不饱和曝光，随后锁曝光；"
            "扫描禁止retake，饱和即硬停（须配合2026-12-16附文件）"
        ),
    )
    p.add_argument(
        "--out",
        default=DEFAULT_DEVICE_OUT,
        help="--device 采集目录（必须为新目录/空目录；非空或 r1 拒绝）",
    )
    p.add_argument("--dry-run-out", default=str(DRYRUN_JSON), help="dry-run JSON 输出路径")
    p.add_argument("--verify-out", default=str(VERIFY_MD), help="verify Markdown 输出路径")
    p.add_argument(
        "--verify-no-cli",
        action="store_true",
        help="verify 时跳过 v3 CLI 子进程探针（仍为纯离线静态核对）",
    )
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--slm-wavelength", type=int, default=SLM_WAVELENGTH_NM)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--exposure-ms", type=float, default=0.1)
    p.add_argument("--wait-until-idle", type=float, default=900.0)
    p.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify:
        return run_verify(args)
    if args.device:
        return run_device(args)
    return run_dry_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
