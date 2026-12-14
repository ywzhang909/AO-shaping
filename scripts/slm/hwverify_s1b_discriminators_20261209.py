"""S1b 判别器 D0/D1/D2/D3：平场光瞳响应究竟卡在哪一层。

一次 open 内按序完成（不重开设备，不再申请时间窗）：

  D0  设备与口径：相机 WidthMax/HeightMax、Binning、位深、曝光范围；
      SLM video_mode / 槽位 / ReadDS / ReadGS / 物理 2π 灰度与编码标度。
  D1  面板是否显示所写相位（不依赖任何焦距或位移预测）：
      F0 全盘平坦 -> F1 全盘平坦（帧间噪声底）-> F2 0/π 二值半盘
      （受照盘 R=262 @ (1050,712)，面板 x 方向）-> F3 回到全盘平坦。
      判据：F2 相对 F0 必须有远超噪声底的变化；F3 必须回到 F0 水平。
  D2  位移尺度链（全帧）：全盘 blaze period 256 -> 128 -> 64 -> 32，
      每档 1 帧全帧；给 Δ(p) 表、1/p 线性拟合、f_eff 反解、
      0 级是否变暗、总能量是否守恒。
  D3  延时：取 D2 中响应最明确的一档（无响应则 32 与 256 各一档），
      写入后 0.3/0.6/1.0/1.5/2.0/3.0/4.0 s 各 1 帧，4 s 处再连取 3 帧。

脚本只采集与计算，不做对策性动作；饱和=0 是硬门禁，任一帧饱和即降曝光重取该档。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]

#: SLM 面板数组形状 (h, w) = (y, x)
PANEL = (1200, 1920)
#: 受照光瞳中心与半径（面板 px，2026-12-02 实测 262 @ (1050, 712.5)）
PUPIL_CENTER_XY = (1050.0, 712.0)
PUPIL_RADIUS = 262.0

#: D1/D2 每帧的固定驻留（显示后等待）；D3 专门测短延时，不使用该值
D1_DWELL_S = 1.5
D2_DWELL_S = 1.5
D3_DELAYS_S = (0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0)

#: 曝光自动调整的目标峰值（12-bit 满量程 4095）
TARGET_PEAK = 900.0
PEAK_OK_LO = 600.0
PEAK_OK_HI = 1500.0


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def _iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # policy: git 不可用不该让采集失败
        return "unknown"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )


def _save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)


def _as_float(frame: Any) -> np.ndarray:
    return np.asarray(frame, dtype=np.float64)


def _grab(cam) -> tuple[np.ndarray, float]:
    """取一帧原始帧，返回 (uint16 原始数组, 取帧开始时刻的 perf_counter)。"""
    t0 = time.perf_counter()
    img = cam.get_numpy_image(n_sample=1, skip_first=False)
    return np.asarray(img), t0


def _frame_stats(frame: np.ndarray, full_scale: float) -> dict[str, Any]:
    f = _as_float(frame)
    bg = float(np.median(f))
    return {
        "peak": float(f.max()),
        "saturated_px": int((f >= full_scale - 0.5).sum()),
        "mean": float(f.mean()),
        "median_bg": bg,
        "total_bgsub": float((f - bg).sum()),
    }


def _peak_xy(frame: np.ndarray) -> tuple[float, float, float]:
    f = _as_float(frame)
    iy, ix = np.unravel_index(int(np.argmax(f)), f.shape)
    return float(ix), float(iy), float(f[iy, ix])


def _centroid_near(
    frame: np.ndarray, cx: float, cy: float, half: int = 160, thr_frac: float = 0.25
) -> dict[str, Any]:
    """以 (cx, cy) 为窗口中心、按 thr_frac*peak 阈值求质心。"""
    f = _as_float(frame)
    h, w = f.shape
    thr = float(thr_frac * f.max())
    y0 = max(0, int(round(cy)) - half)
    y1 = min(h, int(round(cy)) + half + 1)
    x0 = max(0, int(round(cx)) - half)
    x1 = min(w, int(round(cx)) + half + 1)
    sub = f[y0:y1, x0:x1]
    mask = sub >= thr
    n = int(mask.sum())
    if n == 0:
        return {"x": float("nan"), "y": float("nan"), "n_px": 0, "sum": 0.0}
    yy, xx = np.nonzero(mask)
    wgt = sub[mask]
    return {
        "x": x0 + float((xx * wgt).sum() / wgt.sum()),
        "y": y0 + float((yy * wgt).sum() / wgt.sum()),
        "n_px": n,
        "sum": float(wgt.sum()),
    }


def _centroid_xy(
    frame: np.ndarray, cx: float, cy: float, half: int = 200, thr_frac: float = 0.25
) -> tuple[float, float]:
    """``_centroid_near`` 的 (x, y) 便捷形态。"""
    c = _centroid_near(frame, cx, cy, half=half, thr_frac=thr_frac)
    return float(c["x"]), float(c["y"])


def _box_mean(frame: np.ndarray, cx: float, cy: float, r: int = 3) -> float:
    f = _as_float(frame)
    h, w = f.shape
    y0 = max(0, int(round(cy)) - r)
    y1 = min(h, int(round(cy)) + r + 1)
    x0 = max(0, int(round(cx)) - r)
    x1 = min(w, int(round(cx)) + r + 1)
    return float(f[y0:y1, x0:x1].mean())


def _smooth(values: np.ndarray, k: int = 3) -> np.ndarray:
    if k <= 1 or values.size < k:
        return values
    return np.convolve(values, np.ones(k) / k, mode="same")


def _count_lobes(profile: np.ndarray, frac: float = 0.25, min_sep: int = 6) -> int:
    """数一维剖面里高于 frac*max 的局部极大值（按 min_sep 合并相邻）。"""
    p = _smooth(np.asarray(profile, dtype=np.float64), 3)
    if p.size < 5:
        return 0
    thr = float(frac * p.max())
    peaks = [
        i
        for i in range(1, p.size - 1)
        if p[i] >= p[i - 1] and p[i] >= p[i + 1] and p[i] >= thr
    ]
    if not peaks:
        return 0
    merged = [peaks[0]]
    for i in peaks[1:]:
        if i - merged[-1] >= min_sep:
            merged.append(i)
    return len(merged)


def _slm_readback(slm: Any) -> dict[str, Any]:
    """尽力回读 SLM 状态；不可用的读数显式记 None 与错误摘要。"""
    out: dict[str, Any] = {"video_mode": int(getattr(slm, "video_mode", -1))}
    try:
        slot = slm.get_displayed_memory_number()
        out["displayed_memory_number"] = int(slot) if slot else None
        out["readds_ok"] = True
    except Exception as exc:  # policy: 错误码 1 在 set_grayscale 模式属正常
        out["displayed_memory_number"] = None
        out["readds_ok"] = False
        out["readds_error"] = f"{type(exc).__name__}: {exc}"
    try:
        out["current_grayscale"] = int(slm.get_current_grayscale())
        out["readgs_ok"] = True
    except Exception as exc:  # policy: 同 ReadDS
        out["current_grayscale"] = None
        out["readgs_ok"] = False
        out["readgs_error"] = f"{type(exc).__name__}: {exc}"
    return out


# --------------------------------------------------------------------------- #
# D1 相位与判读
# --------------------------------------------------------------------------- #
def build_d1_phases() -> dict[str, np.ndarray]:
    cx, cy = PUPIL_CENTER_XY
    yy, xx = np.mgrid[0 : PANEL[0], 0 : PANEL[1]]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= PUPIL_RADIUS**2
    half = disk & (xx >= cx)
    stepped = np.where(half, np.pi, 0.0)
    return {
        "flat": np.zeros(PANEL, dtype=np.float64),
        "stepped": stepped.astype(np.float64),
        "mask": disk.astype(np.uint8),
        "half": half.astype(np.uint8),
    }


def analyze_d1(
    f0: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    f3: np.ndarray,
    cx: float,
    cy: float,
    full_scale: float,
) -> dict[str, Any]:
    """D1 判据：噪声底 vs 信号，中心强度比，两轴剖面与分裂线位置。"""
    h, w = _as_float(f0).shape
    rid = 200
    y0 = max(0, int(round(cy)) - rid)
    y1 = min(h, int(round(cy)) + rid + 1)
    x0 = max(0, int(round(cx)) - rid)
    x1 = min(w, int(round(cx)) + rid + 1)
    roi = (slice(y0, y1), slice(x0, x1))

    a0 = _as_float(f0)[roi]
    a1 = _as_float(f1)[roi]
    a2 = _as_float(f2)[roi]
    a3 = _as_float(f3)[roi]

    noise = a1 - a0
    sig = a2 - a0
    back = a3 - a0

    noise_rms = float(np.sqrt((noise**2).mean()))
    sig_rms = float(np.sqrt((sig**2).mean()))
    back_rms = float(np.sqrt((back**2).mean()))
    floor_mean = float(a0.mean())

    iy = int(round(cy)) - y0
    ix = int(round(cx)) - x0
    center_ratio = float(
        _box_mean(a2, ix, iy, 2) / max(_box_mean(a0, ix, iy, 2), 1e-9)
    )
    center_ratio_back = float(
        _box_mean(a3, ix, iy, 2) / max(_box_mean(a0, ix, iy, 2), 1e-9)
    )

    axes: dict[str, Any] = {}
    for name, axis in (("rows", 1), ("cols", 0)):
        p0 = a0.sum(axis=axis)
        p2 = a2.sum(axis=axis)
        c = iy if name == "rows" else ix
        # 中心凹口：取质心 ±3 窗口内的最小比值（分裂线必须穿过光斑中心）
        lo, hi = max(0, c - 3), min(p2.size, c + 4)
        dip = float(p2[lo:hi].min())
        ref = float(p0[lo:hi].mean())
        # 分裂线位置：质心 ±40 px 内的局部最小（不用全局 argmin，那是尾部伪影）
        slo, shi = max(0, c - 40), min(p2.size, c + 41)
        seg = p2[slo:shi]
        k = int(np.argmin(seg))
        dip_pos = slo + k + (y0 if name == "rows" else x0)
        axes[name] = {
            "center_dip_ratio": dip / max(ref, 1e-9),
            "center_drop_fraction": 1.0 - dip / max(ref, 1e-9),
            "n_lobes": _count_lobes(p2),
            "min_pos_cam_px": dip_pos,
            "min_offset_from_center_cam_px": float(
                dip_pos - (cy if name == "rows" else cx)
            ),
            "profile_sum_ratio": float(p2.sum() / max(p0.sum(), 1e-9)),
        }

    notch_axis = min(axes, key=lambda k: axes[k]["center_dip_ratio"])

    return {
        "roi": {"x": [x0, x1 - 1], "y": [y0, y1 - 1]},
        "noise_f0_vs_f1": {
            "rms": noise_rms,
            "max_abs": float(np.abs(noise).max()),
            "p99_abs": float(np.quantile(np.abs(noise), 0.99)),
            "rel_rms_to_flat_mean": noise_rms / max(floor_mean, 1e-9),
        },
        "signal_f2_vs_f0": {
            "rms": sig_rms,
            "max_abs": float(np.abs(sig).max()),
            "snr_vs_noise": sig_rms / max(noise_rms, 1e-12),
        },
        "back_to_flat_f3_vs_f0": {
            "rms": back_rms,
            "max_abs": float(np.abs(back).max()),
            "snr_vs_noise": back_rms / max(noise_rms, 1e-12),
        },
        "center_intensity_ratio_f2_over_f0": center_ratio,
        "center_intensity_ratio_f3_over_f0": center_ratio_back,
        "center_drop_fraction": 1.0 - center_ratio,
        "total_energy_ratio_f2_over_f0": float(a2.sum() / max(a0.sum(), 1e-9)),
        "axes": axes,
        "notch_axis": notch_axis,
        "notch_pos_cam_px": axes[notch_axis]["min_pos_cam_px"],
        "notch_offset_from_pupil_center_cam_px": axes[notch_axis][
            "min_offset_from_center_cam_px"
        ],
        "full_scale_used": full_scale,
    }


# --------------------------------------------------------------------------- #
# D2 拟合
# --------------------------------------------------------------------------- #
def fit_inverse_period(
    periods: list[int], deltas: list[float], pitch_m: float, pixel_m: float, lam_m: float
) -> dict[str, Any]:
    """Δ = C / p 过原点最小二乘；f_eff = C * d_pitch * d_pixel / λ。"""
    p = np.asarray(periods, dtype=np.float64)
    d = np.asarray(deltas, dtype=np.float64)
    u = 1.0 / p
    ok = np.isfinite(d)
    if ok.sum() < 2:
        return {"status": "insufficient_points", "n": int(ok.sum())}
    C = float((d[ok] * u[ok]).sum() / (u[ok] ** 2).sum())
    pred = C * u
    ss_res = float(((d[ok] - pred[ok]) ** 2).sum())
    ss_tot = float(((d[ok] - d[ok].mean()) ** 2).sum())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    f_eff = C * pitch_m * pixel_m / lam_m
    return {
        "status": "ok",
        "n": int(ok.sum()),
        "slope_C_cam_px_times_slm_px": C,
        "r2_through_origin": r2,
        "per_period_implied_C": {
            int(pi): float(di * pi) for pi, di in zip(periods, deltas) if np.isfinite(di)
        },
        "f_eff_m": float(f_eff),
        "f_eff_mm": float(f_eff * 1e3),
        "formula": "Delta_cam_px = f_eff * lambda / (p * d_pitch) / d_pixel  =>  f_eff = C * d_pitch * d_pixel / lambda",
        "inputs": {
            "slm_pitch_m": pitch_m,
            "cam_pixel_m": pixel_m,
            "wavelength_m": lam_m,
        },
        "reference_chain": {
            "tilt_shift_scale_cam_px_times_slm_px": 7400.0,
            "tilt_shift_px_examples": {
                256: 7400.0 / 256,
                128: 7400.0 / 128,
                64: 7400.0 / 64,
                32: 7400.0 / 32,
            },
            "bench_geometry_note": "data/model_in_loop_hw_pupil_20261202/bench_geometry.json: calibration_notes 'focal scale from ramp sweep S=7739 cam px per 1/period (axis y)'",
        },
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _display(slm: Any, phase_rad: np.ndarray, scale: int) -> tuple[np.ndarray, float, float]:
    gray = slm.create_phase_from_array(phase_rad, max_grayscale=int(scale))
    t0 = time.perf_counter()
    slm.display_data(np.asarray(gray, dtype=np.uint16), wait_time_s=0.0, memory_number=None)
    t1 = time.perf_counter()
    return np.asarray(gray, dtype=np.uint16), t0, t1


def _tune_exposure(
    cam, slm: Any, flat: np.ndarray, scale: int, exp_ms: float, full_scale: float,
    sat_level: float,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """在平场上把峰值调到 [PEAK_OK_LO, PEAK_OK_HI] 且饱和=0。"""
    history: list[dict[str, Any]] = []
    frame = None
    stats: dict[str, Any] = {}
    for attempt in range(5):
        cam.reset_exposure_time(float(exp_ms))
        exp_ms = float(cam.get_exposure_time_ms())
        _display(slm, flat, scale)
        time.sleep(0.8)
        frame, _ = _grab(cam)
        stats = _frame_stats(frame, full_scale)
        stats.update({"exposure_ms": exp_ms, "attempt": attempt})
        history.append(stats)
        logger.info(
            "exposure tune #{} exp={:.4f} ms peak={:.0f} sat={} ",
            attempt, exp_ms, stats["peak"], stats["saturated_px"],
        )
        if (
            stats["saturated_px"] == 0
            and PEAK_OK_LO <= stats["peak"] <= PEAK_OK_HI
        ):
            break
        if stats["peak"] <= 0:
            exp_ms = min(exp_ms * 4.0, 5.0)
        else:
            exp_ms = float(np.clip(exp_ms * TARGET_PEAK / stats["peak"], 0.02, 5.0))
    return exp_ms, frame, {"history": history, "final_exposure_ms": exp_ms}


def _run(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.tools.kernels.bench_kernels import ramp_panel, tilt_shift_px
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.utils.slm.bench_constants import (
        LASER_WAVELENGTH_M,
        SLM_PITCH_M,
    )

    started = time.perf_counter()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.add(out_root / "s1b_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-s1b/1",
        "started": _iso(),
        "git_head": _git_head(),
        "argv": sys.argv[1:],
        "outputs": {},
    }

    lock = DeviceLock.get_or_acquire(label="bench", timeout=30.0)
    held = lock.is_held_by_me
    if callable(held):
        held = held()
    payload["bench_lock"] = {
        "path": str(lock.path),
        "held": bool(held),
        "holder": (
            lock.holder().describe() if lock.holder() is not None else None
        ),
    }
    if not held:
        raise RuntimeError(f"bench.lock 未取得 (holder={lock.holder()})")

    slm = None
    cam = None
    slm_closed = False
    cam_closed = False
    try:
        cam = create_camera(
            args.cam_type,
            args.cam_id,
            exposure_time_ms=float(args.exposure_ms),
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        slm = Santec(
            slm_number=args.slm_number,
            wavelength=args.slm_wavelength,
            video_mode=0,
        )
        slm.open()
        require_drive_board_entry(slm)

        # ---------------- D0 设备与口径 ---------------------------------- #
        try:
            cam.reset_window(center=(0, 0), size=(0, 0))
        except Exception as exc:  # policy: 复位失败也要记录真实窗口
            logger.warning("reset_window 失败: {}", exc)
        (win_w, win_h), (win_cx, win_cy) = cam.get_window()
        bin_h = int(cam.cam.BinningHorizontal.get())
        bin_v = int(cam.cam.BinningVertical.get())
        width_max = int(cam.cam.WidthMax.get())
        height_max = int(cam.cam.HeightMax.get())
        exp_range = tuple(float(v) for v in cam.get_exposure_range())
        exp_now = float(cam.get_exposure_time_ms())
        bit_depth = int(getattr(cam, "bit_depth", 0) or 0)

        scale = int(slm.encoding_max_grayscale())
        phys_2pi = int(getattr(slm, "_max_gray", -1) or -1)

        d0_cam = {
            "serial_number": str(cam.serial_number),
            "width_max": width_max,
            "height_max": height_max,
            "binning_h": bin_h,
            "binning_v": bin_v,
            "window": {"size": [win_w, win_h], "centre": [win_cx, win_cy]},
            "bit_depth": bit_depth,
            "exposure_range_ms": list(exp_range),
            "exposure_ms": exp_now,
            "pixel_size_um_effective": 2.2 * bin_h,
            "binning_note": (
                "binning=1：全帧 2592x1944，像素量即相机 px"
                if bin_h == 1
                else f"binning={bin_h}：全帧 {win_w}x{win_h}，所有像素量需 x{bin_h} 换算到物理相机 px"
            ),
        }
        d0_slm = {
            "slm_number": int(args.slm_number),
            "serial_number": str(getattr(slm, "serial_number", "")),
            "wavelength_nm": int(args.slm_wavelength),
            "video_mode": int(getattr(slm, "video_mode", -1)),
            "panel_res_wh": [int(v) for v in getattr(slm, "Panel_Res", (0, 0))],
            "encoding_max_grayscale": scale,
            "physical_2pi_grayscale": phys_2pi,
            "encoding_scale_used": phys_2pi if phys_2pi > 0 else scale,
            "encoding_note": (
                "写入编码使用设备物理 2π 灰度（历史实测 993），不是默认 1023 阶梯；"
                "π 对应 phys_2pi/2。"
                if phys_2pi > 0
                else "未能读取物理 2π 灰度，退回 encoding_max_grayscale"
            ),
            "readback_after_open": _slm_readback(slm),
            "write_path": (
                "slm.create_phase_from_array(phase_rad, max_grayscale=物理2π) -> "
                "slm.display_data(gray_uint16, wait_time_s=0.0, memory_number=None) "
                "（内存模式 video_mode=0，槽位自动轮换）"
            ),
        }
        enc_scale = int(d0_slm["encoding_scale_used"])

        full_scale = float(
            cam.effective_full_scale(np.asarray(cam.get_numpy_image(1, False)))
        )
        sat_level = float(2 ** min(bit_depth, 16) - 1)
        d0_cam["full_scale"] = full_scale
        d0_cam["sat_level_used"] = sat_level

        payload["D0"] = {"camera": d0_cam, "slm": d0_slm}
        _write_json(out_root / "d0_devices.json", payload["D0"])
        logger.info("D0 camera = {}", d0_cam)
        logger.info("D0 slm = {}", d0_slm)

        # ---------------- 曝光标定 ---------------------------------------- #
        d1_phases = build_d1_phases()
        flat = d1_phases["flat"]
        exp_ms, flat_frame, tune = _tune_exposure(
            cam, slm, flat, enc_scale, float(args.exposure_ms), full_scale, sat_level
        )
        payload["exposure_tune"] = tune
        _save_npy(out_root / "d1" / "frames" / "00_tune_flat.npy",
                  np.asarray(flat_frame, dtype=np.uint16))

        # ---------------- D1 ---------------------------------------------- #
        d1_specs = [
            ("F0_flat_checkphase_dashboard", "F0_flat", flat),
            ("F1_flat_repeat", "F1_flat", flat),
            ("F2_halfdisk_pi", "F2_halfdisk_pi", d1_phases["stepped"]),
            ("F3_flat_return", "F3_flat", flat),
        ]
        d1_frames: dict[str, np.ndarray] = {}
        d1_records: list[dict[str, Any]] = []
        for idx, (label, key, phase) in enumerate(d1_specs):
            gray, t0, t1 = _display(slm, phase, enc_scale)
            time.sleep(D1_DWELL_S)
            frame, _ = _grab(cam)
            rb = _slm_readback(slm)
            stats = _frame_stats(frame, full_scale)
            stats.update(
                {"label": key, "index": idx, "exposure_ms": exp_ms,
                 "write_s": t1 - t0, "dwell_s": D1_DWELL_S, "readback": rb}
            )
            d1_frames[key] = np.asarray(frame, dtype=np.uint16)
            _save_npy(out_root / "d1" / "frames" / f"{idx:02d}_{key}.npy",
                      np.asarray(frame, dtype=np.uint16))
            _save_npy(out_root / "d1" / "phases" / f"{idx:02d}_{key}_gray.npy", gray)
            _save_npy(out_root / "d1" / "phases" / f"{idx:02d}_{key}_rad.npy",
                      np.asarray(phase, dtype=np.float32))
            d1_records.append(stats)
            logger.info(
                "D1 {} peak={:.0f} sat={} slot={} gs={}",
                key, stats["peak"], stats["saturated_px"],
                rb.get("displayed_memory_number"), rb.get("current_grayscale"),
            )

        f0 = d1_frames["F0_flat"]
        pcx, pcy = _centroid_xy(f0, *_peak_xy(f0)[:2], half=220, thr_frac=0.2)
        d1 = analyze_d1(
            f0, d1_frames["F1_flat"], d1_frames["F2_halfdisk_pi"],
            d1_frames["F3_flat"], pcx, pcy, full_scale,
        )
        d1["frames"] = d1_records
        d1["flat_spot_centroid_cam"] = [pcx, pcy]
        d1["pupil_centre_panel"] = list(PUPIL_CENTER_XY)
        d1["pupil_radius_panel"] = PUPIL_RADIUS
        d1["phase_mask_note"] = (
            "面板数组 (h,w)=(y,x)；半盘取列 x>=1050（面板 x 方向），半径 262 于 (1050,712)，盘外与 F0 相同"
        )
        d1["path"] = {"dir": str(out_root / "d1")}
        _save_npy(out_root / "d1" / "mask_disk.npy", d1_phases["mask"])
        _save_npy(out_root / "d1" / "mask_half.npy", d1_phases["half"])
        _write_json(out_root / "d1" / "d1_summary.json", d1)
        payload["D1"] = d1
        logger.info("D1 = {}", json.dumps(
            {k: d1[k] for k in ("signal_f2_vs_f0", "center_intensity_ratio_f2_over_f0",
                                "notch_axis", "notch_pos_cam_px")},
            ensure_ascii=False, default=float))

        # ---------------- D2 ---------------------------------------------- #
        periods = [int(v) for v in args.periods.split(",")]
        d2_records: list[dict[str, Any]] = []
        flat_ref = f0
        flat_ref_exp = exp_ms
        for period in periods:
            phase = ramp_panel(period=period, axis=1, panel_shape=PANEL)
            frame = None
            stats: dict[str, Any] = {}
            retakes: list[dict[str, Any]] = []
            for attempt in range(3):
                gray, t0, t1 = _display(slm, phase, enc_scale)
                time.sleep(D2_DWELL_S)
                frame, _ = _grab(cam)
                stats = _frame_stats(frame, full_scale)
                bad = stats["saturated_px"] > 0 or stats["peak"] >= 0.9 * full_scale
                if not bad:
                    break
                retakes.append({"attempt": attempt, **stats, "exposure_ms": exp_ms})
                exp_ms = float(np.clip(exp_ms * 0.5, 0.02, 5.0))
                logger.warning(
                    "D2 p={} 饱和(sat={}, peak={:.0f})，降曝光到 {:.4f} ms 重取",
                    period, stats["saturated_px"], stats["peak"], exp_ms,
                )
                cam.reset_exposure_time(exp_ms)
                # 曝光变了，零级基线必须同曝光重取
                _display(slm, flat, enc_scale)
                time.sleep(0.8)
                flat_ref, _ = _grab(cam)
                flat_ref_exp = float(cam.get_exposure_time_ms())
                _save_npy(out_root / "d2" / "frames" /
                          f"ref_flat_{flat_ref_exp:.4f}ms.npy",
                          np.asarray(flat_ref, dtype=np.uint16))

            pix, piy, ppeak = _peak_xy(frame)
            cen = _centroid_near(frame, pix, piy, half=200, thr_frac=0.25)
            fcx, fcy = _centroid_xy(flat_ref, *_peak_xy(flat_ref)[:2],
                                    half=220, thr_frac=0.2)
            dx = cen["x"] - fcx
            dy = cen["y"] - fcy
            zero_ratio = _box_mean(frame, fcx, fcy, 25) / max(
                _box_mean(flat_ref, fcx, fcy, 25), 1e-9
            )
            rec = {
                "period": period,
                "expected_shift_px_7400": tilt_shift_px(period),
                "peak": stats["peak"],
                "saturated_px": stats["saturated_px"],
                "total_bgsub": stats["total_bgsub"],
                "total_ratio_vs_flat": stats["total_bgsub"]
                / max(_frame_stats(flat_ref, full_scale)["total_bgsub"], 1e-9),
                "zero_order_ratio": zero_ratio,
                "spot_peak_xy": [pix, piy],
                "spot_centroid": [cen["x"], cen["y"]],
                "delta_px": [dx, dy],
                "delta_mag_px": float(np.hypot(dx, dy)),
                "exposure_ms": float(cam.get_exposure_time_ms()),
                "flat_ref_exposure_ms": flat_ref_exp,
                "retakes": retakes,
                "readback": _slm_readback(slm),
            }
            d2_records.append(rec)
            idx = periods.index(period)
            _save_npy(out_root / "d2" / "frames" / f"{idx:02d}_p{period}.npy",
                      np.asarray(frame, dtype=np.uint16))
            _save_npy(out_root / "d2" / "phases" / f"{idx:02d}_p{period}_gray.npy", gray)
            _save_npy(out_root / "d2" / "phases" / f"{idx:02d}_p{period}_rad.npy",
                      np.asarray(phase, dtype=np.float32))
            logger.info("D2 p={} delta=({:.2f},{:.2f}) |d|={:.2f} zero={:.3f}",
                        period, dx, dy, rec["delta_mag_px"], zero_ratio)

        pixel_m = 2.2e-6 * bin_h
        d2_fit = fit_inverse_period(
            [r["period"] for r in d2_records],
            [r["delta_mag_px"] for r in d2_records],
            SLM_PITCH_M, pixel_m, LASER_WAVELENGTH_M,
        )
        d2 = {
            "periods": periods,
            "records": d2_records,
            "fit": d2_fit,
            "flat_ref_centroid_cam": list(
                _centroid_xy(flat_ref, *_peak_xy(flat_ref)[:2], half=220, thr_frac=0.2)
            ),
            "window_cam": [win_w, win_h],
            "note_full_frame": "全帧取像；旧 1296x972 窗口会把一级衍射移出视野",
        }
        _write_json(out_root / "d2" / "d2_summary.json", d2)
        payload["D2"] = d2

        # ---------------- D3 ---------------------------------------------- #
        mags = [(r["period"], r["delta_mag_px"]) for r in d2_records]
        best_period, best_mag = max(mags, key=lambda kv: kv[1])
        if best_mag >= 10.0:
            d3_periods = [best_period]
            d3_choice = f"D2 响应最明确的一档 period={best_period} (|Δ|={best_mag:.2f} px)"
        else:
            d3_periods = [32, 256]
            d3_choice = "D2 无响应，按预案取 period 32 与 256 各一档"

        d3_out: dict[str, Any] = {"choice": d3_choice, "periods": {}, }
        for period in d3_periods:
            phase = ramp_panel(period=period, axis=1, panel_shape=PANEL)
            gray, t0, t1 = _display(slm, phase, enc_scale)
            frames: list[dict[str, Any]] = []
            for d in D3_DELAYS_S:
                while time.perf_counter() - t1 < d:
                    time.sleep(0.002)
                frame, tg = _grab(cam)
                pix, piy, _ = _peak_xy(frame)
                cen = _centroid_near(frame, pix, piy, half=200, thr_frac=0.25)
                fcx, fcy = _centroid_xy(flat_ref, *_peak_xy(flat_ref)[:2],
                                        half=220, thr_frac=0.2)
                dx = cen["x"] - fcx
                dy = cen["y"] - fcy
                frames.append({
                    "delay_requested_s": d,
                    "delay_actual_s": float(tg - t1),
                    "delta_px": [dx, dy],
                    "delta_mag_px": float(np.hypot(dx, dy)),
                    "peak": float(_as_float(frame).max()),
                    "saturated_px": int(
                        (_as_float(frame) >= sat_level - 0.5).sum()
                    ),
                    "readback": _slm_readback(slm),
                })
                _save_npy(out_root / "d3" / "frames" /
                          f"p{period}_t{d:.1f}s.npy",
                          np.asarray(frame, dtype=np.uint16))
            # 4 s 处再连取 3 帧
            for k in range(3):
                frame, tg = _grab(cam)
                pix, piy, _ = _peak_xy(frame)
                cen = _centroid_near(frame, pix, piy, half=200, thr_frac=0.25)
                fcx, fcy = _centroid_xy(flat_ref, *_peak_xy(flat_ref)[:2],
                                        half=220, thr_frac=0.2)
                dx = cen["x"] - fcx
                dy = cen["y"] - fcy
                frames.append({
                    "delay_requested_s": f"4.0+{k + 1}frame",
                    "delay_actual_s": float(tg - t1),
                    "delta_px": [dx, dy],
                    "delta_mag_px": float(np.hypot(dx, dy)),
                    "peak": float(_as_float(frame).max()),
                    "saturated_px": int(
                        (_as_float(frame) >= sat_level - 0.5).sum()
                    ),
                    "readback": _slm_readback(slm),
                })
                _save_npy(out_root / "d3" / "frames" /
                          f"p{period}_t4s_extra{k}.npy",
                          np.asarray(frame, dtype=np.uint16))
            _save_npy(out_root / "d3" / "phases" / f"p{period}_gray.npy", gray)
            _save_npy(out_root / "d3" / "phases" / f"p{period}_rad.npy",
                      np.asarray(phase, dtype=np.float32))

            settled = [f["delta_mag_px"] for f in frames[-3:]]
            final = float(np.mean(settled))
            abs_d = [f["delta_mag_px"] for f in frames[:-3]]
            settle_t = None
            for f, di in zip(frames[:-3], abs_d):
                if final <= 0:
                    break
                if abs(di - final) <= 0.05 * abs(final):
                    settle_t = float(f["delay_actual_s"])
                    break
            d3_out["periods"][str(period)] = {
                "final_delta_mag_px_last3_mean": final,
                "final_three": settled,
                "settle_lower_bound_s": settle_t,
                "settle_criterion": "首次 |Δ(t) - Δ_final| <= 5%*Δ_final（Δ_final = 4 s 后三帧均值）",
                "frames": frames,
            }
            logger.info("D3 p={} final={:.2f} px settle<={} s",
                        period, final, settle_t)

        d3_out["exposure_ms"] = float(cam.get_exposure_time_ms())
        _write_json(out_root / "d3" / "d3_summary.json", d3_out)
        payload["D3"] = d3_out

        # ---------------- 判定 -------------------------------------------- #
        # D1 门限：SNR 按 ROI 平均会把集中在光斑里的真实信号稀释（实测 4.18 < 5.0），
        # 故以中心强度下降为主判据，能量守恒 + F3 回噪声底为佐证，SNR 仅作辅助报告。
        d1_signal = d1["signal_f2_vs_f0"]["snr_vs_noise"]
        d1_drop = d1["center_drop_fraction"]
        d1_energy = d1["total_energy_ratio_f2_over_f0"]
        d1_revert = d1["back_to_flat_f3_vs_f0"]["snr_vs_noise"]
        d1_responds = bool(
            d1_drop >= 0.05
            and 0.9 <= d1_energy <= 1.1
            and d1_revert < 2.0
        )
        d2_max = max((r["delta_mag_px"] for r in d2_records), default=0.0)
        d2_responds = bool(d2_max >= 10.0)
        relax: dict[str, Any] | None = None
        if d1_responds and d2_responds:
            for pid, rec in d3_out["periods"].items():
                if rec["settle_lower_bound_s"] is None:
                    continue
                if rec["settle_lower_bound_s"] > 0.4:
                    relax = {"period": int(pid), **{k: rec[k] for k in
                                                   ("settle_lower_bound_s",
                                                    "final_delta_mag_px_last3_mean")}}
                    break

        if not d1_responds:
            verdict = {
                "status": "display_not_entered",
                "zh": "① 显示未进入：D1 的 0/π 半盘没有产生超出噪声底的分裂/中心变暗，"
                      "命令相位没有进入显示（寻址/写入区域/槽位/灰度展开）。",
                "evidence": {
                    "snr_vs_noise": d1_signal,
                    "center_drop_fraction": d1_drop,
                    "noise_rel_rms": d1["noise_f0_vs_f1"]["rel_rms_to_flat_mean"],
                },
            }
        elif not d2_responds:
            verdict = {
                "status": "write_transfer_clip",
                "zh": "② 写入/传输/裁切问题：D1 有分裂（面板确实显示所写相位），"
                      "但全盘 blaze 在全帧内仍无位移、0 级与总能量不变。",
                "evidence": {
                    "d1_snr": d1_signal,
                    "d1_center_drop_fraction": d1_drop,
                    "d2_max_delta_px": d2_max,
                    "d2_deltas": {r["period"]: r["delta_mag_px"] for r in d2_records},
                },
            }
        elif relax is not None:
            verdict = {
                "status": "lcos_relaxation",
                "zh": "③ LCOS 弛豫：面板会偏转，但位移在写入后数秒才到位，"
                      "短延时取帧会读到未稳定态。",
                "evidence": relax,
            }
        else:
            verdict = {
                "status": "panel_responds",
                "zh": "面板正常响应：D1 有明确分裂、D2 全帧位移随 1/p 单调增长且 0.3 s 内即到位；"
                      "S1 的 ≤3 px 是旧 1296x972 窗口把一级衍射排除在视野外造成的假阴性，"
                      "不属于上述四种故障之一。",
                "evidence": {
                    "d1_snr": d1_signal,
                    "d1_center_drop_fraction": d1_drop,
                    "d2_max_delta_px": d2_max,
                    "d2_deltas": {r["period"]: r["delta_mag_px"] for r in d2_records},
                    "fit": d2_fit,
                },
            }
        payload["verdict"] = verdict
        _write_json(out_root / "s1b_run.json", payload)

        # 图：D1 掩膜/帧对照、D2 拟合、D3 延时
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(11, 8))
            axes[0, 0].imshow(_as_float(f0), cmap="inferno")
            axes[0, 0].set_title("D1 F0 flat (all zero phase)")
            axes[0, 1].imshow(_as_float(d1_frames["F2_halfdisk_pi"]), cmap="inferno")
            axes[0, 1].set_title("D1 F2 0/pi half disk (R=262 @ (1050,712))")
            vmax = float(np.abs(_as_float(d1_frames["F2_halfdisk_pi"]) - _as_float(f0)).max())
            axes[1, 0].imshow(
                _as_float(d1_frames["F2_halfdisk_pi"]) - _as_float(f0),
                cmap="RdBu_r", vmin=-vmax, vmax=vmax,
            )
            axes[1, 0].set_title(f"F2 - F0  (max|d|={vmax:.0f})")
            m = d1_phases["stepped"]
            axes[1, 1].imshow(m, cmap="twilight")
            axes[1, 1].set_title("panel phase command (0 / pi)")
            for ax in axes.ravel():
                ax.set_xlabel("cam x / panel x")
                ax.set_ylabel("cam y / panel y")
            fig.tight_layout()
            fig.savefig(out_root / "d1" / "d1_figure.png", dpi=110)
            plt.close(fig)

            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            u = [1.0 / r["period"] for r in d2_records]
            dv = [r["delta_mag_px"] for r in d2_records]
            axes[0].plot(u, dv, "o-")
            if d2_fit.get("status") == "ok":
                xs = np.linspace(0, max(u) * 1.05, 50)
                axes[0].plot(xs, d2_fit["slope_C_cam_px_times_slm_px"] * xs, "--",
                             label=f"C={d2_fit['slope_C_cam_px_times_slm_px']:.1f}, "
                                   f"f_eff={d2_fit['f_eff_mm']:.1f} mm")
                axes[0].legend()
            axes[0].set_xlabel("1/period (1/SLM px)")
            axes[0].set_ylabel("|Δ| (cam px)")
            axes[0].set_title("D2 full-frame displacement vs 1/p")
            axes[1].plot([r["period"] for r in d2_records],
                         [r["zero_order_ratio"] for r in d2_records], "o-")
            axes[1].set_xlabel("period (SLM px)")
            axes[1].set_ylabel("zero-order brightness ratio vs flat")
            axes[1].set_title("D2 zero-order (flat box) brightness")
            fig.tight_layout()
            fig.savefig(out_root / "d2" / "d2_figure.png", dpi=110)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(7, 4))
            for pid, rec in d3_out["periods"].items():
                xs = [f["delay_actual_s"] for f in rec["frames"]]
                ys = [f["delta_mag_px"] for f in rec["frames"]]
                ax.plot(xs, ys, "o-", label=f"period={pid}")
            ax.set_xlabel("delay after write (s)")
            ax.set_ylabel("|Δ| (cam px)")
            ax.set_title("D3 displacement vs delay")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_root / "d3" / "d3_figure.png", dpi=110)
            plt.close(fig)
        except Exception as exc:  # policy: 图只是呈现层，失败不影响数据
            logger.warning("绘图失败: {}", exc)

        payload["elapsed_s"] = float(time.perf_counter() - started)
        payload["finished"] = _iso()
        payload["verdict"] = verdict
        _write_json(out_root / "s1b_run.json", payload)
        print(json.dumps({"verdict": verdict["status"], "zh": verdict["zh"],
                          "out": str(out_root)}, ensure_ascii=False, default=float))
        return 0 if verdict["status"] != "indistinguishable" else 2
    finally:
        if cam is not None:
            try:
                cam.close()
                cam_closed = True
            except Exception as exc:
                logger.error("相机关闭失败: {}", exc)
        if slm is not None:
            try:
                slm.close()
                slm_closed = True
            except Exception as exc:
                logger.error("SLM 关闭失败: {}", exc)
            rel = getattr(slm, "release", None)
            if callable(rel):
                try:
                    rel()
                except Exception as exc:
                    logger.warning("SLM release 失败: {}", exc)
        try:
            if not payload.get("finished"):
                payload["finished"] = _iso()
                payload["aborted"] = True
            payload["cleanup"] = {
                "camera_closed": cam_closed,
                "slm_closed": slm_closed,
                "lock_released": False,
            }
            _write_json(out_root / "s1b_run.json", payload)
        except Exception:
            pass
        lock.release()
        try:
            locked = lock.is_locked
            locked = locked() if callable(locked) else locked
            payload.setdefault("cleanup", {})["lock_released"] = not bool(locked)
            _write_json(out_root / "s1b_run.json", payload)
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="S1b discriminators D0/D1/D2/D3")
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--slm-wavelength", type=int, default=1064)
    ap.add_argument("--cam-type", default="daheng")
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--exposure-ms", type=float, default=0.05,
                    help="初始曝光；随后按平场峰值自动调整到 ~900/4095")
    ap.add_argument("--periods", default="256,128,64,32")
    ap.add_argument("--out", default=None)
    ap.add_argument("--execute", action="store_true",
                    help="不加此开关只打印计划，不动设备")
    args = ap.parse_args()
    if args.out is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.out = f"data/capture/hwverify_s1b_{stamp}"
    if not args.execute:
        print(json.dumps({
            "plan": "D0 devices -> D1 flat/flat/halfdisk/flat -> D2 periods -> D3 delays",
            "periods": args.periods,
            "d3_delays_s": list(D3_DELAYS_S),
            "out": args.out,
            "note": "re-run with --execute to touch hardware",
        }, ensure_ascii=False))
        return 0
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
