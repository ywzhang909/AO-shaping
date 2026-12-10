"""S2b 受照光瞳二维照度图：用扫描小圆盘 + 闪耀的一级光能量裁定光瞳几何。

本脚本只做 Stage 1（二维照度测量与裁定），不进入多形状/多相位采集。

方法
----
在 SLM 面板上写「半径 40 panel px 的圆盘内 period-32 线性闪耀、圆外平坦」，
圆盘中心按粗网格 (120 px) 扫过面板，随后在有效区按 60 px 加密。
每位置取一帧，测**固定的一级光窗口**（384x384 相机 px，中心由全屏闪耀参考帧
测出的一级光峰确定）内的背景扣除能量 E(x,y)。另取平场与全屏闪耀参考帧的
首/尾两次，记录参考漂移。

判读
----
对 E(x,y) 做二维高斯与二阶多项式拟合（都报 RMS），给出拟合中心、径向累积
能量曲线、包含 50%/90%/95% 可搬光的半径、x/y 边缘位置，并裁定有效受照
光瞳半径 R 及其不确定度，最后与候选 R=262 px @ (1050,712.5) 比较。

设备纪律
--------
``--wait-until-idle`` 先等设备空闲并拿 ``bench.lock``；排队场景须再加
``--post-acquire-delay-s 210``（避免两次 SLM open 间隔 <200 s）。
任何 ``-10002`` 都只做一次 Windows 侧枚举判定物理层，不反复 open。
"""

from __future__ import annotations

import argparse
import importlib.util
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
sys.path.insert(0, str(REPO_ROOT / "src"))

# 复用 S1b 脚本的通用工具，保持锁/设备/写盘约定一致
_spec = importlib.util.spec_from_file_location(
    "s1b",
    REPO_ROOT / "scripts" / "slm" / "hwverify_s1b_discriminators_20261209.py",
)
S1B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S1B)

from ao_shaping.tools.kernels.bench_kernels import (
    ramp_panel,
    tilt_shift_px,
)

# --------------------------------------------------------------------------- #
# 固定配置（不在运行中改变，保证跨批次可比）
# --------------------------------------------------------------------------- #
PANEL_H, PANEL_W = 1200, 1920
DARK_BASE_COUNTS = 15.0          # 暗场中值基线（221x221 窗，48841 px，2026-12-08 实测）
FULL_SCALE = 4095.0              # 12-bit
SATURATION_FRACTION = 0.95       # 3890 counts 以上视为过曝风险
SAT_LEVEL = FULL_SCALE * SATURATION_FRACTION

DISK_RADIUS_PANEL = 40.0
BLAZE_PERIOD = 32
DWELL_S = 0.5
FIRST_ORDER_HALF = 192            # 384x384 相机 px 固定一级窗

COARSE_STEP = 120.0
REFINE_STEP = 60.0
COARSE_X = (600.0, 1400.0)
COARSE_Y = (300.0, 1000.0)
REFINE_THRESHOLD_FRAC = 0.15     # 相对 (max-min) 的有效区阈值
ZERO_ORDER_MASK_R = 80.0         # 找一级峰时遮蔽平场零级的半径（相机 px）

FLAT_TARGET_PEAK = 2800.0
FLAT_OK_LO = 2000.0
FLAT_OK_HI = 3600.0
MAX_EXPOSURE_MS = 5.0

CANDIDATE_R_PANEL = 262.0
CANDIDATE_CENTER_PANEL = (1050.0, 712.5)

_iso = S1B._iso
_git_head = S1B._git_head
_write_json = S1B._write_json
_save_npy = S1B._save_npy
_as_float = S1B._as_float
_frame_stats = S1B._frame_stats
_peak_xy = S1B._peak_xy
_centroid_near = S1B._centroid_near
_box_mean = S1B._box_mean
_slm_readback = S1B._slm_readback


# --------------------------------------------------------------------------- #
# 设备锁 / 异常诊断
# --------------------------------------------------------------------------- #
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _release_lock(lock: Any, record: dict[str, Any]) -> None:
    acquired = record.get("acquired_utc")
    if acquired is not None:
        record["held_s"] = round(
            (
                datetime.now(timezone.utc) - datetime.fromisoformat(str(acquired))
            ).total_seconds(),
            3,
        )
    try:
        lock.release()
        record["released"] = True
    except Exception as exc:  # policy: 释放失败只记录
        record["released"] = False
        record["release_error"] = repr(exc)
    record["released_utc"] = _utc_now()


def _windows_enumeration() -> dict[str, Any]:
    """-10002 的判据：Windows 侧枚举，绝不靠反复 open 恢复。"""
    out: dict[str, Any] = {"commands": [], "pnp": "", "serial_ports": ""}
    commands = [
        "Get-PnpDevice -PresentOnly | Where-Object { $_.FriendlyName -match 'Santec|SLM|FTDI|USB Serial' } | Select-Object Status,FriendlyName,InstanceId | Format-Table -Auto | Out-String -Width 200",
        "Get-CimInstance Win32_SerialPort | Select-Object DeviceID,Name | Format-Table -Auto | Out-String -Width 200",
    ]
    for cmd in commands:
        out["commands"].append(cmd)
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                capture_output=True,
                text=True,
                timeout=30,
            )
            text = (res.stdout or "") + (res.stderr or "")
        except Exception as exc:  # policy: 枚举失败也要留证
            text = f"<enumeration failed: {exc!r}>"
        if "serial_ports" not in out or not out["pnp"]:
            out["pnp"] = text.strip()
        else:
            out["serial_ports"] = text.strip()
    out["physical_layer_suspected"] = (
        not out["pnp"].strip() and not out["serial_ports"].strip()
    )
    return out


def _device_unavailable(exc: Exception) -> dict[str, Any]:
    from ao_shaping.tools.kernels.device_mutex import classify_device_unavailable

    cls = classify_device_unavailable(str(exc))
    return {
        "error": repr(exc),
        "classification": {
            "code": getattr(cls, "code", None),
            "headline": getattr(cls, "headline", ""),
            "advice": getattr(cls, "advice", ""),
        }
        if cls is not None
        else None,
        "windows_enumeration": _windows_enumeration(),
        "action": "stop; do not retry open(); report to user for physical reset",
    }


# --------------------------------------------------------------------------- #
# 相位 / 采帧 / 窗口能量
# --------------------------------------------------------------------------- #
def build_disk_blaze(
    center_xy: tuple[float, float],
    radius: float = DISK_RADIUS_PANEL,
    period: int = BLAZE_PERIOD,
) -> np.ndarray:
    """圆盘内 2π 闪耀、圆外平坦；与 S2a ``build_disk_blaze`` 同一口径。"""
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
    cx, cy = float(center_xy[0]), float(center_xy[1])
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= float(radius) ** 2
    ramp = ramp_panel(period, axis=1, panel_shape=(PANEL_H, PANEL_W))
    return np.where(disk, ramp, 0.0)


def _display(slm: Any, phase: np.ndarray, enc_scale: int) -> None:
    gray = slm.create_phase_from_array(phase, max_grayscale=enc_scale)
    slm.display_data(gray, wait_time_s=0.0, memory_number=None)


def _grab_with_retake(
    cam: Any,
    slm: Any,
    phase: np.ndarray,
    enc_scale: int,
    exp_ms: float,
    max_retakes: int = 3,
) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    """显示相位、驻留、取帧；饱和则降曝光重取同一相位（不跳过该位置）。"""
    retakes: list[dict[str, Any]] = []
    cur_exp = float(exp_ms)
    for attempt in range(max_retakes + 1):
        _display(slm, phase, enc_scale)
        time.sleep(DWELL_S)
        frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
        st = _frame_stats(frame, FULL_SCALE)
        if st["saturated_px"] == 0:
            return frame, cur_exp, retakes
        retakes.append(
            {
                "attempt": attempt,
                "exposure_ms": cur_exp,
                "peak": st["peak"],
                "saturated_px": st["saturated_px"],
                "action": "reduce_exposure",
            }
        )
        if attempt == max_retakes:
            break
        cur_exp = float(cam.reset_exposure_time(max(0.02, cur_exp * 0.7)))
    raise RuntimeError(
        f"saturated_px>0 after {max_retakes} retakes (last={st['saturated_px']})"
    )


def _window_energy(
    frame: np.ndarray,
    cx: float,
    cy: float,
    half: int = FIRST_ORDER_HALF,
) -> dict[str, Any]:
    """固定一级窗内的背景扣除能量；基线取该帧中值（暗场中值 15 counts）。"""
    f = _as_float(frame)
    h, w = f.shape
    bg = float(np.median(f))
    x0, x1 = max(0, int(cx) - half), min(w, int(cx) + half)
    y0, y1 = max(0, int(cy) - half), min(h, int(cy) + half)
    sub = f[y0:y1, x0:x1]
    cen = _centroid_near(f, cx, cy, half=half, thr_frac=0.25)
    return {
        "E": float((sub - bg).sum()),
        "base": bg,
        "peak": float(sub.max()),
        "window": [x0, y0, x1, y1],
        "window_centroid_cam": [cen["x"], cen["y"]],
        "window_centroid_n_px": cen["n_px"],
        "window_saturated_px": int((sub >= SAT_LEVEL).sum()),
    }


def _first_order_peak(
    blaze_frame: np.ndarray, zero_peak: tuple[float, float]
) -> dict[str, Any]:
    """从全屏闪耀帧找一级峰：遮蔽零级核心后用 8x8 块和定位，再阈值质心细化。"""
    f = _as_float(blaze_frame)
    bg = float(np.median(f))
    d = f - bg
    h, w = d.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.where(
        (xx - zero_peak[0]) ** 2 + (yy - zero_peak[1]) ** 2 <= ZERO_ORDER_MASK_R**2,
        -np.inf,
        d,
    )
    bs = 8
    hh, ww = h // bs * bs, w // bs * bs
    blocks = d[:hh, :ww].reshape(h // bs, bs, w // bs, bs).sum(axis=(1, 3))
    iy, ix = np.unravel_index(int(np.argmax(blocks)), blocks.shape)
    px, py = float(ix * bs + bs / 2), float(iy * bs + bs / 2)
    cen = _centroid_near(f, px, py, half=80, thr_frac=0.25)
    if cen["n_px"] > 0:
        px, py = float(cen["x"]), float(cen["y"])
    shift = float(np.hypot(px - zero_peak[0], py - zero_peak[1]))
    return {
        "peak_cam": [px, py],
        "block_peak_cam": [float(ix * bs + bs / 2), float(iy * bs + bs / 2)],
        "shift_from_zero_cam": shift,
        "expected_shift_cam": tilt_shift_px(BLAZE_PERIOD),
        "base": bg,
        "peak_counts": float(f[int(round(py)), int(round(px))] - bg),
    }


def _grid_values(lo: float, hi: float, step: float) -> list[float]:
    vals = list(np.arange(lo, hi + 1e-9, step, dtype=np.float64))
    if not vals or abs(vals[-1] - hi) > 1e-9:
        vals.append(float(hi))
    return sorted(set(float(v) for v in vals))


def _coarse_grid() -> list[tuple[float, float]]:
    xs = _grid_values(*COARSE_X, COARSE_STEP)
    ys = _grid_values(*COARSE_Y, COARSE_STEP)
    return [(float(x), float(y)) for y in ys for x in xs]


def _refine_grid(records: list[dict[str, Any]]) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    energy = np.array([float(r["window_energy"]["E"]) for r in records])
    coords = np.array([r["center_panel"] for r in records], dtype=np.float64)
    if energy.size == 0:
        return [], {"reason": "no coarse records"}
    lo = float(energy.min())
    hi = float(energy.max())
    thr = lo + REFINE_THRESHOLD_FRAC * max(hi - lo, 1.0)
    eff = coords[energy >= thr]
    if eff.size == 0:
        eff = coords
    xmin, ymin = eff.min(axis=0)
    xmax, ymax = eff.max(axis=0)
    xs = _grid_values(
        max(COARSE_X[0], float(xmin) - REFINE_STEP),
        min(COARSE_X[1], float(xmax) + REFINE_STEP),
        REFINE_STEP,
    )
    ys = _grid_values(
        max(COARSE_Y[0], float(ymin) - REFINE_STEP),
        min(COARSE_Y[1], float(ymax) + REFINE_STEP),
        REFINE_STEP,
    )
    seen = {(float(c[0]), float(c[1])) for c in coords}
    grid = [
        (float(x), float(y))
        for y in ys
        for x in xs
        if (float(x), float(y)) not in seen
    ]
    meta = {
        "threshold_E": thr,
        "coarse_E_min": lo,
        "coarse_E_max": hi,
        "effective_box_panel": [float(xmin), float(ymin), float(xmax), float(ymax)],
        "refine_step_panel": REFINE_STEP,
        "refine_points": len(grid),
    }
    return grid, meta


def _tune_exposure(cam: Any, initial_ms: float) -> tuple[float, np.ndarray, dict[str, Any]]:
    cam.reset_exposure_time(float(initial_ms))
    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
    history: list[dict[str, Any]] = []
    exp_ms = float(initial_ms)
    for _ in range(12):
        st = _frame_stats(frame, FULL_SCALE)
        history.append({"exposure_ms": exp_ms, **st})
        if st["saturated_px"] == 0 and FLAT_OK_LO <= st["peak"] <= FLAT_OK_HI:
            break
        if st["peak"] <= 0:
            exp_ms = min(exp_ms * 4.0, MAX_EXPOSURE_MS)
        else:
            exp_ms = float(np.clip(exp_ms * FLAT_TARGET_PEAK / st["peak"], 0.02, MAX_EXPOSURE_MS))
        exp_ms = float(cam.reset_exposure_time(exp_ms))
        frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
    return exp_ms, frame, {"history": history, "final_exposure_ms": exp_ms}


# --------------------------------------------------------------------------- #
# 采集
# --------------------------------------------------------------------------- #
def _run(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    started = time.perf_counter()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "s2b_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-s2b/1",
        "started": _iso(),
        "git_head": _git_head(),
        "argv": sys.argv[1:],
        "method": {
            "disk_radius_panel": DISK_RADIUS_PANEL,
            "blaze_period": BLAZE_PERIOD,
            "expected_first_order_shift_cam": tilt_shift_px(BLAZE_PERIOD),
            "first_order_window_half_cam": FIRST_ORDER_HALF,
            "coarse_step_panel": COARSE_STEP,
            "coarse_range_x_panel": list(COARSE_X),
            "coarse_range_y_panel": list(COARSE_Y),
            "refine_step_panel": REFINE_STEP,
            "dark_base_counts": DARK_BASE_COUNTS,
        },
    }
    _write_json(out_root / "s2b_manifest.json", payload)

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
    payload["bench_lock"] = lock_record
    _write_json(out_root / "s2b_manifest.json", payload)

    if args.post_acquire_delay_s > 0:
        logger.info("持锁空等 {:.0f}s（避免 SLM open 间隔 <200s）", args.post_acquire_delay_s)
        time.sleep(float(args.post_acquire_delay_s))

    slm = None
    cam = None
    slm_closed = False
    cam_closed = False
    try:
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
            _write_json(out_root / "s2b_manifest.json", payload)
            logger.error("SLM 打开失败，按纪律停手（不重试 open）: {}", diag)
            raise RuntimeError("SLM open failed; stop per hardware discipline") from exc

        try:
            cam.reset_window(center=(0, 0), size=(0, 0))
        except Exception as exc:  # policy: 复位失败也记录真实窗口
            logger.warning("reset_window 失败: {}", exc)
        (win_w, win_h), (win_cx, win_cy) = cam.get_window()
        bin_h = int(cam.cam.BinningHorizontal.get())
        bin_v = int(cam.cam.BinningVertical.get())
        width_max = int(cam.cam.WidthMax.get())
        height_max = int(cam.cam.HeightMax.get())
        exp_range = [float(v) for v in cam.get_exposure_range()]
        scale = int(slm.encoding_max_grayscale())
        phys_2pi = int(getattr(slm, "_max_gray", -1) or -1)
        enc_scale = int(phys_2pi if phys_2pi > 0 else scale)
        payload["devices"] = {
            "camera": {
                "serial_number": str(cam.serial_number),
                "window": [int(win_w), int(win_h)],
                "window_centre": [int(win_cx), int(win_cy)],
                "binning": [bin_h, bin_v],
                "width_max": width_max,
                "height_max": height_max,
                "exposure_range_ms": exp_range,
                "bit_depth": 12,
                "full_scale": FULL_SCALE,
                "saturation_level": SAT_LEVEL,
            },
            "slm": {
                "slm_number": int(args.slm_number),
                "serial_number": str(getattr(slm, "serial_number", "")),
                "wavelength_nm": int(args.slm_wavelength),
                "video_mode": int(getattr(slm, "video_mode", -1)),
                "panel_res_wh": [int(v) for v in getattr(slm, "Panel_Res", (0, 0))],
                "encoding_max_grayscale": scale,
                "physical_2pi_grayscale": phys_2pi,
                "encoding_scale_used": enc_scale,
                "readback_after_open": _slm_readback(slm),
            },
        }
        _write_json(out_root / "s2b_manifest.json", payload)

        # 平场（全 0 相位）→ 调曝光；起始 0.1 ms
        _display(slm, np.zeros((PANEL_H, PANEL_W), dtype=np.float64), enc_scale)
        time.sleep(DWELL_S)
        exp_ms, flat_start, tune = _tune_exposure(cam, float(args.exposure_ms))
        payload["exposure"] = {
            "start_ms": float(args.exposure_ms),
            "final_ms": exp_ms,
            "tune": tune,
        }
        flat_peak = _peak_xy(flat_start)
        payload["references"] = {
            "flat_start": {
                "frame": "references/flat_start.npy",
                "peak_xy_cam": [flat_peak[0], flat_peak[1]],
                "peak": flat_peak[2],
                **_frame_stats(flat_start, FULL_SCALE),
            }
        }
        _save_npy(out_root / "references" / "flat_start.npy", flat_start.astype(np.uint16))
        _write_json(out_root / "s2b_manifest.json", payload)
        logger.info("曝光 {:.4f} ms; 平场峰 {} @ ({:.0f},{:.0f})", exp_ms, flat_peak[2], flat_peak[0], flat_peak[1])

        # 全屏闪耀参考 → 定一级窗
        blaze = ramp_panel(BLAZE_PERIOD, axis=1, panel_shape=(PANEL_H, PANEL_W))
        blaze_start, exp_ms, retakes_blz = _grab_with_retake(
            cam, slm, blaze, enc_scale, exp_ms
        )
        fo = _first_order_peak(blaze_start, (flat_peak[0], flat_peak[1]))
        first_win = (int(round(fo["peak_cam"][0])), int(round(fo["peak_cam"][1])))
        payload["references"]["blaze_start"] = {
            "frame": "references/blaze_start.npy",
            "exposure_ms": exp_ms,
            "retakes": retakes_blz,
            "first_order": fo,
            **_frame_stats(blaze_start, FULL_SCALE),
        }
        payload["first_order_window"] = {
            "cam_xy": list(first_win),
            "half": FIRST_ORDER_HALF,
            "size": [2 * FIRST_ORDER_HALF, 2 * FIRST_ORDER_HALF],
        }
        _save_npy(out_root / "references" / "blaze_start.npy", blaze_start.astype(np.uint16))
        _write_json(out_root / "s2b_manifest.json", payload)
        logger.info("一级窗中心 cam=({},{}) 位移 {:.1f}px", first_win[0], first_win[1], fo["shift_from_zero_cam"])

        # 粗扫 + 加密：每位置一帧
        coarse = _coarse_grid()
        payload["grid"] = {"coarse": coarse, "refine": [], "coarse_step": COARSE_STEP, "refine_step": REFINE_STEP}
        _write_json(out_root / "s2b_manifest.json", payload)
        records: list[dict[str, Any]] = []
        for stage, points in (("coarse", coarse),):
            for i, (cx, cy) in enumerate(points):
                phase = build_disk_blaze((cx, cy))
                frame, exp_ms, retakes = _grab_with_retake(
                    cam, slm, phase, enc_scale, exp_ms
                )
                rel = f"frames/{stage}/x{int(round(cx)):04d}_y{int(round(cy)):04d}.npy"
                _save_npy(out_root / rel, frame.astype(np.uint16))
                rec = {
                    "stage": stage,
                    "center_panel": [float(cx), float(cy)],
                    "frame": rel,
                    "exposure_ms": exp_ms,
                    "retakes": retakes,
                    "frame_stats": _frame_stats(frame, FULL_SCALE),
                    "window_energy": _window_energy(frame, *first_win),
                }
                records.append(rec)
                if (i + 1) % 10 == 0 or i + 1 == len(points):
                    payload["records"] = records
                    payload["grid"]["coarse_done"] = i + 1
                    _write_json(out_root / "s2b_manifest.json", payload)
                    logger.info("粗扫 {}/{} @ ({:.0f},{:.0f}) E={:.0f}", i + 1, len(points), cx, cy, rec["window_energy"]["E"])

        refine, refine_meta = _refine_grid(records)
        payload["grid"]["refine"] = refine
        payload["grid"]["refine_meta"] = refine_meta
        _write_json(out_root / "s2b_manifest.json", payload)
        logger.info("加密 {} 点, 有效区 {}", len(refine), refine_meta.get("effective_box_panel"))
        for i, (cx, cy) in enumerate(refine):
            phase = build_disk_blaze((cx, cy))
            frame, exp_ms, retakes = _grab_with_retake(cam, slm, phase, enc_scale, exp_ms)
            rel = f"frames/refine/x{int(round(cx)):04d}_y{int(round(cy)):04d}.npy"
            _save_npy(out_root / rel, frame.astype(np.uint16))
            rec = {
                "stage": "refine",
                "center_panel": [float(cx), float(cy)],
                "frame": rel,
                "exposure_ms": exp_ms,
                "retakes": retakes,
                "frame_stats": _frame_stats(frame, FULL_SCALE),
                "window_energy": _window_energy(frame, *first_win),
            }
            records.append(rec)
            if (i + 1) % 10 == 0 or i + 1 == len(refine):
                payload["records"] = records
                payload["grid"]["refine_done"] = i + 1
                _write_json(out_root / "s2b_manifest.json", payload)
                logger.info("加密 {}/{} @ ({:.0f},{:.0f}) E={:.0f}", i + 1, len(refine), cx, cy, rec["window_energy"]["E"])

        # 尾参考（漂移）
        blaze_end, exp_ms, retakes_blz_end = _grab_with_retake(cam, slm, blaze, enc_scale, exp_ms)
        fo_end = _first_order_peak(blaze_end, (flat_peak[0], flat_peak[1]))
        _display(slm, np.zeros((PANEL_H, PANEL_W), dtype=np.float64), enc_scale)
        time.sleep(DWELL_S)
        flat_end = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
        _save_npy(out_root / "references" / "blaze_end.npy", blaze_end.astype(np.uint16))
        _save_npy(out_root / "references" / "flat_end.npy", flat_end.astype(np.uint16))
        fp_end = _peak_xy(flat_end)
        payload["references"]["blaze_end"] = {
            "frame": "references/blaze_end.npy",
            "exposure_ms": exp_ms,
            "retakes": retakes_blz_end,
            "first_order": fo_end,
            **_frame_stats(blaze_end, FULL_SCALE),
        }
        payload["references"]["flat_end"] = {
            "frame": "references/flat_end.npy",
            "peak_xy_cam": [fp_end[0], fp_end[1]],
            "peak": fp_end[2],
            **_frame_stats(flat_end, FULL_SCALE),
        }
        payload["references"]["drift"] = {
            "flat_peak_shift_cam": [fp_end[0] - flat_peak[0], fp_end[1] - flat_peak[1]],
            "flat_total_ratio": _frame_stats(flat_end, FULL_SCALE)["total_bgsub"]
            / _frame_stats(flat_start, FULL_SCALE)["total_bgsub"],
            "first_order_peak_shift_cam": [
                fo_end["peak_cam"][0] - fo["peak_cam"][0],
                fo_end["peak_cam"][1] - fo["peak_cam"][1],
            ],
            "first_order_energy_window_ratio": _window_energy(blaze_end, *first_win)["E"]
            / max(_window_energy(blaze_start, *first_win)["E"], 1.0),
        }
        payload["records"] = records
        payload["exposure"]["final_ms"] = exp_ms
        payload["saturation"] = {
            "max_saturated_px_any_frame": max(
                int(r["frame_stats"]["saturated_px"]) for r in records
            ),
            "retake_frames": sum(1 for r in records if r["retakes"]),
        }
        _write_json(out_root / "s2b_manifest.json", payload)

        summary = analyze(out_root, payload)
        payload["analysis"] = summary
        payload["finished"] = _iso()
        payload["elapsed_s"] = round(time.perf_counter() - started, 3)
        _write_json(out_root / "s2b_manifest.json", payload)
        logger.info("裁定: {}", json.dumps(summary["verdict"], ensure_ascii=False))
    finally:
        if slm is not None and not slm_closed:
            try:
                slm.close()
                slm_closed = True
                logger.info("SLM 已关闭")
            except Exception as exc:
                logger.warning("SLM 关闭失败: {}", exc)
        if cam is not None and not cam_closed:
            try:
                cam.close()
                cam_closed = True
                logger.info("相机已关闭")
            except Exception as exc:
                logger.warning("相机关闭失败: {}", exc)
        _release_lock(lock, lock_record)
        lock_record["slm_released"] = slm_closed
        lock_record["camera_released"] = cam_closed
        _write_json(out_root / "device_release.json", lock_record)
        payload["bench_lock"] = lock_record
        payload.setdefault("finished", _iso())
        payload.setdefault("elapsed_s", round(time.perf_counter() - started, 3))
        _write_json(out_root / "s2b_manifest.json", payload)
    return 0


# --------------------------------------------------------------------------- #
# 二维拟合与裁定（离线可重算）
# --------------------------------------------------------------------------- #
def _gaussian2d(
    xy: tuple[np.ndarray, np.ndarray],
    amp: float,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    off: float,
) -> np.ndarray:
    x, y = xy
    return off + amp * np.exp(
        -0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2)
    )


def _poly2(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.ones_like(x), x, y, x * x, x * y, y * y]
    )


def _edge_crossings(axis_vals: np.ndarray, vals: np.ndarray, level: float) -> tuple[float, float]:
    """沿一条截线找首次上穿/下穿 level 的位置（线性插值）。"""
    above = vals >= level
    if not above.any():
        return float("nan"), float("nan")
    i0 = int(np.argmax(above))
    lo = float("nan")
    if 0 < i0:
        v0, v1 = vals[i0 - 1], vals[i0]
        if v1 != v0:
            lo = float(axis_vals[i0 - 1] + (level - v0) / (v1 - v0) * (axis_vals[i0] - axis_vals[i0 - 1]))
    i1 = i0
    while i1 + 1 < vals.size and above[i1 + 1]:
        i1 += 1
    hi = float("nan")
    if i1 + 1 < vals.size:
        v0, v1 = vals[i1], vals[i1 + 1]
        if v1 != v0:
            hi = float(axis_vals[i1] + (level - v1) / (v0 - v1) * (axis_vals[i1 + 1] - axis_vals[i1]))
    return lo, hi


def analyze(out_root: Path, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """从已存帧重算能量、拟合二维照度并裁定 R；不依赖任何硬件。"""
    from scipy.optimize import curve_fit

    if manifest is None:
        manifest = json.loads((out_root / "s2b_manifest.json").read_text(encoding="utf-8"))
    win = manifest["first_order_window"]
    wcx, wcy = float(win["cam_xy"][0]), float(win["cam_xy"][1])
    half = int(win["half"])
    records = manifest["records"]

    pts: list[tuple[float, float, float]] = []
    recalc: list[dict[str, Any]] = []
    for rec in records:
        frame = np.load(out_root / rec["frame"])
        we = _window_energy(frame, wcx, wcy, half)
        cx, cy = map(float, rec["center_panel"])
        pts.append((cx, cy, float(we["E"])))
        recalc.append(
            {
                "center_panel": [cx, cy],
                "E_stored": float(rec["window_energy"]["E"]),
                "E_recomputed": float(we["E"]),
                "stage": rec.get("stage"),
            }
        )
    arr = np.asarray(pts, dtype=np.float64)
    x, y, e = arr[:, 0], arr[:, 1], arr[:, 2]

    # 帧内已按中值（暗场 15 counts）扣基线；扫描区内仍是连续照度，
    # 不能再扣一个"远端底"——那会把真实照度当作背景。故 floor=0。
    cx0, cy0 = float(np.average(x, weights=np.clip(e, 0, None))), float(
        np.average(y, weights=np.clip(e, 0, None))
    )
    floor = 0.0
    efit = np.maximum(e - floor, 0.0)

    # 二维高斯
    p0 = [max(float(efit.max()), 1.0), cx0, cy0, 250.0, 250.0, 0.0]
    bounds = (
        [0.0, x.min(), y.min(), 10.0, 10.0, -np.inf],
        [np.inf, x.max(), y.max(), 1000.0, 1000.0, np.inf],
    )
    try:
        popt, pcov = curve_fit(
            _gaussian2d, (x, y), efit, p0=p0, bounds=bounds, maxfev=20000
        )
        pred = _gaussian2d((x, y), *popt)
        gauss = {
            "amplitude": float(popt[0]),
            "center_panel": [float(popt[1]), float(popt[2])],
            "sigma_x_panel": float(popt[3]),
            "sigma_y_panel": float(popt[4]),
            "offset": float(popt[5]),
            "rms_residual": float(np.sqrt(np.mean((efit - pred) ** 2))),
            "rms_fraction_of_peak": float(np.sqrt(np.mean((efit - pred) ** 2)) / max(float(efit.max()), 1.0)),
            "center_std_from_cov_panel": [
                float(np.sqrt(max(pcov[1, 1], 0.0))),
                float(np.sqrt(max(pcov[2, 2], 0.0))),
            ],
        }
    except Exception as exc:  # policy: 拟合失败留证，不假装成功
        gauss = {"fit_failed": repr(exc)}

    # 二阶多项式
    A = _poly2(x, y)
    coef, *_ = np.linalg.lstsq(A, efit, rcond=None)
    pred_p = A @ coef
    a, b, c, d, ee, f = [float(v) for v in coef]
    M = np.array([[2 * d, ee], [ee, 2 * f]])
    center_p = None
    try:
        center_p = [float(v) for v in np.linalg.solve(M, np.array([-b, -c]))]
    except np.linalg.LinAlgError:
        pass
    poly = {
        "coefficients_1_x_y_x2_xy_y2": [a, b, c, d, ee, f],
        "center_panel": center_p,
        "rms_residual": float(np.sqrt(np.mean((efit - pred_p) ** 2))),
        "rms_fraction_of_peak": float(np.sqrt(np.mean((efit - pred_p) ** 2)) / max(float(efit.max()), 1.0)),
    }

    fit_center = (
        list(map(float, gauss["center_panel"]))
        if "center_panel" in gauss
        else (center_p if center_p else [cx0, cy0])
    )
    cfx, cfy = float(fit_center[0]), float(fit_center[1])

    # 径向累积曲线（bin = REFINE_STEP）
    rad = np.hypot(x - cfx, y - cfy)
    edges = np.arange(0.0, float(rad.max()) + REFINE_STEP, REFINE_STEP)
    radii, cum, bin_sum, bin_n = [], [], [], []
    running = 0.0
    total = float(efit.sum())
    for i in range(len(edges) - 1):
        m = (rad >= edges[i]) & (rad < edges[i + 1])
        s = float(efit[m].sum())
        running += s
        radii.append(float((edges[i] + edges[i + 1]) / 2.0))
        bin_sum.append(s)
        bin_n.append(int(m.sum()))
        cum.append(running / total if total > 0 else 0.0)

    def radius_at(frac: float) -> float:
        c = np.asarray(cum)
        rr = np.asarray(radii)
        idx = np.where(c >= frac)[0]
        if idx.size == 0:
            return float("nan")
        i = int(idx[0])
        if i == 0:
            return float(rr[0])
        c0, c1 = c[i - 1], c[i]
        if c1 == c0:
            return float(rr[i])
        return float(rr[i - 1] + (frac - c0) / (c1 - c0) * (rr[i] - rr[i - 1]))

    r50, r90, r95 = radius_at(0.50), radius_at(0.90), radius_at(0.95)

    # x/y 边缘：用多项式横/纵截线在中心处的 10% 峰值高度
    xs = np.sort(np.unique(x))
    ys = np.sort(np.unique(y))
    x_row = _poly2(xs, np.full_like(xs, cfy)) @ coef
    y_col = _poly2(np.full_like(ys, cfx), ys) @ coef
    # 门限取各截线自身动态范围的 10%（照度有非零基底，不能用绝对 10% 峰值）
    x_level = float(x_row.min() + 0.10 * (x_row.max() - x_row.min()))
    y_level = float(y_col.min() + 0.10 * (y_col.max() - y_col.min()))
    xlo, xhi = _edge_crossings(xs, x_row, x_level)
    ylo, yhi = _edge_crossings(ys, y_col, y_level)
    # 扫描窗内未出现下穿时记为 None（受照区延伸到扫描边界之外），不要写 NaN
    xlo = None if not np.isfinite(xlo) else xlo
    ylo = None if not np.isfinite(ylo) else ylo
    xhi = None if not np.isfinite(xhi) else xhi
    yhi = None if not np.isfinite(yhi) else yhi

    r_eff = r95
    r_unc = REFINE_STEP
    center_unc = REFINE_STEP
    cand_center = CANDIDATE_CENTER_PANEL
    estimators: dict[str, list[float]] = {
        "gaussian": [cfx, cfy],
        "weighted_centroid": [cx0, cy0],
    }
    if center_p is not None:
        estimators["poly2"] = [float(center_p[0]), float(center_p[1])]
    dists = {
        k: float(np.hypot(v[0] - cand_center[0], v[1] - cand_center[1]))
        for k, v in estimators.items()
    }
    center_ok = any(d <= max(2.0 * center_unc, 80.0) for d in dists.values())
    center_bad = all(d > max(4.0 * center_unc, 160.0) for d in dists.values())
    center_relation = (
        "consistent" if center_ok else ("inconsistent" if center_bad else "undecidable")
    )
    radius_diff = abs(CANDIDATE_R_PANEL - r_eff) if np.isfinite(r_eff) else float("inf")
    radius_ok = radius_diff <= max(2.0 * r_unc, 80.0)
    radius_relation = (
        "consistent"
        if radius_ok
        else ("inconsistent" if radius_diff > max(4.0 * r_unc, 160.0) else "undecidable")
    )
    if "inconsistent" in (center_relation, radius_relation):
        relation = "inconsistent"
    elif center_relation == radius_relation == "consistent":
        relation = "consistent"
    else:
        relation = "undecidable"

    verdict = {
        "R_effective_panel": r_eff,
        "R_uncertainty_panel": r_unc,
        "R_definition": (
            "radius enclosing 95% of dark-base-subtracted movable-light signal; "
            "a lower bound if illumination extends beyond the scanned grid"
        ),
        "center_panel": [cfx, cfy],
        "center_uncertainty_panel": center_unc,
        "center_estimators_panel": estimators,
        "candidate": {"R_panel": CANDIDATE_R_PANEL, "center_panel": list(cand_center)},
        "candidate_center_distance_panel": dists.get("gaussian", float("nan")),
        "candidate_center_distance_by_estimator_panel": dists,
        "center_relation": center_relation,
        "radius_relation": radius_relation,
        "relation_to_candidate": relation,
        "note": (
            "候选 262 px 是离焦拟合的有效参数；二维一级光扫描给出的 r95 远大于 262 px，"
            "故半径不相容；中心由多种估计量给出，存在拟合间分歧。"
            if relation == "inconsistent"
            else "二维照度图与候选中心/半径在不确定度内相容。"
        ),
    }

    summary = {
        "n_points": len(pts),
        "energy_floor_counts": floor,
        "energy_recomputed_max_abs_diff": max(
            (abs(r["E_stored"] - r["E_recomputed"]) for r in recalc), default=0.0
        ),
        "records_energy": recalc,
        "gaussian_fit": gauss,
        "poly2_fit": poly,
        "fit_center_panel": [cfx, cfy],
        "radial_cumulative": {
            "bin_width_panel": REFINE_STEP,
            "radius_mid_panel": radii,
            "bin_energy": bin_sum,
            "bin_points": bin_n,
            "cumulative_fraction": cum,
        },
        "fraction_radii_panel": {"r50": r50, "r90": r90, "r95": r95},
        "edge_positions_panel": {
            "x_low": xlo,
            "x_high": xhi,
            "y_low": ylo,
            "y_high": yhi,
            "level_definition": "10% of each cross-section's own dynamic range (min + 0.1*(max-min))",
            "x_level_counts": x_level,
            "y_level_counts": y_level,
        },
        "verdict": verdict,
    }
    _write_json(out_root / "illumination_map.json", summary)
    _plot(out_root, summary, x, y, efit)
    return summary


def _plot(out_root: Path, s: dict[str, Any], x: np.ndarray, y: np.ndarray, e: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    sc = ax.scatter(x, y, c=e, s=18, cmap="inferno")
    fig.colorbar(sc, ax=ax, label="E (counts, base-subtracted)")
    cfx, cfy = s["fit_center_panel"]
    ax.plot(cfx, cfy, "c+", ms=12, mew=2, label="fitted center")
    ax.plot(CANDIDATE_CENTER_PANEL[0], CANDIDATE_CENTER_PANEL[1], "gx", ms=10, mew=2, label="candidate")
    r95 = s["fraction_radii_panel"]["r95"]
    if np.isfinite(r95):
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(cfx + r95 * np.cos(t), cfy + r95 * np.sin(t), "c--", lw=1, label="r95")
    ax.set_xlim(COARSE_X[0], COARSE_X[1])
    ax.set_ylim(COARSE_Y[1], COARSE_Y[0])
    ax.set_xlabel("panel x (px)")
    ax.set_ylabel("panel y (px)")
    ax.set_title("2D illumination map (first-order energy)")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    rc = s["radial_cumulative"]
    ax.plot(rc["radius_mid_panel"], rc["cumulative_fraction"], "o-", ms=3)
    for frac, key in ((0.5, "r50"), (0.9, "r90"), (0.95, "r95")):
        rv = s["fraction_radii_panel"][key]
        if np.isfinite(rv):
            ax.axvline(rv, ls="--", lw=1, label=f"{key}={rv:.0f} px")
    ax.axvline(CANDIDATE_R_PANEL, color="g", ls=":", lw=1, label=f"candidate {CANDIDATE_R_PANEL:.0f} px")
    ax.set_xlabel("radius from fitted center (panel px)")
    ax.set_ylabel("cumulative fraction")
    ax.set_ylim(0, 1.05)
    ax.set_title("Radial cumulative movable-light energy")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "illumination_map.png", dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="真正开设备采集（默认只 dry-run）")
    p.add_argument("--analyze-only", action="store_true", help="只从已有帧重算拟合，不开设备")
    p.add_argument("--out", default="data/capture/hwverify_s2b_20261210")
    p.add_argument("--wait-until-idle", type=float, default=0.0, help="等设备空闲秒数")
    p.add_argument("--post-acquire-delay-s", type=float, default=0.0)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--slm-wavelength", type=int, default=1064)
    p.add_argument("--exposure-ms", type=float, default=0.1, help="起始曝光（ms）")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    if args.analyze_only:
        root = Path(args.out)
        s = analyze(root)
        manifest_path = root / "s2b_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["analysis"] = {
                "artifact": "illumination_map.json",
                "verdict": s["verdict"],
            }
            manifest.setdefault("finished", _iso())
            started_s = manifest.get("started")
            if manifest.get("elapsed_s") is None and started_s:
                manifest["elapsed_s"] = round(
                    (
                        datetime.now(timezone.utc) - datetime.fromisoformat(str(started_s))
                    ).total_seconds(),
                    3,
                )
            _write_json(manifest_path, manifest)
        print(json.dumps(s["verdict"], ensure_ascii=False, indent=2))
        return 0
    if not args.execute:
        coarse = _coarse_grid()
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "out": args.out,
                    "coarse_points": len(coarse),
                    "coarse_x": _grid_values(*COARSE_X, COARSE_STEP),
                    "coarse_y": _grid_values(*COARSE_Y, COARSE_STEP),
                    "refine_step_panel": REFINE_STEP,
                    "first_order_window_half_cam": FIRST_ORDER_HALF,
                    "note": "no device opened; pass --execute to run",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
