"""动态闭环整形 Stage 0+1 联合硬件采集脚本（单会话：健康自检 + 光瞳裁决 + 离轴一阶与硬件ROI标定）。

遵循 docs/dev/hardware_discipline.md 与
report/beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md：
- 默认 ``--dry-run`` 不导入任何硬件驱动、不取设备锁、不触碰设备；
- ``--execute`` 在单次 ``DeviceLock.default("bench")`` 与单次 ``cam.open()/slm.open()`` 会话内完成：
  1. Stage 0：大恒相机身份与 50 帧流稳态检查 + Santec SLM ``require_drive_board()`` 与身份核验（失败即停不重试）；
  2. Stage 1A：调整后光路平场曝光收敛（双帧同入 [2000, 3400] 且零饱和）+ 零级锚点 + 4 档线性度检查；
  3. Stage 1B：双轴 2 遍半平面刀口扫描（同时输出冻结 E64、扩展 E128 与无模型经验 R_w）+ 同心圆闪耀光阑径向交叉标定；
  4. Stage 1C：光瞳门控四向×三周期离轴一阶 2×2 载波矩阵标定 + 512×512 硬件 ROI 帧率与无饱和曝光窗实测，结束恢复全幅。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PANEL_H, PANEL_W = 1200, 1920
FULL_W, FULL_H = 2592, 1944
ENCODING_SCALE = 993
FULL_SCALE = 4095
SAT_LEVEL = int(0.95 * FULL_SCALE)  # 3890
OK_LO, OK_HI = 2000, 3400
CORE_R = 40
DWELL_S = 0.25
SWEEP_X_STAGE1 = (450.0, 1350.0, 25.0)
SWEEP_Y_STAGE1 = (200.0, 1050.0, 25.0)
DISC_RADII_PX = (60, 100, 140, 180, 220, 260, 300, 350, 420, 520)
CARRIER_PERIODS_PX = (16, 24, 32)
CHECK_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
ROI_SIZE = (512, 512)


def _iso_utc() -> str:
    return datetime.now(UTC).isoformat()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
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


def build_blazed_grating(
    axis: str, period_px: float, sign: int = 1
) -> np.ndarray:
    """构造全面板线性闪耀光栅相位（弧度 [0, 2π)）。"""
    if axis == "x":
        coord = np.arange(PANEL_W, dtype=np.float32)[None, :]
        ramp = (sign * 2.0 * np.pi * coord / float(period_px)) % (2.0 * np.pi)
        return np.broadcast_to(ramp, (PANEL_H, PANEL_W)).copy()
    if axis == "y":
        coord = np.arange(PANEL_H, dtype=np.float32)[:, None]
        ramp = (sign * 2.0 * np.pi * coord / float(period_px)) % (2.0 * np.pi)
        return np.broadcast_to(ramp, (PANEL_H, PANEL_W)).copy()
    raise ValueError(f"Unsupported axis: {axis}")


def build_halfplane_blazed(axis: str, edge: float, period_px: float = 32.0) -> np.ndarray:
    """半平面闪耀光栅：coord < edge 为 0，coord >= edge 为线性闪耀。"""
    phase = build_blazed_grating(axis, period_px, sign=1)
    if axis == "x":
        mask = np.arange(PANEL_W, dtype=np.float32)[None, :] >= float(edge)
    else:
        mask = np.arange(PANEL_H, dtype=np.float32)[:, None] >= float(edge)
    return np.where(mask, phase, np.float32(0.0))


def build_disc_blazed(
    cx: float, cy: float, radius: float, axis: str = "x", period_px: float = 32.0, sign: int = 1
) -> np.ndarray:
    """圆形光瞳门控闪耀光栅：圆内为闪耀光栅，圆外归零。"""
    yy, xx = np.ogrid[:PANEL_H, :PANEL_W]
    mask = (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2 <= float(radius) ** 2
    phase = build_blazed_grating(axis, period_px, sign=sign)
    return np.where(mask, phase, np.float32(0.0))


def _bg_median(frame: np.ndarray) -> tuple[float, float]:
    border = np.concatenate(
        [
            frame[:64, :].ravel(),
            frame[-64:, :].ravel(),
            frame[:, :64].ravel(),
            frame[:, -64:].ravel(),
        ]
    ).astype(np.float64)
    med = float(np.median(border))
    mad = float(np.median(np.abs(border - med)))
    return med, float(1.4826 * mad)


def _window_energy(frame: np.ndarray, cx: float, cy: float, half: int) -> float:
    bg, _ = _bg_median(frame)
    h, w = frame.shape
    x0, x1 = max(0, int(round(cx)) - half), min(w, int(round(cx)) + half + 1)
    y0, y1 = max(0, int(round(cy)) - half), min(h, int(round(cy)) + half + 1)
    patch = np.maximum(frame[y0:y1, x0:x1].astype(np.float64) - bg, 0.0)
    return float(patch.sum())


def _core_stats(frame: np.ndarray, x: int, y: int, radius: int = CORE_R) -> dict[str, float]:
    bg, sigma = _bg_median(frame)
    h, w = frame.shape
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    patch = frame[y0:y1, x0:x1].astype(np.float64)
    excess = np.maximum(patch - bg, 0.0)
    total_excess = float(np.maximum(frame.astype(np.float64) - bg, 0.0).sum())
    core_excess = float(excess[mask].sum())
    row = np.maximum(frame[y, :].astype(np.float64) - bg, 0.0)
    col = np.maximum(frame[:, x].astype(np.float64) - bg, 0.0)

    def _fwhm(prof: np.ndarray, idx: int) -> float:
        half_max = 0.5 * float(prof[idx])
        if half_max <= 0:
            return 0.0
        left = idx
        while left > 0 and prof[left] >= half_max:
            left -= 1
        right = idx
        while right < prof.size - 1 and prof[right] >= half_max:
            right += 1
        return float(max(1, right - left))

    return {
        "bg_median": bg,
        "bg_sigma": sigma,
        "peak": float(frame[y, x]),
        "core_excess": core_excess,
        "total_excess": total_excess,
        "core_fraction": core_excess / total_excess if total_excess > 0 else 0.0,
        "fwhm_x_px": _fwhm(row, x),
        "fwhm_y_px": _fwhm(col, y),
    }


def _find_first_order_peak(
    frame: np.ndarray, zero_xy: tuple[float, float], exclude_r: float = 80.0
) -> dict[str, float]:
    """在排除零级圆盘后定位最强一级衍射峰及其局部质心。"""
    bg, _ = _bg_median(frame)
    work = np.maximum(frame.astype(np.float64) - bg, 0.0)
    h, w = work.shape
    yy, xx = np.ogrid[:h, :w]
    zx, zy = float(zero_xy[0]), float(zero_xy[1])
    work[(xx - zx) ** 2 + (yy - zy) ** 2 <= exclude_r**2] = 0.0
    py, px = np.unravel_index(int(np.argmax(work)), work.shape)
    peak_val = float(work[py, px])
    # 在峰值周围 ±20px 用 >30% 峰值像素求亚像素质心
    x0, x1 = max(0, px - 20), min(w, px + 21)
    y0, y1 = max(0, py - 20), min(h, py + 21)
    sub = work[y0:y1, x0:x1]
    thr = 0.3 * peak_val
    m = sub >= thr
    if np.any(m):
        ys, xs = np.mgrid[y0:y1, x0:x1]
        wsum = float(sub[m].sum())
        cx = float((xs[m] * sub[m]).sum() / wsum)
        cy = float((ys[m] * sub[m]).sum() / wsum)
    else:
        cx, cy = float(px), float(py)
    dx, dy = cx - zx, cy - zy
    return {
        "peak_x": float(px),
        "peak_y": float(py),
        "centroid_x": cx,
        "centroid_y": cy,
        "dx_px": dx,
        "dy_px": dy,
        "shift_px": float(np.hypot(dx, dy)),
        "peak_excess": peak_val,
        "E64": _window_energy(frame, cx, cy, 64),
        "E128": _window_energy(frame, cx, cy, 128),
    }


def _empirical_knife_metrics(xs: np.ndarray, energies: np.ndarray) -> dict[str, float | None]:
    e_lo, e_hi = float(np.min(energies)), float(np.max(energies))
    rng = e_hi - e_lo
    if rng <= 0:
        return {"x90": None, "x50": None, "x10": None, "cx_emp": None, "R_w": None, "R_16_84": None}

    def _cross(level: float) -> float | None:
        for i in range(len(xs) - 1):
            y0, y1 = float(energies[i]), float(energies[i + 1])
            if (y0 >= level >= y1) or (y0 <= level <= y1):
                if abs(y1 - y0) < 1e-12:
                    return float(xs[i])
                frac = (level - y0) / (y1 - y0)
                return float(xs[i] + frac * (xs[i + 1] - xs[i]))
        return None

    x90 = _cross(e_lo + 0.90 * rng)
    x84 = _cross(e_lo + 0.84 * rng)
    x50 = _cross(e_lo + 0.50 * rng)
    x16 = _cross(e_lo + 0.16 * rng)
    x10 = _cross(e_lo + 0.10 * rng)
    r_w = (x10 - x90) / 1.4 if (x10 is not None and x90 is not None) else None
    r_16_84 = 0.5 * abs(x16 - x84) if (x16 is not None and x84 is not None) else None
    cx_emp = 0.5 * (x90 + x10) if (x10 is not None and x90 is not None) else x50
    return {
        "x90": x90,
        "x84": x84,
        "x50": x50,
        "x16": x16,
        "x10": x10,
        "cx_emp": cx_emp,
        "R_w": r_w,
        "R_16_84": r_16_84,
    }


def fit_carrier_jacobian(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """用四向×三周期实测一级位移拟合 2×2 载波映射矩阵 [dx_ccd, dy_ccd]^T = J @ [fx, fy]^T。"""
    f_mat = np.array([[r["fx_cyc_per_px"], r["fy_cyc_per_px"]] for r in rows], dtype=np.float64)
    d_mat = np.array([[r["dx_px"], r["dy_px"]] for r in rows], dtype=np.float64)
    # 最小二乘解 F @ J^T = D
    jt, *_ = np.linalg.lstsq(f_mat, d_mat, rcond=None)
    jac = jt.T  # shape (2, 2)
    pred = f_mat @ jt
    err = np.linalg.norm(d_mat - pred, axis=1)
    return {
        "jacobian_ccd_px_per_cyc_per_slm_px": jac.tolist(),
        "max_residual_px": float(np.max(err)),
        "mean_residual_px": float(np.mean(err)),
        "rms_residual_px": float(np.sqrt(np.mean(err**2))),
        "n_points": len(rows),
    }


def _disc_gate(
    disc_rows: list[dict[str, Any]], emp_radii: dict[str, float]
) -> tuple[float | None, float | None, float | None, float]:
    e_disc = np.array([row["E128_first_order"] for row in disc_rows], dtype=np.float64)
    r_disc = np.array([row["radius_px"] for row in disc_rows], dtype=np.float64)
    e_max = float(np.max(e_disc)) if e_disc.size else 1.0
    frac_disc = e_disc / max(e_max, 1e-9)

    def _interp_r(target_frac: float) -> float | None:
        for i in range(len(r_disc) - 1):
            if frac_disc[i] <= target_frac <= frac_disc[i + 1]:
                df = frac_disc[i + 1] - frac_disc[i]
                return float(r_disc[i] + (target_frac - frac_disc[i]) / max(df, 1e-9) * (r_disc[i + 1] - r_disc[i]))
        return None

    disc_r50 = _interp_r(0.50)
    disc_r80 = _interp_r(0.80)
    disc_r90 = _interp_r(0.90)
    # 优先取 r90，无交点时沿用采集阶段的刀口半径回退规则。
    r_work = float(disc_r90) if disc_r90 is not None else float(1.35 * np.mean(list(emp_radii.values())))
    r_work = float(np.clip(r_work, 150.0, 420.0))
    return disc_r50, disc_r80, disc_r90, r_work


def _display_phase(slm: Any, phase_rad: np.ndarray) -> None:
    gray = np.round((np.mod(phase_rad, 2.0 * np.pi) / (2.0 * np.pi)) * ENCODING_SCALE)
    gray_u16 = np.clip(gray, 0, ENCODING_SCALE).astype(np.uint16)
    slm.display_data(gray_u16, wait_time_s=0.0)


def _read_slm_temperature(slm: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr in ("get_temperatures", "get_temperature", "read_temperature", "get_status"):
        fn = getattr(slm, attr, None)
        if callable(fn):
            try:
                out[attr] = _jsonable(fn())
            except Exception as exc:
                out[attr] = f"err: {exc!r}"
    return out


def _read_frame_safe(cam: Any) -> np.ndarray:
    frame = cam.get_numpy_image(n_sample=1, skip_first=True)
    return np.asarray(frame, dtype=np.uint16)


def _set_exposure_checked(cam: Any, ms: float) -> float:
    actual = float(cam.reset_exposure_time(float(ms)))
    readback = float(cam.get_exposure_time_ms())
    if abs(readback - ms) > max(0.002, 0.05 * ms):
        raise RuntimeError(f"曝光读回偏差过大: req={ms:.4f}ms, actual={actual:.4f}ms, readback={readback:.4f}ms")
    return readback


def _run_dry_run(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 纯离线验证几何构造与载波 Jacobian 拟合
    flat = np.zeros((PANEL_H, PANEL_W), dtype=np.float32)
    g_x = build_blazed_grating("x", 32.0, sign=1)
    g_d = build_disc_blazed(886.0, 633.0, 185.0, "x", 32.0, sign=1)
    synth_rows = []
    # 模拟 90° 轴交换与 7500 px/(cyc/px) 尺度
    j_true = np.array([[0.0, 7500.0], [-7500.0, 0.0]])
    for p in CARRIER_PERIODS_PX:
        for ax, sgn in (("x", 1), ("x", -1), ("y", 1), ("y", -1)):
            fx = sgn / float(p) if ax == "x" else 0.0
            fy = sgn / float(p) if ax == "y" else 0.0
            dx, dy = j_true @ np.array([fx, fy])
            synth_rows.append({"fx_cyc_per_px": fx, "fy_cyc_per_px": fy, "dx_px": float(dx), "dy_px": float(dy)})
    j_fit = fit_carrier_jacobian(synth_rows)
    payload = {
        "mode": "dry-run",
        "device_touched": False,
        "utc": _iso_utc(),
        "panel_shape": [PANEL_H, PANEL_W],
        "flat_max": float(flat.max()),
        "grating_range_rad": [float(g_x.min()), float(g_x.max())],
        "disc_nonzero_fraction": float(np.count_nonzero(g_d) / g_d.size),
        "sweep_x_count": len(np.arange(SWEEP_X_STAGE1[0], SWEEP_X_STAGE1[1] + 0.5, SWEEP_X_STAGE1[2])),
        "sweep_y_count": len(np.arange(SWEEP_Y_STAGE1[0], SWEEP_Y_STAGE1[1] + 0.5, SWEEP_Y_STAGE1[2])),
        "disc_radii_px": list(DISC_RADII_PX),
        "carrier_periods_px": list(CARRIER_PERIODS_PX),
        "roi_size": list(ROI_SIZE),
        "jacobian_self_test": j_fit,
        "status": "DRY_RUN_OK",
    }
    _atomic_json(out_dir / "dry_run_record.json", payload)
    logger.info("dry-run 自检通过: jacobian_rms={:.3e}px, out={}", j_fit["rms_residual_px"], out_dir)
    return 0


def _run_execute(args: argparse.Namespace, out_dir: Path) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, find_device_using_processes
    from scripts.slm import hwverify_halfplane_20261214 as hp

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "mode": "execute",
        "utc_start": _iso_utc(),
        "args": vars(args),
        "events": [],
        "errors": [],
        "stopped_on_minus_10002": False,
        "stopped_on_drive_board": False,
        "stage0": {},
        "stage1a_flat": {},
        "stage1b_pupil": {},
        "stage1c_carrier_roi": {},
        "verdict": "INCOMPLETE",
    }
    release: dict[str, Any] = {
        "slm_opened": False,
        "slm_zeroed": False,
        "slm_closed": False,
        "camera_opened": False,
        "camera_fullframe_restored": True,
        "camera_closed": False,
        "lock_acquired": False,
        "lock_released": False,
    }

    def log_event(name: str, extra: dict[str, Any] | None = None) -> None:
        item: dict[str, Any] = {"utc": _iso_utc(), "event": name}
        if extra:
            item.update(extra)
        record["events"].append(item)
        _atomic_json(out_dir / "record.json", record)

    def _safe_cleanup(name: str, fn: Any, flag_key: str) -> None:
        try:
            fn()
        except Exception as exc:
            record["errors"].append(f"{name}: {exc!r}")
            if "-10002" in repr(exc):
                record["stopped_on_minus_10002"] = True
            log_event(f"{name}_failed", {"error": repr(exc)})
        else:
            release[flag_key] = True
            log_event(name)

    def _occupiers() -> list[int]:
        return [
            p.pid
            for p in find_device_using_processes(exclude_pids=(os.getpid(), os.getppid()))
        ]

    flat = np.zeros((PANEL_H, PANEL_W), dtype=np.float32)
    lock = DeviceLock.default("bench")
    cam: Any = None
    slm: Any = None
    roi_changed = False

    try:
        record["occupiers_before"] = _occupiers()
        log_event("queue_start")
        t_wait0 = time.monotonic()
        if not lock.acquire(timeout=args.wait_until_idle):
            raise RuntimeError("获取台架设备锁超时")
        wait_elapsed = time.monotonic() - t_wait0
        release["lock_acquired"] = True

        with ExitStack() as stack:
            stack.callback(_safe_cleanup, "lock_released", lock.release, "lock_released")
            log_event("locked", {"wait_elapsed_s": wait_elapsed})

            # 若排队等待超过 0.5s，强制不少于 210s 冷却；否则按显式参数执行
            effective_delay = max(int(args.post_acquire_delay_s), 210 if wait_elapsed > 0.5 else 0)
            record["effective_post_acquire_delay_s"] = effective_delay
            if effective_delay > 0:
                log_event("cooldown_start", {"seconds": effective_delay})
                time.sleep(effective_delay)
                log_event("cooldown_done")

            occ_now = _occupiers()
            if occ_now or Path("bench.lock").exists():
                raise RuntimeError(f"台架仍被占用: occupiers={occ_now}")

            # ---------- STAGE 0: 打开相机与 SLM 并做硬身份与健康自检 ----------
            cam = create_camera("daheng", 0, exposure_time_ms=0.050, bit_depth=12)
            stack.callback(_safe_cleanup, "camera_closed", cam.close, "camera_closed")
            log_event("camera_open_attempt")
            cam.open()
            release["camera_opened"] = True
            log_event("camera_open")

            # 确保相机处于全幅
            win_size, win_center = cam.get_window()
            if tuple(win_size) != (FULL_W, FULL_H):
                win_size, win_center = cam.reset_window(center=(FULL_W // 2, FULL_H // 2), size=(FULL_W, FULL_H))
            exp_range = tuple(float(x) for x in cam.get_exposure_range())
            cam_info = {
                "serial_number": str(cam.serial_number),
                "bit_depth": int(cam.bit_depth),
                "window_size": list(win_size),
                "window_center": list(win_center),
                "exposure_range_ms": list(exp_range),
            }

            slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
            stack.callback(_safe_cleanup, "slm_closed", slm.close, "slm_closed")
            log_event("slm_open_attempt")
            slm.open()
            release["slm_opened"] = True
            # 与当日成功脚本（collect_compare_20261223 / onsite_retest_20261223）一致：
            # _set_memory_mode 后等待 2.5s 再查驱动板，避免控制器切换模式期间 ReadSDO 瞬态空回
            time.sleep(2.5)
            try:
                drive_id = slm.require_drive_board()
            except Exception as exc:
                record["stopped_on_drive_board"] = True
                raise RuntimeError(f"SLM驱动板硬检失败(不重试): {exc!r}") from exc
            log_event("slm_open", {"drive_board_id": str(drive_id)})

            stack.callback(_safe_cleanup, "slm_zero_final", lambda: _display_phase(slm, flat), "slm_zeroed")
            _display_phase(slm, flat)
            time.sleep(DWELL_S)
            log_event("slm_zero_initial")

            slm_info = {
                "drive_board_id": str(drive_id),
                "serial_number": str(drive_id),
                "wavelength_gray": [int(x) for x in slm.get_wavelength_info()],
                "temperature_start": _read_slm_temperature(slm),
            }

            # Stage 0: 50 帧连续全幅流健康检查（0.030 ms 防饱和）
            s0_exp = _set_exposure_checked(cam, 0.030)
            t0 = time.perf_counter()
            s0_peaks: list[int] = []
            s0_sats: list[int] = []
            for _ in range(50):
                fr = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False), dtype=np.uint16)
                s0_peaks.append(int(fr.max()))
                s0_sats.append(int(np.count_nonzero(fr >= FULL_SCALE)))
            s0_dt = time.perf_counter() - t0
            record["stage0"] = {
                "camera": cam_info,
                "slm": slm_info,
                "stream_test_frames": 50,
                "stream_exposure_ms": s0_exp,
                "stream_elapsed_s": s0_dt,
                "fullframe_fps": 50.0 / s0_dt if s0_dt > 0 else 0.0,
                "peak_min": min(s0_peaks),
                "peak_max": max(s0_peaks),
                "saturated_px_total": sum(s0_sats),
                "pass": (
                    slm_info["wavelength_gray"] == [1064, ENCODING_SCALE]
                    and cam_info["bit_depth"] == 12
                    and sum(s0_sats) == 0
                ),
            }
            log_event("stage0_complete", {"pass": record["stage0"]["pass"], "fps": record["stage0"]["fullframe_fps"]})
            if not record["stage0"]["pass"]:
                raise RuntimeError(f"Stage 0 健康自检未通过: {record['stage0']}")

            # ---------- STAGE 1A: 平场双帧曝光收敛 + 零级锚点 + 线性度 ----------
            exp_ms = 0.060
            flat_hist: list[dict[str, Any]] = []
            converged_ms: float | None = None
            zero_xy = [0, 0]
            flat_ref_frame: np.ndarray | None = None
            for step_idx in range(10):
                actual_ms = _set_exposure_checked(cam, exp_ms)
                pair_peaks: list[int] = []
                pair_frames: list[np.ndarray] = []
                for rep in range(2):
                    fr = _read_frame_safe(cam)
                    pk = int(fr.max())
                    sat = int(np.count_nonzero(fr >= FULL_SCALE))
                    pair_peaks.append(pk)
                    pair_frames.append(fr)
                    np.save(raw_dir / f"s1a_flat_{step_idx}_{rep}.npy", fr)
                    if sat > 0 or pk >= SAT_LEVEL:
                        # 保护性下调曝光继续寻找安全档
                        break
                flat_hist.append({"step": step_idx, "exposure_ms": actual_ms, "peaks": pair_peaks})
                if len(pair_peaks) == 2 and all(OK_LO <= p <= OK_HI for p in pair_peaks):
                    converged_ms = actual_ms
                    flat_ref_frame = pair_frames[-1]
                    py, px = np.unravel_index(int(np.argmax(flat_ref_frame)), flat_ref_frame.shape)
                    zero_xy = [int(px), int(py)]
                    break
                max_pk = max(pair_peaks)
                if max_pk >= SAT_LEVEL:
                    exp_ms = max(0.020, actual_ms * 0.5)
                elif max_pk > OK_HI:
                    exp_ms = max(0.020, actual_ms * (2700.0 / max_pk))
                else:
                    exp_ms = min(0.200, actual_ms * (2700.0 / max(max_pk, 50)))

            if converged_ms is None or flat_ref_frame is None:
                raise RuntimeError(f"Stage 1A 曝光未收敛到 [{OK_LO}, {OK_HI}]: {flat_hist}")

            zero_stats = _core_stats(flat_ref_frame, zero_xy[0], zero_xy[1])
            # 4 档线性度检验（<= converged_ms，确保零饱和）
            lin_exps = sorted(
                {round(max(0.020, converged_ms * f), 4) for f in (0.30, 0.55, 0.80, 1.00)}
            )
            lin_rows: list[dict[str, Any]] = []
            for li, l_ms in enumerate(lin_exps):
                act = _set_exposure_checked(cam, l_ms)
                vals = []
                pks = []
                for r in range(2):
                    fr = _read_frame_safe(cam)
                    np.save(raw_dir / f"s1a_lin_{li}_{r}.npy", fr)
                    st = _core_stats(fr, zero_xy[0], zero_xy[1])
                    vals.append(st["core_excess"])
                    pks.append(st["peak"])
                lin_rows.append({"exposure_ms": act, "core_excess_mean": float(np.mean(vals)), "peak_max": max(pks)})
            xs_lin = np.array([r["exposure_ms"] for r in lin_rows], dtype=np.float64)
            ys_lin = np.array([r["core_excess_mean"] for r in lin_rows], dtype=np.float64)
            lin_r2 = float(np.corrcoef(xs_lin, ys_lin)[0, 1] ** 2) if xs_lin.size >= 3 else 1.0

            record["stage1a_flat"] = {
                "converged_exposure_ms": converged_ms,
                "zero_xy_ccd": zero_xy,
                "zero_stats": zero_stats,
                "tuning_history": flat_hist,
                "linearity_rows": lin_rows,
                "linearity_r2": lin_r2,
            }
            log_event("stage1a_complete", {"zero_xy": zero_xy, "flat_ms": converged_ms, "r2": lin_r2})

            # ---------- STAGE 1B: 双轴 2 遍刀口 + 同心圆光阑闪耀交叉标定 ----------
            # 使用安全刀口曝光（~0.75 * converged_ms，防止局部散斑触顶）
            knife_ms = _set_exposure_checked(cam, max(0.025, round(converged_ms * 0.75, 4)))
            knife_out: dict[str, Any] = {"exposure_ms": knife_ms, "axes": {}}
            emp_centres: dict[str, float] = {}
            emp_radii: dict[str, float] = {}

            for axis, sweep_cfg in (("x", SWEEP_X_STAGE1), ("y", SWEEP_Y_STAGE1)):
                # 全面板 32px 闪耀光栅定位 +1 级峰
                full_tilt = build_blazed_grating(axis, 32.0, sign=1)
                _display_phase(slm, full_tilt)
                time.sleep(DWELL_S)
                ref_fr = _read_frame_safe(cam)
                np.save(raw_dir / f"s1b_tilt_ref_{axis}.npy", ref_fr)
                fo = _find_first_order_peak(ref_fr, (zero_xy[0], zero_xy[1]))
                if fo["shift_px"] < 120.0:
                    raise RuntimeError(f"Stage 1B {axis} 轴一级峰分离不足: {fo}")

                edges = np.arange(sweep_cfg[0], sweep_cfg[1] + 0.5, sweep_cfg[2], dtype=np.float64)
                check_indices = {int(round(f * (len(edges) - 1))) for f in CHECK_FRACTIONS}
                axis_passes: list[dict[str, Any]] = []

                for p_idx in (1, 2):
                    e64_list: list[float] = []
                    e128_list: list[float] = []
                    sat_total = 0
                    peak_max = 0
                    flat_checks: list[dict[str, float]] = []

                    for i, edge in enumerate(edges):
                        if i in check_indices:
                            _display_phase(slm, flat)
                            time.sleep(DWELL_S)
                            ffr = _read_frame_safe(cam)
                            fst = _core_stats(ffr, zero_xy[0], zero_xy[1])
                            flat_checks.append(
                                {"index": i, "edge": float(edge), "peak": fst["peak"], "core_excess": fst["core_excess"]}
                            )
                        ph = build_halfplane_blazed(axis, float(edge), period_px=32.0)
                        _display_phase(slm, ph)
                        time.sleep(DWELL_S)
                        fr = _read_frame_safe(cam)
                        sat_px = int(np.count_nonzero(fr >= FULL_SCALE))
                        pk = int(fr.max())
                        sat_total += sat_px
                        peak_max = max(peak_max, pk)
                        if p_idx == 1 and i % 4 == 0:
                            np.save(raw_dir / f"s1b_knife_{axis}_p{p_idx}_{i:02d}.npy", fr)
                        if sat_px > 0:
                            raise RuntimeError(f"Stage 1B 刀口扫描饱和: {axis} p{p_idx} edge={edge} peak={pk}")
                        e64_list.append(_window_energy(fr, fo["centroid_x"], fo["centroid_y"], 64))
                        e128_list.append(_window_energy(fr, fo["centroid_x"], fo["centroid_y"], 128))

                    e64_arr = np.asarray(e64_list, dtype=np.float64)
                    e128_arr = np.asarray(e128_list, dtype=np.float64)
                    emp_128 = _empirical_knife_metrics(edges, e128_arr)
                    # 并列调用冻结 hp.fit_pupil_profile（只读复算，不改冻结实现）
                    try:
                        fit_q = hp.fit_pupil_profile(edges, e64_arr, use_quad=True)
                        fit_l = hp.fit_pupil_profile(edges, e64_arr, use_quad=False)
                        rq, rl = float(fit_q.get("R") or 0.0), float(fit_l.get("R") or 0.0)
                        rrel = abs(rq - rl) / max(rq, rl) if rq > 0 and rl > 0 else None
                        cxdiff = abs(float(fit_q["cx"]) - float(fit_l["cx"])) if fit_q.get("converged") and fit_l.get("converged") else None
                        c5b_diag = {"R_quad": rq, "R_lin": rl, "cx_quad": fit_q.get("cx"), "cx_lin": fit_l.get("cx"), "Rrel": rrel, "cxdiff": cxdiff}
                    except Exception as exc:
                        c5b_diag = {"error": repr(exc)}

                    axis_passes.append(
                        {
                            "pass": p_idx,
                            "edges": edges.tolist(),
                            "E64": e64_list,
                            "E128": e128_list,
                            "empirical_E128": emp_128,
                            "frozen_E64_fit": c5b_diag,
                            "flat_checks": flat_checks,
                            "peak_max": peak_max,
                            "saturated_px_total": sat_total,
                        }
                    )

                cxs = [p["empirical_E128"]["cx_emp"] for p in axis_passes if p["empirical_E128"]["cx_emp"] is not None]
                rws = [p["empirical_E128"]["R_w"] for p in axis_passes if p["empirical_E128"]["R_w"] is not None]
                r16s = [p["empirical_E128"]["R_16_84"] for p in axis_passes if p["empirical_E128"]["R_16_84"] is not None]
                cx_mean = float(np.mean(cxs)) if cxs else (PANEL_W / 2.0 if axis == "x" else PANEL_H / 2.0)
                rw_mean = float(np.mean(rws)) if rws else 200.0
                r16_mean = float(np.mean(r16s)) if r16s else rw_mean
                emp_centres[axis] = cx_mean
                emp_radii[axis] = r16_mean
                knife_out["axes"][axis] = {
                    "first_order": fo,
                    "passes": axis_passes,
                    "cx_emp_mean": cx_mean,
                    "cx_emp_diff": float(abs(cxs[0] - cxs[1])) if len(cxs) == 2 else None,
                    "R_w_mean": rw_mean,
                    "R_16_84_mean": r16_mean,
                    "R_16_84_diff": float(abs(r16s[0] - r16s[1])) if len(r16s) == 2 else None,
                }
                log_event(f"stage1b_knife_{axis}_done", {"cx": cx_mean, "R_16_84": r16_mean, "R_w": rw_mean})

            # 同心圆闪耀光阑径向交叉验证（10 半径 × 1 帧）
            cx_est, cy_est = emp_centres["x"], emp_centres["y"]
            fo_x = knife_out["axes"]["x"]["first_order"]
            disc_rows: list[dict[str, Any]] = []
            for r_px in DISC_RADII_PX:
                ph = build_disc_blazed(cx_est, cy_est, float(r_px), axis="x", period_px=32.0, sign=1)
                _display_phase(slm, ph)
                time.sleep(DWELL_S)
                fr = _read_frame_safe(cam)
                np.save(raw_dir / f"s1b_disc_r{r_px:03d}.npy", fr)
                sat_px = int(np.count_nonzero(fr >= FULL_SCALE))
                if sat_px > 0:
                    raise RuntimeError(f"同心圆光阑扫描饱和: r={r_px}")
                e128 = _window_energy(fr, fo_x["centroid_x"], fo_x["centroid_y"], 128)
                z_core = _core_stats(fr, zero_xy[0], zero_xy[1])["core_excess"]
                disc_rows.append({"radius_px": int(r_px), "E128_first_order": e128, "zero_core_excess": z_core, "peak": int(fr.max())})

            disc_r50, disc_r80, disc_r90, r_work = _disc_gate(disc_rows, emp_radii)

            record["stage1b_pupil"] = {
                "knife_edge": knife_out,
                "concentric_disc": {
                    "centre_xy_slm": [cx_est, cy_est],
                    "rows": disc_rows,
                    "r50_px": disc_r50,
                    "r80_px": disc_r80,
                    "r90_px": disc_r90,
                },
                "recommended_pupil": {
                    "centre_x_slm": cx_est,
                    "centre_y_slm": cy_est,
                    "knife_R_16_84_xy": [emp_radii["x"], emp_radii["y"]],
                    "disc_r80_px": disc_r80,
                    "disc_r90_px": disc_r90,
                    "working_gate_radius_px": r_work,
                },
            }
            log_event("stage1b_complete", {"cx": cx_est, "cy": cy_est, "r80": disc_r80, "r90": disc_r90, "r_work": r_work})

            # ---------- STAGE 1C: 离轴一阶 2×2 载波矩阵标定 + 512×512 硬件 ROI 实测 ----------
            carrier_rows: list[dict[str, Any]] = []
            # 先采一次同曝光平场作零级分母参照
            _display_phase(slm, flat)
            time.sleep(DWELL_S)
            flat_c = _read_frame_safe(cam)
            np.save(raw_dir / "s1c_flat_ref.npy", flat_c)
            z_flat_excess = _core_stats(flat_c, zero_xy[0], zero_xy[1])["core_excess"]

            for period in CARRIER_PERIODS_PX:
                for ax, sgn in (("x", 1), ("x", -1), ("y", 1), ("y", -1)):
                    ph = build_disc_blazed(cx_est, cy_est, r_work, axis=ax, period_px=float(period), sign=sgn)
                    _display_phase(slm, ph)
                    time.sleep(DWELL_S)
                    dxs, dys, e128s, z_ratios, pks = [], [], [], [], []
                    for rep in range(2):
                        fr = _read_frame_safe(cam)
                        if rep == 0:
                            np.save(raw_dir / f"s1c_carrier_{ax}{'+' if sgn > 0 else '-'}p{period}.npy", fr)
                        if int(np.count_nonzero(fr >= FULL_SCALE)) > 0:
                            raise RuntimeError(f"Stage 1C 载波帧饱和: {ax}{sgn} p={period}")
                        fo_c = _find_first_order_peak(fr, (zero_xy[0], zero_xy[1]))
                        z_ex = _core_stats(fr, zero_xy[0], zero_xy[1])["core_excess"]
                        dxs.append(fo_c["dx_px"])
                        dys.append(fo_c["dy_px"])
                        e128s.append(fo_c["E128"])
                        z_ratios.append(z_ex / max(z_flat_excess, 1.0))
                        pks.append(fo_c["peak_excess"])
                    fx = sgn / float(period) if ax == "x" else 0.0
                    fy = sgn / float(period) if ax == "y" else 0.0
                    carrier_rows.append(
                        {
                            "axis": ax,
                            "sign": sgn,
                            "period_px": int(period),
                            "fx_cyc_per_px": fx,
                            "fy_cyc_per_px": fy,
                            "dx_px": float(np.mean(dxs)),
                            "dy_px": float(np.mean(dys)),
                            "shift_px": float(np.hypot(np.mean(dxs), np.mean(dys))),
                            "first_order_xy_ccd": [float(zero_xy[0] + np.mean(dxs)), float(zero_xy[1] + np.mean(dys))],
                            "E128_mean": float(np.mean(e128s)),
                            "first_order_peak_excess": float(np.mean(pks)),
                            "zero_residual_ratio": float(np.mean(z_ratios)),
                            "diffraction_efficiency_est": float(np.mean(e128s) / max(z_flat_excess, 1.0)),
                        }
                    )

            jac_info = fit_carrier_jacobian(carrier_rows)

            # 选择最优离轴 +1 工作区：满足距零级 >= 260 px（保证 512×512 ROI 边界与零级净距 >= 0 且留余量，更好的是 >= 320px）且在全幅安全内框内
            def _roi_margin(c_xy: list[float]) -> float:
                cx_c, cy_c = c_xy
                return min(cx_c - ROI_SIZE[0] / 2, FULL_W - (cx_c + ROI_SIZE[0] / 2), cy_c - ROI_SIZE[1] / 2, FULL_H - (cy_c + ROI_SIZE[1] / 2))

            # 过滤在传感器内且零级不落入 512×512 ROI 内的候选项（shift_px >= 340 => 边界距零级 >= 84px；或按最高效率选取同时检验零级在 ROI 外）
            valid_candidates = [
                r
                for r in carrier_rows
                if _roi_margin(r["first_order_xy_ccd"]) >= 32.0
                and max(abs(r["dx_px"]), abs(r["dy_px"])) >= (ROI_SIZE[0] / 2.0 + 60.0)
            ]
            if not valid_candidates:
                # 若 p=16 才有足够间距，退化按最大 shift 且在画幅内选取
                valid_candidates = [r for r in carrier_rows if _roi_margin(r["first_order_xy_ccd"]) >= 16.0]
            best_carrier = max(valid_candidates, key=lambda r: (r["shift_px"] >= 316.0, r["E128_mean"]))
            roi_cx = int(round(best_carrier["first_order_xy_ccd"][0]))
            roi_cy = int(round(best_carrier["first_order_xy_ccd"][1]))

            # 下发最优载波相位，切换 Daheng 硬件 ROI 512×512 做实测速度与曝光阶梯测试
            best_ph = build_disc_blazed(
                cx_est,
                cy_est,
                r_work,
                axis=str(best_carrier["axis"]),
                period_px=float(best_carrier["period_px"]),
                sign=int(best_carrier["sign"]),
            )
            _display_phase(slm, best_ph)
            time.sleep(DWELL_S)

            def _restore_fullframe() -> None:
                if roi_changed and cam is not None:
                    cam.reset_window(center=(FULL_W // 2, FULL_H // 2), size=(FULL_W, FULL_H))

            stack.callback(_safe_cleanup, "camera_fullframe_restored", _restore_fullframe, "camera_fullframe_restored")
            actual_roi_size, actual_roi_center = cam.reset_window(center=(roi_cx, roi_cy), size=ROI_SIZE)
            roi_changed = True
            release["camera_fullframe_restored"] = False
            log_event("roi_configured", {"size": list(actual_roi_size), "center": list(actual_roi_center)})

            # 50 帧硬件 ROI 速度基准
            t_roi0 = time.perf_counter()
            roi_peaks: list[int] = []
            for _ in range(50):
                rfr = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False), dtype=np.uint16)
                roi_peaks.append(int(rfr.max()))
            t_roi_dt = time.perf_counter() - t_roi0
            roi_fps = 50.0 / t_roi_dt if t_roi_dt > 0 else 0.0

            # +1 级硬件 ROI 无饱和曝光阶梯（测试动态闭环可用高信噪比曝光范围）
            roi_exp_ladder: list[dict[str, Any]] = []
            for r_ms in (0.05, 0.10, 0.20, 0.40, 0.80, 1.50):
                act_ms = _set_exposure_checked(cam, r_ms)
                rfr = _read_frame_safe(cam)
                pk = int(rfr.max())
                sat = int(np.count_nonzero(rfr >= FULL_SCALE))
                bg_r, sig_r = _bg_median(rfr)
                roi_exp_ladder.append(
                    {
                        "exposure_ms": act_ms,
                        "peak": pk,
                        "saturated_px": sat,
                        "bg_median": bg_r,
                        "bg_sigma": sig_r,
                        "snr_peak": float((pk - bg_r) / max(sig_r, 0.5)),
                    }
                )
                np.save(raw_dir / f"s1c_roi_exp_{r_ms:.2f}ms.npy", rfr)
                if sat > 0 or pk >= 3400:
                    break

            # 立即恢复全幅并核验读回
            restored_size, restored_center = cam.reset_window(center=(FULL_W // 2, FULL_H // 2), size=(FULL_W, FULL_H))
            roi_changed = False
            release["camera_fullframe_restored"] = tuple(restored_size) == (FULL_W, FULL_H)
            log_event("roi_restored_fullframe", {"size": list(restored_size), "center": list(restored_center)})

            record["stage1c_carrier_roi"] = {
                "carrier_rows": carrier_rows,
                "jacobian": jac_info,
                "best_carrier": best_carrier,
                "roi_actual_size": list(actual_roi_size),
                "roi_actual_center": list(actual_roi_center),
                "roi_50frames_elapsed_s": t_roi_dt,
                "roi_fps": roi_fps,
                "speedup_vs_fullframe": roi_fps / max(record["stage0"]["fullframe_fps"], 1e-6),
                "roi_exposure_ladder": roi_exp_ladder,
            }
            record["stage0"]["slm"]["temperature_end"] = _read_slm_temperature(slm)
            record["verdict"] = "STAGE01_COMPLETE"
            log_event("stage1c_complete", {"roi_fps": roi_fps, "jacobian_rms_px": jac_info["rms_residual_px"]})

        record["occupiers_after"] = _occupiers()
        record["lock_free"] = (not record["occupiers_after"]) and (not Path("bench.lock").exists())
        record["utc_end"] = _iso_utc()
        _atomic_json(out_dir / "device_release.json", release)
        _atomic_json(out_dir / "record.json", record)
        record["sha256_file_count"] = _write_sha256sums(out_dir)
        _atomic_json(out_dir / "record.json", record)
        logger.info(
            "Stage 0+1 采集完成! zero_xy={}, pupil=({:.1f},{:.1f}) r_work={:.1f}, jac_rms={:.2f}px, roi_fps={:.1f}fps",
            record["stage1a_flat"]["zero_xy_ccd"],
            cx_est,
            cy_est,
            r_work,
            jac_info["rms_residual_px"],
            roi_fps,
        )
        return 0

    except Exception as exc:
        record["errors"].append(repr(exc))
        if "-10002" in repr(exc):
            record["stopped_on_minus_10002"] = True
        record["utc_end"] = _iso_utc()
        record["occupiers_after"] = _occupiers()
        record["lock_free"] = (not record["occupiers_after"]) and (
            not Path("bench.lock").exists()
        )
        _atomic_json(out_dir / "device_release.json", release)
        _atomic_json(out_dir / "record.json", record)
        logger.error("Stage 0+1 中止: {}", repr(exc))
        if record["stopped_on_minus_10002"] or record["stopped_on_drive_board"]:
            return 3
        return 2


HISTORICAL_RECORD = (
    ROOT
    / "data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json"
)
NEW_SLM_PREREGISTRATION = ROOT / "data/debug/new_slm_recalib_20261224/preregistration.json"


def _match(field: str, actual: Any, expected: Any) -> None:
    values = np.asarray(actual)
    if (
        values.dtype.kind not in "iuf"
        or values.shape != np.shape(expected)
        or not np.isfinite(values).all()
        or not np.allclose(values, expected, atol=1e-8, rtol=1e-10)
    ):
        raise ValueError(f"{field} 与复算不符")


def _check_record(record: dict[str, Any]) -> dict[str, Any]:
    """只复核已完成采集的历史数据，不能据此推断当前设备或光路状态。"""
    if (
        record["mode"] != "execute"
        or record["verdict"] != "STAGE01_COMPLETE"
        or record["errors"] != []
        or record["stopped_on_minus_10002"]
        or record["stopped_on_drive_board"]
    ):
        raise ValueError("记录未完成或存在错误")
    start = datetime.fromisoformat(record["utc_start"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(record["utc_end"].replace("Z", "+00:00"))
    if start.utcoffset() != UTC.utcoffset(None) or end < start or start > datetime.now(UTC):
        raise ValueError("记录时间无效或尚未完成")
    health = record["stage0"]
    if (
        health["pass"] != 1
        or health["slm"]["wavelength_gray"] != [1064, ENCODING_SCALE]
        or health["camera"]["bit_depth"] != 12
        or health["saturated_px_total"] != 0
        or health["stream_test_frames"] != 50
        or not 0 < health["peak_min"] <= health["peak_max"] < FULL_SCALE
    ):
        raise ValueError("历史设备自检未通过")
    carrier = record["stage1c_carrier_roi"]
    rows = carrier["carrier_rows"]
    required = {
        (axis, sign, period)
        for axis in "xy"
        for sign in (-1, 1)
        for period in CARRIER_PERIODS_PX
    }
    zero = np.asarray(record["stage1a_flat"]["zero_xy_ccd"])
    if zero.shape != (2,) or not ((zero >= 0) & (zero < [FULL_W, FULL_H])).all():
        raise ValueError("零级坐标超出传感器范围")
    for row in rows:
        axis, sign, period = row["axis"], row["sign"], row["period_px"]
        required.remove((axis, sign, period))
        frequency = [sign / period, 0] if axis == "x" else [0, sign / period]
        _match("frequency", [row["fx_cyc_per_px"], row["fy_cyc_per_px"]], frequency)
        displacement = np.array([row["dx_px"], row["dy_px"]])
        _match("first_order_xy_ccd", row["first_order_xy_ccd"], zero + displacement)
        _match("shift_px", row["shift_px"], np.linalg.norm(displacement))
    if required:
        raise ValueError("载波方向或周期缺失")
    fit = fit_carrier_jacobian(rows)
    if np.linalg.matrix_rank(fit["jacobian_ccd_px_per_cyc_per_slm_px"]) != 2:
        raise ValueError("雅可比退化")
    for key, value in fit.items():
        _match(key, carrier["jacobian"][key], value)

    pupil = record["stage1b_pupil"]
    radii, centres = {}, {}
    for axis, (start, stop, step) in (("x", SWEEP_X_STAGE1), ("y", SWEEP_Y_STAGE1)):
        passes = pupil["knife_edge"]["axes"][axis]["passes"]
        _match("knife passes", [item["pass"] for item in passes], [1, 2])
        metrics = []
        edges = np.arange(start, stop + step, step)
        for item in passes:
            _match("edges", item["edges"], edges)
            energy = np.asarray(item["E128"])
            if (
                energy.shape != edges.shape
                or not np.isfinite(energy).all()
                or np.min(energy) < 0
                or np.ptp(energy) <= 0
                or item["saturated_px_total"] != 0
            ):
                raise ValueError("刀口扫描无效")
            metrics.append(_empirical_knife_metrics(edges, energy))
        centres[axis] = float(np.mean([m["cx_emp"] for m in metrics]))
        radii[axis] = float(np.mean([m["R_16_84"] for m in metrics]))
    disc = pupil["concentric_disc"]
    scans = disc["rows"]
    _match("disc radii", [r["radius_px"] for r in scans], DISC_RADII_PX)
    _match("disc centre", disc["centre_xy_slm"], list(centres.values()))
    energies = np.array([r["E128_first_order"] for r in scans])
    if (
        not np.isfinite(energies).all()
        or np.min(energies) < 0
        or any(r["peak"] >= FULL_SCALE for r in scans)
    ):
        raise ValueError("圆孔扫描无效")
    r50, r80, r90, gate = _disc_gate(scans, radii)
    for key, radius in zip(
        ("r50_px", "r80_px", "r90_px"), (r50, r80, r90), strict=True
    ):
        if radius is None:
            raise ValueError(f"缺少圆孔能量交点 {key}")
        _match(key, disc[key], radius)
    recommendation = {
        "centre_x_slm": centres["x"],
        "centre_y_slm": centres["y"],
        "knife_R_16_84_xy": list(radii.values()),
        "disc_r80_px": r80,
        "disc_r90_px": r90,
        "working_gate_radius_px": gate,
    }
    for key, value in recommendation.items():
        _match(key, pupil["recommended_pupil"][key], value)
    return {
        "historical_stage0": health,
        "jacobian": fit,
        "recommended_pupil": recommendation,
    }


def _compare_slm_identity(
    record: dict[str, Any], preregistration: dict[str, Any]
) -> dict[str, Any]:
    """对比已登记的新旧器件身份，不探测当前台架，也不把历史标定迁移给新器件。"""
    if preregistration["schema"] != "new_slm_recalib_identity/1":
        raise ValueError("新SLM身份登记版本不支持")
    old = record["stage0"]["slm"]
    new = preregistration["devices"]
    old_id = {
        "serial_number": old["serial_number"],
        "two_pi_gray": old["wavelength_gray"][1],
    }
    new_id = {"serial_number": new["slm_serial"], "two_pi_gray": new["two_pi_gray"]}
    if (
        new["wavelength_nm"] != 1064
        or not all(
            isinstance(v, str) and v
            for v in (old_id["serial_number"], new_id["serial_number"])
        )
        or not all(
            isinstance(v, int) and 0 < v < FULL_SCALE
            for v in (old_id["two_pi_gray"], new_id["two_pi_gray"])
        )
    ):
        raise ValueError("SLM身份字段无效")
    different = [key for key in old_id if old_id[key] != new_id[key]]
    note = (
        "历史记录与新SLM身份不同；几何和相位编码不得直接复用。"
        if different
        else "身份字段一致也不能证明当前在线器件或光路未变化，仍须重新标定。"
    )
    return {
        "historical_slm": old_id,
        "new_slm": {**new_id, "source": str(NEW_SLM_PREREGISTRATION)},
        "same_identity": not different,
        "different_fields": different,
        "historical_calibration_usable_for_new_slm": False,
        "note": note + "当前实际器件未探测。",
    }


def _run_check(source: Path, out_dir: Path) -> int:
    try:
        data = source.read_bytes()
        record = json.loads(data)
        result = _check_record(record)
        result["slm_identity_comparison"] = _compare_slm_identity(
            record, json.loads(NEW_SLM_PREREGISTRATION.read_bytes())
        )
        result.update(
            mode="check-only",
            current_device_status="not_checked",
            source=str(source.resolve()),
            source_sha256=hashlib.sha256(data).hexdigest(),
            utc=_iso_utc(),
        )
        out_dir.mkdir(parents=True, exist_ok=False)
        _atomic_json(out_dir / "check_only.json", result)
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as exc:
        logger.error("离线复核失败: {}", exc)
        return 2
    logger.info("历史记录复核通过，当前设备未检查。输出 {}", out_dir)
    return 0



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute", action="store_true", help="真实上机执行（默认仅 dry-run）"
    )
    mode.add_argument(
        "--check-only", action="store_true", help="离线复算历史记录，不打开设备"
    )
    parser.add_argument(
        "--record", type=Path, help="供 --check-only 复核的历史 record.json"
    )
    parser.add_argument(
        "--wait-until-idle", type=int, default=3600, help="等待设备锁超时（秒）"
    )
    parser.add_argument(
        "--post-acquire-delay-s",
        type=int,
        default=0,
        help="获锁后额外冷却秒数（排队时自动不少于 210s）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出目录（默认 data/debug/dynamic_closed_loop_20261223/stage01_<UTC>/）",
    )
    args = parser.parse_args(argv)
    if args.check_only:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = (
            args.out
            or ROOT / f"data/debug/analytic_init_evidence_20261226/{stamp}/stage01"
        )
        return _run_check(args.record or HISTORICAL_RECORD, output)
    if args.record:
        parser.error("--record 仅用于 --check-only")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out or (
        ROOT / f"data/debug/dynamic_closed_loop_20261223/stage01_{stamp}"
    )
    if not args.execute:
        return _run_dry_run(out_dir)
    return _run_execute(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
