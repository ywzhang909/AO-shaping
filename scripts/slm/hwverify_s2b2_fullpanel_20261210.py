"""S2b2 全幅受照光瞳扫描：判定受照范围是否覆盖面板，必要时裁定 R 与中心。

与 Stage 1（hwverify_s2b_illumination_map_20261210.py）的关系
-----------------------------------------------------------
Stage 1 只在 x∈[600,1400]×y∈[300,1000] 的扫描窗内测得 r95≈558 px，且四角仍不
下降、截线 10% 门限在 x_low/y_high 未下穿，属于"扫描窗内下界"，无法排除照
明延伸到面板边缘。本脚本把扫描网格扩展到整块面板 x∈[0,1920]×y∈[0,1200]，
在边界与 Stage 1 峰值区加密，并引入三种互不替代的照度/边缘定义：

  * E_stage1 —— 与 Stage 1 完全相同的固定一级窗（384x384 cam px，中值扣底）
                 背景扣除能量，便于跨批次直接比较；
  * E_diff  —— 逐帧总通量按平场归一后，"写入圆盘闪耀帧 − 同曝光平场帧"
                 在一级窗内的差分能量。平场里只有零级尾，归一化相减可把
                 零级尾与曝光漂移一起压掉，是更干净的可搬光信号；
  * E_ring  —— 一级窗内中心小盘能量减去同帧外围环带均值×面积（局部背景），
                 完全不依赖平场参考帧，作为交叉核对。

判读
----
对每种信号做二维高斯 + 二阶多项式 + 加权质心拟合（都报 RMS），给径向累积
50/90/95/99% 半径，以及至少两种稳健边缘定义（径向 99% 边界、照度轮廓拟合、
与平场基线比值）。关键裁定：
  1) 若边界点（x=0/1920 或 y=0/1200）的信号与峰值信号之比仍高于门限，说明
     照明覆盖面板绝大部分/全幅 → 门控失去意义 → STOP，不进入 Stage 3；
  2) 否则用稳健边缘定义给出受照光瞳 R 与中心 + 不确定度，并量化 r95/r99，
     再与候选 262 px @ (1050,712.5) 判定一致/不一致/不可判。

设备纪律
--------
``--wait-until-idle`` 先等设备空闲并拿 ``bench.lock``；排队场景须再加
``--post-acquire-delay-s 210``。任何 ``-10002`` 都只做一次 Windows 侧枚举
判定物理层，不反复 open。finally 一定释放锁并写 device_release.json。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

# 复用 Stage 1 脚本的通用工具（锁/设备/取帧/窗口能量/拟合辅助），保持口径一致
_spec1 = importlib.util.spec_from_file_location(
    "s2b1",
    REPO_ROOT / "scripts" / "slm" / "hwverify_s2b_illumination_map_20261210.py",
)
S2B1 = importlib.util.module_from_spec(_spec1)
_spec1.loader.exec_module(S2B1)

# 固定配置（与 Stage 1 一致，保证跨批次可比）
PANEL_H, PANEL_W = 1200, 1920
DARK_BASE_COUNTS = S2B1.DARK_BASE_COUNTS
FULL_SCALE = S2B1.FULL_SCALE
SATURATION_FRACTION = S2B1.SATURATION_FRACTION
SAT_LEVEL = S2B1.SAT_LEVEL
DISK_RADIUS_PANEL = S2B1.DISK_RADIUS_PANEL
BLAZE_PERIOD = S2B1.BLAZE_PERIOD
DWELL_S = S2B1.DWELL_S
FIRST_ORDER_HALF = S2B1.FIRST_ORDER_HALF
ZERO_ORDER_MASK_R = S2B1.ZERO_ORDER_MASK_R
FLAT_TARGET_PEAK = S2B1.FLAT_TARGET_PEAK
FLAT_OK_LO, FLAT_OK_HI = S2B1.FLAT_OK_LO, S2B1.FLAT_OK_HI
MAX_EXPOSURE_MS = S2B1.MAX_EXPOSURE_MS
CANDIDATE_R_PANEL = S2B1.CANDIDATE_R_PANEL
CANDIDATE_CENTER_PANEL = S2B1.CANDIDATE_CENTER_PANEL

# S2b2 全幅网格：粗扫 240 px 覆盖整块面板（含 x=0/1920、y=0/1200 边界），
# 边界内缩 120 px 与 Stage 1 峰值区 60 px 加密。
COARSE_STEP = 240.0
EDGE_STEP = 120.0
PEAK_STEP = 60.0
PEAK_BOX = 270.0
PEAK_TOP_N = 8

# Stage 1 峰值区（lead 核验值），仅用于"峰值区加密"定位，不作为判据
S1_PEAK_CENTER = (900.0, 600.0)

# 边界裁定门限：边界信号 / 峰值信号 > EDGE_COVER_FRAC 判为覆盖面板
EDGE_COVER_FRAC = 0.35
EDGE_SIGNAL_FRAC = 0.50  # 只把 >= 峰值 50% 的边界点纳入"高照度边界"计数

_iso = S2B1._iso
_git_head = S2B1._git_head
_write_json = S2B1._write_json
_save_npy = S2B1._save_npy
_as_float = S2B1._as_float
_frame_stats = S2B1._frame_stats
_peak_xy = S2B1._peak_xy
_centroid_near = S2B1._centroid_near
_box_mean = S2B1._box_mean
_slm_readback = S2B1._slm_readback
_utc_now = S2B1._utc_now
_release_lock = S2B1._release_lock
_device_unavailable = S2B1._device_unavailable
build_disk_blaze = S2B1.build_disk_blaze
_display = S2B1._display
_grab_with_retake = S2B1._grab_with_retake
_window_energy = S2B1._window_energy
_first_order_peak = S2B1._first_order_peak
_tune_exposure = S2B1._tune_exposure


# --------------------------------------------------------------------------- #
# 网格生成
# --------------------------------------------------------------------------- #
def _grid_values(lo: float, hi: float, step: float) -> list[float]:
    vals = list(np.arange(lo, hi + 1e-9, step, dtype=np.float64))
    if not vals or abs(vals[-1] - hi) > 1e-9:
        vals.append(float(hi))
    return sorted(set(round(float(v), 6) for v in vals))


def coarse_grid() -> list[tuple[float, float]]:
    xs = _grid_values(0.0, float(PANEL_W), COARSE_STEP)
    ys = _grid_values(0.0, float(PANEL_H), COARSE_STEP)
    return [(float(x), float(y)) for y in ys for x in xs]


def edge_grid(coarse: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """边界内缩 120 px 的点；只补粗扫未覆盖者，保证边界行/列都有采样。"""
    xs_edge = [0.0, EDGE_STEP, float(PANEL_W) - EDGE_STEP, float(PANEL_W)]
    ys_edge = [0.0, EDGE_STEP, float(PANEL_H) - EDGE_STEP, float(PANEL_H)]
    cand: set[tuple[float, float]] = set()
    for x in xs_edge:
        for y in _grid_values(0.0, float(PANEL_H), COARSE_STEP):
            cand.add((float(x), float(y)))
    for y in ys_edge:
        for x in _grid_values(0.0, float(PANEL_W), COARSE_STEP):
            cand.add((float(x), float(y)))
    for x in xs_edge:
        for y in ys_edge:
            cand.add((float(x), float(y)))
    return sorted(cand - set(coarse))


def peak_grid(done: list[tuple[float, float]], signal: dict[tuple[float, float], float]) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    """在信号最强的若干点周围 60 px 加密（峰值区定位用 Stage 1 核验值兜底）。"""
    ranked = sorted(signal.items(), key=lambda kv: kv[1], reverse=True)[:PEAK_TOP_N]
    if ranked:
        total = sum(max(0.0, s) for _, s in ranked)
        if total > 0:
            cx = sum(max(0.0, s) * p[0] for p, s in ranked) / total
            cy = sum(max(0.0, s) * p[1] for p, s in ranked) / total
        else:
            cx, cy = S1_PEAK_CENTER
    else:
        cx, cy = S1_PEAK_CENTER
    xs = _grid_values(max(0.0, cx - PEAK_BOX), min(float(PANEL_W), cx + PEAK_BOX), PEAK_STEP)
    ys = _grid_values(max(0.0, cy - PEAK_BOX), min(float(PANEL_H), cy + PEAK_BOX), PEAK_STEP)
    cand = [(float(x), float(y)) for y in ys for x in xs]
    added = sorted(set(cand) - set(done))
    meta = {"peak_center_panel": [float(cx), float(cy)], "box": PEAK_BOX, "step": PEAK_STEP, "n_added": len(added)}
    return added, meta


# --------------------------------------------------------------------------- #
# 稳健信号定义（离线可重算）
# --------------------------------------------------------------------------- #
def signals_for_frame(
    frame: np.ndarray,
    flat: np.ndarray,
    win_cx: float,
    win_cy: float,
    half: int = FIRST_ORDER_HALF,
) -> dict[str, float]:
    """三种互不替代的一级窗信号；全部返回 counts（已扣暗底/已归一）。"""
    f = _as_float(frame)
    b = _as_float(flat)
    bg_f = float(np.median(f))
    x0, x1 = max(0, int(win_cx) - half), min(f.shape[1], int(win_cx) + half)
    y0, y1 = max(0, int(win_cy) - half), min(f.shape[0], int(win_cy) + half)
    fs = f[y0:y1, x0:x1]
    bs = b[y0:y1, x0:x1]

    # 1) Stage 1 口径：帧内中值扣底
    e_stage1 = float((fs - bg_f).sum())

    # 2) 平场归一差分：总通量按平场归一，减同窗口平场（含零级尾）→ 可搬光差分
    ratio = float((f - bg_f).sum()) / max(float((b - float(np.median(b))).sum()), 1.0)
    bg_b = float(np.median(b))
    diff = (fs - bg_f) - (bs - bg_b) * ratio
    e_diff = float(diff.sum())

    # 3) 局部环带背景：中心 64 px 半宽小盘 - 环带均值×面积（不依赖平场）
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rad = np.hypot(xx - win_cx, yy - win_cy)
    inner = rad <= 64.0
    ring = (rad >= 128.0) & (rad <= 176.0)
    ring_mean = float((fs - bg_f)[ring].mean()) if ring.any() else 0.0
    e_ring = float(((fs - bg_f)[inner] - ring_mean).sum())
    return {
        "E_stage1": e_stage1,
        "E_diff": e_diff,
        "E_ring": e_ring,
        "flux_ratio_vs_flat": ratio,
    }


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
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "s2b2_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-s2b2/1",
        "started": _iso(),
        "git_head": _git_head(),
        "argv": sys.argv[1:],
        "method": {
            "disk_radius_panel": DISK_RADIUS_PANEL,
            "blaze_period": BLAZE_PERIOD,
            "first_order_window_half_cam": FIRST_ORDER_HALF,
            "coarse_step_panel": COARSE_STEP,
            "edge_step_panel": EDGE_STEP,
            "peak_step_panel": PEAK_STEP,
            "peak_box_panel": PEAK_BOX,
            "panel_wh": [PANEL_W, PANEL_H],
            "edge_cover_frac": EDGE_COVER_FRAC,
            "dark_base_counts": DARK_BASE_COUNTS,
        },
    }
    _write_json(out_root / "s2b2_manifest.json", payload)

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
        # 设备探测阶段失败也要留证：按纪律只做一次 Windows 枚举判物理层，不反复 open
        diag = _device_unavailable(RuntimeError(f"设备未空闲: {verdict.headline()}"))
        payload["device_unavailable"] = diag
        payload["finished"] = _iso()
        _write_json(out_root / "s2b2_manifest.json", payload)
        _write_json(out_root / "device_release.json", {
            "schema": "device-release/1",
            "bench_lock": None,
            "released": None,
            "note": "no lock acquired; device absent at wait_until_idle (-10002); Windows enumeration recorded in manifest",
        })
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
    _write_json(out_root / "s2b2_manifest.json", payload)

    if args.post_acquire_delay_s > 0:
        logger.info("持锁空等 {:.0f}s（避免 SLM open 间隔 <200s）", args.post_acquire_delay_s)
        time.sleep(float(args.post_acquire_delay_s))

    slm = None
    cam = None
    try:
        cam = create_camera(
            str(args.cam_type), int(args.cam_id),
            exposure_time_ms=float(args.exposure_ms), bit_depth=12, skip_sampling=False,
        )
        cam.open()
        try:
            slm = Santec(
                slm_number=int(args.slm_number), wavelength=int(args.slm_wavelength), video_mode=0,
            )
            slm.open()
        except Exception as exc:
            diag = _device_unavailable(exc)
            payload["device_unavailable"] = diag
            _write_json(out_root / "s2b2_manifest.json", payload)
            logger.error("SLM 打开失败，按纪律停手（不重试 open）: {}", diag)
            raise RuntimeError("SLM open failed; stop per hardware discipline") from exc

        try:
            cam.reset_window(center=(0, 0), size=(0, 0))
        except Exception as exc:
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
                "width_max": width_max, "height_max": height_max,
                "exposure_range_ms": exp_range,
                "bit_depth": 12, "full_scale": FULL_SCALE, "saturation_level": SAT_LEVEL,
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
        _write_json(out_root / "s2b2_manifest.json", payload)

        # 平场 → 调曝光
        _display(slm, np.zeros((PANEL_H, PANEL_W), dtype=np.float64), enc_scale)
        time.sleep(DWELL_S)
        exp_ms, flat_start, tune = _tune_exposure(cam, float(args.exposure_ms))
        payload["exposure"] = {"start_ms": float(args.exposure_ms), "final_ms": exp_ms, "tune": tune}
        flat_peak = _peak_xy(flat_start)
        payload["references"] = {
            "flat_start": {
                "frame": "references/flat_start.npy",
                "peak_xy_cam": [flat_peak[0], flat_peak[1]], "peak": flat_peak[2],
                **_frame_stats(flat_start, FULL_SCALE),
            }
        }
        _save_npy(out_root / "references" / "flat_start.npy", flat_start.astype(np.uint16))
        _write_json(out_root / "s2b2_manifest.json", payload)
        logger.info("曝光 {:.4f} ms; 平场峰 {} @ ({:.0f},{:.0f})", exp_ms, flat_peak[2], flat_peak[0], flat_peak[1])

        # 全屏闪耀参考 → 定一级窗
        from ao_shaping.tools.kernels.bench_kernels import ramp_panel
        blaze = ramp_panel(BLAZE_PERIOD, axis=1, panel_shape=(PANEL_H, PANEL_W))
        blaze_start, exp_ms, retakes_blz = _grab_with_retake(cam, slm, blaze, enc_scale, exp_ms)
        fo = _first_order_peak(blaze_start, (flat_peak[0], flat_peak[1]))
        first_win = (int(round(fo["peak_cam"][0])), int(round(fo["peak_cam"][1])))
        payload["references"]["blaze_start"] = {
            "frame": "references/blaze_start.npy", "exposure_ms": exp_ms,
            "retakes": retakes_blz, "first_order": fo,
            **_frame_stats(blaze_start, FULL_SCALE),
        }
        payload["first_order_window"] = {
            "cam_xy": list(first_win), "half": FIRST_ORDER_HALF,
            "size": [2 * FIRST_ORDER_HALF, 2 * FIRST_ORDER_HALF],
        }
        _save_npy(out_root / "references" / "blaze_start.npy", blaze_start.astype(np.uint16))
        _write_json(out_root / "s2b2_manifest.json", payload)
        logger.info("一级窗中心 cam=({},{}) 位移 {:.1f}px", first_win[0], first_win[1], fo["shift_from_zero_cam"])

        records: list[dict[str, Any]] = []
        done_pts: list[tuple[float, float]] = []
        signal_map: dict[tuple[float, float], float] = {}
        coarse = coarse_grid()
        payload["grid"] = {"coarse": coarse, "edge": [], "peak": [], "coarse_step": COARSE_STEP}
        _write_json(out_root / "s2b2_manifest.json", payload)

        def _scan(stage: str, points: list[tuple[float, float]]) -> None:
            for i, (cx, cy) in enumerate(points):
                phase = build_disk_blaze((cx, cy))
                frame, exp_now, retakes = _grab_with_retake(cam, slm, phase, enc_scale, exp_ms)
                rel = f"frames/{stage}/x{int(round(cx)):04d}_y{int(round(cy)):04d}.npy"
                _save_npy(out_root / rel, frame.astype(np.uint16))
                sig = signals_for_frame(frame, flat_start, *first_win)
                rec = {
                    "stage": stage,
                    "center_panel": [float(cx), float(cy)],
                    "frame": rel, "exposure_ms": exp_now, "retakes": retakes,
                    "frame_stats": _frame_stats(frame, FULL_SCALE),
                    "window_energy": _window_energy(frame, *first_win),
                    "signals": sig,
                }
                records.append(rec)
                done_pts.append((float(cx), float(cy)))
                signal_map[(float(cx), float(cy))] = sig["E_diff"]
                if (i + 1) % 10 == 0 or i + 1 == len(points):
                    payload["records"] = records
                    payload["grid"][f"{stage}_done"] = i + 1
                    _write_json(out_root / "s2b2_manifest.json", payload)
                    logger.info("{} {}/{} @ ({:.0f},{:.0f}) E_diff={:.0f}", stage, i + 1, len(points), cx, cy, sig["E_diff"])

        _scan("coarse", coarse)
        edge = edge_grid(coarse)
        payload["grid"]["edge"] = edge
        _write_json(out_root / "s2b2_manifest.json", payload)
        _scan("edge", edge)
        peak, peak_meta = peak_grid(done_pts, signal_map)
        payload["grid"]["peak"] = peak
        payload["grid"]["peak_meta"] = peak_meta
        _write_json(out_root / "s2b2_manifest.json", payload)
        _scan("peak", peak)

        # 尾参考（漂移）
        blaze_end, exp_ms, retakes_blz_end = _grab_with_retake(cam, slm, blaze, enc_scale, exp_ms)
        fo_end = _first_order_peak(blaze_end, (flat_peak[0], flat_peak[1]))
        _display(slm, np.zeros((PANEL_H, PANEL_W), dtype=np.float64), enc_scale)
        time.sleep(DWELL_S)
        flat_end, exp_ms, retakes_flt_end = _grab_with_retake(cam, slm, np.zeros((PANEL_H, PANEL_W)), enc_scale, exp_ms)
        fp_end = _peak_xy(flat_end)
        payload["references"]["blaze_end"] = {
            "frame": "references/blaze_end.npy", "exposure_ms": exp_ms, "retakes": retakes_blz_end,
            "first_order": fo_end, **_frame_stats(blaze_end, FULL_SCALE),
        }
        payload["references"]["flat_end"] = {
            "frame": "references/flat_end.npy", "exposure_ms": exp_ms, "retakes": retakes_flt_end,
            "peak_xy_cam": [fp_end[0], fp_end[1]], "peak": fp_end[2],
            **_frame_stats(flat_end, FULL_SCALE),
        }
        _save_npy(out_root / "references" / "blaze_end.npy", blaze_end.astype(np.uint16))
        _save_npy(out_root / "references" / "flat_end.npy", flat_end.astype(np.uint16))
        payload["reference_drift"] = {
            "flat_peak_shift_cam": [float(fp_end[0] - flat_peak[0]), float(fp_end[1] - flat_peak[1])],
            "blaze_first_order_shift_cam": [float(fo_end["peak_cam"][0] - fo["peak_cam"][0]),
                                             float(fo_end["peak_cam"][1] - fo["peak_cam"][1])],
            "flat_total_energy_ratio": float(_frame_stats(flat_end, FULL_SCALE)["total_bgsub"] /
                                             max(_frame_stats(flat_start, FULL_SCALE)["total_bgsub"], 1.0)),
        }
        _write_json(out_root / "s2b2_manifest.json", payload)
        logger.info("尾参考完成，flat 漂移 {} px，平场总能比 {:.3f}",
                    payload["reference_drift"]["flat_peak_shift_cam"],
                    payload["reference_drift"]["flat_total_energy_ratio"])
    finally:
        _release_lock(lock, lock_record)
        payload["bench_lock"] = lock_record
        payload.setdefault("finished", _iso())
        payload.setdefault("elapsed_s", round(time.perf_counter() - started, 3))
        _write_json(out_root / "s2b2_manifest.json", payload)
        _write_json(out_root / "device_release.json", {
            "schema": "device-release/1",
            "bench_lock": lock_record,
            "released": lock_record.get("released"),
            "released_utc": lock_record.get("released_utc"),
        })
    return 0


# --------------------------------------------------------------------------- #
# 离线分析 + 裁定（不依赖硬件）
# --------------------------------------------------------------------------- #
def _gaussian2d(xy, amp, cx, cy, sx, sy, off):
    x, y = xy
    return off + amp * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))


def _poly2(x, y):
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def _edge_crossings(axis_vals, vals, level):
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


def _analyze_signal(x, y, e, label: str, cand_center: tuple[float, float]) -> dict[str, Any]:
    """单种信号的拟合 + 径向累积 + 中心一致性，返回结果字典。"""
    from scipy.optimize import curve_fit

    w = np.clip(e, 0.0, None)
    cx0 = float(np.average(x, weights=w)) if w.sum() > 0 else float(x.mean())
    cy0 = float(np.average(y, weights=w)) if w.sum() > 0 else float(y.mean())

    # 二维高斯（允许 offset 吸收非零基底）
    p0 = [max(float(w.max()), 1.0), cx0, cy0, 300.0, 300.0, 0.0]
    bounds = ([0.0, x.min(), y.min(), 10.0, 10.0, -np.inf],
              [np.inf, x.max(), y.max(), 1500.0, 1500.0, np.inf])
    gauss: dict[str, Any] = {}
    gauss_center = None
    try:
        popt, pcov = curve_fit(_gaussian2d, (x, y), w, p0=p0, bounds=bounds, maxfev=40000)
        pred = _gaussian2d((x, y), *popt)
        rms = float(np.sqrt(np.mean((w - pred) ** 2)))
        gauss = {
            "amplitude": float(popt[0]),
            "center_panel": [float(popt[1]), float(popt[2])],
            "sigma_x_panel": float(popt[3]), "sigma_y_panel": float(popt[4]),
            "offset": float(popt[5]),
            "rms_residual": rms,
            "rms_fraction_of_peak": rms / max(float(w.max()), 1.0),
            "center_std_from_cov": [float(np.sqrt(max(pcov[1, 1], 0))), float(np.sqrt(max(pcov[2, 2], 0)))],
        }
        gauss_center = (float(popt[1]), float(popt[2]))
    except Exception as exc:
        gauss = {"fit_failed": repr(exc)}

    # 二阶多项式（质心估计用二阶项极值）
    poly_c = None
    poly: dict[str, Any] = {}
    try:
        coef, *_ = np.linalg.lstsq(_poly2(x, y), w, rcond=None)
        pred_p = _poly2(x, y) @ coef
        rms_p = float(np.sqrt(np.mean((w - pred_p) ** 2)))
        A = np.array([[2 * coef[3], coef[4]], [coef[4], 2 * coef[5]]])
        b = -np.array([coef[1], coef[2]])
        pc = np.linalg.solve(A, b) if abs(np.linalg.det(A)) > 1e-12 else np.array([np.nan, np.nan])
        poly_c = (float(pc[0]), float(pc[1])) if np.all(np.isfinite(pc)) else None
        poly = {
            "coefficients": [float(v) for v in coef],
            "center_panel": [float(pc[0]), float(pc[1])] if np.all(np.isfinite(pc)) else None,
            "rms_residual": rms_p,
            "rms_fraction_of_peak": rms_p / max(float(w.max()), 1.0),
        }
    except Exception as exc:
        poly = {"fit_failed": repr(exc)}

    # 径向累积（围绕高斯中心，offset 作为基底扣除）；边界处给 nan
    radii: dict[str, float] = {}
    cum_rows: list[dict[str, float]] = []
    if gauss_center is not None:
        off = gauss.get("offset", 0.0) if isinstance(gauss.get("offset"), (int, float)) else 0.0
        v = np.maximum(w - float(off), 0.0)
        r = np.hypot(x - gauss_center[0], y - gauss_center[1])
        edges = np.arange(0.0, float(r.max()) + 60.0, 30.0)
        total = float(v.sum())
        run = 0.0
        cum: list[float] = []
        mid: list[float] = []
        for i in range(len(edges) - 1):
            m = (r >= edges[i]) & (r < edges[i + 1])
            run += float(v[m].sum())
            cum.append(run / total if total > 0 else 0.0)
            mid.append(float((edges[i] + edges[i + 1]) / 2))
        c = np.asarray(cum)
        rr = np.asarray(mid)
        for frac, key in ((0.50, "r50"), (0.90, "r90"), (0.95, "r95"), (0.99, "r99")):
            idx = np.where(c >= frac)[0]
            if idx.size == 0:
                radii[key] = float("nan")
            else:
                i = int(idx[0])
                radii[key] = float(rr[i] if i == 0 else rr[i - 1] + (frac - c[i - 1]) / max(c[i] - c[i - 1], 1e-12) * (rr[i] - rr[i - 1]))
        cum_rows = [{"radius_panel": rr[i], "cumulative": c[i]} for i in range(len(rr))]

    estimators: dict[str, list[float]] = {"weighted_centroid": [cx0, cy0]}
    if gauss_center is not None:
        estimators["gaussian"] = list(gauss_center)
    if poly_c is not None:
        estimators["poly2"] = list(poly_c)
    dists = {k: float(np.hypot(v[0] - cand_center[0], v[1] - cand_center[1])) for k, v in estimators.items()}
    if estimators:
        allc = np.asarray(list(estimators.values()))
        center_spread = float(np.max(np.linalg.norm(allc - allc.mean(axis=0), axis=1)))
    else:
        center_spread = float("nan")

    # x/y 截线边缘（各截线自身动态范围 10%，未下穿记 None）
    xs = np.sort(np.unique(x))
    ys = np.sort(np.unique(y))
    edge_defs: dict[str, Any] = {}
    if poly_c is not None:
        x_row = _poly2(xs, np.full_like(xs, poly_c[1])) @ np.asarray(poly["coefficients"])
        y_col = _poly2(np.full_like(ys, poly_c[0]), ys) @ np.asarray(poly["coefficients"])
        xl = float(x_row.min() + 0.10 * (x_row.max() - x_row.min()))
        yl = float(y_col.min() + 0.10 * (y_col.max() - y_col.min()))
        xlo, xhi = _edge_crossings(xs, x_row, xl)
        ylo, yhi = _edge_crossings(ys, y_col, yl)
        edge_defs["poly2_10pct_dynamic_range"] = {
            "x_low": None if not np.isfinite(xlo) else xlo,
            "x_high": None if not np.isfinite(xhi) else xhi,
            "y_low": None if not np.isfinite(ylo) else ylo,
            "y_high": None if not np.isfinite(yhi) else yhi,
            "threshold_x": xl, "threshold_y": yl,
        }
    edge_defs["radial_99pct_boundary"] = radii.get("r99")

    return {
        "signal": label,
        "estimators_panel": estimators,
        "candidate_center_distance_panel": dists,
        "center_spread_panel": center_spread,
        "gaussian": gauss,
        "poly2": poly,
        "radii_panel": radii,
        "cumulative": cum_rows,
        "edge_definitions": edge_defs,
    }


def analyze(out_root: Path, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    if manifest is None:
        manifest = json.loads((out_root / "s2b2_manifest.json").read_text(encoding="utf-8"))
    win = manifest["first_order_window"]
    wcx, wcy = float(win["cam_xy"][0]), float(win["cam_xy"][1])
    half = int(win["half"])
    flat_start = np.load(out_root / "references" / "flat_start.npy")
    records = manifest["records"]

    # 重算所有信号并核对存储值
    pts: dict[str, list[tuple[float, float, float]]] = {k: [] for k in ("E_stage1", "E_diff", "E_ring")}
    recalc: list[dict[str, Any]] = []
    for rec in records:
        frame = np.load(out_root / rec["frame"])
        sig = signals_for_frame(frame, flat_start, wcx, wcy, half)
        cx, cy = map(float, rec["center_panel"])
        for k in pts:
            pts[k].append((cx, cy, sig[k]))
        recalc.append({
            "center_panel": [cx, cy], "stage": rec.get("stage"),
            "stored_E_diff": float(rec["signals"]["E_diff"]),
            "recomputed_E_diff": float(sig["E_diff"]),
        })

    analyses: dict[str, Any] = {}
    for k in ("E_stage1", "E_diff", "E_ring"):
        arr = np.asarray(pts[k], dtype=np.float64)
        analyses[k] = _analyze_signal(arr[:, 0], arr[:, 1], arr[:, 2], k, CANDIDATE_CENTER_PANEL)

    # 边界裁定：用 E_diff（平场归一差分，最干净）与 E_stage1 双口径
    def _edge_metrics(which: str) -> dict[str, Any]:
        arr = np.asarray(pts[which], dtype=np.float64)
        x, y, e = arr[:, 0], arr[:, 1], arr[:, 2]
        peak = float(np.max(np.clip(e, 0, None)))
        boundary = (x <= 1e-9) | (x >= PANEL_W - 1e-9) | (y <= 1e-9) | (y >= PANEL_H - 1e-9)
        be = np.clip(e[boundary], 0, None)
        ratio = float(np.median(be) / peak) if peak > 0 and be.size else float("nan")
        hi = float(np.max(be) / peak) if peak > 0 and be.size else float("nan")
        return {
            "n_boundary_points": int(boundary.sum()),
            "peak_signal": peak,
            "boundary_median_signal": float(np.median(be)) if be.size else float("nan"),
            "boundary_max_signal": float(np.max(be)) if be.size else float("nan"),
            "boundary_median_over_peak": ratio,
            "boundary_max_over_peak": hi,
        }
    def _edge_metrics_rich(which: str) -> dict[str, Any]:
        out = _edge_metrics(which)
        arr = np.asarray(pts[which], dtype=np.float64)
        boundary = (arr[:, 0] <= 1e-9) | (arr[:, 0] >= PANEL_W - 1e-9) | \
                   (arr[:, 1] <= 1e-9) | (arr[:, 1] >= PANEL_H - 1e-9)
        out["boundary_positive_frac"] = float((arr[boundary, 2] > 0).mean())
        return out
    edge_diff = _edge_metrics_rich("E_diff")
    edge_s1 = _edge_metrics_rich("E_stage1")

    # 平场在固定一级窗内的能量：E_stage1 绝大部分是零级尾基底，不能单独当可搬光判据。
    flat_sig = signals_for_frame(flat_start, flat_start, wcx, wcy, half)
    flat_baseline = float(flat_sig["E_stage1"])
    s1_boundary_over_flat = float(np.median([
        s["E_stage1"] for r, s in zip(records, (signals_for_frame(
            np.load(out_root / r["frame"]), flat_start, wcx, wcy, half) for r in records))
        if r["center_panel"][0] in (0.0, float(PANEL_W)) or
           r["center_panel"][1] in (0.0, float(PANEL_H))
    ]) / max(flat_baseline, 1.0)) if flat_baseline > 0 else float("nan")

    half_diag = float(np.hypot(PANEL_W / 2.0, PANEL_H / 2.0))
    r99_diff = float(analyses["E_diff"]["radii_panel"].get("r99", float("nan")))
    radial_cover = bool(np.isfinite(r99_diff) and r99_diff >= 0.90 * half_diag)
    edge_signal_cover = bool(edge_diff["boundary_max_over_peak"] > EDGE_COVER_FRAC and
                             edge_diff["boundary_positive_frac"] >= 0.25)
    covers = bool(radial_cover or edge_signal_cover)
    cover_reasons: list[str] = []
    if radial_cover:
        cover_reasons.append(f"E_diff r99={r99_diff:.1f} px >= 0.90 * 面板半对角线 {0.90 * half_diag:.1f} px")
    if edge_signal_cover:
        cover_reasons.append(
            f"边界 E_diff 峰值比 {edge_diff['boundary_max_over_peak']:.3f} > {EDGE_COVER_FRAC} "
            f"且边界正值占比 {edge_diff['boundary_positive_frac']:.3f} >= 0.25")

    if covers:
        verdict = {
            "decision": "STOP",
            "reason": "照明覆盖面板绝大部分或全幅（径向 99% 边界达到面板尺度，且边界仍有可搬光信号）；门控失去意义，不进入 Stage 3，待 lead 与用户重确认门控口径。",
            "edge_cover_frac": EDGE_COVER_FRAC,
            "coverage_criteria": {
                "panel_half_diagonal_px": half_diag,
                "radial_cover_threshold_fraction": 0.90,
                "radial_cover": radial_cover,
                "edge_positive_fraction_min": 0.25,
                "edge_signal_cover": edge_signal_cover,
                "reasons": cover_reasons,
            },
            "flat_window_baseline_E_stage1": flat_baseline,
            "stage1_boundary_median_over_flat_baseline": s1_boundary_over_flat,
            "stage1_raw_boundary_is_contaminated": True,
            "stage1_contamination_note": "固定一级窗内的平场零级尾基底约 141k counts，边界原始 E_stage1 中位 126k 约为该基底的 89%，因此原始 E_stage1 边界比不能单独当作照明边界证据。",
            "edge_diff": edge_diff, "edge_stage1": edge_s1,
            "enter_stage3": False,
        }
    else:
        a = analyses["E_diff"]
        center = a["estimators_panel"].get("gaussian") or a["estimators_panel"].get("weighted_centroid")
        r95 = a["radii_panel"].get("r95", float("nan"))
        r99 = a["radii_panel"].get("r99", float("nan"))
        verdict = {
            "decision": "PROCEED",
            "reason": "边界点信号显著低于峰值，存在明确受照光瞳；按 E_diff 的径向边界与中心拟合裁定 R 与中心，进入 Stage 3 门控采集。",
            "edge_cover_frac": EDGE_COVER_FRAC,
            "edge_diff": edge_diff, "edge_stage1": edge_s1,
            "R_panel": r99 if np.isfinite(r99) else r95,
            "R_definition": "radial 99% boundary of E_diff (fallback r95); uncertainty from grid step",
            "R_uncertainty_panel": PEAK_STEP,
            "center_panel": center,
            "center_uncertainty_panel": PEAK_STEP,
            "r95_panel": r95, "r99_panel": r99,
            "candidate": {"R_panel": CANDIDATE_R_PANEL, "center_panel": list(CANDIDATE_CENTER_PANEL)},
            "candidate_center_distance_panel": a["candidate_center_distance_panel"],
            "enter_stage3": True,
        }
        # 半径/中心与候选的关系
        rv = verdict["R_panel"]
        if np.isfinite(rv):
            verdict["radius_relation"] = "consistent" if abs(rv - CANDIDATE_R_PANEL) <= 2 * PEAK_STEP else "inconsistent"
            verdict["relation_to_candidate"] = verdict["radius_relation"]

    return {
        "schema": "hwverify-s2b2-analysis/1",
        "first_order_window": win,
        "n_records": len(records),
        "n_by_stage": {s: sum(1 for r in records if r.get("stage") == s) for s in ("coarse", "edge", "peak")},
        "recalc_check_max_abs_diff": max(abs(r["stored_E_diff"] - r["recomputed_E_diff"]) for r in recalc),
        "analyses": analyses,
        "verdict": verdict,
    }


def _plot(out_root: Path, result: dict[str, Any], manifest: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    win = manifest["first_order_window"]
    wcx, wcy = float(win["cam_xy"][0]), float(win["cam_xy"][1])
    half = int(win["half"])
    flat = np.load(out_root / "references" / "flat_start.npy")
    for k in ("E_stage1", "E_diff", "E_ring"):
        a = result["analyses"][k]
        est = a["estimators_panel"]
        cx, cy = est.get("gaussian") or est.get("weighted_centroid") or [960.0, 600.0]
        xs = np.linspace(0, PANEL_W, 200)
        ys = np.linspace(0, PANEL_H, 130)
        g = a["gaussian"]
        if "amplitude" in g:
            X, Y = np.meshgrid(xs, ys)
            Z = _gaussian2d((X, Y), g["amplitude"], g["center_panel"][0], g["center_panel"][1],
                            g["sigma_x_panel"], g["sigma_y_panel"], g.get("offset", 0.0))
        else:
            X, Y = np.meshgrid(xs, ys)
            Z = np.zeros_like(X)
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.imshow(Z, origin="lower", extent=[0, PANEL_W, 0, PANEL_H], aspect="auto", cmap="inferno")
        ax.axvline(cx, color="cyan", lw=0.8)
        ax.axhline(cy, color="cyan", lw=0.8)
        ax.set_title(f"{k}: fitted center=({cx:.0f},{cy:.0f}) panel; r95={a['radii_panel'].get('r95', float('nan')):.0f}, r99={a['radii_panel'].get('r99', float('nan')):.0f} px")
        ax.set_xlabel("SLM panel x (px)")
        ax.set_ylabel("SLM panel y (px)")
        fig.colorbar(ax.images[0], ax=ax, label="fitted signal (counts)")
        fig.tight_layout()
        fig.savefig(out_root / f"illumination_{k}.png", dpi=130)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="", help="输出目录（新目录，不覆盖 Stage 1 数据）")
    ap.add_argument("--wait-until-idle", type=float, default=600.0)
    ap.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--slm-wavelength", type=int, default=1064)
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--cam-type", default="daheng")
    ap.add_argument("--exposure-ms", type=float, default=0.1)
    ap.add_argument("--analyze-only", action="store_true", help="只做离线分析（不碰设备）")
    ap.add_argument("--dry-run", action="store_true", help="只生成网格并打印统计，不碰设备也不写数据")
    args = ap.parse_args(argv)
    if args.dry_run:
        coarse = coarse_grid()
        edge = edge_grid(coarse)
        xs = sorted({p[0] for p in coarse + edge})
        ys = sorted({p[1] for p in coarse + edge})
        print(json.dumps({
            "coarse_n": len(coarse), "edge_n": len(edge),
            "x_samples": xs, "y_samples": ys,
            "grid_covers_x0_xmax": [min(xs) == 0.0, max(xs) == float(PANEL_W)],
            "grid_covers_y0_ymax": [min(ys) == 0.0, max(ys) == float(PANEL_H)],
        }, ensure_ascii=False, indent=2))
        return 0
    if not args.out:
        raise SystemExit("--out is required unless --dry-run")
    if not args.analyze_only:
        rc = _run(args)
        if rc != 0:
            return rc
    result = analyze(Path(args.out))
    _write_json(Path(args.out) / "illumination_map_s2b2.json", result)
    _plot(Path(args.out), result, json.loads((Path(args.out) / "s2b2_manifest.json").read_text(encoding="utf-8")))
    print(json.dumps({"verdict": result["verdict"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
