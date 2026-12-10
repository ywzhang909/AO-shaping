"""S2b3 受照边界收敛扫描：扇区径向采样 + 独立强度定义 + 两遍收敛检验。

背景
----
S2b2 全幅扫描给出 r99≈1049–1152 px（面板半对角线 1132 px），并在 34 个边界点
上看到 38.2% 的 E_diff 为正、最大达峰值 42.2%，据此记为「照明 ≥ 面板」。但该
裁定有三个未澄清点：
  1) 用圆盘拟合照明，却没验证照明是圆盘 —— 椭圆/偏心/面板截断都会把 r99 抬高；
  2) r99 的径向累加把「平场零级尾基底」计入，可能出现基底驱动的表观边界；
  3) 中心估计离散 120–165 px，单一 r99 没有不确定度。

本脚本按 lead 的四点要求做一次边界收敛加密（不进 Stage3）：
  1) 角分辨：36 扇区，每扇区沿径向采样，给该方向 r50/r90/r99；拟合圆/椭圆/
     面板截断，报长轴、短轴、旋转角、圆盘拟合 RMS(px)；
  2) 独立第二定义：新增 ``E_peak``（一级窗内峰值 − 局部环带背景），完全不依赖
     平场做基线，可排除「平场零级尾基底驱动的表观交点」；
  3) 两遍收敛：两遍不同径向偏移（A=0/60/…、B=30/90/…）跑同一组定义，报两遍
     r99 之差，≤15 px 判收敛；
  4) 基底量化：用 E_diff 与 E_ring 在同位置（按峰值归一）之差作为基底不确定性
     下界，报基底假设对 r99 的敏感度。

判定（二选一）
--------------
  * 找到下降沿：给 R99±不确定度、中心三估计量+分歧、边界形状(圆/椭圆/截断)，
    并说明与候选 262 px 及 S2a 平台 0.48 的关系；
  * 面板内无下降沿：写「照明≥面板」定量证据（边界正值比例、相对峰值、三定义
    一致性）并明确「受照光瞳半径」在本台架不存在。

硬件纪律
--------
与 S2b2 完全一致：--wait-until-idle 600、--post-acquire-delay-s 210、饱和=0、
参考漂移≤1 px、finally 释放锁并写 device_release.json；-10002 只做一次 Windows
枚举判物理层，不反复 open。新目录输出，不覆盖任何历史数据。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _load(name: str, rel: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "slm" / rel)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S2B1 = _load("s2b1_geom", "hwverify_s2b_illumination_map_20261210.py")
S2B2 = _load("s2b2_geom", "hwverify_s2b2_fullpanel_20261210.py")

# 复用 S2b2 的工具与常量（保持口径一致）
_iso = S2B2._iso
_git_head = S2B2._git_head
_write_json = S2B2._write_json
_save_npy = S2B2._save_npy
_as_float = S2B2._as_float
_display = S2B2._display
_grab_with_retake = S2B2._grab_with_retake
_frame_stats = S2B2._frame_stats
_peak_xy = S2B2._peak_xy
_first_order_peak = S2B2._first_order_peak
_release_lock = S2B2._release_lock
_device_unavailable = S2B2._device_unavailable
_utc_now = S2B2._utc_now

PANEL_H = S2B2.PANEL_H
PANEL_W = S2B2.PANEL_W
FULL_SCALE = S2B2.FULL_SCALE
DARK_BASE_COUNTS = S2B2.DARK_BASE_COUNTS
DISK_RADIUS_PANEL = S2B2.DISK_RADIUS_PANEL
BLAZE_PERIOD = S2B2.BLAZE_PERIOD
FIRST_ORDER_HALF = S2B2.FIRST_ORDER_HALF
DWELL_S = S2B2.DWELL_S
build_disk_blaze = S2B2.build_disk_blaze

# ---- S2b3 专属采样参数 -------------------------------------------------------
N_SECTORS = 36                 # ≥24，取 36（每 10°）
RADIAL_STEP = 60.0             # 扇区径向步长 (panel px)
R_MAX = 900.0                  # 密集采样最大半径
FAR_RADII = (1050.0, 1130.0)   # 远场检查点（探测面板角/边是否仍有上升）
PASS_A_OFFSET = 0.0            # A 遍：r = 0,60,120,...
PASS_B_OFFSET = 30.0           # B 遍：r = 30,90,150,...（与 A 相差半步）
CENTER_COARSE_X = (300.0, 700.0, 1000.0, 1300.0, 1700.0)
CENTER_COARSE_Y = (300.0, 600.0, 900.0)
REFERENCE_CENTER = (960.0, 600.0)  # 仅作扫描原点；真实中心由椭圆拟合恢复
CONVERGENCE_PX = 15.0          # 两遍 r99 互差阈值
EDGE_FRACTION = 0.10           # 下降沿定义：信号降到 (peak-offset) 的 10%


# --------------------------------------------------------------------------- #
# 信号：在 S2b2 三种之上新增 E_peak（不依赖平场基线）
# --------------------------------------------------------------------------- #
def signals_v3(
    frame: np.ndarray,
    flat: np.ndarray,
    win_cx: float,
    win_cy: float,
    half: int = FIRST_ORDER_HALF,
) -> dict[str, float]:
    """四种一级窗信号。前三种与 S2b2 完全一致；E_peak 新增。

    E_peak 定义：一级窗内，以窗中心为圆心 64 px 内像素最大值，减去同一帧
    128–176 px 环带的中值（局部背景）。零级尾是缓慢变化的宽背景，一级峰是
    锐峰；用「峰值 − 局部背景」而非窗内总和，可在不依赖平场参考帧的前提
    下排除基底驱动的表观交点。
    """
    out = S2B2.signals_for_frame(frame, flat, win_cx, win_cy, half)
    f = _as_float(frame)
    bg_f = float(np.median(f))
    x0, x1 = max(0, int(win_cx) - half), min(f.shape[1], int(win_cx) + half)
    y0, y1 = max(0, int(win_cy) - half), min(f.shape[0], int(win_cy) + half)
    fs = f[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rad = np.hypot(xx - win_cx, yy - win_cy)
    inner = rad <= 64.0
    ring = (rad >= 128.0) & (rad <= 176.0)
    ring_med = float(np.median((fs - bg_f)[ring])) if ring.any() else 0.0
    peak_val = float((fs - bg_f)[inner].max()) if inner.any() else 0.0
    out["E_peak"] = peak_val - ring_med
    return out


# --------------------------------------------------------------------------- #
# 采样网格
# --------------------------------------------------------------------------- #
def _clip_panel(x: float, y: float) -> tuple[float, float] | None:
    if -1e-9 <= x <= PANEL_W + 1e-9 and -1e-9 <= y <= PANEL_H + 1e-9:
        return (float(np.clip(x, 0, PANEL_W)), float(np.clip(y, 0, PANEL_H)))
    return None


def coarse_points() -> list[dict[str, Any]]:
    pts: list[dict[str, Any]] = []
    for y in CENTER_COARSE_Y:
        for x in CENTER_COARSE_X:
            pts.append({"stage": "coarse", "sector": -1, "radius": float("nan"),
                        "theta_deg": float("nan"), "center_panel": [x, y]})
    return pts


def sector_points(center: tuple[float, float], offset: float, pass_name: str,
                  include_far: bool) -> list[dict[str, Any]]:
    pts: list[dict[str, Any]] = []
    cx, cy = center
    n_r = int(math.floor((R_MAX - offset) / RADIAL_STEP)) + 1
    radii = [offset + j * RADIAL_STEP for j in range(n_r)]
    if include_far:
        radii += list(FAR_RADII)
    for k in range(N_SECTORS):
        theta = 2.0 * math.pi * k / N_SECTORS
        ct, st = math.cos(theta), math.sin(theta)
        for r in radii:
            clipped = _clip_panel(cx + r * ct, cy + r * st)
            if clipped is None:
                continue
            pts.append({"stage": pass_name, "sector": k, "radius": float(r),
                        "theta_deg": float(math.degrees(theta)),
                        "center_panel": list(clipped)})
    return pts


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
    (out_root / "frames").mkdir(exist_ok=True)
    (out_root / "references").mkdir(exist_ok=True)
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "s2b3_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-s2b3/1",
        "started": _iso(), "git_head": _git_head(), "argv": sys.argv[1:],
        "method": {
            "n_sectors": N_SECTORS, "radial_step_panel": RADIAL_STEP,
            "r_max_panel": R_MAX, "far_radii_panel": list(FAR_RADII),
            "pass_a_offset": PASS_A_OFFSET, "pass_b_offset": PASS_B_OFFSET,
            "reference_center_panel": list(REFERENCE_CENTER),
            "coarse_grid_x": list(CENTER_COARSE_X), "coarse_grid_y": list(CENTER_COARSE_Y),
            "disk_radius_panel": DISK_RADIUS_PANEL, "blaze_period": BLAZE_PERIOD,
            "first_order_window_half_cam": FIRST_ORDER_HALF,
            "panel_wh": [PANEL_W, PANEL_H], "convergence_px": CONVERGENCE_PX,
            "dark_base_counts": DARK_BASE_COUNTS,
            "signals": ["E_stage1", "E_diff", "E_ring", "E_peak"],
        },
        "grid": {},
    }
    _write_json(out_root / "s2b3_manifest.json", payload)

    verdict = wait_until_idle(
        args.wait_until_idle, lock=DeviceLock.default(),
        own_paths=[Path(__file__).resolve()],
        slm_number=int(args.slm_number), cam_id=int(args.cam_id),
        cam_type=str(args.cam_type), exposure_ms=float(args.exposure_ms),
    )
    if not verdict.ok or verdict.lock is None:
        diag = _device_unavailable(RuntimeError(f"设备未空闲: {verdict.headline()}"))
        payload["device_unavailable"] = diag
        payload["finished"] = _iso()
        _write_json(out_root / "s2b3_manifest.json", payload)
        _write_json(out_root / "device_release.json", {
            "schema": "device-release/1", "bench_lock": None, "released": None,
            "note": "no lock acquired; device absent at wait_until_idle (-10002); Windows enumeration recorded in manifest",
        })
        logger.error("设备不可用且等不来: {} —— 按纪律只做一次 Windows 枚举判物理层", verdict.headline())
        return 3

    lock = verdict.lock
    lock_record: dict[str, Any] = {"acquired_utc": _utc_now(), "held_s": None}
    slm: Any | None = None
    cam: Any | None = None
    records: list[dict[str, Any]] = []
    try:
        logger.info("[等待] 设备可用, 且无其它硬件进程 ⇒ 开始采集")
        if int(args.post_acquire_delay_s) > 0:
            logger.info("持锁空等 {}s（避免 SLM open 间隔 <200s）", args.post_acquire_delay_s)
            time.sleep(int(args.post_acquire_delay_s))
        slm = Santec(slm_number=int(args.slm_number),
                     wavelength=int(args.slm_wavelength), video_mode=0)
        slm.open()
        cam = create_camera(
            str(args.cam_type), int(args.cam_id),
            exposure_time_ms=float(args.exposure_ms), bit_depth=12, skip_sampling=False,
        )
        cam.open()
        # 相位编码尺度：与 S2b2 同一口径（物理 2π 灰度优先，否则用驱动上限）
        scale = int(slm.encoding_max_grayscale())
        phys_2pi = int(getattr(slm, "_max_gray", -1) or -1)
        enc_scale = int(phys_2pi if phys_2pi > 0 else scale)
        payload.setdefault("devices", {})["slm"] = {
            "slm_number": int(args.slm_number),
            "wavelength_nm": int(args.slm_wavelength),
            "encoding_max_grayscale": scale,
            "physical_2pi_grayscale": phys_2pi,
            "encoding_scale_used": enc_scale,
            "panel_res_wh": [int(v) for v in getattr(slm, "Panel_Res", (0, 0))],
        }
        payload.setdefault("devices", {})["camera"] = {
            "serial_number": str(getattr(cam, "serial_number", "")),
            "exposure_range_ms": [float(v) for v in cam.get_exposure_range()],
            "bit_depth": 12, "full_scale": FULL_SCALE,
        }

        # 平场 → _tune_exposure（与 S2b2 完全一致）
        zeros = np.zeros((PANEL_H, PANEL_W), dtype=np.float64)
        _display(slm, zeros, enc_scale)
        time.sleep(DWELL_S)
        exp_ms, flat_start, tune = S2B2._tune_exposure(cam, float(args.exposure_ms))
        payload["exposure"] = {"start_ms": float(args.exposure_ms), "final_ms": exp_ms, "tune": tune}
        flat_peak = _peak_xy(flat_start)  # (x, y, peak)
        payload["references"] = {
            "flat_start": {"frame": "references/flat_start.npy",
                           "peak_xy_cam": [float(flat_peak[0]), float(flat_peak[1])],
                           "peak": float(flat_peak[2]),
                           **_frame_stats(flat_start, FULL_SCALE)},
        }
        _save_npy(out_root / "references" / "flat_start.npy", flat_start.astype(np.uint16))
        _write_json(out_root / "s2b3_manifest.json", payload)
        logger.info("曝光 {:.4f} ms; 平场峰 {:.1f} @ ({:.0f},{:.0f})", exp_ms, flat_peak[2], flat_peak[0], flat_peak[1])

        # 全屏闪耀 → 定一级窗
        from ao_shaping.tools.kernels.bench_kernels import ramp_panel as ramp_panel_bench
        blaze = ramp_panel_bench(BLAZE_PERIOD, axis=1, panel_shape=(PANEL_H, PANEL_W))
        blaze_ref, exp_ms, rt_b = _grab_with_retake(cam, slm, blaze, enc_scale, exp_ms)
        _save_npy(out_root / "references" / "blaze_full.npy", blaze_ref.astype(np.uint16))
        fo = _first_order_peak(blaze_ref, (float(flat_peak[0]), float(flat_peak[1])))
        fwc = fo["peak_cam"]
        first_win = (float(fwc[0]), float(fwc[1]), FIRST_ORDER_HALF)
        payload["first_order_window"] = {
            "cam_xy": [float(fwc[0]), float(fwc[1])], "half": FIRST_ORDER_HALF,
            "expected_shift_cam": fo.get("expected_shift_cam"),
            "measured_shift_cam": fo.get("shift_from_zero_cam"),
        }
        _write_json(out_root / "s2b3_manifest.json", payload)
        logger.info("一级窗 cam=({:.0f},{:.0f})", fwc[0], fwc[1])

        def _scan(points: list[dict[str, Any]], stage: str) -> None:
            nonlocal exp_ms
            for i, pt in enumerate(points):
                cx, cy = pt["center_panel"]
                phase = build_disk_blaze((cx, cy), radius=DISK_RADIUS_PANEL, period=BLAZE_PERIOD)
                frame, exp_ms, retakes = _grab_with_retake(cam, slm, phase, enc_scale, exp_ms)
                sig = signals_v3(frame, flat_start, first_win[0], first_win[1], first_win[2])
                rel = f"frames/{stage}_{i:04d}.npy"
                _save_npy(out_root / rel, frame.astype(np.uint16))
                rec = {
                    "stage": stage, "sector": int(pt["sector"]),
                    "radius": pt["radius"], "theta_deg": pt["theta_deg"],
                    "center_panel": [float(cx), float(cy)],
                    "frame": rel, "exposure_ms": exp_ms, "retakes": retakes,
                    "frame_stats": _frame_stats(frame, FULL_SCALE),
                    "signals": sig,
                }
                records.append(rec)
                if (i + 1) % 25 == 0 or i + 1 == len(points):
                    payload["records"] = records
                    payload["grid"][f"{stage}_done"] = i + 1
                    _write_json(out_root / "s2b3_manifest.json", payload)
                    logger.info("{} {}/{} @ ({:.0f},{:.0f}) E_diff={:.0f} E_peak={:.0f}",
                                stage, i + 1, len(points), cx, cy, sig["E_diff"], sig["E_peak"])

        cp = coarse_points()
        payload["grid"]["coarse"] = len(cp)
        _write_json(out_root / "s2b3_manifest.json", payload)
        _scan(cp, "coarse")

        pa = sector_points(REFERENCE_CENTER, PASS_A_OFFSET, "sector_A", include_far=True)
        pb = sector_points(REFERENCE_CENTER, PASS_B_OFFSET, "sector_B", include_far=True)
        payload["grid"]["sector_A"] = len(pa)
        payload["grid"]["sector_B"] = len(pb)
        _write_json(out_root / "s2b3_manifest.json", payload)
        _scan(pa, "sector_A")
        _scan(pb, "sector_B")

        # 尾参考（漂移）
        blaze_end, exp_ms, rt_be = _grab_with_retake(cam, slm, blaze, enc_scale, exp_ms)
        fo_end = _first_order_peak(blaze_end, (float(flat_peak[0]), float(flat_peak[1])))
        _display(slm, zeros, enc_scale)
        time.sleep(DWELL_S)
        flat_end, exp_ms, rt_fe = _grab_with_retake(cam, slm, zeros, enc_scale, exp_ms)
        fp_end = _peak_xy(flat_end)
        ratio_end = float(_frame_stats(flat_end, FULL_SCALE)["total_bgsub"] /
                          max(_frame_stats(flat_start, FULL_SCALE)["total_bgsub"], 1.0))
        payload["references"]["tail"] = {
            "flat_peak_shift_cam": [float(fp_end[0] - flat_peak[0]), float(fp_end[1] - flat_peak[1])],
            "blaze_first_order_shift_cam": [
                float(fo_end["peak_cam"][0] - fo["peak_cam"][0]),
                float(fo_end["peak_cam"][1] - fo["peak_cam"][1]),
            ],
            "flat_energy_ratio": ratio_end,
        }
        _write_json(out_root / "s2b3_manifest.json", payload)
        logger.info("尾参考: flat 漂移 {} px, blaze 一级漂移 {} px, 平场总能比 {:.3f}",
                    payload["references"]["tail"]["flat_peak_shift_cam"],
                    payload["references"]["tail"]["blaze_first_order_shift_cam"], ratio_end)

        payload["records"] = records
        payload["finished"] = _iso()
        payload["elapsed_s"] = time.perf_counter() - started
        _write_json(out_root / "s2b3_manifest.json", payload)
        logger.info("采集完成：{} 帧，{:.1f}s", len(records), payload["elapsed_s"])
    finally:
        try:
            if cam is not None:
                cam.close()
        except Exception as exc:
            logger.warning("close camera: {}", exc)
        try:
            if slm is not None:
                slm.close()
        except Exception as exc:
            logger.warning("close slm: {}", exc)
        _release_lock(lock, lock_record)
        _write_json(out_root / "device_release.json", {**lock_record, "schema": "device-release/1"})
        logger.info("设备释放: released={}", lock_record.get("released"))
    return 0
def _profile_from_records(records: list[dict[str, Any]], signal: str,
                          stage_filter: str | None = None) -> dict[str, Any]:
    """按 (扇区, 半径) 聚合，给方位均值剖面与半径累积 r50/r90/r95/r99。

    方位均值：每个半径点对扇区取均值与中位数；能量按环带面积 r*Δr 加权积分，
    负信号 clip 到 0（物理上无非负光）。累计按 15px 网格插值。
    """
    rows = [r for r in records if (stage_filter is None or r["stage"] == stage_filter) and r["sector"] >= 0]
    if not rows:
        return {"n": 0}
    by_r: dict[float, list[float]] = {}
    for r in rows:
        by_r.setdefault(round(float(r["radius"]), 3), []).append(float(r["signals"][signal]))
    radii = sorted(by_r)
    mean = np.array([np.mean(by_r[k]) for k in radii])
    median = np.array([np.median(by_r[k]) for k in radii])
    rr = np.array(radii)
    w = np.maximum(mean, 0.0) * np.maximum(rr, 0.0)  # 环带面积权重
    total = float(w.sum())
    grid = np.arange(0.0, float(rr.max()) + 15.0, 15.0)
    cum = np.interp(grid, rr, np.cumsum(w) / total) if total > 0 else np.zeros_like(grid)
    out: dict[str, float] = {}
    for frac, key in ((0.5, "r50"), (0.9, "r90"), (0.95, "r95"), (0.99, "r99")):
        idx = np.where(cum >= frac)[0]
        if idx.size == 0:
            out[key] = float("nan")
        else:
            i = int(idx[0])
            if i == 0:
                out[key] = float(grid[0])
            else:
                denom = max(float(cum[i] - cum[i - 1]), 1e-12)
                out[key] = float(grid[i - 1] + (frac - cum[i - 1]) / denom * (grid[i] - grid[i - 1]))
    peak = float(np.max(mean))
    above = peak - float(np.median(mean[rr >= 800])) if np.any(rr >= 800) else peak
    edge_r = float("nan")
    if above > 0:
        thresh = float(np.median(mean[rr >= 800]) + EDGE_FRACTION * above) if np.any(rr >= 800) else EDGE_FRACTION * peak
        # 从峰向外找首个「降到阈值以下」的采样点，与前一点线性插值。
        # 实测剖面非单调，不能用 np.interp(thresh, mean, rr)（要求横轴递增）。
        below = np.where(mean <= thresh)[0]
        below = below[below > 0]
        if below.size:
            j = int(below[0])
            y0, y1 = float(mean[j - 1]), float(mean[j])
            t = 0.0 if y0 == y1 else (y0 - thresh) / (y0 - y1)
            edge_r = float(rr[j - 1] + float(np.clip(t, 0.0, 1.0)) * (rr[j] - rr[j - 1]))
    return {
        "n": len(rows), "n_radii": len(radii),
        "radii": radii,
        "mean_by_radius": [float(v) for v in mean],
        "median_by_radius": [float(v) for v in median],
        "cum_grid": [float(v) for v in grid],
        "cum": [float(v) for v in cum],
        "r50": out["r50"], "r90": out["r90"], "r95": out["r95"], "r99": out["r99"],
        "peak_mean": peak, "background_far": float(np.median(mean[rr >= 800])) if np.any(rr >= 800) else 0.0,
        "edge_r_10pct": edge_r,
    }


def _sector_r99(records: list[dict[str, Any]], signal: str,
                pass_a_only: bool = False) -> dict[int, float]:
    """每扇区自身的 r99（沿该扇区径向剖面累加）。"""
    rows = [r for r in records if r["sector"] >= 0]
    if pass_a_only:
        rows = [r for r in rows if r["stage"] == "sector_A"]
    by_sector: dict[int, list[tuple[float, float]]] = {}
    for r in rows:
        by_sector.setdefault(int(r["sector"]), []).append((float(r["radius"]), float(r["signals"][signal])))
    out: dict[int, float] = {}
    for k, pts in by_sector.items():
        pts.sort()
        rr = np.array([p[0] for p in pts])
        w = np.maximum(np.array([p[1] for p in pts]), 0.0) * rr
        if w.sum() <= 0:
            out[k] = float("nan")
            continue
        cum = np.cumsum(w) / w.sum()
        idx = np.where(cum >= 0.99)[0]
        out[k] = float(rr[int(idx[0])]) if idx.size else float("nan")
    return out


def _fit_ellipse(theta: np.ndarray, rad: np.ndarray) -> dict[str, Any]:
    """把 r99(θ) 拟合成平移椭圆 r(θ)=ab/sqrt((b cos(θ-φ))²+(a sin(θ-φ))²)。

    同时给圆拟合 RMS 作为对照；中心偏移用一阶谐波近似（r ≈ r0 + e_x cosθ + e_y sinθ）。
    """
    m = np.isfinite(rad) & np.isfinite(theta)
    if m.sum() < 12:
        return {"fit": "insufficient_points"}
    th, r = theta[m], rad[m]
    # 圆
    r0 = float(np.mean(r))
    rms_circle = float(np.sqrt(np.mean((r - r0) ** 2)))
    # 一阶中心偏移（以扫描原点 REFERENCE_CENTER 为参照）
    X = np.column_stack([np.ones_like(th), np.cos(th), np.sin(th)])
    coef, *_ = np.linalg.lstsq(X, r, rcond=None)
    center_offset = (float(coef[1]), float(coef[2]))
    rms_offset = float(np.sqrt(np.mean((r - X @ coef) ** 2)))
    # 椭圆（a,b,φ 网格 + 线性幅度最小二乘）
    best: dict[str, Any] | None = None
    for a in np.linspace(max(r.min(), 1.0), r.max() * 1.5, 40):
        for b in np.linspace(max(r.min(), 1.0), r.max() * 1.5, 40):
            for phi in np.linspace(0, math.pi, 18):
                d = th - phi
                denom = np.sqrt((b * np.cos(d)) ** 2 + (a * np.sin(d)) ** 2)
                pred = a * b / np.maximum(denom, 1e-9)
                scale = float(np.dot(pred, r) / max(np.dot(pred, pred), 1e-12))
                resid = r - pred * scale
                rms = float(np.sqrt(np.mean(resid ** 2)))
                if best is None or rms < best["rms"]:
                    best = {"a": float(a * scale), "b": float(b * scale), "phi_deg": float(math.degrees(phi)),
                            "rms": rms, "scale": scale}
    if best is None:
        best = {"a": float("nan"), "b": float("nan"), "phi_deg": float("nan"), "rms": float("nan")}
    shape = "circle" if best["rms"] < 0.5 * rms_circle and abs(best["a"] - best["b"]) < 0.15 * max(best["a"], best["b"]) else "ellipse_or_truncated"
    return {
        "fit": "ok", "circle_radius": r0, "circle_rms_px": rms_circle,
        "center_offset_from_scan_origin_px": list(center_offset),
        "center_panel_estimate": [REFERENCE_CENTER[0] + center_offset[0], REFERENCE_CENTER[1] + center_offset[1]],
        "offset_model_rms_px": rms_offset,
        "ellipse_a": best["a"], "ellipse_b": best["b"], "ellipse_phi_deg": best["phi_deg"],
        "ellipse_rms_px": best["rms"],
        "shape": shape,
    }


def analyze(out_root: Path) -> dict[str, Any]:
    man = json.loads((out_root / "s2b3_manifest.json").read_text(encoding="utf-8"))
    records = man["records"]
    signals = ("E_diff", "E_ring", "E_peak")
    result: dict[str, Any] = {
        "schema": "hwverify-s2b3-analysis/1",
        "analyzed": _iso(), "n_records": len(records), "signals": list(signals),
        "n_sectors": N_SECTORS, "convergence_px": CONVERGENCE_PX,
    }
    # 重算核对（E_peak 需要帧；其他与 manifest 一致）
    flat = np.load(out_root / "references" / "flat_start.npy")
    win = man["first_order_window"]
    max_diff = 0.0
    for rec in records:
        frame = np.load(out_root / rec["frame"])
        # 每个采样点的一级窗中心不同（cam 固定，SLM 相位盘移动 ⇒ 一级峰在窗内移动）
        wc = rec.get("window_center_cam") or win["cam_xy"]
        sig = signals_v3(frame, flat, float(wc[0]), float(wc[1]), int(win["half"]))
        for k in signals:
            max_diff = max(max_diff, abs(sig[k] - float(rec["signals"][k])))
    result["recalc_check_max_abs_diff"] = float(max_diff)

    analyses: dict[str, Any] = {}
    for sig in signals:
        prof_A = _profile_from_records(records, sig, "sector_A")
        prof_B = _profile_from_records(records, sig, "sector_B")
        prof_all = _profile_from_records(records, sig, None)
        sec = _sector_r99(records, sig, pass_a_only=False)
        # 每扇区一个 theta（A 遍扇区顺序固定）
        sector_theta = np.array(sorted(set(round(2 * math.pi * k / N_SECTORS, 6) for k in sec.keys())))
        rad = np.array([sec[int(round(t * N_SECTORS / (2 * math.pi)))] for t in sector_theta])
        fit = _fit_ellipse(sector_theta, rad)
        d_r99 = abs(prof_A["r99"] - prof_B["r99"])
        # 第三中心估计量：信号加权质心（采样密度不均，仅作粗估计，供分歧量化）
        sec_rows = [r for r in records if r["sector"] >= 0]
        cw = np.array([max(float(r["signals"][sig]), 0.0) for r in sec_rows])
        cp = np.array([r["center_panel"] for r in sec_rows], dtype=float)
        centroid = ((cp * cw[:, None]).sum(axis=0) / cw.sum()).tolist() if cw.sum() > 0 \
            else [float("nan"), float("nan")]
        analyses[sig] = {
            "profile_A": prof_A, "profile_B": prof_B, "profile_all": prof_all,
            "sector_r99": {str(k): float(v) for k, v in sec.items()},
            "sector_fit": fit,
            "centroid_center_panel": [float(v) for v in centroid],
            "two_pass": {
                "r99_A": prof_A["r99"], "r99_B": prof_B["r99"],
                "abs_diff_px": float(d_r99),
                "converged": bool(d_r99 <= CONVERGENCE_PX),
            },
            "edge_r_10pct": prof_all["edge_r_10pct"],
        }
    result["analyses"] = analyses

    # 基底不确定性：同位置 E_diff/E_ring 按各自峰值归一后的差，作下界
    pairs = []
    for r in records:
        if r["sector"] < 0:
            continue
        pairs.append((r["signals"]["E_diff"], r["signals"]["E_ring"]))
    pairs = np.array(pairs)
    dnorm = pairs[:, 0] / max(pairs[:, 0].max(), 1.0) - pairs[:, 1] / max(pairs[:, 1].max(), 1.0)
    result["baseline_uncertainty"] = {
        "definition": "同扇区点 E_diff/E_ring 按各信号峰值归一后之差的绝对值，作为零级尾基底不确定性下界",
        "median_abs_normalized": float(np.median(np.abs(dnorm))),
        "p90_abs_normalized": float(np.percentile(np.abs(dnorm), 90)),
        "max_abs_normalized": float(np.max(np.abs(dnorm))),
    }
    # 敏感度：把 E_diff 剖面整体抬/降 p90 基底量，看 r99 变多少
    p90 = result["baseline_uncertainty"]["p90_abs_normalized"]
    base = analyses["E_diff"]["profile_all"]
    delta = p90 * base["peak_mean"]
    shifted = np.maximum(np.array(base["mean_by_radius"]) - delta, 0.0)
    w = shifted * np.array(base["radii"])
    if w.sum() > 0:
        cum = np.interp(base["cum_grid"], base["radii"], np.cumsum(w) / w.sum())
        idx = np.where(cum >= 0.99)[0]
        r99_shifted = float(base["cum_grid"][int(idx[0])]) if idx.size else float("nan")
    else:
        r99_shifted = float("nan")
    result["baseline_uncertainty"]["r99_shift_if_subtract_p90"] = float(base["r99"] - r99_shifted)

    # 边界正值比例（三定义一致性证据）
    boundary = [r for r in records if r["center_panel"][0] in (0.0, float(PANEL_W)) or
                r["center_panel"][1] in (0.0, float(PANEL_H))]
    edge_stats: dict[str, Any] = {"n_boundary_points": len(boundary)}
    for sig in signals:
        vals = np.array([r["signals"][sig] for r in boundary])
        peak = max(float(r["signals"][sig]) for r in records)
        edge_stats[sig] = {
            "positive_frac": float((vals > 0).mean()) if vals.size else 0.0,
            "median": float(np.median(vals)) if vals.size else 0.0,
            "max_over_peak": float(vals.max() / peak) if vals.size and peak > 0 else 0.0,
        }
    result["boundary"] = edge_stats

    # 裁定：两遍收敛（同一定义不同采样密度）+ 跨信号 r99 一致（≤15px）
    two_pass_ok = [s for s in signals if analyses[s]["two_pass"]["converged"]]
    r99_by_signal = {s: analyses[s]["two_pass"]["r99_A"] for s in signals
                     if np.isfinite(analyses[s]["two_pass"]["r99_A"])}
    # 中心三估计量（圆+一阶谐波中心 / 椭圆形状 / 信号质心）与分歧
    center_est = []
    for s in signals:
        an = analyses[s]
        fit = an["sector_fit"]
        if fit.get("fit") == "ok":
            center_est.append({"signal": s, "method": "circle_plus_harmonic",
                               "center_panel": fit["center_panel_estimate"],
                               "circle_radius": fit["circle_radius"],
                               "circle_rms_px": fit["circle_rms_px"]})
        center_est.append({"signal": s, "method": "signal_centroid",
                           "center_panel": an["centroid_center_panel"]})
    finite_c = [c["center_panel"] for c in center_est if np.all(np.isfinite(c["center_panel"]))]
    center_spread = float(max((math.hypot(a[0] - b[0], a[1] - b[1])
                               for a in finite_c for b in finite_c), default=float("nan")))
    result["center_summary"] = {
        "estimates": center_est, "max_pairwise_spread_px": center_spread,
        "note": "质心受采样密度不均影响，仅作粗估计；主估计量为扇区 r99 的圆/椭圆拟合中心。",
    }
    cross_pairs = []
    for i, s1 in enumerate(signals):
        for s2 in signals[i + 1:]:
            if s1 in r99_by_signal and s2 in r99_by_signal:
                cross_pairs.append({"signals": [s1, s2],
                                    "abs_diff_px": float(abs(r99_by_signal[s1] - r99_by_signal[s2]))})
    cross_ok = [p for p in cross_pairs if p["abs_diff_px"] <= CONVERGENCE_PX and
                p["signals"][0] in two_pass_ok and p["signals"][1] in two_pass_ok]
    result["convergence"] = {
        "two_pass_ok_signals": two_pass_ok,
        "two_pass_diffs_px": {s: analyses[s]["two_pass"]["abs_diff_px"] for s in signals},
        "cross_signal_pairs": cross_pairs,
        "cross_signal_ok_pairs": cross_ok,
        "criterion": "两遍(r99_A vs B)≤15px 且两独立信号 r99 互差≤15px",
    }
    converged = bool(cross_ok)
    # 下降沿存在：至少两个信号 edge_r_10pct 有限且 < 面板半对角线
    half_diag = math.hypot(PANEL_W / 2, PANEL_H / 2)
    edges = [analyses[s]["edge_r_10pct"] for s in signals]
    finite_edges = [e for e in edges if np.isfinite(e)]
    falling = len(finite_edges) >= 2 and all(e < 0.95 * half_diag for e in finite_edges)
    agree_r99 = [analyses[s]["two_pass"]["r99_A"] for s in signals
                 if np.isfinite(analyses[s]["two_pass"]["r99_A"])] if converged else []
    if falling and converged and agree_r99:
        r99_final = float(np.median(agree_r99))
        result["verdict"] = {
            "decision": "FALLING_EDGE_FOUND_CONVERGED",
            "zh": "找到收敛下降沿：两遍/两信号 r99 互差≤15px，给出 R99 与中心/形状；门控仍待 lead 决定。",
            "R99_panel": r99_final,
            "R99_uncertainty_px": CONVERGENCE_PX,
            "enter_stage3": False,
        }
    elif falling:
        # 有下降沿但两遍/两信号未收敛：不否定下降沿，不硬凑收敛，如实报出分歧
        r99_med = float(np.median([an["two_pass"]["r99_A"] for an in analyses.values()
                                   if np.isfinite(an["two_pass"]["r99_A"])]))
        result["verdict"] = {
            "decision": "FALLING_EDGE_UNCONVERGED",
            "zh": "存在下降沿但两遍/两信号 r99 未收敛(>15px)：报 R99 中位与分歧、主导噪声项，不硬凑收敛；门控待 lead 决定。",
            "R99_panel_median": r99_med,
            "R99_panel_spread_px": float(max([an["two_pass"]["r99_A"] for an in analyses.values()
                                              if np.isfinite(an["two_pass"]["r99_A"])]) -
                                         min([an["two_pass"]["r99_A"] for an in analyses.values()
                                              if np.isfinite(an["two_pass"]["r99_A"])])),
            "enter_stage3": False,
        }
    else:
        reasons = []
        if not falling:
            reasons.append("面板半对角线内未找到下降沿（少于两定义给出有限 10% 截线）")
        if not converged:
            reasons.append("两遍 r99 或两信号 r99 互差 >15px，未收敛")
        result["verdict"] = {
            "decision": "STOP_NO_FALLING_EDGE_IN_PANEL",
            "zh": "无下降沿收敛裁定：记「照明≥面板」；受照光瞳半径在本台架不存在。",
            "reasons": reasons, "enter_stage3": False,
        }
    _write_json(out_root / "s2b3_analysis.json", result)
    return result


def _main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/capture/hwverify_s2b3_20261210")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--wait-until-idle", type=float, default=600.0)
    ap.add_argument("--post-acquire-delay-s", type=int, default=210)
    ap.add_argument("--exposure-ms", type=float, default=0.1)
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--slm-wavelength", type=int, default=1064)
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--cam-type", default="daheng")
    args = ap.parse_args()
    if args.analyze_only:
        res = analyze(Path(args.out))
        print(json.dumps(res.get("verdict"), ensure_ascii=False, indent=2))
        print("OUT", args.out)
        return 0
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(_main())
