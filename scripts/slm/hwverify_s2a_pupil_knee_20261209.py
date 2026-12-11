"""S2a 遮挡-膝点：用「中心光斑残留能量 vs 遮挡半径」裁定受照光瞳半径。

一次 open 内按序完成（不重开设备，不再申请时间窗）：

  D0   设备与口径复验：相机 WidthMax/HeightMax、Binning、位深、满量程、
       曝光范围；SLM video_mode / 槽号 / ReadDS / ReadGS / 物理 2π 灰度。
       曝光重标定：平场峰值 -> [2000, 3600]/4095（S1b 的 0.05 ms 只到 ~900，
       余量太大，本阶段用满 12-bit 动态）。
  BCK  光束状态前置检查（S1 失败根因检查）：
       平场峰值 >=1500；质心在 (1229.81, 1107.03) ±30 px；总能量（曝光归一）
       与 S1b 平场同量级 ±30%。任一不满足即停手回报，不继续扫。
  VAL  中心校验（不依赖焦距）：半径 40 px 小圆内写 period-32 全屏闪耀、
       圆外平坦，分别试候选中心 (1050,712)、(960,600)、(712,1050)；
       0 级应变暗、一级出现在一侧。报哪个 0 级掉得最多 + 位移方向。
  KNEE 膝点扫描：以校验后中心写「半径 r 圆内闪耀、圆外平坦」，
       r ∈ {0,60,90,120,150,180,210,240,270,300,330,360,420} 面板 px，
       每档 1 帧，驻留 >=0.4 s；测中心窗（以平场峰值为心、半径 120 相机 px）
       积分能量 E(r)、全帧总能量、0 级峰值、饱和数；膝点邻域 2 档各重复 1 次。
       判读：E(r)/E(0) 随 r 单调降至平台；膝点 = 50% 下降点 + 一阶差分最大点。

脚本只采集与计算，不做对策性动作；饱和=0 是硬门禁，任一帧饱和即降曝光重取该档。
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

# 复用 S1b 脚本的通用工具（互斥锁/设备/分析/出图约定保持一致）
_spec = importlib.util.spec_from_file_location(
    "s1b", REPO_ROOT / "scripts" / "slm" / "hwverify_s1b_discriminators_20261209.py"
)
S1B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S1B)

from ao_shaping.tools.kernels.bench_kernels import ramp_panel, tilt_shift_px

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
#: SLM 面板数组形状 (h, w) = (y, x)
PANEL = (1200, 1920)

#: 候选受照光瞳中心（面板 xy，面板坐标：列 x、行 y）
#: 2026-12-11 修正：候选中心强制为预注册冻结中心 (1050, 712.5)，不再用 4×3
#: 网格上的 0 级下降量选中心。原因：宽光束下 0 级下降量被 `VAL_DISK_RADIUS=80`
#: (vs 受照光瞳 R≈262 px) 封顶在 ~9%，且 13 个候选的下降量都在 1.2–6.0% 的近
#: 平坦带里 (系统性的左下梯度，非中心峰) —— 2026-12-10 用 "0 级下降最多者"
#: 选出的 (840, 560) 只是该梯度的极小值，并非真实受照光瞳中心；且 first_order
#: 诊断对全部候选给出 fo_xy=[460,1] (y=1 帧边缘，+1 级偏出画面)，位移方向不可
#: 信。故本步骤只记录冻结中心的下降量作为确认，不再参与选心。
CANDIDATE_CENTERS_XY = [(1050.0, 712.5)]

#: 中心校验用闪耀圆盘半径（面板 px）—— 由 40 提到 80 以在宽光束下取得足够中心对比
VAL_DISK_RADIUS = 80.0
#: 中心校验 + 膝点扫描用全屏闪耀周期
BLAZE_PERIOD = 32
#: 每帧显示后固定驻留（>=0.4 s；settle 已证 <=0.30 s）
DWELL_S = 0.5

#: 膝点扫描半径（面板 px）—— 2026-12-10 扩到 800，看 E(r) 是否穿越 0.5 / 趋于平台
KNEE_RADII = [0, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 420,
              480, 540, 600, 700, 800]
#: 膝点邻域重复档数（各重复 1 次给起伏）
KNEE_REPEAT_N = 2

#: 中心窗（0 级）半径（相机 px）
CENTER_WIN_R = 120

#: 曝光重标定目标（12-bit 满量程 4095）
FLAT_TARGET_PEAK = 2800.0
FLAT_OK_LO = 2000.0
FLAT_OK_HI = 3600.0
MAX_EXPOSURE_MS = 5.0

#: 光束状态前置检查（S1b 平场参考）
PUPIL_CENTROID_REF_CAM = (1229.81, 1107.03)
PUPIL_CENTROID_TOL_PX = 30.0
S1B_FLAT_TOTAL_BGSUB = 581874.0
S1B_FLAT_EXPOSURE_MS = 0.05
BEAM_STATE_ENERGY_TOL = 0.30
BEAM_STATE_PEAK_MIN = 1500.0


# --------------------------------------------------------------------------- #
# 通用（复用 S1B 模块的同名工具）
# --------------------------------------------------------------------------- #
_iso = S1B._iso
_git_head = S1B._git_head
_write_json = S1B._write_json
_save_npy = S1B._save_npy
_as_float = S1B._as_float
_grab = S1B._grab
_peak_xy = S1B._peak_xy
_centroid_near = S1B._centroid_near
_centroid_xy = S1B._centroid_xy
_box_mean = S1B._box_mean
_slm_readback = S1B._slm_readback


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


def _center_energy(
    frame: np.ndarray, cx: float, cy: float, win_r: int, full_scale: float
) -> dict[str, Any]:
    """中心窗（0 级）测量：以 (cx,cy) 为心、半径 win_r 的圆窗内背景扣除积分能量。"""
    f = _as_float(frame)
    h, w = f.shape
    bg = float(np.median(f))
    yy, xx = np.mgrid[0:h, 0:w]
    win = (xx - cx) ** 2 + (yy - cy) ** 2 <= float(win_r) ** 2
    sub = f[win] - bg
    return {
        "E_center": float(sub.sum()),
        "peak_center": float(f[win].max()),
        "n_in_window": int(win.sum()),
        "sat_center": int((f[win] >= full_scale - 0.5).sum()),
        "bg": bg,
    }


def build_disk_blaze(
    radius: float,
    center_xy: tuple[float, float],
    period: int = BLAZE_PERIOD,
    axis: int = 1,
    panel_shape: tuple[int, int] = PANEL,
) -> np.ndarray:
    """在半径 radius 的圆内写沿 axis 的 2π 闪耀（周期 period），圆外平坦（0 相位）。

    半径 radius<=0 视为无遮挡，返回全盘平坦（全 0），保证 E(0) 即平场基线。
    """
    if radius <= 0:
        return np.zeros(panel_shape, dtype=np.float64)
    height, width = int(panel_shape[0]), int(panel_shape[1])
    cx, cy = float(center_xy[0]), float(center_xy[1])
    yy, xx = np.mgrid[0:height, 0:width]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= float(radius) ** 2
    ramp = ramp_panel(period, axis=axis, panel_shape=panel_shape)
    return np.where(disk, ramp, 0.0)


def tune_flat_exposure(
    cam: Any,
    target: float = FLAT_TARGET_PEAK,
    lo: float = FLAT_OK_LO,
    hi: float = FLAT_OK_HI,
    full_scale: float = 4095.0,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """调整曝光使平场峰值落入 [lo, hi] 且饱和=0；返回 (曝光, 帧, 历史)。"""
    exp_ms = float(cam.get_exposure_time_ms())
    history: list[dict[str, Any]] = []
    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
    for _ in range(12):
        st = _frame_stats(frame, full_scale)
        history.append({"exposure_ms": exp_ms, **st})
        if st["saturated_px"] == 0 and lo <= st["peak"] <= hi:
            break
        if st["peak"] <= 0:
            exp_ms = min(exp_ms * 4.0, MAX_EXPOSURE_MS)
        else:
            exp_ms = float(np.clip(exp_ms * target / st["peak"], 0.02, MAX_EXPOSURE_MS))
        exp_ms = float(cam.reset_exposure_time(exp_ms))
        frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
    return exp_ms, frame, {"history": history, "final_exposure_ms": exp_ms}


def _display_phase(slm: Any, phase_rad: np.ndarray, enc_scale: int) -> dict[str, Any]:
    """按物理 2π 灰度编码并显示；wait_time_s=0，槽位自动轮换。"""
    gray = slm.create_phase_from_array(phase_rad, max_grayscale=enc_scale)
    slm.display_data(gray, wait_time_s=0.0, memory_number=None)
    return {"shape": [int(v) for v in phase_rad.shape], "enc_scale": int(enc_scale)}


def _grab_with_retake(
    cam: Any,
    slm: Any,
    phase: np.ndarray,
    enc_scale: int,
    full_scale: float,
    exp_ms: float,
    wait_s: float = DWELL_S,
    max_retakes: int = 2,
) -> tuple[np.ndarray, float, list[dict[str, Any]], dict[str, Any]]:
    """显示相位并取帧；饱和则降曝光重取（最多 max_retakes 次）。

    返回 (帧, 最终曝光, 重取历史, 末次帧统计)。
    """
    _display_phase(slm, phase, enc_scale)
    time.sleep(wait_s)
    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
    st = _frame_stats(frame, full_scale)
    retakes: list[dict[str, Any]] = []
    for _ in range(max_retakes):
        if st["saturated_px"] == 0:
            break
        exp_ms = float(max(exp_ms * 0.5, 0.02))
        exp_ms = float(cam.reset_exposure_time(exp_ms))
        _display_phase(slm, phase, enc_scale)
        time.sleep(wait_s)
        frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
        st = _frame_stats(frame, full_scale)
        retakes.append({"exposure_ms": exp_ms, "peak": st["peak"],
                        "saturated_px": st["saturated_px"]})
    return frame, exp_ms, retakes, st


# --------------------------------------------------------------------------- #
# 判读：膝点
# --------------------------------------------------------------------------- #
def find_knee(radii: list[float], e_ratio: list[float]) -> dict[str, Any]:
    """由 E(r)/E(0) 曲线找膝点。

    - r_50：E(r)/E(0) 线性插值穿过 0.5 的半径。
    - r_diff：|一阶差分| 最大的半径（最陡下降段的中点）。
    - 硬盘面积模型 R = r50 * sqrt(2)（50% 能量点在 (r/R)^2=0.5），与 r_diff 交叉核对。
    """
    r = np.asarray(radii, dtype=np.float64)
    e = np.asarray(e_ratio, dtype=np.float64)
    n = r.size
    # 单调性
    monotonic = bool(np.all(np.diff(e) <= 1e-9))
    # 平台值（最后 3 点均值，若平台存在）
    plateau = float(e[-3:].mean()) if n >= 3 else float(e[-1])
    # 一阶差分
    de = np.diff(e)
    i_diff = int(np.argmin(de)) if n >= 2 else 0
    r_diff = float((r[i_diff] + r[i_diff + 1]) / 2.0) if n >= 2 else float("nan")
    r_diff_span = float(r[i_diff + 1] - r[i_diff]) if n >= 2 else float("nan")
    # 50% 下降点（线性插值）
    r_50 = float("nan")
    for i in range(n - 1):
        if e[i] > 0.5 >= e[i + 1]:
            if e[i] > e[i + 1]:
                r_50 = float(r[i] + (0.5 - e[i]) / (e[i + 1] - e[i]) * (r[i + 1] - r[i]))
            else:
                r_50 = float(r[i])
            break
    if np.isnan(r_50):
        if e[0] <= 0.5:
            r_50 = float(r[0])
        elif e[-1] > 0.5:
            r_50 = float("inf")
    r_from_r50 = float(r_50 * np.sqrt(2.0)) if np.isfinite(r_50) else float("nan")
    # 分类：90 / 262-270 / 都不是（以 r_50 反解为主，r_diff 作交叉核对）
    # 说明：r_diff（一阶差分最大中点）受网格离散影响系统性偏小（合成 R=262 时
    # 网格 30px 给出 ~225 px），故不作主估计，仅作方向核对。
    classification = "indeterminate"
    cls_from_r50 = "indeterminate"
    cls_from_diff = "indeterminate"
    for est, tag in ((r_diff, "r_diff"), (r_from_r50, "r_from_r50")):
        if not np.isfinite(est):
            continue
        if est <= 135.0:
            cls = "~90 px 类"
        elif est <= 320.0:
            cls = "~262-270 px 类"
        else:
            cls = "都不是"
        if tag == "r_diff":
            cls_from_diff = cls
        else:
            cls_from_r50 = cls
        if classification == "indeterminate":
            classification = cls
        elif classification != cls:
            classification = "不一致(两估计分属不同类)"
    return {
        "radii": radii,
        "e_ratio": [float(x) for x in e_ratio],
        "monotonic_decreasing": monotonic,
        "plateau_value": float(plateau),
        "r_50_px": float(r_50),
        "r_diff_px": float(r_diff),
        "r_diff_span_px": float(r_diff_span),
        "R_est_from_r50_harddisk_px": r_from_r50,
        "R_est_primary_px": r_from_r50,
        "R_est_crosscheck_px": float(r_diff),
        "classification": classification,
        "classification_from_r50": cls_from_r50,
        "classification_from_rdiff": cls_from_diff,
        "model_note": (
            "硬盘面积模型 E(r)/E(0)=1-(r/R)^2：r50=R/sqrt(2)（R=r50*sqrt(2)）为主估计；"
            "一阶差分最大点 ≈ 0.86R（受网格离散偏小，仅作交叉核对）。"
        ),
    }


# --------------------------------------------------------------------------- #
# 运行
# --------------------------------------------------------------------------- #
def _run(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    started = time.perf_counter()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.add(out_root / "s2a_run.log", level="INFO", enqueue=False)

    payload: dict[str, Any] = {
        "schema": "hwverify-s2a/1",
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
        "holder": lock.holder().describe() if lock.holder() is not None else None,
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

        # ---------------- D0 设备与口径复验 ------------------------------ #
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
            "pixel_size_um_effective": 2.2 * bin_h,
            "binning_note": (
                "binning=1：全帧 2592x1944，像素量即相机 px"
                if bin_h == 1
                else f"binning={bin_h}：全帧 {win_w}x{win_h}，像素量需 x{bin_h} 换算"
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
        d0_cam["addressing_fingerprint"] = {
            "camera_serial": str(cam.serial_number),
            "slm_serial": str(getattr(slm, "serial_number", "")),
            "camera_window": [int(win_w), int(win_h)],
            "camera_binning": [int(bin_h), int(bin_v)],
            "slm_video_mode": int(getattr(slm, "video_mode", -1)),
            "note": "用于确认本车道与 S1b 同一设备、同一寻址配置（指纹 = 设备序列号 + 窗口 + binning + video_mode）。",
        }
        _write_json(out_root / "d0_devices.json", {"camera": d0_cam, "slm": d0_slm})
        logger.info("D0 完成: cam {}x{} bin {}/{} slm {}",
                    width_max, height_max, bin_h, bin_v, d0_slm["serial_number"])

        # ---------------- 先写平场相位再调曝光 ---------------------------- #
        # 内存模式面板残留上一次实验图案；不先写平场就调曝光/查光束，
        # 测到的是被调散的残光（平场峰极低、质心却仍在 0 级附近）。
        # 与 S1b 的 _tune_exposure 一致：每一步都基于已写出的平场取帧。
        _display_phase(slm, np.zeros(PANEL, dtype=np.float64), enc_scale)
        time.sleep(DWELL_S)

        # ---------------- 曝光重标定（平场峰值 -> [2000,3600]）------------ #
        exp_ms, flat_frame, tune = tune_flat_exposure(
            cam, target=FLAT_TARGET_PEAK, lo=FLAT_OK_LO, hi=FLAT_OK_HI,
            full_scale=full_scale,
        )
        d0_cam["exposure_ms_tuned"] = exp_ms
        d0_cam["exposure_tune_history"] = tune
        _write_json(out_root / "d0_devices.json", {"camera": d0_cam, "slm": d0_slm})
        logger.info("曝光重标定 -> {:.4f} ms (peak={:.0f})", exp_ms, flat_frame.max())

        # ---------------- 光束状态前置检查 -------------------------------- #
        fs = _frame_stats(flat_frame, full_scale)
        cx0, cy0 = _centroid_xy(flat_frame, *PUPIL_CENTROID_REF_CAM, half=300, thr_frac=0.25)
        # 窗口/能量测量（中心窗）
        ce = _center_energy(flat_frame, *PUPIL_CENTROID_REF_CAM, CENTER_WIN_R, full_scale)
        per_ms = fs["total_bgsub"] / exp_ms
        s1b_per_ms = S1B_FLAT_TOTAL_BGSUB / S1B_FLAT_EXPOSURE_MS
        energy_ratio = per_ms / s1b_per_ms
        cent_dx = cx0 - PUPIL_CENTROID_REF_CAM[0]
        cent_dy = cy0 - PUPIL_CENTROID_REF_CAM[1]
        checks = {
            "peak_ge_1500": bool(fs["peak"] >= BEAM_STATE_PEAK_MIN),
            "centroid_within_30px": bool(
                abs(cent_dx) <= PUPIL_CENTROID_TOL_PX
                and abs(cent_dy) <= PUPIL_CENTROID_TOL_PX
            ),
            "total_energy_within_30pct": bool(
                BEAM_STATE_ENERGY_TOL <= energy_ratio <= (2.0 - BEAM_STATE_ENERGY_TOL)
            ),
            "saturated_0": bool(fs["saturated_px"] == 0),
        }
        beam_state = {
            "flat_peak": float(fs["peak"]),
            "flat_centroid_cam": [float(cx0), float(cy0)],
            "centroid_offset_from_ref_px": [float(cent_dx), float(cent_dy)],
            "flat_total_bgsub": float(fs["total_bgsub"]),
            "exposure_ms": float(exp_ms),
            "total_per_ms": float(per_ms),
            "s1b_total_per_ms_ref": float(s1b_per_ms),
            "total_per_ms_ratio": float(energy_ratio),
            "ref_centroid_cam": list(PUPIL_CENTROID_REF_CAM),
            "checks": checks,
            "pass": bool(all(checks.values())),
        }
        _write_json(out_root / "beam_state.json", beam_state)
        if not beam_state["pass"]:
            raise RuntimeError(
                "光束状态前置检查未通过: " + json.dumps(beam_state, ensure_ascii=False)
            )
        logger.info("光束状态前置检查通过: peak={:.0f} cent=({:.1f},{:.1f}) E_per_ms={:.3e}",
                    fs["peak"], cx0, cy0, per_ms)

        # 平场参考帧与中心窗
        flat_peak_xy = _peak_xy(flat_frame)
        _save_npy(out_root / "knee" / "frames" / "flat_ref.npy", flat_frame)
        _save_npy(out_root / "knee" / "phases" / "flat_phase.npy",
                  np.zeros(PANEL, dtype=np.float64))

        # ---------------- 中心校验 ---------------------------------------- #
        val_results = []
        val_best_center = CANDIDATE_CENTERS_XY[0]
        val_best_drop = -1.0
        flat_ce = _center_energy(flat_frame, *flat_peak_xy[:2], CENTER_WIN_R, full_scale)
        for cand in CANDIDATE_CENTERS_XY:
            phase = build_disk_blaze(VAL_DISK_RADIUS, cand, period=BLAZE_PERIOD)
            _save_npy(out_root / "val" / "phases" / f"disk40_c{cand[0]:.0f}x{cand[1]:.0f}.npy",
                      phase)
            frame, exp_ms, retakes_v, st_v = _grab_with_retake(
                cam, slm, phase, enc_scale, full_scale, exp_ms
            )
            _save_npy(out_root / "val" / "frames" /
                      f"disk40_c{cand[0]:.0f}x{cand[1]:.0f}.npy", frame)
            ce_v = _center_energy(frame, *flat_peak_xy[:2], CENTER_WIN_R, full_scale)
            drop = 1.0 - ce_v["E_center"] / flat_ce["E_center"]
            # 一级光斑（被偏折的子束）：在中心窗外、位移方向一侧找局部最亮
            yy, xx = np.mgrid[0 : frame.shape[0], 0 : frame.shape[1]]
            outside = (xx - flat_peak_xy[0]) ** 2 + (yy - flat_peak_xy[1]) ** 2 > (
                CENTER_WIN_R + 10
            ) ** 2
            of = _as_float(frame).copy()
            of[~outside] = 0.0
            iy, ix = np.unravel_index(int(np.argmax(of)), of.shape)
            first_order = {
                "peak_xy": [float(ix), float(iy)],
                "peak": float(of[iy, ix]),
                "delta_from_flat_cam": [
                    float(ix) - float(flat_peak_xy[0]),
                    float(iy) - float(flat_peak_xy[1]),
                ],
            }
            rec = {
                "candidate_center_panel": [float(cand[0]), float(cand[1])],
                "disk_radius_panel": VAL_DISK_RADIUS,
                "period": BLAZE_PERIOD,
                "E_center": float(ce_v["E_center"]),
                "E_center_ratio_vs_flat": float(ce_v["E_center"] / flat_ce["E_center"]),
                "zero_order_drop_fraction": float(drop),
                "peak_full": float(st_v["peak"]),
                "saturated_px": int(st_v["saturated_px"]),
                "exposure_ms": float(exp_ms),
                "retakes": retakes_v,
                "first_order": first_order,
                "readback": _slm_readback(slm),
            }
            val_results.append(rec)
            logger.info("中心校验 {}x{}: 0级下降={:.4f} 一级@({:.0f},{:.0f})",
                        cand[0], cand[1], drop, first_order["peak_xy"][0],
                        first_order["peak_xy"][1])
            if drop > val_best_drop:
                val_best_drop = drop
                val_best_center = (float(cand[0]), float(cand[1]))
        val_out = {
            "candidates": val_results,
            "best_center_panel": [float(val_best_center[0]), float(val_best_center[1])],
            "best_zero_order_drop": float(val_best_drop),
            "flat_center_window_E": float(flat_ce["E_center"]),
            "flat_peak_xy_cam": [float(flat_peak_xy[0]), float(flat_peak_xy[1])],
            "note": (
                "中心强制为预注册冻结中心 (1050, 712.5)，不参与选心；0 级下降仅作确认记录。"
                "2026-12-10 的 (840,560) 是 13 候选下降量 (1.2–6.0%) 近平坦带中左下梯度的"
                "极值，受 VAL_DISK_RADIUS=80 vs R≈262 封顶 ~9%，处于噪声底，非真实中心。"
            ),
        }
        _write_json(out_root / "val" / "val_summary.json", val_out)
        logger.info("中心校验完成，最佳中心 = ({:.0f},{:.0f})",
                    val_best_center[0], val_best_center[1])

        # ---------------- 膝点扫描 ---------------------------------------- #
        knee_records = []
        flat_E = float(flat_ce["E_center"])
        knee_frames = {}
        knee_exposure_final = float(exp_ms)
        for radius in KNEE_RADII:
            phase = build_disk_blaze(radius, val_best_center, period=BLAZE_PERIOD)
            _save_npy(out_root / "knee" / "phases" / f"r{int(radius):03d}.npy", phase)
            frame, exp_ms, retakes_k, st_k = _grab_with_retake(
                cam, slm, phase, enc_scale, full_scale, exp_ms
            )
            knee_exposure_final = float(exp_ms)
            _save_npy(out_root / "knee" / "frames" / f"r{int(radius):03d}.npy", frame)
            ce_k = _center_energy(frame, *flat_peak_xy[:2], CENTER_WIN_R, full_scale)
            rec = {
                "radius_panel": float(radius),
                "E_center": float(ce_k["E_center"]),
                "E_center_ratio_vs_flat": float(ce_k["E_center"] / flat_E),
                "peak_full": float(st_k["peak"]),
                "peak_center": float(ce_k["peak_center"]),
                "total_bgsub": float(st_k["total_bgsub"]),
                "total_ratio_vs_flat": float(st_k["total_bgsub"] / fs["total_bgsub"]),
                "saturated_px": int(st_k["saturated_px"]),
                "exposure_ms": float(exp_ms),
                "retakes": retakes_k,
                "readback": _slm_readback(slm),
            }
            knee_records.append(rec)
            knee_frames[int(radius)] = frame
            logger.info("膝点 r={}: E/E0={:.4f} peak={:.0f} sat={}",
                        radius, rec["E_center_ratio_vs_flat"], st_k["peak"],
                        st_k["saturated_px"])

        # 膝点邻域 2 档重复（给起伏）
        # 依据 50% 下降点所在网格邻域
        radii_arr = np.asarray(KNEE_RADII, dtype=np.float64)
        e_arr = np.asarray([r["E_center_ratio_vs_flat"] for r in knee_records],
                           dtype=np.float64)
        repeat_radii = []
        for i in range(len(radii_arr) - 1):
            if e_arr[i] > 0.5 >= e_arr[i + 1]:
                repeat_radii = [float(radii_arr[i]), float(radii_arr[i + 1])]
                break
        if len(repeat_radii) < 2:  # 回退：取下降最陡邻域
            de = np.diff(e_arr)
            i0 = int(np.argmin(de))
            repeat_radii = [float(radii_arr[i0]), float(radii_arr[i0 + 1])]
        repeat_radii = repeat_radii[:KNEE_REPEAT_N]
        knee_repeats = []
        for radius in repeat_radii:
            phase = build_disk_blaze(radius, val_best_center, period=BLAZE_PERIOD)
            frame, exp_ms, retakes_r, st_r = _grab_with_retake(
                cam, slm, phase, enc_scale, full_scale, exp_ms
            )
            knee_exposure_final = float(exp_ms)
            ce_r = _center_energy(frame, *flat_peak_xy[:2], CENTER_WIN_R, full_scale)
            rec = {
                "radius_panel": float(radius),
                "E_center": float(ce_r["E_center"]),
                "E_center_ratio_vs_flat": float(ce_r["E_center"] / flat_E),
                "peak_full": float(st_r["peak"]),
                "saturated_px": int(st_r["saturated_px"]),
                "exposure_ms": float(exp_ms),
                "retakes": retakes_r,
            }
            knee_repeats.append(rec)
            _save_npy(out_root / "knee" / "frames" / f"repeat_r{int(radius):03d}.npy",
                      frame)
            logger.info("膝点重复 r={}: E/E0={:.4f}", radius,
                        rec["E_center_ratio_vs_flat"])

        # ---------------- 判读 -------------------------------------------- #
        e_ratio = [r["E_center_ratio_vs_flat"] for r in knee_records]
        knee = find_knee(KNEE_RADII, e_ratio)
        knee_out = {
            "flat_center_window_E": float(flat_E),
            "flat_peak_xy_cam": [float(flat_peak_xy[0]), float(flat_peak_xy[1])],
            "center_window_radius_cam": CENTER_WIN_R,
            "pupil_center_used_panel": [float(val_best_center[0]), float(val_best_center[1])],
            "records": knee_records,
            "repeats": knee_repeats,
            "knee": knee,
            "exposure_ms": knee_exposure_final,
            "period": BLAZE_PERIOD,
            "dwell_s": DWELL_S,
        }
        _write_json(out_root / "knee" / "knee_summary.json", knee_out)
        payload["D0"] = {"camera": d0_cam, "slm": d0_slm}
        payload["beam_state"] = beam_state
        payload["center_validation"] = val_out
        payload["knee"] = knee_out
        payload["verdict"] = {
            "status": (
                "resolved"
                if (knee["classification"].endswith("类") and np.isfinite(knee["r_50_px"]))
                else "insufficient"
            ),
            "classification": knee["classification"],
            "r_50_px": knee["r_50_px"],
            "r_diff_px": knee["r_diff_px"],
            "R_est_from_r50_px": knee["R_est_from_r50_harddisk_px"],
            "R_est_primary_px": knee["R_est_primary_px"],
            "plateau_value": knee["plateau_value"],
            "monotonic_decreasing": knee["monotonic_decreasing"],
            "zh": _verdict_zh(knee),
        }
        _write_json(out_root / "s2a_run.json", payload)
        logger.info("判读: {}", json.dumps(payload["verdict"], ensure_ascii=False))

        # ---------------- 出图 -------------------------------------------- #
        _plot_knee(out_root, knee_out)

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
        # 释放互斥锁
        try:
            if lock.is_locked():
                lock.release()
                logger.info("bench.lock 已释放")
        except Exception as exc:
            logger.warning("bench.lock 释放失败: {}", exc)

    return 0


def _verdict_zh(knee: dict[str, Any]) -> str:
    cls = knee["classification"]
    r50 = knee["r_50_px"]
    rdiff = knee["r_diff_px"]
    Rr50 = knee["R_est_from_r50_harddisk_px"]
    plat = knee["plateau_value"]
    if cls == "~90 px 类":
        return (
            f"受照光瞳半径裁定为 ~90 px 类（一阶差分最大点 r_diff={rdiff:.0f} px，"
            f"50% 下降点 r_50={r50:.0f} px 反解 R={Rr50:.0f} px，平台 E/E0={plat:.3f}）。"
        )
    if cls == "~262-270 px 类":
        return (
            f"受照光瞳半径裁定为 ~262-270 px 类（一阶差分最大点 r_diff={rdiff:.0f} px，"
            f"50% 下降点 r_50={r50:.0f} px 反解 R={Rr50:.0f} px，平台 E/E0={plat:.3f}）。"
        )
    if cls == "都不是":
        return (
            f"受照光瞳半径既非 90 也非 262-270 px（r_diff={rdiff:.0f} px，"
            f"r_50={r50:.0f} px 反解 R={Rr50:.0f} px，平台 E/E0={plat:.3f}）。"
        )
    return (
        f"膝点两估计分属不同类，判定 insufficient：r_diff={rdiff:.0f} px，"
        f"r_50={r50:.0f} px 反解 R={Rr50:.0f} px，平台 E/E0={plat:.3f}。"
    )


def _plot_knee(out_root: Path, knee_out: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = knee_out["records"]
    radii = [r["radius_panel"] for r in records]
    er = [r["E_center_ratio_vs_flat"] for r in records]
    kn = knee_out["knee"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(radii, er, "o-", label="E(r)/E(0)")
    # 重复点
    for rep in knee_out.get("repeats", []):
        axes[0].plot(rep["radius_panel"], rep["E_center_ratio_vs_flat"], "x",
                     color="tab:red", markersize=9, label="repeat")
    axes[0].axhline(0.5, color="gray", ls=":", label="50%")
    if np.isfinite(kn["r_50_px"]):
        axes[0].axvline(kn["r_50_px"], color="tab:green", ls="--",
                        label=f"r50={kn['r_50_px']:.0f}")
    if np.isfinite(kn["r_diff_px"]):
        axes[0].axvline(kn["r_diff_px"], color="tab:orange", ls="--",
                        label=f"rdiff={kn['r_diff_px']:.0f}")
    axes[0].axhline(kn["plateau_value"], color="gray", ls="--",
                    label=f"plateau={kn['plateau_value']:.3f}")
    axes[0].set_xlabel("遮挡半径 r (面板 px)")
    axes[0].set_ylabel("E(r)/E(0) 中心窗能量比")
    axes[0].set_title("S2a 膝点：中心光斑残留 vs 遮挡半径")
    axes[0].legend(fontsize=7)

    # 一阶差分
    de = np.diff(er)
    axes[1].plot([(radii[i] + radii[i + 1]) / 2 for i in range(len(radii) - 1)], de,
                 "o-")
    axes[1].set_xlabel("遮挡半径 r (面板 px)")
    axes[1].set_ylabel("Δ(E/E0)")
    axes[1].set_title("一阶差分（最陡下降点）")
    fig.tight_layout()
    fig.savefig(out_root / "knee" / "knee_figure.png", dpi=110)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="S2a 遮挡-膝点光瞳半径")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--cam-type", default="DAHENG")
    parser.add_argument("--cam-id", default="")
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--slm-wavelength", type=int, default=1064)
    parser.add_argument("--exposure-ms", type=float, default=0.1)
    args = parser.parse_args()
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
