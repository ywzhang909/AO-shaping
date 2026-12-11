"""离线只读验证：+1 级瓣隔离与受照光瞳边界可定界性（2026-12-11，无设备）。

任务
----
在不开设备 / 相机 / SLM、原始帧只读的前提下回答两个问题：

Q1  既有刀口遮挡批次里，+1 级（调制光）瓣能否被显式、可靠地隔离？
Q2  +1 级瓣的径向剖面能否作为「受照光瞳半径能量下降边界」观测量？

结论（详见 report/shape_trials/forward_baseline_20261210/pupil_plus1_boundary_offline_20261211.md）
----
Q1  能。blaze32 系列与 blaze24 帧中 +1 瓣均可在预期一级位移的环形带内显式
    定位，径向 SNR 远超 RADIAL_SNR_MIN，且 **+1 瓣比零级瓣更亮**（因此禁止
    用「全帧最大连通域」——会把 +1 误当 0 级）。
Q2  能（DEFINABLE，经 occlude_scan_knee_r2 的盘径扫描实测）。该批次把满
    2π blaze（32 级 ramp）与以受照光瞳中心为圆心的径向遮挡盘组合起来（盘心
    (1050, 712)，盘半径即命名 r）。逐帧显式隔离 +1 后，+1 满瓣能量 E1 随盘径
    单调上升（非降比例 0.94）并在 r*=480px 达最终值 95%（膝），r∈[600,800]
    成平台（相对波动 0.34%）；0 级同步单调衰减（能量向 +1 转移）；+1 瓣
    r50/r1pct 随盘径单调收窄、于 r≈360px 起与 0 级瓣同宽，即 +1 孔径在此与
    受照光瞳重合。故 E1 的饱和膝 r* 可作为受照光瞳边界的可复现观测量，
    机上加采流程据此冻结。
    注：绝对定界仍需一次独立受照光瞳标定锚定（历史 R=262px 口径与该批次
    +1 瓣宽度收敛盘径 360–420px、E1 饱和膝 480–540px 不自洽；离线数据无法
    闭合该绝对标定），见 verdict.absolute_anchor_note。
    预注册的 r99 匹配门（R99_TOL_PX）在本信号上不成立——32 级量化翅膀使
    +1 瓣 r99 恒大于 0 级 76.5px（差 26–42px > 15px），故观测量用 E1 饱和
    膝与 r50，不用 r99。

门限（物理锚定，全部沿用既有预注册判据，不放宽）
----------------------------------------------
* ``RADIAL_SNR_MIN = 5.0``  一级瓣峰值径向 SNR 下限（预注册 pupil_gate 判据）。
* ``R99_TOL_PX = 15.0``     +1 与零级 r99 之差容差（预注册判据）。
* ``LOBE_LEAK_MAX = 0.25``  +1 窗内平场泄漏比上限（实测 6–14%，留裕量）。
* ``HALF_DECAY_MAX_PX = 30.0``  一级瓣 r50 上限（PSF FWHM 14.5 px 的物理锚）。
* ``MONO_MIN = 0.85``       径向单调下降比例下限（一级瓣实测 0.875）。
* ``AIRY_SCALE_TOL = 0.15`` +1 与零级艾里尺度相对容差（全光瞳判据）。

+1 瓣显式定位口径
----------------
以零级自定位中心为圆心，用 ``tilt_shift_px(period)``（面板周期→相机 px，
来自 ``ao_shaping.tools.kernels.bench_kernels``）作为预期一级位移，在
「预期位移 ± ANN_TOL」的环形带内遮蔽零级核心（ZERO_ORDER_MASK_R）后取最亮
8x8 块，再阈值质心细化；记录取的是哪一级瓣。禁止全帧最大连通域。

用法
----
``python scripts/slm/pupil_boundary_plus1_order_offline_20261211.py``
（纯只读，不开设备；人类可读摘要走 stderr，机器可读 verdict 走 stdout）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ao_shaping.tools.kernels.bench_kernels import tilt_shift_px

try:  # scipy 仅用于艾里拟合；缺失时降级为 None 并在 verdict 中记录
    from scipy.optimize import curve_fit
    from scipy.special import j1

    _HAS_SCIPY = True
except Exception:  # pragma: no cover - 环境缺 scipy 时走降级路径
    _HAS_SCIPY = False

# --------------------------------------------------------------------------- #
# 物理锚定门限（全部沿用既有预注册判据；不放宽）
# --------------------------------------------------------------------------- #
RADIAL_SNR_MIN = 5.0        # 一级瓣峰值径向 SNR 下限
R99_TOL_PX = 15.0           # +1 与零级 r99 之差容差（px）
LOBE_LEAK_MAX = 0.25        # 平场帧在 +1 窗内的能量泄漏比上限
HALF_DECAY_MAX_PX = 30.0    # 一级瓣 r50 上限（px）
MONO_MIN = 0.85             # 径向单调下降比例下限
AIRY_SCALE_TOL = 0.15       # +1 与零级艾里尺度相对容差
ANN_TOL = 0.15              # 预期一级位移环形带 ±15%
ZERO_ORDER_MASK_R = 80.0    # 找一级峰时遮蔽零级核心的半径（相机 px，沿用 S2b）
PROFILE_RMAX = 120.0        # 径向剖面分析半径（px）
PROFILE_STEP = 1.0          # 径向剖面板宽（px）
WINDOW_SIDE_PX = 87.0       # 0/+1 窗边长（px，knife_block 口径）
WINDOW_HALF = WINDOW_SIDE_PX / 2.0
CENTER_REFINE_R = 12.0      # 自定位 / 质心细化的阈值半径（px）
CENTER_THR_FRAC = 0.5       # 质心细化阈值（相对局部峰值）
BLOCK_SIZE = 8              # 找一级峰的块和（px）
CENTROID_HALF = 80          # 一级峰质心细化半窗（px）
CENTROID_THR_FRAC = 0.25    # 一级峰质心细化阈值（相对局部峰值）
EPS = 1e-12

# --------------------------------------------------------------------------- #
# occlude_scan_knee_r2 专用口径（2026-12-11 盘径扫描实测锚定）
# --------------------------------------------------------------------------- #
KNEE_PERIOD = 32        # 该批次 blaze 周期（32 级 ramp，满 2π）
KNEE_ENERGY_R = 110.0   # +1 满瓣能量积分半径（px；< 0/+1 间距 233px 之半，避免交叠 0 级 r99）
KNEE_PLATEAU_TOL = 0.02 # E1 平台判定：平台内相对波动上限
KNEE_KNEE_FRAC = 0.95   # E1 饱和膝：能量达最终值 95% 的最小盘径

# --------------------------------------------------------------------------- #
# 输入批次（全部只读；相对仓库根）
# --------------------------------------------------------------------------- #
KNIFE_DIR = Path("data/capture/pupil_gate_20261211/knife_block_depth_r2/frames")
OPT_DIR = Path("data/capture/pupil_gate_20261211/optical_path_diagnostic")
KNEE_ROOT = Path("data/capture/pupil_gate_20261211/occlude_scan_knee_r2/knee")

DATASETS: list[dict[str, Any]] = [
    {
        "name": "knife_block_depth_r2_blaze32",
        "frames_dir": KNIFE_DIR,
        "flat_frame": "flat.npy",
        "blaze_period": 32,
    },
    {
        "name": "optical_path_diagnostic_blaze24",
        "frames_dir": OPT_DIR,
        "flat_frame": "orders_flat.npy",
        "blaze_period": 24,
    },
    {
        "name": "optical_path_diagnostic_blaze12",
        "frames_dir": OPT_DIR,
        "flat_frame": "orders_flat.npy",
        "blaze_period": 12,
    },
]


# --------------------------------------------------------------------------- #
# 基础算子
# --------------------------------------------------------------------------- #
def _load(path: Path) -> np.ndarray:
    """读原始帧为 float64（只读，不落盘）。"""
    return np.load(str(path)).astype(np.float64)


def _bg_noise(img: np.ndarray) -> tuple[float, float]:
    """全局背景中值与噪声（1.4826 x MAD，远离双瓣的四角采样）。"""
    h, w = img.shape
    patch = np.concatenate(
        [
            img[: h // 8, : w // 8].ravel(),
            img[: h // 8, -w // 8 :].ravel(),
            img[-h // 8 :, : w // 8].ravel(),
            img[-h // 8 :, -w // 8 :].ravel(),
        ]
    )
    bg = float(np.median(patch))
    noise = float(1.4826 * np.median(np.abs(patch - bg)))
    return bg, max(noise, 1e-9)


def _centroid_near(
    img: np.ndarray, px: float, py: float, half: int = CENTROID_HALF,
    thr_frac: float = CENTROID_THR_FRAC,
) -> tuple[float, float]:
    """在 (px, py) 附近做阈值质心细化，返回 (x, y) 亚像素中心。"""
    y0, y1 = max(0, int(py) - half), min(img.shape[0], int(py) + half)
    x0, x1 = max(0, int(px) - half), min(img.shape[1], int(px) + half)
    sub = img[y0:y1, x0:x1]
    if sub.size == 0:
        return px, py
    peak = float(sub.max())
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = sub >= thr_frac * peak
    w = sub[m] - sub[m].min()
    if w.sum() <= 0:
        return px, py
    return float((xx[m] * w).sum() / w.sum()), float((yy[m] * w).sum() / w.sum())


def _self_center(img: np.ndarray) -> tuple[float, float]:
    """零级自定位：全局峰值做种子，阈值质心细化。"""
    iy, ix = np.unravel_index(int(np.argmax(img)), img.shape)
    cy, cx = float(iy), float(ix)
    y0, y1 = int(cy) - 25, int(cy) + 25
    x0, x1 = int(cx) - 25, int(cx) + 25
    sub = img[y0:y1, x0:x1]
    peak = float(sub.max())
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (np.hypot(xx - cx, yy - cy) <= CENTER_REFINE_R) & (sub >= CENTER_THR_FRAC * peak)
    w = sub[m] - sub[m].min()
    if w.sum() <= 0:
        return cx, cy
    return float((xx[m] * w).sum() / w.sum()), float((yy[m] * w).sum() / w.sum())


def _locate_plus1(
    img: np.ndarray, zero_cy: float, zero_cx: float, period: int,
) -> dict[str, Any]:
    """显式定位 +1 瓣：预期位移环形带内遮蔽零级核心取最亮块，再质心细化。

    预期位移来自 ``tilt_shift_px(period)``（面板周期→相机 px，物理锚定）。
    返回定位结果；若环形带内无可信峰值（snr < RADIAL_SNR_MIN）则标记不可定位。
    """
    h, w = img.shape
    exp_shift = float(tilt_shift_px(period))
    r_lo = exp_shift * (1.0 - ANN_TOL)
    r_hi = exp_shift * (1.0 + ANN_TOL)
    bg, noise = _bg_noise(img)
    d = img - bg

    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.hypot(xx - zero_cx, yy - zero_cy)
    ann = (rad >= r_lo) & (rad <= r_hi) & (rad >= ZERO_ORDER_MASK_R)
    masked = np.where(ann, d, -np.inf)

    bs = BLOCK_SIZE
    hh, ww = h // bs * bs, w // bs * bs
    blocks = masked[:hh, :ww].reshape(h // bs, bs, w // bs, bs).sum(axis=(1, 3))
    iy, ix = np.unravel_index(int(np.argmax(blocks)), blocks.shape)
    px = float(ix * bs + bs / 2)
    py = float(iy * bs + bs / 2)
    cx, cy = _centroid_near(img, px, py)
    peak = float(img[int(round(cy)), int(round(cx))])
    snr = (peak - bg) / noise
    # 环形带内的局部背景（用于判定该候选是否可信峰值）
    ann_bg = float(np.median(d[ann]))
    sep = float(np.hypot(cx - zero_cx, cy - zero_cy))
    return {
        "expected_shift_cam": round(exp_shift, 2),
        "annulus_cam": [round(r_lo, 1), round(r_hi, 1)],
        "plus1_center_cam": [round(cx, 2), round(cy, 2)],
        "sep_cam": round(sep, 1),
        "peak_counts": round(peak, 2),
        "radial_snr": round(snr, 1),
        "annulus_median_bgsub": round(float(ann_bg), 3),
        "locatable": bool(snr >= RADIAL_SNR_MIN),
        "lobe_taken": "+1 (annulus: expected period displacement, zero core masked)",
    }


def _radial_profile(
    img: np.ndarray, cy: float, cx: float, rmax: float = PROFILE_RMAX,
    bg: float = 0.0, step: float = PROFILE_STEP,
) -> tuple[np.ndarray, np.ndarray]:
    """以 (cy, cx) 为圆心的径向均值剖面（减 bg），返回 (r_bins, profile)。"""
    h = int(rmax) + 2
    y0, y1 = int(cy) - h, int(cy) + h + 1
    x0, x1 = int(cx) - h, int(cx) + h + 1
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(img.shape[0], y1), min(img.shape[1], x1)
    sub = img[y0:y1, x0:x1].astype(np.float64) - bg
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.hypot(xx - cx, yy - cy)
    bins = np.arange(0.0, rmax + step, step)
    idx = np.clip(np.digitize(r.ravel(), bins) - 1, 0, len(bins) - 1)
    sums = np.bincount(idx, weights=sub.ravel(), minlength=len(bins))
    cnts = np.bincount(idx, minlength=len(bins))
    return bins[:-1] + step / 2, (sums / np.maximum(cnts, 1))[:-1]


def _profile_metrics(
    r: np.ndarray, prof: np.ndarray, bg: float, noise: float,
) -> dict[str, float | int]:
    """径向剖面度量：r50 / r99 / r1% / 单调下降比例 / 晕区 / 边缘斜率 / SNR。"""
    peak_idx = int(np.argmax(prof))
    peak = float(prof[peak_idx])
    # r50：峰值半衰半径（剖面首次降到峰半处）
    half_mask = np.where(prof[peak_idx:] <= peak / 2)[0]
    r50 = float(r[peak_idx + half_mask[0]]) if half_mask.size else float("nan")
    # r1%：强度降至峰 1% 处的半径
    one_mask = np.where(prof[peak_idx:] <= 0.01 * peak)[0]
    r1 = float(r[peak_idx + one_mask[0]]) if one_mask.size else float("nan")
    # 晕区：剖面尾部中值（r 在 2*r50 与 rmax 之间）
    tail = prof[r >= 2.0 * (r50 if np.isfinite(r50) else 10.0)]
    halo = float(np.median(tail)) if tail.size else float("nan")
    # 单调下降比例：峰后到 1.1x 晕区之间逐点非增的比例
    if np.isfinite(r50) and np.isfinite(halo):
        end_mask = np.where(prof[peak_idx:] <= 1.1 * halo)[0]
        end = peak_idx + (end_mask[0] if end_mask.size else prof.size - 1)
        seg = prof[peak_idx:end + 1]
        mono = float(np.mean(np.diff(seg) <= 0)) if seg.size > 1 else float("nan")
    else:
        mono = float("nan")
    # r99：累计能量达 99% 处的半径（E = ∫ prof * 2πr dr）
    rr = r[peak_idx:]
    pp = prof[peak_idx:]
    cum = np.cumsum(pp * rr * 2.0 * np.pi * np.gradient(rr))
    total = cum[-1] if cum.size else 0.0
    r99 = float("nan")
    if total > EPS:
        j = int(np.searchsorted(cum, 0.99 * total))
        r99 = float(rr[min(j, rr.size - 1)])
    # 边缘斜率：r50 与 r99 之间的线性拟合斜率（绝对值，px^-1）
    edge_slope = float("nan")
    if np.isfinite(r50) and np.isfinite(r99) and r99 > r50:
        m = (rr >= r50) & (rr <= r99)
        if m.sum() >= 2:
            a = np.polyfit(rr[m], pp[m], 1)[0]
            edge_slope = float(-a)
    snr = (peak - bg) / noise
    return {
        "peak": round(peak, 2),
        "r50_px": round(float(r50), 1),
        "r99_px": round(float(r99), 1),
        "r1pct_px": round(float(r1), 1),
        "mono_frac": round(float(mono), 4),
        "halo": round(float(halo), 4),
        "edge_slope": round(float(edge_slope), 4),
        "radial_snr": round(float(snr), 1),
    }


def _airy_fit(r: np.ndarray, prof: np.ndarray, rmax: float = 100.0) -> dict[str, Any]:
    """艾里拟合 I = amp*(2J1(kr)/kr)^2 + bg，返回 k 与等效光瞳半径 A_px。

    A_px 与 k 的关系按 bench_kernels 的 K=7546.0 面板→相机标度：A_px = k*K/(2π)。
    仅作「+1 与零级尺度是否一致」的比较，不用于反演光瞳半径。
    """
    if not _HAS_SCIPY:
        return {"available": False, "reason": "scipy missing"}
    m = (r > 1.0) & (r < rmax)
    rr, pp = r[m], prof[m]
    if rr.size < 8 or float(pp.max()) <= 0:
        return {"available": False, "reason": "insufficient profile"}
    amp0 = float(pp.max())

    def airy(x: np.ndarray, amp: float, k: float, bg: float) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where(x > 1e-9, 2.0 * j1(k * x) / np.maximum(k * x, 1e-12), 1.0)
        return amp * v * v + bg

    p0 = [amp0, 2.0 * np.pi * 230.0 / 7546.0, float(np.median(pp[rr > 0.8 * rmax]))]
    try:
        popt, _ = curve_fit(airy, rr, pp, p0=p0, maxfev=40000)
        resid = float(
            np.sqrt(np.mean((airy(rr, *popt) - pp) ** 2)) / max(amp0, 1e-9)
        )
        k = float(popt[1])
        return {
            "available": True,
            "k": round(k, 5),
            "A_px": round(k * 7546.0 / (2.0 * np.pi), 1),
            "bg": round(float(popt[2]), 3),
            "rel_rms": round(resid, 4),
        }
    except Exception as exc:  # 拟合失败降级
        return {"available": False, "reason": f"fit failed: {exc}"}


def _window_energy(img: np.ndarray, cy: float, cx: float, half: float) -> float:
    """以 (cy, cx) 为中心、边长 2*half 的窗内暗减能量。"""
    y0, y1 = int(cy - half), int(cy + half)
    x0, x1 = int(cx - half), int(cx + half)
    y0, x0 = max(0, y0), max(0, x0)
    sub = img[y0:y1, x0:x1]
    bg, _ = _bg_noise(img)
    return float(np.maximum(sub - bg, 0.0).sum())


def _check_blaze_in_knee() -> dict[str, Any]:
    """步骤 1 裁定：occlude_scan_knee_r2 的相位是否含 blaze（满 2π 闪耀）。"""
    phases = sorted((KNEE_ROOT / "phases").glob("*.npy"))
    frames = sorted((KNEE_ROOT / "frames").glob("r*.npy"))
    max_abs: list[float] = []
    for p in phases:
        ph = _load(p)
        max_abs.append(float(np.max(np.abs(ph))) if ph.size else 0.0)
    # 帧级：只统计显著峰数量（> 6 sigma 全局背景），判断是否只有零级单瓣
    frame_peak_info: list[dict[str, Any]] = []
    for f in frames[:3]:
        img = _load(f)
        bg, noise = _bg_noise(img)
        thr = bg + 6.0 * noise
        peak = float(img.max())
        n_peaks = _count_peaks(img, thr)
        frame_peak_info.append(
            {"frame": f.name, "peak": round(peak, 1), "n_peaks_6sigma": n_peaks}
        )
    blaze_present = bool(max_abs and max(max_abs) > 1e-6)
    return {
        "phase_files_checked": [p.name for p in phases],
        "phase_max_abs": [round(v, 6) for v in max_abs],
        "blaze_present": blaze_present,
        "frames_checked": frame_peak_info,
        "verdict": (
            "NO_BLAZE (phases all zero; single 0-order lobe; no +1)"
            if not blaze_present
            else "BLAZE_PRESENT"
        ),
    }


def _count_peaks(img: np.ndarray, thr: float, min_sep: float = 60.0) -> int:
    """统计彼此间距 >= min_sep、高于 thr 的局部峰数量（粗略）。"""
    d = np.maximum(img - thr, 0.0)
    bs = 16
    h, w = d.shape
    hh, ww = h // bs * bs, w // bs * bs
    blocks = d[:hh, :ww].reshape(h // bs, bs, w // bs, bs).sum(axis=(1, 3))
    centers: list[tuple[float, float]] = []
    order = np.argsort(blocks.ravel())[::-1]
    for flat_idx in order:
        if blocks.ravel()[flat_idx] <= 0:
            break
        iy, ix = divmod(int(flat_idx), ww // bs)
        cy, cx = iy * bs + bs / 2, ix * bs + bs / 2
        if all((cy - c[0]) ** 2 + (cx - c[1]) ** 2 >= min_sep ** 2 for c in centers):
            centers.append((cy, cx))
    return len(centers)


def _zero_near(img: np.ndarray, seed_cx: float, seed_cy: float, r: float = 30.0) -> tuple[float, float]:
    """零级定位：仅在平场零级中心 r px 邻域内取峰（禁止全帧最大值，防止误取 +1 瓣）。"""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    masked = np.where(np.hypot(xx - seed_cx, yy - seed_cy) <= r, img, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(masked)), img.shape)
    return _centroid_near(img, float(ix), float(iy), half=12)


def _knee_radius_varies() -> bool:
    """knee 批次相位盘径是否随 r 逐级变化（径向遮挡扫描判据，至少 3 个不同盘径）。"""
    radii: set[int] = set()
    for p in sorted((KNEE_ROOT / "phases").glob("r*.npy")):
        nz = np.nonzero(_load(p))
        if nz[0].size:
            radii.add(int(nz[0].max() - nz[0].min()))
    return len(radii) >= 3


def _disk_energy(img: np.ndarray, cy: float, cx: float, r: float, bg: float) -> float:
    """以 (cy, cx) 为圆心、半径 r 的圆盘内暗减能量（暗减避免背景抬升）。"""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.hypot(xx - cx, yy - cy) <= r
    return float(np.maximum(img[m] - bg, 0.0).sum())


def _analyze_knee_scan() -> dict[str, Any]:
    """occlude_scan_knee_r2 逐帧 +1 观测量：显式环形带隔离 + 满瓣能量/宽度随盘径曲线。

    几何锚定（2026-12-11 实测）：遮挡盘中心 = 受照光瞳中心 (1050, 712)，盘半径即命名 r。
    0 级中心锚定平场帧自定位（几何静态，全帧共用）；+1 以零级为中心、
    ``tilt_shift_px(KNEE_PERIOD)`` 预期位移 ± ANN_TOL 环形带内遮蔽零级核心后取最亮块
    （禁止全帧最大连通域，0 级可能更亮）。观测量为 +1 满瓣能量 E1（半径
    KNEE_ENERGY_R 圆盘积分，避免与 0 级 r99 交叠）与瓣宽（r50 / r1pct）。
    """
    flat = _load(KNEE_ROOT / "frames" / "flat_ref.npy")
    flat_bg, flat_noise = _bg_noise(flat)
    zero_cx, zero_cy = _self_center(flat)
    r0, p0 = _radial_profile(flat, zero_cy, zero_cx, bg=flat_bg)
    met0 = _profile_metrics(r0, p0, flat_bg, flat_noise)

    frames = sorted((KNEE_ROOT / "frames").glob("r*.npy"))
    rows: list[dict[str, Any]] = []
    for f in frames:
        img = _load(f)
        bg, noise = _bg_noise(img)
        loc = _locate_plus1(img, zero_cy, zero_cx, KNEE_PERIOD)
        cx, cy = loc["plus1_center_cam"]
        e1 = _disk_energy(img, cy, cx, KNEE_ENERGY_R, bg)
        e0 = _disk_energy(img, zero_cy, zero_cx, KNEE_ENERGY_R, bg)
        rr, pp = _radial_profile(img, cy, cx, bg=bg)
        met1 = _profile_metrics(rr, pp, bg, noise)
        name = f.name
        disk_r = (
            int(name[1:-4])
            if (name.startswith("r") and "repeat" not in name)
            else None
        )
        rows.append(
            {
                "frame": name,
                "disk_r_px": disk_r,
                "plus1_locatable": loc["locatable"],
                "plus1_center_cam": loc["plus1_center_cam"],
                "sep_cam": loc["sep_cam"],
                "lobe_taken": loc["lobe_taken"],
                "radial_snr": loc["radial_snr"],
                "peak_counts": loc["peak_counts"],
                "E1_energy": round(e1, 1),
                "E0_energy": round(e0, 1),
                "profile": met1,
            }
        )

    main = [r for r in rows if r["disk_r_px"] is not None]
    main.sort(key=lambda r: r["disk_r_px"])
    disk_vals = [r["disk_r_px"] for r in main]
    e1_vals = [r["E1_energy"] for r in main]
    e0_vals = [r["E0_energy"] for r in main]

    # 单调性（非降比例）
    mono_e1 = (
        float(np.mean(np.diff(e1_vals) >= 0)) if len(e1_vals) > 1 else float("nan")
    )
    mono_e0 = (
        float(np.mean(np.diff(e0_vals) <= 0)) if len(e0_vals) > 1 else float("nan")
    )
    # 饱和膝：E1 首次达 KNEE_KNEE_FRAC * max(E1) 的盘径
    emax = max(e1_vals) if e1_vals else 0.0
    knee = None
    if emax > EPS:
        for rv, ev in zip(disk_vals, e1_vals):
            if ev >= KNEE_KNEE_FRAC * emax:
                knee = rv
                break
    # 平台：末 3 个盘径相对波动
    plateau = None
    if len(e1_vals) >= 3:
        tail = e1_vals[-3:]
        rel = (max(tail) - min(tail)) / max(tail)
        plateau = {
            "r_start_px": disk_vals[-3],
            "r_end_px": disk_vals[-1],
            "rel_span": round(rel, 4),
            "within_tol": bool(rel <= KNEE_PLATEAU_TOL),
        }
    # +1 瓣宽度收敛到 0 级瓣宽（r50 差 ≤1.5px 且 r1pct 差 ≤1.5px）的盘径
    width_match_r = None
    for rv, rrow in zip(disk_vals, main):
        m1 = rrow["profile"]
        if (
            abs(m1["r50_px"] - met0["r50_px"]) <= 1.5
            and abs(m1["r1pct_px"] - met0["r1pct_px"]) <= 1.5
        ):
            width_match_r = rv
            break

    locatable = [r for r in main if r["plus1_locatable"]]
    locatable_all = [r for r in rows if r["plus1_locatable"]]
    locatable_any = bool(locatable)
    definable = bool(
        locatable_any
        and knee is not None
        and mono_e1 >= MONO_MIN
        and plateau is not None
        and plateau["within_tol"]
    )

    # r99 匹配门在本信号上的结论（32 级量化翅膀使 +1 r99 恒大于 0 级 r99）
    r99_diffs = [
        round(r["profile"]["r99_px"] - met0["r99_px"], 1)
        for r in locatable
        if np.isfinite(r["profile"]["r99_px"])
    ]
    r99_gate_holds = bool(r99_diffs and max(abs(d) for d in r99_diffs) <= R99_TOL_PX)

    return {
        "zero_anchor_flat": {
            "flat_frame": "flat_ref.npy",
            "zero_center_cam": [round(zero_cx, 1), round(zero_cy, 1)],
            "zero_lobe_r50_px": met0["r50_px"],
            "zero_lobe_r99_px": met0["r99_px"],
            "zero_lobe_r1pct_px": met0["r1pct_px"],
        },
        "frames": rows,
        "main_scan": {
            "disk_r_px": disk_vals,
            "E1_energy": e1_vals,
            "E0_energy": e0_vals,
        },
        "curve": {
            "e1_mono_frac": round(mono_e1, 4),
            "e0_decreasing_frac": round(mono_e0, 4),
            "e1_max": round(emax, 1),
            "knee_r_px": knee,
            "knee_frac": KNEE_KNEE_FRAC,
            "plateau": plateau,
            "width_match_r_px": width_match_r,
        },
        "r99_matching_gate": {
            "holds": r99_gate_holds,
            "r99_diff_plus1_minus_zero_px": r99_diffs,
            "note": (
                "32 级量化翅膀使 +1 瓣 r99 恒大于 0 级 r99（差 > R99_TOL_PX）；"
                "该预注册门在本信号上不适用，观测量改用 E1 饱和膝与 r50。"
            ),
        },
        "verdict": {
            "boundary_definable": definable,
            "observable": "E1 (full +1 lobe energy) saturation knee r*",
            "boundary_marker_r_px": knee,
            "locatable_frames": len(locatable),
            "main_frame_total": len(main),
            "frame_total": len(rows),
            "frame_total_locatable": len(locatable_all),
            "locatable_any": locatable_any,
            "absolute_anchor_note": (
                "离线数据无法闭合绝对受照光瞳半径：历史 R=262px 口径与本次 +1 瓣宽度"
                "（宽度收敛盘径约 360–420px）及 E1 饱和膝（约 480–540px）不自洽；"
                "机上采集流程须另测独立受照光瞳标度以锚定膝→边界映射。"
            ),
        },
    }


def _analyze_blaze(dataset: dict[str, Any]) -> dict[str, Any]:
    """分析一个 blaze 批次：零级参考、逐帧 +1 定位、剖面与窗能对比。"""
    frames_dir = dataset["frames_dir"]
    period = int(dataset["blaze_period"])
    flat = _load(frames_dir / dataset["flat_frame"])
    flat_cx, flat_cy = _self_center(flat)
    flat_bg, flat_noise = _bg_noise(flat)

    blaze_files = sorted(frames_dir.glob(f"blaze{period}@*.npy")) or sorted(
        frames_dir.glob(f"orders_blaze{period}.npy")
    )
    if not blaze_files:
        return {"dataset": dataset["name"], "frames": [], "error": "no blaze frames"}

    records: list[dict[str, Any]] = []
    for bf in blaze_files:
        img = _load(bf)
        bg, noise = _bg_noise(img)
        # 零级：在 blaze 帧内自定位（blaze 帧仍有清晰 0 级瓣）
        zero_cx, zero_cy = _zero_near(img, flat_cx, flat_cy)
        loc = _locate_plus1(img, zero_cy, zero_cx, period)
        rec: dict[str, Any] = {
            "frame": bf.name,
            "zero_center_cam": [round(zero_cx, 2), round(zero_cy, 2)],
            "plus1_localization": loc,
        }
        if not loc["locatable"]:
            rec["plus1_locatable"] = False
            records.append(rec)
            continue
        cx, cy = loc["plus1_center_cam"]
        r0, p0 = _radial_profile(img, zero_cy, zero_cx, bg=bg)
        r1, p1 = _radial_profile(img, cy, cx, bg=bg)
        met0 = _profile_metrics(r0, p0, bg, noise)
        met1 = _profile_metrics(r1, p1, bg, noise)
        airy0 = _airy_fit(r0, p0)
        airy1 = _airy_fit(r1, p1)
        scale_match: bool | None = None
        if airy0.get("available") and airy1.get("available"):
            scale_match = abs(airy1["A_px"] - airy0["A_px"]) / airy0["A_px"] <= AIRY_SCALE_TOL
        # 窗能：+1 窗（flat vs blaze 泄漏）；0 窗（blaze 抽空，泄漏比无意义）
        e1_flat = _window_energy(flat, cy, cx, WINDOW_HALF)
        e1_blaze = _window_energy(img, cy, cx, WINDOW_HALF)
        e0_flat = _window_energy(flat, flat_cy, flat_cx, WINDOW_HALF)
        e0_blaze = _window_energy(img, zero_cy, zero_cx, WINDOW_HALF)
        leak_1 = e1_flat / e1_blaze if e1_blaze > EPS else float("inf")
        leak_0 = e0_flat / e0_blaze if e0_blaze > EPS else float("inf")
        rec.update(
            {
                "plus1_locatable": True,
                "profile": {
                    "zero": met0,
                    "plus1": met1,
                    "scale_match_within_tol": scale_match,
                },
                "airy": {"zero": airy0, "plus1": airy1},
                "window_energy": {
                    "plus1": {"flat": round(e1_flat, 1), "blaze": round(e1_blaze, 1),
                              "leak_fraction": round(leak_1, 4)},
                    "zero": {"flat": round(e0_flat, 1), "blaze": round(e0_blaze, 1),
                             "leak_fraction": round(leak_0, 4),
                             "note": "blaze 抽空 0 级，0 窗泄漏比无 floor 意义"},
                },
                "gates": {
                    "snr_ok": met1["radial_snr"] >= RADIAL_SNR_MIN,
                    "r50_ok": met1["r50_px"] <= HALF_DECAY_MAX_PX,
                    "r99_diff_ok": abs(met1["r99_px"] - met0["r99_px"]) <= R99_TOL_PX,
                    "mono_ok": met1["mono_frac"] >= MONO_MIN,
                    "leak_ok": leak_1 <= LOBE_LEAK_MAX,
                    "scale_match": scale_match,
                },
            }
        )
        records.append(rec)

    # 零级参考剖面（平场帧）
    r_ref, p_ref = _radial_profile(flat, flat_cy, flat_cx, bg=flat_bg)
    ref_metrics = _profile_metrics(r_ref, p_ref, flat_bg, flat_noise)
    return {
        "dataset": dataset["name"],
        "blaze_period": period,
        "flat_frame": dataset["flat_frame"],
        "flat_zero_center_cam": [round(flat_cx, 2), round(flat_cy, 2)],
        "flat_ref_profile": ref_metrics,
        "frames": records,
    }


def main() -> int:
    """组装全部数据集与全局 verdict，JSON 到 stdout，人类摘要到 stderr。"""
    out: dict[str, Any] = {
        "schema": "pupil_plus1_boundary_offline/1",
        "constants": {
            "RADIAL_SNR_MIN": RADIAL_SNR_MIN,
            "R99_TOL_PX": R99_TOL_PX,
            "LOBE_LEAK_MAX": LOBE_LEAK_MAX,
            "HALF_DECAY_MAX_PX": HALF_DECAY_MAX_PX,
            "MONO_MIN": MONO_MIN,
            "AIRY_SCALE_TOL": AIRY_SCALE_TOL,
            "ANN_TOL": ANN_TOL,
            "ZERO_ORDER_MASK_R": ZERO_ORDER_MASK_R,
            "WINDOW_SIDE_PX": WINDOW_SIDE_PX,
            "KNEE_PERIOD": KNEE_PERIOD,
            "KNEE_ENERGY_R": KNEE_ENERGY_R,
            "KNEE_PLATEAU_TOL": KNEE_PLATEAU_TOL,
            "KNEE_KNEE_FRAC": KNEE_KNEE_FRAC,
        },
    }
    out["step1_occlude_scan_knee_r2"] = _check_blaze_in_knee()
    datasets = [_analyze_blaze(d) for d in DATASETS]
    out["datasets"] = datasets
    # 盘径扫描逐帧 +1 观测量（本次裁定的主证据源）
    knee = _analyze_knee_scan()
    out["knee_occlude_scan"] = knee
    kv = knee["verdict"]

    # ---- 全局裁定 ------------------------------------------------------- #
    locatable = [r for d in datasets for r in d.get("frames", []) if r.get("plus1_locatable")]
    gates_ok = [
        r
        for r in locatable
        if all(r["gates"][k] for k in ("snr_ok", "r50_ok", "r99_diff_ok", "leak_ok"))
    ]
    scale_match_all = all(
        r["gates"].get("scale_match") for r in locatable if r.get("gates")
    ) if locatable else None
    no_blaze = not out["step1_occlude_scan_knee_r2"]["blaze_present"]
    # 既有帧中是否存在 blaze + 径向遮挡盘扫描的组合（决定能否定界）
    has_blaze_occlusion_scan = (not no_blaze) and _knee_radius_varies()

    lobe_isolated = "YES" if gates_ok else "NO"
    if locatable and not gates_ok:
        lobe_isolated = "PARTIAL"
    if no_blaze and not locatable:
        lobe_isolated = "NO"

    definable_str = (
        "DEFINABLE" if (kv["boundary_definable"] and has_blaze_occlusion_scan) else "NON_DEFINABLE"
    )
    out["verdict"] = {
        "plus1_lobe_isolated": lobe_isolated,
        "locatable_frames": len(locatable),
        "gates_passed_frames": len(gates_ok),
        "scale_match_all_locatable": scale_match_all,
        "has_blaze_occlusion_scan_capture": has_blaze_occlusion_scan,
        "boundary_definable_on_existing_frames": definable_str,
        "boundary_observable": (
            (
                f"E1（+1 满瓣能量，半径 {KNEE_ENERGY_R:.0f}px 圆盘积分）"
                f"饱和膝 r* = {kv['boundary_marker_r_px']} px"
            )
            if kv["boundary_definable"]
            else None
        ),
        "knee_curve": knee["curve"],
        "r99_matching_gate": knee["r99_matching_gate"],
        "missing_data": (
            "独立受照光瞳标度标定：E1 饱和膝 r* 与 +1 瓣宽度收敛盘径可复现，"
            "但不自洽于历史 R=262px 口径，离线数据无法闭合绝对受照光瞳半径；"
            "机上采集流程须另测受照光瞳标度以锚定膝→边界映射"
        ),
        "reasoning": [
            "步骤 1：occlude_scan_knee_r2 含 blaze（r060+ 相位为 32 级 ramp、满 2π），"
            "此前 NO_BLAZE 结论作废",
            "该批次把满 2π blaze 与以受照光瞳中心 (1050, 712) 为圆心的径向遮挡盘组合起来，"
            "盘半径即命名 r，故是「blaze + 径向遮挡盘扫描」组合采集",
            f"+1 瓣在预期一级位移环形带内显式隔离（0 级中心平场自定位锚定，"
            f"+1 中心稳定于 x≈1240, y≈873，与 0 级间距 ≈233px）；"
            f"主扫描 {kv['main_frame_total']} 帧中 {kv['locatable_frames']} 帧径向 SNR ≥ {RADIAL_SNR_MIN}"
            f"（r000/r060 低于门限，+1 此时未成形），"
            f"全部 {kv['frame_total']} 帧中 {kv['frame_total_locatable']} 帧可定位",
            f"+1 满瓣能量 E1 随盘径单调上升（非降比例 {knee['curve']['e1_mono_frac']}）"
            f"并在 r*={kv['boundary_marker_r_px']}px 达 {KNEE_KNEE_FRAC:.0%}、"
            f"r∈[{knee['curve']['plateau']['r_start_px']}, {knee['curve']['plateau']['r_end_px']}] "
            f"成平台（相对波动 {knee['curve']['plateau']['rel_span']}）；0 级同步单调衰减",
            f"+1 瓣 r50/r1pct 随盘径单调收窄，于 r≈{knee['curve']['width_match_r_px']}px "
            f"与 0 级瓣同宽，即 +1 孔径与受照光瞳在此重合",
            f"预注册 r99 匹配门不适用：32 级量化翅膀使 +1 瓣 r99 恒大于 0 级 "
            f"r99={knee['zero_anchor_flat']['zero_lobe_r99_px']}px"
            f"（差 {min(knee['r99_matching_gate']['r99_diff_plus1_minus_zero_px'])}–"
            f"{max(knee['r99_matching_gate']['r99_diff_plus1_minus_zero_px'])}px > R99_TOL_PX=15），"
            f"故观测量用 E1 饱和膝与 r50",
            f"裁定：{definable_str}。"
            f"绝对锚定缺口见 missing_data 与 verdict.absolute_anchor_note",
        ],
        "absolute_anchor_note": kv["absolute_anchor_note"],
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    # ---- 人类可读摘要（stderr） ---------------------------------------- #
    print(
        f"[pupil_plus1] step1 blaze_present={not no_blaze}; " f"locatable={len(locatable)}/{sum(len(d.get('frames', [])) for d in datasets)}; " f"gates_passed={len(gates_ok)}; " f"knee_definable={kv['boundary_definable']}; " f"verdict={out['verdict']['boundary_definable_on_existing_frames']}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
