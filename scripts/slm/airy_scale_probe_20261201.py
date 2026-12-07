"""艾里斑（理想衍射极限光斑）的尺度标定与自动探测（纯离线）。

用途
----
把「衍射极限公式 → 焦距/光斑尺寸的自动测量 → 像元大小到 CCD 像素的换算」
落成一个可复算的判读脚本。本脚本**不打开 SLM / CCD / 激光**，只读已落盘的
``manifest.json`` 与 ``sample_*.npz``，只写 ``--out-json`` / ``--out-md``。

两种模式
--------
* ``--self-test``（默认）：合成数据自检 —— 斜坡反解、艾里往返、口径↔FWHM↔r0 闭环；
* ``--run DIR``：离线判读一次已采集的 ``direction_abba`` 目录（真跑，见验收）。

公式（焦平面、小角、硬圆孔近似）
--------------------------------
* 艾里第一零点半径 ``r0 = 1.21967·λ·f/D`` (m)，第一环峰在 ``r ≈ 1.34·r0``；
* 艾里 FWHM（**直径**）``= 0.8436·r0 = 1.0289·λ·f/D``；
* 角 → 相机像素 ``px_per_rad = f / camera_pixel_m``；
* 相位坡度 ``g`` (rad / SLM px) 使光偏转 ``θ = λ·g/(2π·p_slm)``，相机位移
  ``= f·θ/p_ccd = [λ·f/(2π·p_slm·p_ccd)]·g``。记
  ``ramp_gain_px = λ·f/(p_slm·p_ccd)``（≈7556 CCD px × SLM px / 周期），则周期
  ``Λ`` 的 ±1 级相对零级位移 ``= ramp_gain_px/Λ``、两斑间距 ``= 2·ramp_gain_px/Λ``。
  本实验系统该值与 ``data/slm_geometry_calib_20261111.npz`` 的 Kx 一致到 0.02%，
  与本次方向采集的实测 K 差 0.08%（x 轴）/ 0.24%（y 轴）—— 这是焦距自检的恒等式；
* 反解焦距 ``f = K·p_slm·p_ccd/λ``（``K = 2π·C``，C 为 ``displacement ~ g`` 斜率）；
* 反解等效口径 ``D = 1.0289·λ·f/(FWHM_px·p_ccd)``。

上述公式的**唯一实现**在
:class:`ao_shaping.tools.slm.panel.target_size.OpticalLimits`（``ccd_px_per_rad`` /
``ramp_gain_px`` / ``airy_*`` / ``focal_from_ramp_gain`` / ``aperture_from_fwhm_px``）；
本脚本只调用，不复制系数。

判读口径（写进 JSON 的 ``spot.method``）
----------------------------------------
光斑尺寸**不用二阶矩**（旁瓣让它发散），用两条：
* FWHM：以强度重心为中心，取过中心的水平/垂直剖面（各 5 行/列平均），半高两侧
  线性插值求全宽，``fwhm_x`` / ``fwhm_y`` 取均值作 FWHM 直径；
* EE90：直接复用 ``ao_shaping.utils.image.beam_metrics.measure_spot_diameter_cam``
  的环围能量半径（90% 能量直径）。

注意本实验系统的高斯照明**没有硬光阑**，实测斑没有真正的零点，因此 ``r0_px`` 是
「由 FWHM 反推的等效量」，不是几何第一零点；这写进 ``warnings``。

重心与掩膜（为什么不能直接用整窗重心）
--------------------------------------
探针窗口以该行 ``spot_xy`` 为中心（光斑随斜坡平移）。但周期 Λ=128 时 ±1 级与零级
只隔 ~59 px，而窗口半宽 96 px 会把零级一起框进来：整窗重心被拉回，实测把 K 从
7551 拉到 6533（低 13%）。所以脚本**两遍读**：

1. 先只读 ``reference_start`` 量出 FWHM；
2. 再以 ``--mask-factor``×FWHM（默认 2× ≈ 28.6 px）为半径的圆孔重测所有探针，
   圆孔外不参与重心。

整窗重心与 manifest ``spot_xy`` 的结果仍各拟合一条对照曲线（JSON 里的
``ramp.*.K_from_full_window_centroid`` / ``K_from_manifest_spot_xy``），偏差本身
就是判读可信度的一部分。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import fmt_metric
from ao_shaping.tools.slm.panel.target_size import (
    AIRY_FIRST_ZERO_COEFF,
    AIRY_FWHM_DIAMETER_PER_R0,
    DEFAULT_SYSTEM,
    OpticalLimits,
)
from ao_shaping.utils.image.beam_metrics import measure_spot_diameter_cam
from ao_shaping.utils.image.frame_analysis import despike_frame, measure_spot, smooth_frame

logger = logging.getLogger(__name__)

SCHEMA = "ao_shaping.airy_scale.v1"
DEFAULT_RUN_DIR = (
    ROOT / "data" / "debug" / "slm_transfer" / "direction_abba_20261201_r2"
)
DEFAULT_OUT_JSON = (
    ROOT / "report" / "shape_trials" / "airy_scale_20261201" / "airy_scale.json"
)
GEOMETRY_NPZ = ROOT / "data" / "slm_geometry_calib_20261111.npz"
TARGET_SIZE_JSON = ROOT / "data" / "calibration" / "target_size_calibration.json"
RAMP_LABEL_RE = re.compile(r"ramp_([xy])_(\d+)_([+-]?1)")
DEFAULT_HALF_WINDOW_PX = 96
DEFAULT_MASK_FACTOR = 2.0
REFERENCE_LABEL = "reference_start"
#: 同一次会话末尾的第二个零相位参考。不参与斜坡反解，只作**会话内**漂移对照
#: （同一曝光下再量一次 FWHM / 峰值），用来把「跨会话差」与「会话内漂移」分开。
REFERENCE_END_LABEL = "reference_end"


# --------------------------------------------------------------------------- #
# 输入：manifest / 光学参数
# --------------------------------------------------------------------------- #
def load_manifest(run_dir: Path) -> list[dict[str, Any]]:
    """读 ``manifest.json``，同时接受裸 list 与 ``{"samples": [...]}`` 两种形态。"""
    path = Path(run_dir) / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("samples") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} 里没有样本行（期望裸 list 或 {{'samples': [...]}}）")
    return [dict(row) for row in rows if isinstance(row, dict)]


def load_limits() -> tuple[OpticalLimits, dict[str, str]]:
    """从 ``data/calibration/target_size_calibration.json`` 取光路参数，缺项用默认值。"""
    defaults = DEFAULT_SYSTEM
    fields = {
        "wavelength_m": defaults.wavelength_m,
        "focal_m": defaults.focal_m,
        "pixel_pitch_m": defaults.pixel_pitch_m,
        "camera_pixel_m": defaults.camera_pixel_m,
    }
    sources = {name: "OpticalLimits 默认值" for name in fields}
    if TARGET_SIZE_JSON.exists():
        payload = json.loads(TARGET_SIZE_JSON.read_text(encoding="utf-8"))
        for name in fields:
            if isinstance(payload.get(name), (int, float)):
                fields[name] = float(payload[name])
                sources[name] = str(TARGET_SIZE_JSON.relative_to(ROOT))
    return OpticalLimits(**fields), sources


# --------------------------------------------------------------------------- #
# 窗口 / 质心 / FWHM
# --------------------------------------------------------------------------- #
def _window_bounds(
    cx: float, cy: float, half: int, shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    """以 ``(cx, cy)`` 为中心的方形窗口 ``(y0, y1, x0, x1)``，越界处裁到传感器内。"""
    rows, cols = int(shape[0]), int(shape[1])
    y0 = max(0, int(round(cy - half)))
    x0 = max(0, int(round(cx - half)))
    y1 = min(rows, y0 + 2 * half + 1)
    x1 = min(cols, x0 + 2 * half + 1)
    return y0, y1, x0, x1


def _centroid(win: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """窗口内强度重心 ``(x, y)``（窗口局部坐标，0 起）；``mask`` 外不参与。"""
    weights = win if mask is None else np.where(mask, win, 0.0)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("窗口内总强度为 0，无法求重心")
    gy, gx = np.mgrid[: win.shape[0], : win.shape[1]]
    return (
        float(np.sum(weights * gx) / total),
        float(np.sum(weights * gy) / total),
    )


def _disk_mask(
    shape: tuple[int, int], center_xy: tuple[float, float], radius_px: float
) -> np.ndarray:
    """以 ``center_xy`` 为心的圆孔掩膜（窗口局部坐标）。"""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (xx - center_xy[0]) ** 2 + (yy - center_xy[1]) ** 2 <= float(radius_px) ** 2


def _gauss_centroid(
    win: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, float] | None:
    """可选的二维高斯拟合重心；拟合失败返回 ``None``（调用方回退重心）。

    ``mask`` 外的像素置 0（并参与常数项拟合），避免窗口里相邻衍射级把峰位拖走。
    """
    data = win if mask is None else np.where(mask, win, 0.0)
    try:
        from scipy.optimize import curve_fit

        yy, xx = np.mgrid[: win.shape[0], : win.shape[1]]
        peak = float(data.max())
        if peak <= 0.0:
            return None
        x0, y0 = _centroid(win, mask)

        def model(
            _yy: np.ndarray,
            amp: float,
            cx: float,
            cy: float,
            sx: float,
            sy: float,
            offset: float,
        ) -> np.ndarray:
            return (
                offset
                + amp
                * np.exp(
                    -0.5 * ((xx - cx) ** 2 / sx**2 + (yy - cy) ** 2 / sy**2)
                ).ravel()
            )

        popt, _ = curve_fit(
            model,
            yy,
            data.ravel(),
            p0=(peak, x0, y0, 4.0, 4.0, float(np.percentile(data, 25))),
            bounds=(
                (0.0, 0.0, 0.0, 0.3, 0.3, -np.inf),
                (np.inf, win.shape[1], win.shape[0], 60.0, 60.0, np.inf),
            ),
            maxfev=2000,
        )
        return float(popt[1]), float(popt[2])
    except Exception:  # 拟合不收敛/形状异常：调用方回退重心，不掩盖主判读
        return None


def _half_max_crossing(
    profile: np.ndarray, inside: int, step: int, half_max: float
) -> float | None:
    """从 ``inside`` 沿 ``step`` 找半高交点，线性插值返回亚像素位置。"""
    for i in range(inside, 0 if step < 0 else profile.size - 1, step):
        a = float(profile[i])
        b = float(profile[i + step])
        if a <= half_max <= b or b <= half_max <= a:
            if b == a:
                return float(i)
            return float(i) + (half_max - a) / (b - a) * step
    return None


# --------------------------------------------------------------------------- #
# FWHM 两种口径（为什么必须并列，不能替换）
# --------------------------------------------------------------------------- #
def measure_spot_fwhm(frame: np.ndarray) -> float:
    """``measure_spot`` 口径的 FWHM 直径（px）——几何标定 npz 用的就是这一路。

    与 :func:`measure_fwhm_profiles` 的差别有两处, 都会让同一帧给出不同的数:

    * 本函数先 ``despike(3) + smooth(5)``（box 5×5 模糊）再测宽; 脚本自己的剖面
      法**不平滑**。实测 box 模糊把宽度撑大 0.8–0.95 px（本实验系统的斑比高斯更
      尖峰, 所以相对展宽比纯高斯的 +0.354 px 更大）。
    * 本函数在**单峰像素行/列**上测半高; 脚本自己的剖面法取过中心 5 行/列的
      **平均**剖面。尖峰上单行取到的局部峰更高 ⇒ 半高交点更靠外 ⇒ 更宽。

    合起来两条路径在同一帧上差约 1 px（实测新采集 15.724 vs 14.689、r2
    15.104 vs 14.303）。几何标定 npz 的 ``fwhm0 = 15.404`` 是 ``measure_spot``
    产出的, 所以**对外引用 FWHM 必须用本函数**, 否则跨会话比较会把口径差
    误读成物理变化。

    底噪扣除对 FWHM 几乎无影响（p0→p75 只变 0.02–0.04 px）: 半高交点在峰
    附近, 离底噪很远。所以「减底噪」不是口径差的主因, 平滑才是。
    """
    spot = measure_spot(np.asarray(frame, dtype=np.float64))
    value = float(spot.fwhm_px)
    return value if math.isfinite(value) else float("nan")


def measure_spot_fwhm_for_row(run_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    """按几何标定 npz 的口径量一条探针: **整帧**均值帧上的 ``measure_spot``。

    为什么必须用整帧而不是 96-px 窗口
    ----------------------------------
    ``scripts/slm/calib_geometry_from_orders.py`` 写 npz 时走的是
    ``measure_spot(整帧均值帧)``（``capture()`` 对整帧取平均后整帧送进
    ``measure_spot``）。要与 npz 的 ``fwhm0`` 比大小, 就得照它的口径来:
    窗口会切掉斑外的照明包络, 而 ``measure_spot`` 的 argmax 与半高交点都
    取自**平滑后**的图, 窗口边界附近的 ``edge`` padding 会轻微改值。

    同时给出**逐轴**宽度（despike+smooth 后过质心的 5 行/列平均剖面）:
    单看一个 FWHM 直径会漏掉像散 —— 2026-12-01 那次会话内漂移就是 x 向
    展宽、y 向收窄, 而总功率守恒, 直径只涨了 3%。

    返回 ``fwhm_px`` / ``fwhm_x_px`` / ``fwhm_y_px`` / ``peak`` /
    ``centroid_xy``（npz 口径的质心, 供漂移对照）。
    """
    with np.load(Path(run_dir) / str(row["file"])) as payload:
        raw = np.asarray(payload["raw_frames"])
    mean = np.asarray(raw.mean(axis=0), dtype=np.float64)
    spot = measure_spot(mean)
    smoothed = smooth_frame(despike_frame(mean, 3), 5)
    profiles = measure_fwhm_profiles(
        smoothed, (float(spot.centroid_x), float(spot.centroid_y))
    )
    return {
        "fwhm_px": float(spot.fwhm_px),
        "fwhm_x_px": profiles.get("fwhm_x"),
        "fwhm_y_px": profiles.get("fwhm_y"),
        "peak": float(spot.peak),
        "centroid_xy": [float(spot.centroid_x), float(spot.centroid_y)],
        "hollowness": float(spot.hollowness),
    }


def measure_fwhm_profiles(
    win: np.ndarray, center_xy: tuple[float, float], band: int = 2
) -> dict[str, Any]:
    """半高全宽（px）：过中心的双剖面，返回 ``fwhm_x`` / ``fwhm_y`` 与峰值位置。"""
    cx, cy = center_xy
    rows, cols = win.shape
    x_band = slice(max(0, int(round(cy)) - band), min(rows, int(round(cy)) + band + 1))
    y_band = slice(max(0, int(round(cx)) - band), min(cols, int(round(cx)) + band + 1))
    prof_x = np.asarray(win[x_band, :].mean(axis=0), dtype=np.float64)
    prof_y = np.asarray(win[:, y_band].mean(axis=1), dtype=np.float64)
    out: dict[str, Any] = {}
    for axis, profile in (("x", prof_x), ("y", prof_y)):
        peak_idx = int(np.argmax(profile))
        peak = float(profile[peak_idx])
        half_max = 0.5 * peak
        left = _half_max_crossing(profile, peak_idx, -1, half_max)
        right = _half_max_crossing(profile, peak_idx, +1, half_max)
        out[f"fwhm_{axis}"] = (
            None if left is None or right is None else float(right - left)
        )
        out[f"peak_{axis}"] = float(peak_idx)
    return out


# --------------------------------------------------------------------------- #
# 探针判读
# --------------------------------------------------------------------------- #
def measure_probe(
    run_dir: Path,
    row: dict[str, Any],
    half: int,
    centroid_method: str,
    mask_radius_px: float | None = None,
) -> dict[str, Any]:
    """读一条探针的 npz，按曝光归一并扣四分位底噪，给出重心与峰值。

    窗口以该行 ``spot_xy`` 为中心（光斑随斜坡平移，固定 crop 会偏出窗口）。
    给出两个重心：整窗 ``centroid_full_window`` 与圆孔内的 ``centroid_xy``；
    后者在 ``mask_radius_px`` 不为 ``None`` 时使用，理由是周期 Λ=128 时相邻级
    间距只有 ~59 px，整窗重心会把零级拉进平均（实测把 K 拉低 20–30%）。
    """
    exposure_ms = float(row["exposure_ms"])
    if not math.isfinite(exposure_ms) or exposure_ms <= 0.0:
        raise ValueError(f"{row['label']}: exposure_ms 非正: {exposure_ms!r}")
    spot = row.get("spot_xy")
    if not spot:
        raise ValueError(f"{row['label']}: manifest 行缺 spot_xy，无法定位窗口")
    cx0, cy0 = float(spot[0]), float(spot[1])

    with np.load(Path(run_dir) / str(row["file"])) as payload:
        raw = np.asarray(payload["raw_frames"])
    if raw.ndim != 3:
        raise ValueError(f"{row['label']}: raw_frames 维度应为 3，实际 {raw.shape}")
    y0, y1, x0, x1 = _window_bounds(cx0, cy0, half, raw.shape[1:])
    frames = int(raw.shape[0])
    rates = np.empty((frames, y1 - y0, x1 - x0), dtype=np.float64)
    for i in range(frames):
        rates[i] = np.asarray(raw[i, y0:y1, x0:x1], dtype=np.float64) / exposure_ms

    mean_win = rates.mean(axis=0)
    floor = float(np.percentile(mean_win, 25))
    mean_bg = np.clip(mean_win - floor, 0.0, None)
    local_center = (cx0 - x0, cy0 - y0)
    mask = (
        None
        if mask_radius_px is None
        else _disk_mask(mean_bg.shape, local_center, mask_radius_px)
    )
    per_frame = [np.clip(rate - floor, 0.0, None) for rate in rates]
    per_centroids = np.array(
        [_centroid(win, mask) for win in per_frame], dtype=np.float64
    )

    method_used = "centroid"
    local: tuple[float, float] | None = None
    if centroid_method == "gauss":
        local = _gauss_centroid(mean_bg, mask)
        if local is not None:
            method_used = "gauss"
    if local is None:
        local = _centroid(mean_bg, mask)
    full_local = _centroid(mean_bg)

    clipped = (y1 - y0) < 2 * half + 1 or (x1 - x0) < 2 * half + 1
    fwhm_raw = measure_fwhm_profiles(mean_bg, full_local)
    return {
        "label": row["label"],
        "file": str(row["file"]),
        "exposure_ms": exposure_ms,
        "frames": frames,
        "half_window_px": half,
        "mask_radius_px": mask_radius_px,
        "window_clipped": clipped,
        "window": [int(x0), int(y0), int(x1), int(y1)],
        "spot_xy_manifest": [cx0, cy0],
        "centroid_xy": [x0 + local[0], y0 + local[1]],
        "centroid_full_window": [x0 + full_local[0], y0 + full_local[1]],
        "centroid_method": method_used,
        "centroid_std_px": [
            float(per_centroids[:, 0].std()),
            float(per_centroids[:, 1].std()),
        ],
        "peak_counts_per_ms": float(mean_bg.max()),
        "background_floor_counts_per_ms": floor,
        "fwhm_profile": fwhm_raw,
        "_mean_bg": mean_bg,
    }


def _reference_end_block(
    rows: list[dict[str, Any]],
    run_dir: Path,
    half: int,
    centroid_method: str,
    mask_radius: float | None,
    fwhm_px: float,
    reference: dict[str, Any],
) -> dict[str, Any] | None:
    """会话末尾的第二个零相位参考：同曝光下的 FWHM / 峰值 / 质心漂移。

    为什么单列一块
    --------------
    ``reference_start`` 与 ``reference_end`` 是**同一次会话**里同一相位（零相位）、
    锁定模式下同一曝光的两次取样，两者的差只能来自激光功率、光路或温漂。有这块数字，
    才能把「跨会话差（对 npz 的偏差）」与「会话内漂移」分开，而不是把 FWHM 的偏差一律
    归给曝光。没有 ``reference_end`` 行（旧采集 / 只跑了斜坡）时返回 ``None``。
    """
    row = next(
        (record for record in rows if record.get("label") == REFERENCE_END_LABEL), None
    )
    if row is None:
        return None
    measured = measure_probe(
        run_dir, row, half, centroid_method, mask_radius_px=mask_radius
    )
    fwhm = measured["fwhm_profile"]
    if fwhm.get("fwhm_x") is None or fwhm.get("fwhm_y") is None:
        return {"label": REFERENCE_END_LABEL, "skipped": "FWHM 剖面未找到半高交点"}
    fwhm_end = 0.5 * (float(fwhm["fwhm_x"]) + float(fwhm["fwhm_y"]))
    dx = float(measured["centroid_xy"][0] - reference["centroid_xy"][0])
    dy = float(measured["centroid_xy"][1] - reference["centroid_xy"][1])
    # npz 口径（对外引用口径）的会话内漂移：与 spot 块的 fwhm_measure_spot_px 同源。
    spot_measured = measure_spot_fwhm_for_row(run_dir, row)
    spot_reference = measure_spot_fwhm_for_row(
        run_dir, next(r for r in rows if r.get("label") == REFERENCE_LABEL)
    )
    fwhm_end_spot = float(spot_measured["fwhm_px"])
    fwhm_ref_spot = float(spot_reference["fwhm_px"])
    astig_x = float(spot_measured["fwhm_x_px"]) - float(spot_measured["fwhm_y_px"])
    astig_ref = float(spot_reference["fwhm_x_px"]) - float(spot_reference["fwhm_y_px"])
    return {
        "label": REFERENCE_END_LABEL,
        "exposure_ms": float(measured["exposure_ms"]),
        "fwhm_x_px": float(fwhm["fwhm_x"]),
        "fwhm_y_px": float(fwhm["fwhm_y"]),
        "fwhm_diameter_px": fwhm_end,
        "fwhm_rel_dev_vs_reference": abs(fwhm_end - fwhm_px) / fwhm_px,
        "fwhm_measure_spot_px": fwhm_end_spot,
        "fwhm_measure_spot_rel_dev_vs_reference": (
            abs(fwhm_end_spot - fwhm_ref_spot) / fwhm_ref_spot
            if math.isfinite(fwhm_ref_spot) and fwhm_ref_spot > 0.0
            else None
        ),
        "fwhm_measure_spot_x_px": float(spot_measured["fwhm_x_px"]),
        "fwhm_measure_spot_y_px": float(spot_measured["fwhm_y_px"]),
        "astigmatism_x_minus_y_px": astig_x,
        "astigmatism_x_minus_y_reference_px": astig_ref,
        "astigmatism_shift_px": astig_x - astig_ref,
        "identical_exposure": abs(
            float(measured["exposure_ms"]) - float(reference["exposure_ms"])
        )
        < 1e-9,
        "peak_counts_per_ms": float(measured["peak_counts_per_ms"]),
        "peak_ratio_vs_reference": float(measured["peak_counts_per_ms"])
        / float(reference["peak_counts_per_ms"]),
        "centroid_shift_px": [dx, dy],
        "centroid_shift_norm_px": float(np.hypot(dx, dy)),
    }


def _linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """最小二乘 ``y = C·x + b``；返回 ``(C, b, 残差 RMS)``。"""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    design = np.stack([x, np.ones_like(x)], axis=1)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coef
    rms = float(np.sqrt(np.mean(residual**2))) if residual.size else 0.0
    return float(coef[0]), float(coef[1]), rms


def _axis_points(
    records: list[dict[str, Any]],
    ref_xy: tuple[float, float],
    unit: np.ndarray | None = None,
    key: str = "centroid_xy",
) -> tuple[list[dict[str, Any]], list[float], list[float], np.ndarray]:
    """把一条轴上的探针投影到该轴在 CCD 上的方向，得到 ``(记录, g, 位移, 单位向量)``。

    ``key`` 选择用哪一路坐标（圆孔重心 / 整窗重心 / manifest ``spot_xy``）。
    ``unit`` 为 ``None`` 时由数据自定：取位移最大的探针方向，并翻转成
    「``sign>0`` 的探针位移为正」，这样 ``C`` 恒为正、与 ``ramp_gain_px`` 同号。
    """
    deltas = np.array(
        [
            [
                record[key][0] - ref_xy[0],
                record[key][1] - ref_xy[1],
            ]
            for record in records
        ],
        dtype=np.float64,
    )
    if unit is None:
        norms = np.linalg.norm(deltas, axis=1)
        anchor = int(np.argmax(norms))
        if not math.isfinite(float(norms[anchor])) or norms[anchor] <= 0.0:
            raise ValueError("斜坡探针位移全为 0，无法确定 CCD 方向")
        unit = deltas[anchor] / norms[anchor]
        if records[anchor]["sign"] < 0:
            unit = -unit
    points: list[dict[str, Any]] = []
    gs: list[float] = []
    shifts: list[float] = []
    for record, delta in zip(records, deltas):
        g = record["sign"] * 2.0 * math.pi / record["period"]
        shift = float(delta @ unit)
        gs.append(g)
        shifts.append(shift)
        points.append(
            {
                "label": record["label"],
                "period_slm_px": record["period"],
                "sign": record["sign"],
                "g_rad_per_slm_px": g,
                "displacement_px": shift,
                "delta_xy_px": [float(delta[0]), float(delta[1])],
                "residual_to_theory_px": float(
                    shift - record["sign"] * record["theory_shift_px"]
                ),
            }
        )
    return points, gs, shifts, np.asarray(unit, dtype=np.float64)


def analyse_ramp(
    probes: dict[str, dict[str, Any]],
    reference: dict[str, Any],
    limits: OpticalLimits,
) -> dict[str, Any]:
    """逐轴拟合 ``displacement = C·g + b``，给出 C、K、f_est 与理论偏差。

    坐标有三路，主判读用圆孔重心 ``centroid_xy``；``centroid_full_window`` 与
    manifest ``spot_xy`` 各拟合一条对照，用来暴露「整窗重心被相邻衍射级拉回」
    或「重心与采集脚本定位不一致」的系统偏差。
    """
    by_axis: dict[str, list[dict[str, Any]]] = {"x": [], "y": []}
    for label, record in probes.items():
        parsed = RAMP_LABEL_RE.fullmatch(label)
        if parsed is None:
            continue
        period = int(parsed.group(2))
        by_axis[parsed.group(1)].append(
            dict(
                record,
                period=period,
                sign=int(parsed.group(3)),
                theory_shift_px=limits.ramp_period_to_shift_px(period),
            )
        )

    def _fit_channel(
        records: list[dict[str, Any]],
        key: str,
        unit: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        ref = reference[key]
        _, gs, shifts, unit_used = _axis_points(
            records, (float(ref[0]), float(ref[1])), unit=unit, key=key
        )
        return 2.0 * math.pi * _linear_fit(gs, shifts)[0], unit_used

    blocks: dict[str, Any] = {}
    for axis, records in by_axis.items():
        if not records:
            blocks[axis] = {"skipped": "该轴没有 ramp 探针"}
            continue
        ref = reference["centroid_xy"]
        points, gs, shifts, unit = _axis_points(records, (float(ref[0]), float(ref[1])))
        c_slope, b_intercept, rms = _linear_fit(gs, shifts)
        k_px = 2.0 * math.pi * c_slope
        f_est = limits.focal_from_ramp_gain(abs(k_px))
        gain_theory = limits.ramp_gain_px
        k_full, _ = _fit_channel(records, "centroid_full_window", unit)
        k_spot, _ = _fit_channel(records, "spot_xy_manifest", unit)
        blocks[axis] = {
            "ccd_axis_unit": [float(unit[0]), float(unit[1])],
            "points": points,
            "slope_C_px_per_rad_per_slm_px": c_slope,
            "intercept_b_px": b_intercept,
            "residual_rms_px": rms,
            "K_px_per_period": k_px,
            "K_abs_px_per_period": abs(k_px),
            "f_est_m": f_est,
            "ramp_gain_theory_px": gain_theory,
            "K_rel_dev_vs_theory": abs(k_px - gain_theory) / gain_theory,
            "C_rel_dev_vs_theory": abs(c_slope - gain_theory / (2.0 * math.pi))
            / (gain_theory / (2.0 * math.pi)),
            "K_from_full_window_centroid": k_full,
            "K_from_manifest_spot_xy": k_spot,
            "K_rel_dev_centroid_vs_spot_xy": abs(abs(k_px) - abs(k_spot)) / abs(k_spot),
        }
    return blocks


def _cross_checks(
    limits: OpticalLimits,
    ramp: dict[str, Any],
    spot_fwhm_px: float,
    spot_fwhm_measure_spot_px: float | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """与既有几何标定 npz / 标定焦距比对；返回 ``(数字块, 警告)``。"""
    checks: dict[str, Any] = {}
    warnings: list[str] = []
    if not GEOMETRY_NPZ.exists():
        return {"geometry_npz": f"缺失: {GEOMETRY_NPZ}"}, warnings
    with np.load(GEOMETRY_NPZ) as payload:
        kx = float(payload["Kx"])
        ky = float(payload["Ky"])
        fwhm0 = float(payload["fwhm0"])
    for axis, reference in (("x", kx), ("y", ky)):
        block = ramp.get(axis) or {}
        k_meas = block.get("K_abs_px_per_period")
        if k_meas is None:
            continue
        rel = abs(k_meas - reference) / reference
        checks[f"K_{axis}_measured_px_per_period"] = k_meas
        checks[f"K_{axis}_npz_{'Kx' if axis == 'x' else 'Ky'}"] = reference
        checks[f"K_{axis}_rel_dev_vs_npz"] = rel
        if rel > 0.005:
            warnings.append(
                f"ramp_{axis} 实测 K 与 npz K{'x' if axis == 'x' else 'y'} 偏差 "
                f"{rel:.2%}（>0.5%）"
            )
    checks["fwhm_npz_px"] = fwhm0
    checks["fwhm_measured_px"] = spot_fwhm_px
    checks["fwhm_rel_dev_vs_npz"] = abs(spot_fwhm_px - fwhm0) / fwhm0
    # npz 同款口径（measure_spot）的对比：这是**对外引用**的口径。
    # npz 的 fwhm0 就是 measure_spot 产的, 拿剖面口径去比它会把约 1 px 的
    # 口径差算成「光斑小了 7%」。
    if (
        spot_fwhm_measure_spot_px is not None
        and math.isfinite(spot_fwhm_measure_spot_px)
    ):
        checks["fwhm_measure_spot_px"] = spot_fwhm_measure_spot_px
        checks["fwhm_measure_spot_rel_dev_vs_npz"] = (
            abs(spot_fwhm_measure_spot_px - fwhm0) / fwhm0
        )
        checks["fwhm_profile_vs_measure_spot_delta_px"] = (
            spot_fwhm_px - spot_fwhm_measure_spot_px
        )
    if checks["fwhm_rel_dev_vs_npz"] > 0.05:
        warnings.append(
            f"FWHM（剖面口径）{spot_fwhm_px:.3f} px 与 npz fwhm0 偏差 "
            f"{checks['fwhm_rel_dev_vs_npz']:.2%}（>5%）：**口径不同不可比**，"
            "npz 的 fwhm0 是 measure_spot 口径，对照请看 fwhm_measure_spot_rel_dev_vs_npz"
        )
    if (
        checks.get("fwhm_measure_spot_rel_dev_vs_npz") is not None
        and checks["fwhm_measure_spot_rel_dev_vs_npz"] > 0.05
    ):
        warnings.append(
            f"FWHM（measure_spot 口径，对外引用）{checks['fwhm_measure_spot_px']:.3f} px "
            f"与 npz fwhm0 偏差 {checks['fwhm_measure_spot_rel_dev_vs_npz']:.2%}"
            f"（>5%）：同口径下两次采集的光斑尺寸不一致，r0 只对本目录成立"
        )
    f_values = [block["f_est_m"] for block in ramp.values() if "f_est_m" in block]
    if f_values:
        f_est = float(np.mean(f_values))
        checks["f_est_mean_m"] = f_est
        checks["focal_rel_dev_vs_calibration"] = (
            abs(f_est - limits.focal_m) / limits.focal_m
        )
    checks["f_from_npz_Kx_m"] = limits.focal_from_ramp_gain(kx)
    checks["f_from_npz_Ky_m"] = limits.focal_from_ramp_gain(ky)
    return checks, warnings


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def _self_test_ramp() -> dict[str, Any]:
    """合成斜坡：已知 K/gain 与零点偏移 + 0.3 px 噪声，反解 K 与 f。"""
    limits = DEFAULT_SYSTEM
    gain = limits.ramp_gain_px
    bias = 2.7
    rng = np.random.default_rng(20261201)
    gs: list[float] = []
    shifts: list[float] = []
    for period in (64, 128):
        for sign in (1, -1):
            g = sign * 2.0 * math.pi / period
            shift = sign * limits.ramp_period_to_shift_px(period) + bias
            gs.append(g)
            shifts.append(shift + float(rng.normal(0.0, 0.3)))
    c_slope, b_intercept, rms = _linear_fit(gs, shifts)
    k_px = 2.0 * math.pi * c_slope
    f_est = limits.focal_from_ramp_gain(abs(k_px))
    rel_k = abs(k_px - gain) / gain
    rel_f = abs(f_est - limits.focal_m) / limits.focal_m
    return {
        "name": "ramp_inversion",
        "C": c_slope,
        "K": k_px,
        "f_est_m": f_est,
        "intercept_b_px": b_intercept,
        "residual_rms_px": rms,
        "rel_K_err": rel_k,
        "rel_f_err": rel_f,
        "pass": rel_k < 5e-3 and rel_f < 5e-3,
        "detail": f"K={fmt_metric(k_px, 1)} (理论 {fmt_metric(gain, 1)}), "
        f"f_est={f_est:.6f} m, 残差 RMS={rms:.3f} px",
    }


def _airy_image(
    r0_px: float, center_xy: tuple[float, float], side: int = 129
) -> np.ndarray:
    """合成艾里斑图 ``I = [2J1(v)/v]^2``，``v = 3.8317·r/r0``（含亚像素中心）。"""
    from scipy.special import j1

    half = side // 2
    gy, gx = np.mgrid[-half : half + 1, -half : half + 1]
    radius = np.hypot(gx - center_xy[0], gy - center_xy[1])
    v = (3.8317059702075125 / r0_px) * radius
    image = np.ones_like(v)
    mask = v > 1e-9
    image[mask] = (2.0 * j1(v[mask]) / v[mask]) ** 2
    return image


def _self_test_airy() -> dict[str, Any]:
    """合成已知 r0 的艾里斑（亚像素采样），用 FWHM 剖面反解 r0。"""
    r0_true = 7.5
    image = _airy_image(r0_true, (0.35, -0.42))
    centroid = _centroid(image)
    fwhm = measure_fwhm_profiles(image, centroid)
    fx, fy = fwhm["fwhm_x"], fwhm["fwhm_y"]
    if fx is None or fy is None:
        return {"name": "airy_roundtrip", "pass": False, "detail": "剖面未找到半高交点"}
    fwhm_px = 0.5 * (fx + fy)
    r0_est = fwhm_px / AIRY_FWHM_DIAMETER_PER_R0
    rel = abs(r0_est - r0_true) / r0_true
    return {
        "name": "airy_roundtrip",
        "r0_true_px": r0_true,
        "r0_est_px": r0_est,
        "fwhm_x_px": fx,
        "fwhm_y_px": fy,
        "fwhm_diameter_px": fwhm_px,
        "rel_r0_err": rel,
        "pass": rel < 3e-2,
        "detail": f"r0_true={r0_true} px, r0_est={r0_est:.3f} px, FWHM={fwhm_px:.3f} px",
    }


def _self_test_closure() -> dict[str, Any]:
    """口径 ↔ FWHM ↔ r0 在 ``OpticalLimits`` 上闭环（相对往返误差 <1e-9）。"""
    limits = DEFAULT_SYSTEM
    diameter = 4.04e-3
    r0_px = limits.airy_first_zero_radius_px(diameter)
    fwhm_px = limits.airy_fwhm_diameter_px(diameter)
    d_back = limits.aperture_from_fwhm_px(fwhm_px)
    r0_from_fwhm = fwhm_px / AIRY_FWHM_DIAMETER_PER_R0
    r0_back = limits.airy_first_zero_radius_px(d_back)
    rel_d = abs(d_back - diameter) / diameter
    rel_r0 = abs(r0_back - r0_px) / r0_px
    rel_scale = abs(r0_from_fwhm - r0_px) / r0_px
    closed_f = limits.focal_from_ramp_gain(limits.ramp_gain_px)
    rel_f = abs(closed_f - limits.focal_m) / limits.focal_m
    ok = rel_d < 1e-9 and rel_r0 < 1e-9 and rel_scale < 1e-9 and rel_f < 1e-9
    return {
        "name": "aperture_fwhm_r0_closure",
        "D_m": diameter,
        "r0_px": r0_px,
        "fwhm_px": fwhm_px,
        "D_back_m": d_back,
        "rel_D_err": rel_d,
        "rel_r0_err": rel_r0,
        "rel_f_err": rel_f,
        "ramp_gain_px": limits.ramp_gain_px,
        "pass": ok,
        "detail": f"D={diameter:.6e} m, r0={r0_px:.3f} px, FWHM={fwhm_px:.3f} px, "
        f"往返 |ΔD/D|={rel_d:.2e}",
    }


def run_self_test() -> bool:
    """依次跑三项自检并打印 PASS/FAIL；全部 PASS 才让退出码为 0。"""
    checks = [_self_test_ramp(), _self_test_airy(), _self_test_closure()]
    for check in checks:
        flag = "PASS" if check["pass"] else "FAIL"
        print(f"[{flag}] {check['name']}: {check['detail']}")
    print(
        f"艾里系数自检: r0 系数 {AIRY_FIRST_ZERO_COEFF}, FWHM/r0 {AIRY_FWHM_DIAMETER_PER_R0}"
    )
    return all(check["pass"] for check in checks)


# --------------------------------------------------------------------------- #
# 判读主流程
# --------------------------------------------------------------------------- #
def analyse_run(
    run_dir: Path, half: int, centroid_method: str, mask_factor: float
) -> dict[str, Any]:
    """读一次采集，产出 JSON 结构（含 ramp / spot / airy / cross_checks / warnings）。

    两遍读：第一遍只读 ``reference_start`` 量出 FWHM；第二遍以
    ``mask_factor·FWHM`` 为圆孔半径重测所有探针（含参考），让所有重心用同一
    半径口径 —— 周期 128 的相邻级间距仅 ~59 px，整窗重心会把零级拉进平均。
    """
    rows = load_manifest(run_dir)
    limits, sources = load_limits()
    warnings: list[str] = []
    targets = [
        row
        for row in rows
        if RAMP_LABEL_RE.fullmatch(str(row["label"])) or row["label"] == REFERENCE_LABEL
    ]
    if not any(row["label"] == REFERENCE_LABEL for row in targets):
        raise ValueError(f"{run_dir} 缺 {REFERENCE_LABEL} 行")
    if not any(RAMP_LABEL_RE.fullmatch(str(row["label"])) for row in targets):
        raise ValueError(f"{run_dir} 里没有 ramp_{{x,y}}_{{period}}_{{sign}} 探针")

    first = measure_probe(
        run_dir,
        next(row for row in targets if row["label"] == REFERENCE_LABEL),
        half,
        centroid_method,
    )
    fwhm = first["fwhm_profile"]
    if fwhm["fwhm_x"] is None or fwhm["fwhm_y"] is None:
        raise ValueError("reference_start 的 FWHM 剖面未找到半高交点")
    fwhm_px = 0.5 * (float(fwhm["fwhm_x"]) + float(fwhm["fwhm_y"]))
    mask_radius = float(mask_factor) * fwhm_px
    if not math.isfinite(mask_radius) or mask_radius <= 0.0:
        mask_radius = None

    probes: dict[str, dict[str, Any]] = {}
    for row in targets:
        probes[str(row["label"])] = measure_probe(
            run_dir, row, half, centroid_method, mask_radius_px=mask_radius
        )
    reference = probes[REFERENCE_LABEL]
    end_block = _reference_end_block(rows, run_dir, half, centroid_method, mask_radius, fwhm_px, reference)
    ramp = analyse_ramp(probes, reference, limits)

    # 几何标定 npz 的口径（measure_spot, 整帧均值帧）—— 对外引用 FWHM 用这一路。
    ref_spot = measure_spot_fwhm_for_row(
        run_dir, next(row for row in targets if row["label"] == REFERENCE_LABEL)
    )
    fwhm_spot_px = float(ref_spot["fwhm_px"])

    ref_window = reference["_mean_bg"]
    ee90_px = float(measure_spot_diameter_cam(np.asarray(ref_window), energy=0.90))
    warnings.append("实测斑无零点，r0 为等效量；本实验系统高斯照明无硬光阑")
    if mask_radius is None:
        warnings.append(
            "未启用圆孔掩膜（mask_factor<=0），重心用整窗；"
            "Λ=128 的相邻级间距仅 ~59 px，K 会被零级拉低"
        )
    else:
        warnings.append(
            f"重信用圆孔掩膜半径 {mask_radius:.2f} px = {mask_factor:g}×FWHM；"
            "整窗重心在 Λ=128（相邻级间距 ~59 px）会被零级拉低，"
            "见 ramp.K_from_full_window_centroid"
        )

    d_eff = limits.aperture_from_fwhm_px(fwhm_px)
    r0_px = fwhm_px / AIRY_FWHM_DIAMETER_PER_R0
    r0_px_from_formula = limits.airy_first_zero_radius_px(d_eff)
    fwhm_px_from_formula = limits.airy_fwhm_diameter_px(d_eff)
    airy = {
        "fwhm_diameter_px": fwhm_px,
        "r0_px": r0_px,
        "r0_px_from_formula": r0_px_from_formula,
        "r0_closure_rel_err": abs(r0_px_from_formula - r0_px) / r0_px,
        "fwhm_px_from_formula": fwhm_px_from_formula,
        "D_eff_m": d_eff,
        "recommended_side_px": 2.0 * r0_px,
        "ee90_diameter_px": ee90_px,
        "ee90_over_fwhm": ee90_px / fwhm_px,
    }
    # npz 同款口径的艾里等效量 —— 对外引用这一套。r0 / D_eff / side 都随 FWHM
    # 线性变化, 所以口径差会整块平移; 报告里的 r0 必须标明是哪个口径。
    d_eff_spot = limits.aperture_from_fwhm_px(fwhm_spot_px)
    r0_spot = fwhm_spot_px / AIRY_FWHM_DIAMETER_PER_R0
    airy_measure_spot = {
        "fwhm_diameter_px": fwhm_spot_px,
        "r0_px": r0_spot,
        "r0_px_from_formula": limits.airy_first_zero_radius_px(d_eff_spot),
        "r0_closure_rel_err": abs(
            limits.airy_first_zero_radius_px(d_eff_spot) - r0_spot
        )
        / r0_spot,
        "D_eff_m": d_eff_spot,
        "recommended_side_px": 2.0 * r0_spot,
        "fwhm_x_px": float(ref_spot["fwhm_x_px"]),
        "fwhm_y_px": float(ref_spot["fwhm_y_px"]),
        "astigmatism_x_minus_y_px": float(ref_spot["fwhm_x_px"])
        - float(ref_spot["fwhm_y_px"]),
        "peak": float(ref_spot["peak"]),
        "centroid_xy": list(ref_spot["centroid_xy"]),
        "hollowness": float(ref_spot["hollowness"]),
    }
    # 同一窗口、同一 r0 的合成艾里斑 EE90：只差「尾巴」，用它判实测是否长尾。
    synthetic = _airy_image(
        r0_px,
        (
            reference["centroid_xy"][0] - reference["window"][0],
            reference["centroid_xy"][1] - reference["window"][1],
        ),
        side=ref_window.shape[0],
    )
    synthetic_ee90 = float(measure_spot_diameter_cam(synthetic, energy=0.90))
    airy["ee90_synthetic_airy_px"] = synthetic_ee90
    airy["ee90_rel_dev_vs_synthetic_airy"] = (
        abs(ee90_px - synthetic_ee90) / synthetic_ee90
    )
    if reference["window_clipped"]:
        warnings.append("reference_start 窗口被传感器边界裁剪，FWHM/EE90 依赖裁后区域")
    if airy["ee90_rel_dev_vs_synthetic_airy"] > 0.15:
        warnings.append(
            f"EE90 实测 {ee90_px:.2f} px 比同窗口同 r0 的合成艾里斑 "
            f"{synthetic_ee90:.2f} px 大 {airy['ee90_rel_dev_vs_synthetic_airy']:.1%}："
            "实测斑比艾里更长尾（高斯照明包络/像差），EE90 不宜用于反解口径"
        )

    cross, cross_warnings = _cross_checks(limits, ramp, fwhm_px, fwhm_spot_px)
    warnings.extend(cross_warnings)
    exposures = sorted({float(p["exposure_ms"]) for p in probes.values()})
    if len(exposures) > 1:
        warnings.append(
            "reference 与 ramp 探针曝光不同 "
            f"({', '.join(f'{v:g}' for v in exposures)} ms)；已按 counts/ms 归一"
        )
    if end_block is not None and "fwhm_diameter_px" in end_block:
        if end_block["fwhm_rel_dev_vs_reference"] > 0.02:
            warnings.append(
                f"会话内 FWHM 漂移 {end_block['fwhm_rel_dev_vs_reference']:.2%}："
                f"reference_start {fwhm_px:.3f} px → reference_end "
                f"{end_block['fwhm_diameter_px']:.3f} px"
            )
        if abs(end_block["peak_ratio_vs_reference"] - 1.0) > 0.10:
            warnings.append(
                "会话内峰值功率漂移 "
                f"{end_block['peak_ratio_vs_reference'] - 1.0:+.1%}"
                "（reference_end / reference_start，已按 counts/ms 归一）"
            )
        # 像散漂移: 直径可能只涨 3%, 但 x 涨 y 跌就是像散/模式变化, 不是均匀离焦。
        astig_shift = float(end_block.get("astigmatism_shift_px") or 0.0)
        astig_ref = float(end_block.get("astigmatism_x_minus_y_reference_px") or 0.0)
        if abs(astig_shift) > 0.5:
            warnings.append(
                f"会话内像散差 (FWHM_x−FWHM_y) 变化 {astig_shift:+.2f} px "
                f"（{astig_ref:+.2f} → "
                f"{astig_ref + astig_shift:+.2f} px）：各向异性宽度变化，"
                "总功率守恒下更像像散/模式漂移，不是均匀离焦"
            )
    # 口径差: 同一帧上两法差 ~1 px。不记这条, 读报告的人会把口径差当成物理变化。
    delta_spot = fwhm_px - fwhm_spot_px
    if abs(delta_spot) > 0.3:
        warnings.append(
            f"FWHM 两口径差 {delta_spot:+.3f} px（剖面 {fwhm_px:.3f} vs npz 同款 "
            f"measure_spot {fwhm_spot_px:.3f}）：主因是 measure_spot 的 box5 平滑"
            "（+0.8~0.95 px）与单峰行取样，不是光斑变了；对外引用请用 measure_spot 口径"
        )

    for label, probe in probes.items():
        offset = float(
            np.hypot(
                probe["centroid_xy"][0] - probe["spot_xy_manifest"][0],
                probe["centroid_xy"][1] - probe["spot_xy_manifest"][1],
            )
        )
        if offset > 3.0:
            warnings.append(f"{label}: 质心与 manifest spot_xy 相距 {offset:.2f} px")

    report = {
        "schema": SCHEMA,
        "run_dir": str(run_dir),
        "generated_by": "scripts/slm/airy_scale_probe_20261201.py",
        "optics": {
            "wavelength_m": limits.wavelength_m,
            "focal_m": limits.focal_m,
            "pixel_pitch_m": limits.pixel_pitch_m,
            "camera_pixel_m": limits.camera_pixel_m,
            "slm_pixels": list(limits.slm_pixels),
            "camera_shape": list(limits.camera_shape),
            "sources": sources,
            "ccd_px_per_rad": limits.ccd_px_per_rad,
            "ramp_gain_px": limits.ramp_gain_px,
        },
        "ramp": ramp,
        "judgement_params": {
            "half_window_px": half,
            "mask_factor": float(mask_factor),
            "mask_radius_px": mask_radius,
            "centroid_method": centroid_method,
            "fwhm_caliber": {
                "primary": "measure_spot (整帧均值帧, despike3+smooth5+单峰行半高)",
                "primary_source": "与 data/slm_geometry_calib_20261111.npz 的 fwhm0 同源",
                "secondary": "过质心 5 行/列平均剖面 (窗口内, 减 25 分位底噪, 不平滑)",
                "secondary_note": "仅内部参考: mask_radius 由它定, 不可与 npz 的 fwhm0 直接比",
            },
            "note": "K 对掩膜半径敏感（mask_factor 2→3 使 Ky 变约 -0.37%），"
            "跨会话比较 K 时必须用同一 mask_factor",
        },
        "spot": {
            "fwhm_x_px": float(fwhm["fwhm_x"]),
            "fwhm_y_px": float(fwhm["fwhm_y"]),
            "fwhm_diameter_px": fwhm_px,
            "fwhm_profile_peak_px": [fwhm["peak_x"], fwhm["peak_y"]],
            "fwhm_measure_spot_px": fwhm_spot_px,
            "fwhm_measure_spot_x_px": float(ref_spot["fwhm_x_px"]),
            "fwhm_measure_spot_y_px": float(ref_spot["fwhm_y_px"]),
            "fwhm_measure_spot_astigmatism_x_minus_y_px": float(
                ref_spot["fwhm_x_px"]
            )
            - float(ref_spot["fwhm_y_px"]),
            "fwhm_caliber_delta_px": fwhm_px - fwhm_spot_px,
            "ee90_diameter_px": ee90_px,
            "ee90_over_fwhm": ee90_px / fwhm_px,
            "frames": reference["frames"],
            "exposure_ms": reference["exposure_ms"],
            "centroid_xy": reference["centroid_xy"],
            "centroid_std_px": reference["centroid_std_px"],
            "peak_counts_per_ms": reference["peak_counts_per_ms"],
            "background_floor_counts_per_ms": reference[
                "background_floor_counts_per_ms"
            ],
            "window": reference["window"],
            "half_window_px": reference["half_window_px"],
            "centroid_method": reference["centroid_method"],
            "method": "FWHM 主口径 measure_spot(整帧均值帧, 与 npz fwhm0 同源); "
            "并列给出过质心水平/垂直剖面(各 5 行/列平均)+半高线性插值的窗口口径; "
            "EE90: beam_metrics.measure_spot_diameter_cam; 未用二阶矩",
        },
        "airy": airy,
        "airy_measure_spot": airy_measure_spot,
        "cross_checks": cross,
        "reference_end": end_block,
        "warnings": warnings,
        "probes": {
            label: {k: v for k, v in probe.items() if not k.startswith("_")}
            for label, probe in probes.items()
        },
    }
    return report


def _sanitize(value: Any) -> Any:
    """递归把非有限浮点换成 ``None``，保证 JSON 里不出现 NaN/Inf。"""
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(report: dict[str, Any], path: Path) -> None:
    """落盘 JSON（``allow_nan=False``，因为 :func:`_sanitize` 已清除非有限值）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize(report), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def render_markdown(report: dict[str, Any]) -> str:
    """把判读结果写成 Markdown（参数表 → ramp → 光斑 → 艾里 → 交叉核对 → 警告）。"""
    optics = report["optics"]
    lines = [
        "# 艾里斑尺度标定与自动探测（理想衍射极限光斑）",
        "",
        f"- schema: `{report['schema']}`",
        f"- 采集目录: `{report['run_dir']}`",
        f"- 生成脚本: `{report['generated_by']}`",
        "",
        "## 1. 光学参数（来源见 JSON ``optics.sources``）",
        "",
        "| 参数 | 值 |",
        "| --- | --- |",
        f"| λ | {fmt_metric(optics['wavelength_m'] * 1e9, 1)} nm |",
        f"| f | {fmt_metric(optics['focal_m'] * 1e3, 2)} mm |",
        f"| p_slm | {fmt_metric(optics['pixel_pitch_m'] * 1e6, 2)} µm |",
        f"| p_ccd | {fmt_metric(optics['camera_pixel_m'] * 1e6, 2)} µm |",
        f"| px_per_rad | {fmt_metric(optics['ccd_px_per_rad'], 1)} CCD px/rad |",
        f"| ramp_gain_px (理论) | {fmt_metric(optics['ramp_gain_px'], 1)} |",
        "",
        "## 2. 斜坡反解（f = K·p_slm·p_ccd/λ）",
        "",
        "| 轴 | C (px per rad/SLM px) | K (px/周期) | f_est (m) | 残差 RMS (px) | 理论 K | \\|ΔK/K\\| | K（整窗重心） | K（manifest spot_xy） |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for axis in ("x", "y"):
        block = report["ramp"].get(axis) or {}
        if "K_px_per_period" not in block:
            lines.append(
                f"| {axis} | — | — | — | — | — | {block.get('skipped', '')} | — | — |"
            )
            continue
        lines.append(
            f"| {axis} | {fmt_metric(block['slope_C_px_per_rad_per_slm_px'], 2)} "
            f"| {fmt_metric(block['K_px_per_period'], 1)} | {block['f_est_m']:.6f} "
            f"| {block['residual_rms_px']:.3f} | {fmt_metric(block['ramp_gain_theory_px'], 1)} "
            f"| {block['K_rel_dev_vs_theory']:.2%} "
            f"| {fmt_metric(block['K_from_full_window_centroid'], 1)} "
            f"| {fmt_metric(block['K_from_manifest_spot_xy'], 1)} |"
        )
    lines += [
        "",
        "逐探针（位移 = 该探针质心相对 `reference_start` 质心在本轴 CCD 方向上的投影）：",
        "",
        "| 探针 | 周期 | 符号 | g (rad/SLM px) | 位移 (px) | 理论位移 (px) | 残差 (px) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for axis in ("x", "y"):
        for point in report["ramp"].get(axis, {}).get("points", []):
            theory = point["displacement_px"] - point["residual_to_theory_px"]
            lines.append(
                f"| {point['label']} | {point['period_slm_px']} | {point['sign']:+d} "
                f"| {point['g_rad_per_slm_px']:.5f} | {point['displacement_px']:.2f} "
                f"| {theory:.2f} | {point['residual_to_theory_px']:+.2f} |"
            )
    spot = report["spot"]
    lines += [
        "",
        "## 3. 零相位基准斑尺寸（reference_start）",
        "",
        "| 量 | 值 |",
        "| --- | --- |",
        f"| FWHM_x | {spot['fwhm_x_px']:.3f} px |",
        f"| FWHM_y | {spot['fwhm_y_px']:.3f} px |",
        f"| FWHM 直径（均值，剖面口径） | {spot['fwhm_diameter_px']:.3f} px |",
        f"| **FWHM 直径（measure_spot 口径，对外引用）** | "
        f"**{spot['fwhm_measure_spot_px']:.3f} px** |",
        f"| 两口径差（剖面 − measure_spot） | {spot['fwhm_caliber_delta_px']:+.3f} px |",
        f"| FWHM_x（measure_spot 口径） | {spot['fwhm_measure_spot_x_px']:.3f} px |",
        f"| FWHM_y（measure_spot 口径） | {spot['fwhm_measure_spot_y_px']:.3f} px |",
        f"| 像散差 FWHM_x−FWHM_y（measure_spot） | "
        f"{spot['fwhm_measure_spot_astigmatism_x_minus_y_px']:+.3f} px |",
        f"| EE90 直径 | {spot['ee90_diameter_px']:.3f} px |",
        f"| EE90 / FWHM | {spot['ee90_over_fwhm']:.2f} |",
        f"| EE90（同窗口同 r0 的合成艾里） | {report['airy']['ee90_synthetic_airy_px']:.3f} px "
        f"（实测偏 {report['airy']['ee90_rel_dev_vs_synthetic_airy']:+.1%}） |",
        f"| 帧数 / 曝光 | {spot['frames']} / {spot['exposure_ms']:g} ms |",
        f"| 质心 | ({spot['centroid_xy'][0]:.2f}, {spot['centroid_xy'][1]:.2f}) px |",
    ]
    end = report.get("reference_end") or {}
    if "fwhm_diameter_px" in end:
        lines += [
            "",
            "会话末的第二次零相位参考（同曝光；不加这一块，跨会话差与会话内漂移分不开）：",
            "",
            "| 量 | 值 |",
            "| --- | --- |",
            f"| FWHM 直径（reference_end，剖面口径） | {end['fwhm_diameter_px']:.3f} px "
            f"（对 reference_start 偏 {end['fwhm_rel_dev_vs_reference']:+.2%}） |",
        ]
        if end.get("fwhm_measure_spot_px") is not None:
            lines += [
                f"| FWHM 直径（reference_end，measure_spot 口径） | "
                f"{end['fwhm_measure_spot_px']:.3f} px "
                f"（对 reference_start 偏 "
                f"{end['fwhm_measure_spot_rel_dev_vs_reference']:+.2%}） |",
                f"| 像散差变化（FWHM_x−FWHM_y） | "
                f"{end.get('astigmatism_shift_px', 0.0):+.2f} px "
                f"（{end.get('astigmatism_x_minus_y_reference_px', 0.0):+.2f} → "
                f"{end.get('astigmatism_x_minus_y_px', 0.0):+.2f} px） |",
            ]
        lines += [
            f"| 曝光是否相同 | {'是' if end['identical_exposure'] else '否'} "
            f"（{end['exposure_ms']:g} ms） |",
            f"| 峰值功率比（end/start） | {end['peak_ratio_vs_reference']:.3f} |",
            f"| 质心漂移 | {end['centroid_shift_norm_px']:.2f} px |",
        ]
    lines += [
        "",
        "## 4. 艾里等效量",
        "",
        "对外引用用 measure_spot 口径（与 `data/slm_geometry_calib_20261111.npz` 的 "
        "`fwhm0` 同源）；剖面口径只作内部参考，因为它定的 `mask_radius` 会反过来影响 K。",
        "",
        "| 量 | measure_spot 口径（主） | 剖面口径（内部参考） |",
        "| --- | --- | --- |",
        f"| FWHM 直径 | {report['airy_measure_spot']['fwhm_diameter_px']:.3f} px | "
        f"{report['airy']['fwhm_diameter_px']:.3f} px |",
        f"| r0_px = FWHM/0.8436 | {report['airy_measure_spot']['r0_px']:.3f} px | "
        f"{report['airy']['r0_px']:.3f} px |",
        f"| r0_px（由 D_eff 回代） | "
        f"{report['airy_measure_spot']['r0_px_from_formula']:.3f} px | "
        f"{report['airy']['r0_px_from_formula']:.3f} px |",
        f"| 等效口径 D_eff | {report['airy_measure_spot']['D_eff_m'] * 1e3:.3f} mm | "
        f"{report['airy']['D_eff_m'] * 1e3:.3f} mm |",
        f"| recommended_side_px = 2·r0_px | "
        f"{report['airy_measure_spot']['recommended_side_px']:.2f} px | "
        f"{report['airy']['recommended_side_px']:.2f} px |",
        "",
        "## 5. 交叉核对",
        "",
        "| 项 | 值 |",
        "| --- | --- |",
    ]
    for key, value in report["cross_checks"].items():
        if isinstance(value, float) and key.endswith("_rel_dev_vs_npz"):
            rendered = f"{value:.3%}"
        elif isinstance(value, (int, float)):
            rendered = f"{value:.6g}"
        else:
            rendered = str(value)
        lines.append(f"| {key} | {rendered} |")
    lines += ["", "## 6. 警告", ""]
    lines += [f"- {w}" for w in report["warnings"]] or ["- 无"]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """命令行入口：``--self-test``（默认）/ ``--run DIR``。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--self-test", action="store_true", help="合成数据自检（默认行为）"
    )
    parser.add_argument("--run", type=Path, default=None, help="离线判读的采集目录")
    parser.add_argument(
        "--half-window",
        type=int,
        default=DEFAULT_HALF_WINDOW_PX,
        help="每个探针窗口的半宽 (CCD px)，默认 96",
    )
    parser.add_argument(
        "--centroid-method",
        choices=("centroid", "gauss"),
        default="centroid",
        help="探针定位方法；gauss 失败自动回退 centroid",
    )
    parser.add_argument(
        "--mask-factor",
        type=float,
        default=DEFAULT_MASK_FACTOR,
        help="圆孔掩膜半径 = 该系数 × reference FWHM 直径（0 或负数=整窗，不推荐）",
    )
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    exit_code = 0
    if args.self_test or args.run is None:
        if not run_self_test():
            exit_code = 1
    if args.run is None:
        return exit_code

    report = analyse_run(
        Path(args.run),
        int(args.half_window),
        str(args.centroid_method),
        float(args.mask_factor),
    )
    out_json = Path(args.out_json)
    out_md = Path(args.out_md) if args.out_md else out_json.with_suffix(".md")
    write_json(report, out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(report), encoding="utf-8")
    logger.info("JSON → %s", out_json)
    logger.info("Markdown → %s", out_md)
    for axis in ("x", "y"):
        block = report["ramp"].get(axis) or {}
        if "K_px_per_period" in block:
            logger.info(
                "ramp_%s: K=%s px/period, f_est=%.6f m, 相对理论 %s",
                axis,
                fmt_metric(block["K_px_per_period"], 1),
                block["f_est_m"],
                f"{block['K_rel_dev_vs_theory']:.2%}",
            )
    logger.info(
        "spot: FWHM=%.3f px, EE90=%.3f px, r0=%.3f px, D_eff=%.3f mm, 边长 %.1f px",
        report["spot"]["fwhm_diameter_px"],
        report["spot"]["ee90_diameter_px"],
        report["airy"]["r0_px"],
        report["airy"]["D_eff_m"] * 1e3,
        report["airy"]["recommended_side_px"],
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
