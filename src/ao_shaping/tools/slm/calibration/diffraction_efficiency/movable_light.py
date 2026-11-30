"""可搬光实测（``efficiency_match`` 离轴批）的光度学与结构化报告。

口径来自冻结 v1 分析器（``scripts/slm/efficiency_match_analyze_20261123.py``）：
三块窗（零级 ``r0`` 圆盘、目标 ``side`` 方框、+1 级 ``r1`` 圆盘）的掩膜与积分
逐字移植，聚合量（``F0``、``G0``、``S0``、``S``、``M0``）按 6 帧平相位 / 4 帧
整形与闪耀的均值给出，并逐项与 ``analysis_offaxis.json`` 的登记值比对。

额外补一个窗口交叠诊断：``+1`` 级窗与零级窗圆心距小于 ``r0 + r1`` 时两窗相交，
``M0`` 会混入零级通量，``R / M0`` 不能直接读成「可搬光里搬走的比例」；诊断给出
把整个交叠区都归给零级残余后的干净 ``+1`` 窗上限。

三层结构里的位置：本模块只做算术（numpy / statistics），不画图、不碰设备。
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.tools.slm.calibration.diffraction_efficiency.capture import (
    ROOT,
    Capture,
    CaptureFrame,
    Thresholds,
    load_image,
    read_capture,
    thresholds_from_config,
)

SCHEMA = "movable-light-report/v1"


# ---------------------------------------------------------------------------
# 光度学原语（逐字移植自 scripts/slm/efficiency_match_analyze_20261123.py）
# ---------------------------------------------------------------------------
def disk_mask(
    shape: tuple[int, int], center: tuple[float, float], radius: float
) -> np.ndarray:
    """以 ``center`` 为心、半径 ``radius`` 的圆盘掩膜（冻结脚本 L440-446）。"""
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    dist2 = (rows - center[0]) ** 2 + (cols - center[1]) ** 2
    return dist2 <= radius * radius


def square_mask(
    shape: tuple[int, int], center: tuple[float, float], side: float
) -> np.ndarray:
    """以 ``center`` 为心、边长 ``side`` 的轴对齐正方形掩膜（冻结脚本 L449-457）。"""
    half = side / 2.0
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    in_rows = np.abs(rows - center[0]) <= half
    in_cols = np.abs(cols - center[1]) <= half
    return np.logical_and(in_rows, in_cols)


def integrate(image: np.ndarray, mask: np.ndarray) -> float:
    """掩膜内积分（输入已是暗减图；冻结脚本 L460-462）。"""
    return float(np.sum(image[mask]))


def global_peak(image: np.ndarray) -> tuple[int, int]:
    """全图最亮点索引（冻结脚本 L465-468）。"""
    flat_index = int(np.argmax(image))
    return divmod(flat_index, image.shape[1])


def refine_centroid(
    image: np.ndarray, peak: tuple[int, int], half: int = 12
) -> tuple[float, float]:
    """在峰值附近做强度加权质心（扣全图中位数背景），返回 ``(row, col)``（冻结脚本 L471-489）。"""
    row, col = int(peak[0]), int(peak[1])
    r0, r1 = max(0, row - half), min(image.shape[0], row + half + 1)
    c0, c1 = max(0, col - half), min(image.shape[1], col + half + 1)
    window = image[r0:r1, c0:c1]
    background = float(np.median(image))
    weight = np.clip(window - background, 0.0, None)
    total = float(weight.sum())
    if total <= 0.0:
        return float(row), float(col)
    rows = np.arange(r0, r1, dtype=np.float64)[:, None]
    cols = np.arange(c0, c1, dtype=np.float64)[None, :]
    return (
        float((weight * rows).sum() / total),
        float((weight * cols).sum() / total),
    )


def _local_max_9(masked: np.ndarray) -> np.ndarray:
    """9x9 窗口局部极大。

    等价于 ``scipy.ndimage.maximum_filter(masked, size=9, mode="constant",
    cval=-inf)``（冻结脚本 L524 的做法），但只用 numpy：本包不引入 scipy。
    """
    height, width = masked.shape
    padded = np.pad(masked, 4, mode="constant", constant_values=-np.inf)
    local = masked.copy()
    for dr in range(9):
        for dc in range(9):
            local = np.maximum(local, padded[dr : dr + height, dc : dc + width])
    return local


def _ring_candidates(
    image: np.ndarray,
    center: tuple[float, float],
    sep: float,
    tol: float,
    exclude: float,
    min_distance: float = 20.0,
    max_candidates: int = 400,
) -> list[tuple[float, int, int]]:
    """环带内的局部极大候选，返回 ``[(value, row, col), ...]`` 按强度降序（冻结脚本 L501-541）。"""
    rows, cols = np.ogrid[: image.shape[0], : image.shape[1]]
    dist = np.hypot(rows - center[0], cols - center[1])
    ring = (dist >= sep - tol) & (dist <= sep + tol) & (dist > exclude)
    if not bool(ring.any()):
        return []
    masked = np.where(ring, image, -np.inf)
    local_max = _local_max_9(masked)
    candidates = np.argwhere((masked > -np.inf) & (masked == local_max))
    ordered = sorted(
        ((float(image[r, c]), int(r), int(c)) for r, c in candidates),
        reverse=True,
    )[:max_candidates]
    picked: list[tuple[float, int, int]] = []
    for value, row, col in ordered:
        if value <= 0.0:
            continue
        ok = True
        for _, pr, pc in picked:
            if math.hypot(row - pr, col - pc) < min_distance:
                ok = False
                break
        if ok:
            picked.append((value, row, col))
    return picked


def find_order_peaks(
    image: np.ndarray,
    center: tuple[float, float],
    thresholds: Thresholds,
) -> tuple[tuple[float, int, int] | None, tuple[float, int, int] | None]:
    """找 +1 与 -1 级峰：最强峰为 +1，其反方向最强峰为 -1（冻结脚本 L544-577）。

    反方向判据是方向余弦 ``<= -0.5``（夹角 >= 120 度）；若反方向没有候选，
    就退回除 +1 外最强的候选。
    """
    candidates = _ring_candidates(
        image, center, thresholds.sep, thresholds.tol, thresholds.zero_exclusion
    )
    if not candidates:
        return None, None
    plus = candidates[0]
    pr, pc = float(plus[1]) - center[0], float(plus[2]) - center[1]
    norm = math.hypot(pr, pc)
    minus: tuple[float, int, int] | None = None
    if norm > 0.0:
        ux, uy = pr / norm, pc / norm
        for candidate in candidates[1:]:
            ox = float(candidate[1]) - center[0]
            oy = float(candidate[2]) - center[1]
            other_norm = math.hypot(ox, oy)
            if other_norm <= 0.0:
                continue
            if (ux * ox + uy * oy) / other_norm <= -0.5:
                minus = candidate
                break
    if minus is None and len(candidates) > 1:
        minus = candidates[1]
    return plus, minus


def circle_intersection_area(r0: float, r1: float, d: float) -> float:
    """两圆交集面积（解析式；含相离与包含两个退化分支，冻结脚本 L702-718）。"""
    if d < 0.0:
        raise ValueError("distance must be non-negative")
    if d >= r0 + r1:
        return 0.0
    if d <= abs(r0 - r1):
        return math.pi * min(r0, r1) ** 2
    a0 = r0 * r0 * math.acos((d * d + r0 * r0 - r1 * r1) / (2.0 * d * r0))
    a1 = r1 * r1 * math.acos((d * d + r1 * r1 - r0 * r0) / (2.0 * d * r1))
    a2 = 0.5 * math.sqrt(
        max((-d + r0 + r1) * (d + r0 - r1) * (d - r0 + r1) * (d + r0 + r1), 0.0)
    )
    return a0 + a1 - a2


# ---------------------------------------------------------------------------
# 结构化报告
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameFlux:
    """单帧的三块窗读数（暗减后，原生 counts）。"""

    role: str
    pass_index: int
    center_rc: tuple[float, float]
    target_rc: tuple[float, float]
    plus1_rc: tuple[float, float] | None
    zero_flux: float
    target_flux: float
    plus1_flux: float | None
    plus1_inside_zero_disk: float | None


@dataclass(frozen=True)
class WindowOverlap:
    """零级窗与 +1 级窗的几何交叠诊断。"""

    sep_px_min: float
    sep_px_max: float
    r0_plus_r1_px: float
    g1_inside_zero_disk_mean: float
    g1_inside_zero_disk_frac_mean: float
    blaze_zero_disk_over_f0_mean: float
    m0_clean_upper_bound: float
    m0_clean_over_f0: float
    r_over_m0_clean: float
    movable_light_upper_bound_valid: bool


@dataclass(frozen=True)
class Check:
    """一项聚合重算值 vs ``analysis.json`` 登记值。"""

    name: str
    recomputed: float
    registered: float
    ok: bool


@dataclass(frozen=True)
class MovableLightReport:
    """可搬光实测的结构化报告（JSON 之外不落任何隐式状态）。"""

    capture_dir: Path
    analysis_json: Path
    r0_px: float
    r1_px: float
    side_px: float
    f0: float
    g0: float
    s0: float
    s: float
    m0: float
    overlap: WindowOverlap
    frames: tuple[FrameFlux, ...]
    checks: tuple[Check, ...]

    @property
    def moved(self) -> float:
        """搬出零级的量 ``R = F0 - G0``。"""
        return self.f0 - self.g0

    @property
    def delta_s(self) -> float:
        """落进目标框的增量 ``ΔS = S - S0``。"""
        return self.s - self.s0

    @property
    def r_over_f0(self) -> float:
        return self.moved / self.f0

    @property
    def ds_over_f0(self) -> float:
        return self.delta_s / self.f0

    @property
    def m0_over_f0(self) -> float:
        return self.m0 / self.f0

    @property
    def r_over_m0(self) -> float:
        return self.moved / self.m0

    @property
    def ds_over_m0(self) -> float:
        return self.delta_s / self.m0

    @property
    def all_checks_ok(self) -> bool:
        """8 项聚合重算是否全部与登记值一致。"""
        return all(check.ok for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        """给 ``movable_light.json`` 用的序列化（键顺序稳定）。"""
        overlap = self.overlap
        return {
            "schema": SCHEMA,
            "capture_dir": _display_path(self.capture_dir),
            "analysis_json": _display_path(self.analysis_json),
            "windows": {
                "r0_px": self.r0_px,
                "r1_px": self.r1_px,
                "side_px": self.side_px,
            },
            "aggregates": {
                "f0": self.f0,
                "g0": self.g0,
                "moved": self.moved,
                "s0": self.s0,
                "s": self.s,
                "delta_s": self.delta_s,
                "m0": self.m0,
                "r_over_f0": self.r_over_f0,
                "ds_over_f0": self.ds_over_f0,
                "m0_over_f0": self.m0_over_f0,
                "r_over_m0": self.r_over_m0,
                "ds_over_m0": self.ds_over_m0,
            },
            "window_overlap": {
                "sep_px_min": overlap.sep_px_min,
                "sep_px_max": overlap.sep_px_max,
                "r0_plus_r1_px": overlap.r0_plus_r1_px,
                "g1_inside_zero_disk_mean": overlap.g1_inside_zero_disk_mean,
                "g1_inside_zero_disk_frac_mean": overlap.g1_inside_zero_disk_frac_mean,
                "blaze_zero_disk_over_f0_mean": overlap.blaze_zero_disk_over_f0_mean,
                "m0_clean_upper_bound": overlap.m0_clean_upper_bound,
                "m0_clean_over_f0": overlap.m0_clean_over_f0,
                "r_over_m0_clean": overlap.r_over_m0_clean,
                "movable_light_upper_bound_valid": overlap.movable_light_upper_bound_valid,
            },
            "frames": [
                {
                    "role": frame.role,
                    "pass_index": frame.pass_index,
                    "center_rc": list(frame.center_rc),
                    "target_rc": list(frame.target_rc),
                    "plus1_rc": None
                    if frame.plus1_rc is None
                    else list(frame.plus1_rc),
                    "zero_flux": frame.zero_flux,
                    "target_flux": frame.target_flux,
                    "plus1_flux": frame.plus1_flux,
                    "plus1_inside_zero_disk": frame.plus1_inside_zero_disk,
                }
                for frame in self.frames
            ],
            "checks": [
                {
                    "name": check.name,
                    "recomputed": check.recomputed,
                    "registered": check.registered,
                    "ok": check.ok,
                }
                for check in self.checks
            ],
            "verdict": {
                "all_checks_ok": self.all_checks_ok,
                "movable_light_upper_bound_valid": overlap.movable_light_upper_bound_valid,
            },
        }


def _display_path(path: Path) -> str:
    """相对仓库根的 posix 路径；跨盘/装在库里时退回绝对路径。"""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def close(left: float, right: float, tol: float = 1e-6) -> bool:
    """相对容差比对（与标注图脚本同一判据）。"""
    return abs(left - right) <= tol * max(abs(left), abs(right), 1.0)


class MovableLightError(RuntimeError):
    """采集或登记值不足以复算可搬光量。"""


def _dark_subtracted(frame: CaptureFrame, dark: np.ndarray) -> np.ndarray:
    """读原始帧并做同曝光暗减：``np.clip(image - dark, 0, None)``。"""
    return np.clip(load_image(frame.path) - dark, 0.0, None)


def analyze_movable_light(capture_dir: Path, analysis_json: Path) -> MovableLightReport:
    """复算 6 帧平相位 / 4 帧整形 / 4 帧闪耀的聚合量，并与登记值逐项比对。

    ``analysis_json`` 提供 ``delta_rc``（目标框相对 ``c_pass`` 的偏移）与每遍
    ``c_pass`` / ``eta_d`` 登记值；三块窗的尺寸来自采集目录的冻结配置。
    """
    capture: Capture = read_capture(Path(capture_dir))
    if capture.dark is None:
        raise MovableLightError("缺暗帧：可搬光复算只对同曝光暗库的正式采集成立")
    analysis_path = Path(analysis_json)
    ana = json.loads(analysis_path.read_text(encoding="utf-8"))
    th = thresholds_from_config(capture.config)
    dark = capture.dark
    delta = np.array(ana["delta_rc"], dtype=float)
    c_pass = {
        int(p["pass"]): (float(p["c_pass"][0]), float(p["c_pass"][1]))
        for p in ana["passes"]
    }

    def target_of(pass_index: int) -> tuple[float, float]:
        cx, cy = c_pass[pass_index]
        return (cx + float(delta[0]), cy + float(delta[1]))

    flats = [f for f in capture.frames if f.role.startswith("flat")]
    shaping = [f for f in capture.frames if f.role == "shaping"]
    blazes = [f for f in capture.frames if f.role == "blaze"]

    flat_recs: list[dict[str, Any]] = []
    for f in flats:
        img = _dark_subtracted(f, dark)
        center = refine_centroid(img, global_peak(img))
        target = target_of(f.pass_index)
        flat_recs.append(
            {
                "frame_id": f.frame_id,
                "pass": f.pass_index,
                "f0": integrate(img, disk_mask(img.shape, center, th.r0)),
                "s0": integrate(img, square_mask(img.shape, target, th.side)),
                "center": center,
                "target": target,
            }
        )

    shape_recs: list[dict[str, Any]] = []
    for f in shaping:
        img = _dark_subtracted(f, dark)
        c0 = c_pass[f.pass_index]
        target = target_of(f.pass_index)
        shape_recs.append(
            {
                "frame_id": f.frame_id,
                "pass": f.pass_index,
                "g0": integrate(img, disk_mask(img.shape, c0, th.r0)),
                "s": integrate(img, square_mask(img.shape, target, th.side)),
                "center": c0,
                "target": target,
            }
        )

    blaze_recs: list[dict[str, Any]] = []
    g1_pass: dict[int, list[float]] = {}
    for f in blazes:
        img = _dark_subtracted(f, dark)
        pass_index = f.pass_index
        plus, _minus = find_order_peaks(img, c_pass[pass_index], th)
        if plus is None:
            raise MovableLightError(f"轮 {pass_index} 未找到 +1 级峰：窗与阈值可能不符")
        plus1 = (float(plus[1]), float(plus[2]))
        g1 = integrate(img, disk_mask(img.shape, plus1, th.r1))
        blaze_recs.append(
            {
                "frame_id": f.frame_id,
                "pass": pass_index,
                "g1": g1,
                "plus1": plus1,
                "image": img,
                "center": c_pass[pass_index],
                "target": target_of(pass_index),
                "target_flux": integrate(
                    img, square_mask(img.shape, target_of(pass_index), th.side)
                ),
            }
        )
        g1_pass.setdefault(pass_index, []).append(g1)

    if len(flat_recs) != 6 or len(shape_recs) != 4 or len(blaze_recs) != 4:
        raise MovableLightError(
            f"帧数不符：flat={len(flat_recs)} shaping={len(shape_recs)} blaze={len(blaze_recs)}"
            "（应为 6 / 4 / 4）"
        )

    # ---------- 聚合重算并与登记值逐项比对 ----------
    f0 = statistics.fmean(r["f0"] for r in flat_recs)
    g0 = statistics.fmean(r["g0"] for r in shape_recs)
    s0 = statistics.fmean(r["s0"] for r in flat_recs)
    s_value = statistics.fmean(r["s"] for r in shape_recs)
    m0 = statistics.fmean(g1_pass[1] + g1_pass[2])

    reg_shape = [r for r in ana["frames"] if str(r["role"]) == "shaping"]
    checks: list[Check] = []

    def add_check(name: str, recomputed: float, registered: float) -> None:
        checks.append(
            Check(
                name=name,
                recomputed=float(recomputed),
                registered=float(registered),
                ok=close(float(recomputed), float(registered)),
            )
        )

    add_check("F0 均值", f0, float(ana["photometry"]["f0_mean"]))
    add_check(
        "G0 均值",
        g0,
        statistics.fmean(float(r["b_zero"]) for r in reg_shape),
    )
    add_check("S0 均值", s0, float(ana["photometry"]["s0_offaxis_mean"]))
    add_check("S 均值", s_value, statistics.fmean(float(r["s"]) for r in reg_shape))
    for pass_index, registered_f0 in sorted(
        (int(k), float(v)) for k, v in ana["photometry"]["f0_pass"].items()
    ):
        add_check(
            f"F0 轮{pass_index} 均值",
            statistics.fmean(r["f0"] for r in flat_recs if r["pass"] == pass_index),
            registered_f0,
        )
    for pass_index, values in sorted(g1_pass.items()):
        registered_eta = next(
            p["eta_d"] for p in ana["passes"] if int(p["pass"]) == pass_index
        )
        add_check(
            f"G1 轮{pass_index} 均值",
            statistics.fmean(values),
            statistics.fmean(e * f0 for e in registered_eta),
        )

    logger.info(
        "F0={:.4f} G0={:.4f} R={:.4f} S0={:.4f} S={:.4f} dS={:.4f} M0={:.4f}",
        f0,
        g0,
        f0 - g0,
        s0,
        s_value,
        s_value - s0,
        m0,
    )

    # ---------- 窗口交叠诊断：+1 级窗与零级窗的几何关系与通量归属 ----------
    height, width = blaze_recs[0]["image"].shape
    rows_g, cols_g = np.ogrid[:height, :width]
    diag_frames: list[dict[str, Any]] = []
    for rb_rec in blaze_recs:
        image = rb_rec["image"]
        zero_c = rb_rec["center"]
        plus_c = rb_rec["plus1"]
        d_zero = np.hypot(rows_g - zero_c[0], cols_g - zero_c[1])
        d_plus = np.hypot(rows_g - plus_c[0], cols_g - plus_c[1])
        w1 = d_plus <= th.r1
        g1 = float(image[w1].sum())
        g1_in = float(image[w1 & (d_zero <= th.r0)].sum())
        gz = float(image[d_zero <= th.r0].sum())
        diag_frames.append(
            {
                "pass": rb_rec["pass"],
                "zero_flux": gz,
                "g1": g1,
                "g1_inside_zero_disk": g1_in,
                "g1_inside_zero_disk_frac": g1_in / g1,
                "g1_outside_zero_disk": g1 - g1_in,
                "blaze_zero_disk_over_f0": gz / f0,
                "sep_px": float(np.hypot(plus_c[0] - zero_c[0], plus_c[1] - zero_c[1])),
            }
        )
        rb_rec["diag"] = diag_frames[-1]
    g1_in_mean = statistics.fmean(d["g1_inside_zero_disk"] for d in diag_frames)
    g1_in_frac_mean = statistics.fmean(
        d["g1_inside_zero_disk_frac"] for d in diag_frames
    )
    m0_clean = statistics.fmean(d["g1_outside_zero_disk"] for d in diag_frames)
    gz_frac_mean = statistics.fmean(d["blaze_zero_disk_over_f0"] for d in diag_frames)
    sep_min = min(d["sep_px"] for d in diag_frames)
    sep_max = max(d["sep_px"] for d in diag_frames)
    r_over_m0_clean = (f0 - g0) / m0_clean

    overlap = WindowOverlap(
        sep_px_min=float(sep_min),
        sep_px_max=float(sep_max),
        r0_plus_r1_px=float(th.r0 + th.r1),
        g1_inside_zero_disk_mean=float(g1_in_mean),
        g1_inside_zero_disk_frac_mean=float(g1_in_frac_mean),
        blaze_zero_disk_over_f0_mean=float(gz_frac_mean),
        m0_clean_upper_bound=float(m0_clean),
        m0_clean_over_f0=float(m0_clean / f0),
        r_over_m0_clean=float(r_over_m0_clean),
        movable_light_upper_bound_valid=bool(r_over_m0_clean <= 1.0),
    )
    # `analysis_offaxis.json` 没有登记 `window_overlap`（该块只存在于图 3 的历史
    # `.diagnostics.json` 里），故交叠量无法与登记值对账；它的正确性由
    # tests/.../test_movable_light.py 的 golden 断言（逐字段 rel=1e-6）守住。
    failures = sum(1 for check in checks if not check.ok)
    logger.info(
        "聚合对账 {} 项：{} 项 ok，{} 项不符",
        len(checks),
        len(checks) - failures,
        failures,
    )
    logger.info(
        "窗口交叠：圆心距 {:.2f}–{:.2f} px（< {:.0f}），+1 窗内 {:.2%} 落在零级盘",
        sep_min,
        sep_max,
        th.r0 + th.r1,
        g1_in_frac_mean,
    )

    # 帧级读数：三个 recs 列表与 flats / shaping / blazes 同序（同一循环里生成），
    # 按 frame_id 落表后再按采集顺序摊平，暗帧自然被排除。
    flux_by_id: dict[str, FrameFlux] = {}

    def _add(frame: CaptureFrame, **values: Any) -> None:
        flux_by_id[frame.frame_id] = FrameFlux(
            role=frame.role, pass_index=frame.pass_index, **values
        )

    for frame, rec in zip(flats, flat_recs, strict=True):
        _add(
            frame,
            center_rc=rec["center"],
            target_rc=rec["target"],
            plus1_rc=None,
            zero_flux=float(rec["f0"]),
            target_flux=float(rec["s0"]),
            plus1_flux=None,
            plus1_inside_zero_disk=None,
        )
    for frame, rec in zip(shaping, shape_recs, strict=True):
        _add(
            frame,
            center_rc=rec["center"],
            target_rc=rec["target"],
            plus1_rc=None,
            zero_flux=float(rec["g0"]),
            target_flux=float(rec["s"]),
            plus1_flux=None,
            plus1_inside_zero_disk=None,
        )
    for frame, rec in zip(blazes, blaze_recs, strict=True):
        _add(
            frame,
            center_rc=rec["center"],
            target_rc=rec["target"],
            plus1_rc=rec["plus1"],
            zero_flux=float(rec["diag"]["zero_flux"]),
            target_flux=float(rec["target_flux"]),
            plus1_flux=float(rec["g1"]),
            plus1_inside_zero_disk=float(rec["diag"]["g1_inside_zero_disk"]),
        )
    frames_out = [
        flux_by_id[f.frame_id] for f in capture.frames if f.frame_id in flux_by_id
    ]

    return MovableLightReport(
        capture_dir=Path(capture_dir),
        analysis_json=analysis_path,
        r0_px=float(th.r0),
        r1_px=float(th.r1),
        side_px=float(th.side),
        f0=float(f0),
        g0=float(g0),
        s0=float(s0),
        s=float(s_value),
        m0=float(m0),
        overlap=overlap,
        frames=tuple(frames_out),
        checks=tuple(checks),
    )


def write_report_json(report: MovableLightReport, path: Path) -> Path:
    """把报告写成 ``movable-light-report/v1`` JSON（UTF-8、LF、2 空格缩进）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    logger.info("写出 {}", path)
    return path
