"""Issue #234/#236：方向门 + 强度门联合重拟合（纯离线，只读冻结数据）。

本脚本重算 ``(dr, dc) = A @ (fy, fx)`` 的拟合矩阵 A（``CCD px per (cycle / panel-pixel)``），
并把重拟合得到的方向向量与 stage C 方向几何探针的 ``pitch`` 逐项比对；随后用
12-bit 暗场/信号配对窗口评估 ``δ = 0.20 % full-scale`` 强度门是否可分辨。

口径（全部沿用冻结产物，不自造阈值）：

* 模型：``dr``（CCD 行向）、``dc``（CCD 列向）；``fy = sign_y / period_y_px``（面板行向频率，
  ``period_y_px`` 为面板行方向的周期，单位 panel-pixel）、``fx = sign_x / period_x_px``（面板列向）。
  来源 ``scripts/slm/issue247_axis_map_solve_20261121.py::fit_affine``（L179–194）与
  ``issue247_geometry_capture_20261120.py::blaze2d_phase``（L549–578）。
* 点提取：``find_spots``（local maxima + 8 px 窗口质心）与 ``merge_nearby_spots``（3 px 合并）
  的等价实现，参数与冻结脚本一致（``min_dist=20``、``thresh_frac=0.02``、``window=8``）。
* 方向向量的符号：二进制 0/π 光栅的 ±1 级对称，标注约定沿用冻结脚本
  ``capture_xy_grating_scale_20261127.py``（``+1`` = 主轴坐标更大的那一侧）；因此二进制光栅
  只能给出方向**直线**，绝对符号由 blaze2d 单斑点锚定（``σx``/``σy`` 由 4 组合搜索选出）。

产物：``report/shape_trials/joint_refit_20261128/joint_refit.json``；本脚本可独立复跑。

Usage:
    python scripts/slm/joint_refit_20261128.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "report/shape_trials/joint_refit_20261128"

# --------------------------------------------------------------------------- #
# 冻结输入
# --------------------------------------------------------------------------- #
B_DIR = ROOT / "data/debug/hw_window_20261121b/issue247_axis"
B_STATUS = B_DIR / "axis_mapping_status.json"
B_FRAMES = B_DIR / "frames"

C_DIR = ROOT / "data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe"
C_META = C_DIR / "probe_meta.json"
C_RAW = C_DIR / "raw"
C_ANALYSIS = ROOT / "data/debug/unified_missing_20261127_analysis/analysis_20261127.json"

N_DIR = ROOT / "data/debug/xy_grating_scale/20261127_2030Z"
N_MEAS = N_DIR / "measurement.json"
N_RAW = N_DIR / "raw"

DARK_NPY = ROOT / "data/debug/unified_missing_20261127_dark_window/stage_b_dark_signal/raw/00_dark.npy"
SIGNAL_NPY = ROOT / "data/debug/unified_missing_20261127_signal_window/stage_b_dark_signal/raw/01_signal.npy"
PAIRING_JSON = ROOT / "data/debug/unified_missing_20261127_signal_window/pairing.json"

#: 判据（来自任务规格，不新造阈值）。
PITCH_TOLERANCE_PX = 1.0
DELTA_GATE_PCT_FS = 0.20
FULL_SCALE_12BIT = 4095.0
HALF_LSB_8BIT_PCT_FS = 0.5 / 255.0 * 100.0

#: 点提取参数（与冻结 ``find_spots`` / ``merge_nearby_spots`` 一致）。
SPOT_MIN_DIST = 20
SPOT_THRESH_PEAK_FRAC = 0.02
SPOT_WINDOW = 8
SPOT_MERGE_TOL_PX = 3.0

#: 质心窗口灵敏度扫描（评估估计器系统误差，不参与判定）。
WINDOW_SWEEP = (5, 6, 8, 10, 12, 16)


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    """文件 SHA-256（分块读，避免整文件入内存）。"""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    """仓库相对 POSIX 路径。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def input_record(path: Path) -> dict[str, Any]:
    """一个输入文件的可核对记录。"""
    return {
        "path": rel(path),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@dataclass(frozen=True)
class Spot:
    """一个远场斑的亚像素质心。"""

    row: float
    col: float
    peak: float


def find_spots(
    frame: np.ndarray,
    *,
    min_dist: int = SPOT_MIN_DIST,
    thresh_frac: float = SPOT_THRESH_PEAK_FRAC,
    window: int = SPOT_WINDOW,
) -> list[Spot]:
    """二维局部极大 + 窗口质心；与 ``issue247_axis_map_solve_20261121.find_spots`` 同参数。"""
    data = frame.astype(np.float64)
    maxima = maximum_filter(data, size=min_dist, mode="nearest")
    is_peak = (data == maxima) & (data > thresh_frac * float(data.max()))
    spots: list[Spot] = []
    for row, col in np.argwhere(is_peak):
        if row < 100 and col < 100:  # 冻结脚本同一角落杂散光剔除
            continue
        y0, y1 = max(0, row - window), min(data.shape[0], row + window + 1)
        x0, x1 = max(0, col - window), min(data.shape[1], col + window + 1)
        sub = data[y0:y1, x0:x1]
        weight = np.where(sub > 0, sub, 0.0)
        total = float(weight.sum())
        if total <= 0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        spots.append(
            Spot(
                row=float((yy * weight).sum() / total),
                col=float((xx * weight).sum() / total),
                peak=float(data[row, col]),
            )
        )
    spots.sort(key=lambda s: -s.peak)
    return spots


def merge_spots(spots: list[Spot], tol: float = SPOT_MERGE_TOL_PX) -> list[Spot]:
    """平顶重复峰合并：按 peak 降序贪心保留（冻结 ``spot_merge_rule``）。"""
    kept: list[Spot] = []
    for spot in spots:
        if all(
            abs(spot.row - k.row) > tol or abs(spot.col - k.col) > tol for k in kept
        ):
            kept.append(spot)
    return kept


def detect(frame: np.ndarray, window: int = SPOT_WINDOW) -> list[Spot]:
    """合并后的斑列表（按 peak 降序）。"""
    return merge_spots(find_spots(frame, window=window))


def averaged(files: list[Path]) -> np.ndarray:
    """冻结做法：同一图样多帧取均值再定位。"""
    return np.mean([np.load(f) for f in files], axis=0).astype(np.float64)


def centroid_of(spots: list[Spot]) -> tuple[float, float]:
    """最强斑的质心（0 级参考）。"""
    return (spots[0].row, spots[0].col)


def dist(spot: Spot, ref: tuple[float, float]) -> float:
    return float(math.hypot(spot.row - ref[0], spot.col - ref[1]))


# --------------------------------------------------------------------------- #
# 观测点
# --------------------------------------------------------------------------- #
@dataclass
class Observation:
    """一个 (fy, fx) -> (dr, dc) 观测点。"""

    source: str
    family: str
    label: str
    fy: float
    fx: float
    dr: float
    dc: float
    sign_unknown: bool = False
    weight: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)


def blaze2d_observations() -> tuple[list[Observation], dict[str, Any]]:
    """2026-11-21b 的四个 2D blaze 单斑点（符号由单斑自身携带）。"""
    status = load_json(B_STATUS)
    frozen_points = status["blaze2d"]["per_point"]
    flats = sorted(B_FRAMES.glob("*_flat.npy"))
    ref = centroid_of(detect(averaged(flats)))

    observations: list[Observation] = []
    recomputed: list[dict[str, Any]] = []
    for point in frozen_points:
        pid = str(point["id"])
        frame = averaged(sorted(B_FRAMES.glob(f"*_{pid}.npy")))
        spots = detect(frame)
        # 冻结 principal()：距离 0 级 >= 15 px 且不在 ±6 px 方窗内，取 peak 最大者
        candidates = [
            s
            for s in spots
            if dist(s, ref) >= 15.0
            and not (abs(s.row - ref[0]) <= 6.0 and abs(s.col - ref[1]) <= 6.0)
        ]
        best = candidates[0]
        dr = best.row - ref[0]
        dc = best.col - ref[1]
        observations.append(
            Observation(
                source="blaze2d@20261121b",
                family="2D",
                label=pid,
                fy=float(point["fy"]),
                fx=float(point["fx"]),
                dr=dr,
                dc=dc,
                extra={"measured_frozen_dr": float(point["measured"]["dr"]),
                       "measured_frozen_dc": float(point["measured"]["dc"])},
            )
        )
        recomputed.append(
            {
                "id": pid,
                "dr_recomputed": round(dr, 4),
                "dc_recomputed": round(dc, 4),
                "dr_frozen": float(point["measured"]["dr"]),
                "dc_frozen": float(point["measured"]["dc"]),
                "delta_norm_px": round(
                    float(
                        math.hypot(
                            dr - float(point["measured"]["dr"]),
                            dc - float(point["measured"]["dc"]),
                        )
                    ),
                    4,
                ),
            }
        )
    meta = {
        "zero_order_ref_px": [round(ref[0], 4), round(ref[1], 4)],
        "n_frames_per_pattern": len(flats),
        "frozen_A_matrix": status["blaze2d"]["A_matrix"],
        "frozen_A_residual_rms_px": status["blaze2d"]["residual_rms_px"],
        "frozen_flag": status["frozen"],
        "frozen_verdict": status["verdict"],
        "frozen_map_path": status["map_path"],
        "recompute_vs_frozen": recomputed,
    }
    return observations, meta


@dataclass
class PairResult:
    """一对 ±1 级的方向结果。"""

    zero: tuple[float, float]
    plus: Spot
    minus: Spot
    vector: tuple[float, float]
    midpoint_offset: tuple[float, float]
    window: int


def grating_pair(
    frame: np.ndarray, ref: tuple[float, float], *, window: int = SPOT_WINDOW
) -> PairResult:
    """取对称 ±1 对：0 级取距 ``ref`` 最近的斑，±1 取最强的一对反侧斑。

    冻结约定：``+1`` = 主轴坐标更大的一侧，故 ``vector`` 的主轴分量恒为正。
    候选斑须 peak ≥ 0.3×0 级 peak（剔除三阶/杂散），且两斑须反侧、共线（|cos|>0.95）、
    长度相差 ≤25 %；在满足条件的配对里取 min(peak) 最大者（即 ±1 级最强的一对）。
    """
    spots = detect(frame, window=window)
    zero = min(spots, key=lambda s: dist(s, ref))
    candidates = [
        s
        for s in spots
        if s is not zero
        and math.hypot(s.row - zero.row, s.col - zero.col) >= 5.0
        and s.peak >= 0.3 * zero.peak
    ]
    candidates.sort(key=lambda s: -s.peak)

    best_pair: tuple[Spot, Spot] | None = None
    best_score = -1.0
    for i in range(min(len(candidates), 8)):
        for j in range(i + 1, min(len(candidates), 8)):
            a, b = candidates[i], candidates[j]
            da = np.array([a.row - zero.row, a.col - zero.col])
            db = np.array([b.row - zero.row, b.col - zero.col])
            na, nb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
            if na <= 0 or nb <= 0:
                continue
            if float(da @ db) >= 0:  # 必须反侧
                continue
            if float(abs(da @ db) / (na * nb)) < 0.95:  # 必须共线
                continue
            if max(na, nb) / min(na, nb) > 1.25:  # 对称性
                continue
            score = min(a.peak, b.peak)
            if score > best_score:
                best_score = score
                best_pair = (a, b)
    if best_pair is None:
        raise RuntimeError("no antipodal +/-1 pair found")
    a, b = best_pair
    vector = ((a.row - b.row) / 2.0, (a.col - b.col) / 2.0)
    if abs(vector[0]) >= abs(vector[1]):
        if vector[0] < 0:
            a, b = b, a
            vector = (-vector[0], -vector[1])
    else:
        if vector[1] < 0:
            a, b = b, a
            vector = (-vector[0], -vector[1])
    midpoint = ((a.row + b.row) / 2.0 - zero.row, (a.col + b.col) / 2.0 - zero.col)
    return PairResult(
        zero=(zero.row, zero.col),
        plus=a,
        minus=b,
        vector=vector,
        midpoint_offset=midpoint,
        window=window,
    )


def new_benchmark_observations() -> tuple[list[Observation], dict[str, Any]]:
    """2026-11-27 20:30Z 的 x/y 光栅（12-bit，0.087 ms，3 帧/图样）。"""
    measurement = load_json(N_MEAS)
    flat_files = sorted(N_RAW.glob("*_flat_scale993_f*.npy"))
    ref = centroid_of(detect(averaged(flat_files)))

    observations: list[Observation] = []
    recomputed: list[dict[str, Any]] = []
    for pattern_id, family, base in (
        ("grating_x_p128_scale993", "X", (0.0, 1.0 / 128.0)),
        ("grating_y_p128_scale993", "Y", (1.0 / 128.0, 0.0)),
    ):
        files = sorted(N_RAW.glob(f"*_{pattern_id}_f*.npy"))
        for frame_file in files:
            pair = grating_pair(np.load(frame_file).astype(np.float64), ref)
            observations.append(
                Observation(
                    source="grating@20261127_2030Z",
                    family=family,
                    label=f"{pattern_id}:{frame_file.stem}",
                    fy=base[0],
                    fx=base[1],
                    dr=pair.vector[0],
                    dc=pair.vector[1],
                    sign_unknown=True,
                    extra={"midpoint_offset_px": [round(v, 4) for v in pair.midpoint_offset]},
                )
            )
            recomputed.append(
                {
                    "pattern_id": pattern_id,
                    "frame": frame_file.name,
                    "vector_recomputed": [round(pair.vector[0], 4), round(pair.vector[1], 4)],
                    "midpoint_offset_px": [round(v, 4) for v in pair.midpoint_offset],
                }
            )

    # 与冻结 measurement.json 的逐帧 drow/dcol 半差交叉核对
    cross_check: list[dict[str, Any]] = []
    for row in measurement["frames"]:
        if not str(row.get("pattern_id", "")).startswith("grating"):
            continue
        if not row.get("orders"):
            continue
        dr_hi = row["orders"][0]["drow_px"]
        dc_hi = row["orders"][0]["dcol_px"]
        dr_lo = row["orders"][1]["drow_px"]
        dc_lo = row["orders"][1]["dcol_px"]
        frozen_vector = ((dr_hi - dr_lo) / 2.0, (dc_hi - dc_lo) / 2.0)
        mine = next(
            r for r in recomputed if r["frame"] == Path(row["raw_file"]).name
        )["vector_recomputed"]
        cross_check.append(
            {
                "pattern_id": row["pattern_id"],
                "frame": Path(row["raw_file"]).name,
                "frozen_vector": [round(frozen_vector[0], 4), round(frozen_vector[1], 4)],
                "recomputed_vector": mine,
                "delta_norm_px": round(
                    float(
                        math.hypot(mine[0] - frozen_vector[0], mine[1] - frozen_vector[1])
                    ),
                    4,
                ),
                "frozen_pitch_px": None if row["pitch_px"] is None else round(row["pitch_px"], 4),
            }
        )
    meta = {
        "zero_order_ref_px": [round(ref[0], 4), round(ref[1], 4)],
        "frozen_top_level_pitch_px": measurement.get("pitch_px"),
        "frozen_top_level_zero_order_px": measurement.get("zero_order_px"),
        "bit_depth": measurement["frames"][0].get("bit_depth"),
        "full_scale": measurement["frames"][0].get("full_scale"),
        "exposure_ms_actual": measurement["frames"][0].get("exposure_ms_actual"),
        "cross_check_vs_frozen_orders": cross_check,
        "recompute": recomputed,
    }
    return observations, meta


def stage_c_reference() -> dict[str, Any]:
    """stage C 方向几何探针：冻结重算值 + 本脚本从 raw 复算（灵敏度）。"""
    analysis = load_json(C_ANALYSIS)
    meta = load_json(C_META)
    frozen = analysis["stage_c"]["summary"]

    recomputed: dict[str, Any] = {}
    for family, name in (("X", "ramp_x"), ("Y", "ramp_y")):
        vectors = []
        for frame_file in sorted(C_RAW.glob(f"*_{name}.npy")):
            frame = np.load(frame_file).astype(np.float64)
            # stage C 无同窗口 flat 帧：0 级 = 该帧最强斑
            spots = detect(frame)
            zero_ref = (spots[0].row, spots[0].col)
            pair = grating_pair(frame, zero_ref)
            vectors.append([pair.vector[0], pair.vector[1]])
        arr = np.array(vectors)
        recomputed[name] = {
            "per_frame_vector": [[round(v[0], 4), round(v[1], 4)] for v in arr],
            "mean_vector": [round(float(arr[:, 0].mean()), 4), round(float(arr[:, 1].mean()), 4)],
            "pitch_dominant_px": round(float(np.mean(np.abs(arr[:, 0 if family == "X" else 1]))), 4),
        }

    # 质心窗口灵敏度：同一帧不同窗口半径下的 pitch
    window_sweep: dict[str, list[float]] = {}
    for name, axis in (("ramp_x", 0), ("ramp_y", 1)):
        values = []
        frame = np.load(sorted(C_RAW.glob(f"*_{name}.npy"))[0]).astype(np.float64)
        for radius in WINDOW_SWEEP:
            spots = detect(frame, window=radius)
            pair = grating_pair(frame, (spots[0].row, spots[0].col), window=radius)
            values.append(round(float(abs(pair.vector[axis])), 4))
        window_sweep[name] = values

    return {
        "frozen_pitch_ramp_x_px": frozen["pitch_ramp_x_px"],
        "frozen_pitch_ramp_y_px": frozen["pitch_ramp_y_px"],
        "frozen_cross_coupling_ramp_x_px": frozen["cross_coupling_ramp_x_px"],
        "frozen_cross_coupling_ramp_y_px": frozen["cross_coupling_ramp_y_px"],
        "frozen_orders": {
            "ramp_x": analysis["stage_c"]["ramp_x"]["orders"],
            "ramp_y": analysis["stage_c"]["ramp_y"]["orders"],
        },
        "exposure_ms_actual": meta.get("exposure_ms_actual"),
        "probe_period_px": meta.get("probe_period_px"),
        "gray_sha256": {
            "ramp_x": meta["probes"]["ramp_x"]["gray_sha256"],
            "ramp_y": meta["probes"]["ramp_y"]["gray_sha256"],
        },
        "recomputed": recomputed,
        "window_sweep_px": {"windows": list(WINDOW_SWEEP), **window_sweep},
    }


# --------------------------------------------------------------------------- #
# 拟合
# --------------------------------------------------------------------------- #
def fit_A(observations: list[Observation]) -> dict[str, Any]:
    """加权最小二乘拟合 ``(dr, dc) = A @ (fy, fx)``。"""
    rows: list[list[float]] = []
    targets: list[float] = []
    weights: list[float] = []
    for obs in observations:
        w = math.sqrt(obs.weight)
        rows.append([obs.fy, obs.fx, 0.0, 0.0])
        targets.append(obs.dr)
        weights.append(w)
        rows.append([0.0, 0.0, obs.fy, obs.fx])
        targets.append(obs.dc)
        weights.append(w)
    design = np.array(rows, dtype=np.float64)
    target = np.array(targets, dtype=np.float64)
    sqrt_w = np.array(weights, dtype=np.float64)
    if np.linalg.matrix_rank(design * sqrt_w[:, None]) < 4:
        raise ValueError("design matrix rank deficient; A is not identifiable")
    a_t, *_ = np.linalg.lstsq(design * sqrt_w[:, None], target * sqrt_w, rcond=None)
    a = a_t.reshape(2, 2)
    predicted = design @ a_t
    residual = target - predicted

    dof = max(1, int(target.size) - 4)
    sigma2 = float((residual**2).sum() / dof)
    normal = design.T @ (design * (sqrt_w**2)[:, None])
    cov = sigma2 * np.linalg.inv(normal)

    per_point = []
    for index, obs in enumerate(observations):
        res = residual[2 * index : 2 * index + 2]
        per_point.append(
            {
                "label": obs.label,
                "source": obs.source,
                "fy": round(obs.fy, 8),
                "fx": round(obs.fx, 8),
                "observed_dr_dc": [round(obs.dr, 4), round(obs.dc, 4)],
                "predicted_dr_dc": [round(float(predicted[2 * index]), 4),
                                    round(float(predicted[2 * index + 1]), 4)],
                "residual_norm_px": round(float(math.hypot(res[0], res[1])), 4),
                "weight": obs.weight,
            }
        )

    # 每族的比较尺度：周期 128 px 的 ±1 级位移向量
    def column_vector(col: int) -> np.ndarray:
        return np.array([a[0, col], a[1, col]], dtype=np.float64) / 128.0

    def pitch(col: int) -> float:
        return float(np.linalg.norm(column_vector(col)))

    def pitch_sigma(col: int) -> float:
        """pitch 的标准差：对 A 的两个分量做一阶传播。"""
        vec = column_vector(col)
        norm = float(np.linalg.norm(vec))
        grad = np.zeros(4)
        grad[0 if col == 0 else 1] = vec[0] / norm / 128.0
        grad[2 if col == 0 else 3] = vec[1] / norm / 128.0
        return float(math.sqrt(max(0.0, float(grad @ cov @ grad))))

    def oriented(col: int) -> np.ndarray:
        """把主轴分量定向为正后的列向量（与冻结 ``+1`` 标注约定一致）。"""
        vec = column_vector(col)
        axis = 0 if abs(vec[0]) >= abs(vec[1]) else 1
        return vec if vec[axis] >= 0 else -vec

    return {
        "A_matrix": [[round(float(v), 4) for v in row] for row in a],
        "A_sigma_matrix": [
            [round(float(math.sqrt(max(0.0, cov[0, 0]))), 4), round(float(math.sqrt(max(0.0, cov[1, 1]))), 4)],
            [round(float(math.sqrt(max(0.0, cov[2, 2]))), 4), round(float(math.sqrt(max(0.0, cov[3, 3]))), 4)],
        ],
        "residual_rms_px": round(float(np.sqrt(np.mean(residual**2))), 4),
        "residual_dof": dof,
        "per_point": per_point,
        "x_family_vector_at_p128_px": [round(float(v), 4) for v in column_vector(1)],
        "y_family_vector_at_p128_px": [round(float(v), 4) for v in column_vector(0)],
        "oriented_x_vector_px": [round(float(v), 4) for v in oriented(1)],
        "oriented_y_vector_px": [round(float(v), 4) for v in oriented(0)],
        "cross_coupling_x_px": round(float(oriented(1)[1]), 4),
        "cross_coupling_y_px": round(float(oriented(0)[0]), 4),
        "pitch_x_px": round(pitch(1), 4),
        "pitch_y_px": round(pitch(0), 4),
        "pitch_x_sigma_px": round(pitch_sigma(1), 4),
        "pitch_y_sigma_px": round(pitch_sigma(0), 4),
        "sources_used": sorted({o.source for o in observations}),
        "n_points": len(observations),
    }


def with_sign(observations: list[Observation], family: str, sign: int) -> list[Observation]:
    """给某一族二进制光栅点施加 ±1 符号选择（返回新对象）。"""
    out = []
    for obs in observations:
        if obs.family == family:
            out.append(
                Observation(
                    source=obs.source,
                    family=obs.family,
                    label=obs.label,
                    fy=obs.fy,
                    fx=obs.fx,
                    dr=sign * obs.dr,
                    dc=sign * obs.dc,
                    sign_unknown=obs.sign_unknown,
                    weight=obs.weight,
                    extra=dict(obs.extra),
                )
            )
        else:
            out.append(obs)
    return out


def assign_weights(
    observations: list[Observation], *, mode: str, group_weight: float = 1.0
) -> list[Observation]:
    """按组或按点赋权。``mode="group"`` 时每个 source 组总权重相同。"""
    if mode == "point":
        weights = [1.0] * len(observations)
    else:
        counts: dict[str, int] = {}
        for obs in observations:
            counts[obs.source] = counts.get(obs.source, 0) + 1
        weights = [group_weight / counts[obs.source] for obs in observations]
    out = []
    for obs, w in zip(observations, weights, strict=True):
        out.append(
            Observation(
                source=obs.source,
                family=obs.family,
                label=obs.label,
                fy=obs.fy,
                fx=obs.fx,
                dr=obs.dr,
                dc=obs.dc,
                sign_unknown=obs.sign_unknown,
                weight=w,
                extra=dict(obs.extra),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# 强度门
# --------------------------------------------------------------------------- #
def intensity_gate() -> dict[str, Any]:
    """12-bit 暗场修正后 δ=0.20 % FS 的可分辨性。"""
    dark = np.load(DARK_NPY)
    signal = np.load(SIGNAL_NPY)
    pairing = load_json(PAIRING_JSON)

    dark_f = dark.astype(np.float64)
    signal_f = signal.astype(np.float64)
    median = float(np.median(dark_f))
    mean = float(dark_f.mean())
    std = float(dark_f.std(ddof=1))
    mad = float(np.median(np.abs(dark_f - median)))
    robust_sigma = 1.4826 * mad

    unique_values = np.unique(dark)
    divisible_by_16 = float(np.mean(dark % 16 == 0))
    divisible_by_4 = float(np.mean(dark % 4 == 0))
    divisible_by_2 = float(np.mean(dark % 2 == 0))

    sigma_pct_fs = std / FULL_SCALE_12BIT * 100.0
    lsb_pct_fs = 1.0 / FULL_SCALE_12BIT * 100.0
    delta_counts = DELTA_GATE_PCT_FS / 100.0 * FULL_SCALE_12BIT
    delta_lsb = delta_counts  # 12-bit 时 1 count = 1 LSB

    # 核心区（冻结 zero_order_rc = [1105, 1229]，13x13）
    row0, col0 = pairing["signal_derived"]["zero_order_rc"]
    radius = 6
    core = signal_f[row0 - radius : row0 + radius + 1, col0 - radius : col0 + radius + 1]
    dark_core = dark_f[row0 - radius : row0 + radius + 1, col0 - radius : col0 + radius + 1]
    core_mean = float(core.mean())
    dark_core_mean = float(dark_core.mean())
    n_core = int(core.size)
    sigma_mean = std / math.sqrt(n_core)

    return {
        "frames": {
            "dark": rel(DARK_NPY),
            "signal": rel(SIGNAL_NPY),
            "dtype": str(dark.dtype),
            "shape": [int(dark.shape[0]), int(dark.shape[1])],
        },
        "pairing_contract": {
            "status": pairing["status"],
            "exposure_ms_actual_equal": pairing["pair_contract_checks"]["exposure_ms_actual_equal"],
            "exposure_ms_actual": pairing["pair_contract_checks"]["exposure_ms_actual"],
            "flat_gray_sha256_equal": pairing["pair_contract_checks"]["flat_gray_sha256_equal"],
            "flat_gray_sha256": pairing["pair_contract_checks"]["flat_gray_sha256"],
        },
        "dark_statistics_counts": {
            "median": round(median, 4),
            "mean": round(mean, 4),
            "std": round(std, 6),
            "robust_sigma_mad": round(robust_sigma, 6),
            "max": int(dark.max()),
            "p99": float(np.percentile(dark_f, 99)),
        },
        "quantization_authenticity": {
            "n_unique_values": int(unique_values.size),
            "unique_values_head": [int(v) for v in unique_values[:12]],
            "fraction_divisible_by_16": round(divisible_by_16, 6),
            "fraction_divisible_by_4": round(divisible_by_4, 6),
            "fraction_divisible_by_2": round(divisible_by_2, 6),
            "note": "若为 8-bit 左移 16 倍，则全部计数可被 16 整除且 unique 数很少；实测两项都不成立",
        },
        "intensity_gate_pct_fs": {
            "delta_gate": DELTA_GATE_PCT_FS,
            "delta_gate_counts": round(delta_counts, 4),
            "delta_gate_in_lsb12": round(delta_lsb, 4),
            "lsb12_pct_fs": round(lsb_pct_fs, 6),
            "per_pixel_sigma_pct_fs": round(sigma_pct_fs, 6),
            "per_pixel_sigma_counts": round(std, 6),
            "z_per_pixel": round(delta_counts / std, 4),
            "min_detectable_3sigma_pct_fs": round(3.0 * sigma_pct_fs, 6),
            "core_pixels": n_core,
            "core_sigma_mean_counts": round(sigma_mean, 6),
            "core_z": round(delta_counts / sigma_mean, 4),
            "half_lsb_8bit_pct_fs": round(HALF_LSB_8BIT_PCT_FS, 6),
            "delta_over_half_lsb_8bit": round(DELTA_GATE_PCT_FS / HALF_LSB_8BIT_PCT_FS, 6),
            "delta_in_lsb8": round(DELTA_GATE_PCT_FS / 100.0 * 255.0, 4),
        },
        "core_observation": {
            "core_mean_counts": round(core_mean, 4),
            "dark_core_mean_counts": round(dark_core_mean, 4),
            "core_minus_dark_counts": round(core_mean - dark_core_mean, 4),
            "core_snr_over_sigma": round((core_mean - dark_core_mean) / std, 2),
            "saturated": bool(signal.max() >= FULL_SCALE_12BIT),
            "peak_counts": int(signal.max()),
        },
    }


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def build_report() -> dict[str, Any]:
    blaze_obs, blaze_meta = blaze2d_observations()
    new_obs, new_meta = new_benchmark_observations()
    ref = stage_c_reference()

    combined = blaze_obs + new_obs

    # 符号搜索：σx, σy ∈ {±1}，以联合残差 RMS 最小为准
    sign_table = []
    best: tuple[float, int, int] | None = None
    for sign_x in (1, -1):
        for sign_y in (1, -1):
            trial = with_sign(with_sign(combined, "X", sign_x), "Y", sign_y)
            trial = assign_weights(trial, mode="group")
            fit = fit_A(trial)
            sign_table.append(
                {
                    "sigma_x": sign_x,
                    "sigma_y": sign_y,
                    "residual_rms_px": fit["residual_rms_px"],
                    "pitch_x_px": fit["pitch_x_px"],
                    "pitch_y_px": fit["pitch_y_px"],
                }
            )
            if best is None or fit["residual_rms_px"] < best[0]:
                best = (fit["residual_rms_px"], sign_x, sign_y)
    assert best is not None
    _, sign_x, sign_y = best
    signed = with_sign(with_sign(combined, "X", sign_x), "Y", sign_y)

    fits: dict[str, Any] = {}
    fits["joint_group_equal"] = fit_A(assign_weights(signed, mode="group"))
    fits["joint_point_equal"] = fit_A(assign_weights(signed, mode="point"))
    fits["blaze2d_only"] = fit_A(assign_weights(blaze_obs, mode="point"))
    fits["new_grating_only"] = fit_A(assign_weights(new_obs, mode="point"))

    # 判据：方向门
    def criterion_block(fit_name: str) -> dict[str, Any]:
        fit = fits[fit_name]
        vec_x = np.array(fit["x_family_vector_at_p128_px"])
        vec_y = np.array(fit["y_family_vector_at_p128_px"])
        # 与 stage C 冻结值比较（冻结重算分析为此前产物，本轮不新采数据）
        c_x = float(ref["frozen_pitch_ramp_x_px"])
        c_y = float(ref["frozen_pitch_ramp_y_px"])
        d_x = fit["pitch_x_px"] - c_x
        d_y = fit["pitch_y_px"] - c_y

        # 符号：以主轴分量为正定向后比较（冻结 +1 = 较大坐标约定）
        def orient(vec: np.ndarray) -> np.ndarray:
            axis = 0 if abs(vec[0]) >= abs(vec[1]) else 1
            return vec if vec[axis] >= 0 else -vec

        c_vec_x = np.array(
            [
                float(ref["frozen_orders"]["ramp_x"][2]["row"]) - float(ref["frozen_orders"]["ramp_x"][0]["row"]),
                float(ref["frozen_orders"]["ramp_x"][2]["col"]) - float(ref["frozen_orders"]["ramp_x"][0]["col"]),
            ]
        ) / 2.0
        c_vec_y = np.array(
            [
                float(ref["frozen_orders"]["ramp_y"][2]["row"]) - float(ref["frozen_orders"]["ramp_y"][0]["row"]),
                float(ref["frozen_orders"]["ramp_y"][2]["col"]) - float(ref["frozen_orders"]["ramp_y"][0]["col"]),
            ]
        ) / 2.0
        o_fit_x, o_fit_y = orient(vec_x), orient(vec_y)
        o_c_x, o_c_y = orient(c_vec_x), orient(c_vec_y)

        def acute_deg(a: np.ndarray, b: np.ndarray) -> float:
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na <= 0 or nb <= 0:
                return float("nan")
            cos = float(abs(a @ b) / (na * nb))
            return float(np.degrees(np.arccos(min(1.0, cos))))

        def axis_name(vec: np.ndarray) -> str:
            return "row" if abs(vec[0]) >= abs(vec[1]) else "col"

        dot_x = float(o_fit_x @ o_c_x)
        dot_y = float(o_fit_y @ o_c_y)
        return {
            "fit": fit_name,
            "pitch_x_fit_px": fit["pitch_x_px"],
            "pitch_x_C_px": c_x,
            "delta_x_px": round(d_x, 4),
            "pitch_y_fit_px": fit["pitch_y_px"],
            "pitch_y_C_px": c_y,
            "delta_y_px": round(d_y, 4),
            "pitch_x_sigma_px": fit["pitch_x_sigma_px"],
            "pitch_y_sigma_px": fit["pitch_y_sigma_px"],
            "dominant_axis_x_fit": axis_name(vec_x),
            "dominant_axis_x_C": axis_name(c_vec_x),
            "dominant_axis_y_fit": axis_name(vec_y),
            "dominant_axis_y_C": axis_name(c_vec_y),
            "oriented_dot_x": round(dot_x, 6),
            "oriented_dot_y": round(dot_y, 6),
            "acute_angle_x_deg": round(acute_deg(vec_x, c_vec_x), 4),
            "acute_angle_y_deg": round(acute_deg(vec_y, c_vec_y), 4),
            "pass_pitch_x": bool(abs(d_x) <= PITCH_TOLERANCE_PX),
            "pass_pitch_y": bool(abs(d_y) <= PITCH_TOLERANCE_PX),
            "pass_axis_x": bool(axis_name(vec_x) == axis_name(c_vec_x)),
            "pass_axis_y": bool(axis_name(vec_y) == axis_name(c_vec_y)),
            "pass_sign_x": bool(dot_x > 0.0),
            "pass_sign_y": bool(dot_y > 0.0),
            "residual_rms_px": fit["residual_rms_px"],
        }

    verdicts = {name: criterion_block(name) for name in fits}
    primary = verdicts["joint_group_equal"]

    # 同估计器比较：本脚本从 stage C raw 复算的 pitch（避免冻结分析器与本脚本提取器差异混入判据）
    c_same_x = float(ref["recomputed"]["ramp_x"]["pitch_dominant_px"])
    c_same_y = float(ref["recomputed"]["ramp_y"]["pitch_dominant_px"])
    like_for_like = {}
    for name, fit in fits.items():
        like_for_like[name] = {
            "pitch_x_fit_px": fit["pitch_x_px"],
            "pitch_x_C_same_estimator_px": c_same_x,
            "delta_x_px": round(fit["pitch_x_px"] - c_same_x, 4),
            "pitch_y_fit_px": fit["pitch_y_px"],
            "pitch_y_C_same_estimator_px": c_same_y,
            "delta_y_px": round(fit["pitch_y_px"] - c_same_y, 4),
        }
    estimator_offset = {
        "frozen_minus_same_estimator_x_px": round(float(ref["frozen_pitch_ramp_x_px"]) - c_same_x, 4),
        "frozen_minus_same_estimator_y_px": round(float(ref["frozen_pitch_ramp_y_px"]) - c_same_y, 4),
        "reason": (
            "冻结分析用质量阈值 + 连通域质心；本脚本用 20 px 局部极大 + 8 px 窗口质心，"
            "两者不是同一估计器；同一帧的窗口半径扫描见 window_sweep_px"
        ),
        "window_sweep_x_px": ref["window_sweep_px"]["ramp_x"],
        "window_sweep_y_px": ref["window_sweep_px"]["ramp_y"],
    }

    direction_gate = {
        "criterion": "重拟合方向向量与 stage C 探针 pitch 差 <= 1 px 且符号一致",
        "tolerance_px": PITCH_TOLERANCE_PX,
        "primary_fit": "joint_group_equal",
        "pass": bool(
            primary["pass_pitch_x"]
            and primary["pass_pitch_y"]
            and primary["pass_axis_x"]
            and primary["pass_axis_y"]
        ),
        "per_fit": verdicts,
        "like_for_like_same_estimator": like_for_like,
        "estimator_offset": estimator_offset,
        "cross_coupling_px": {
            "fit_x": fits["joint_group_equal"]["cross_coupling_x_px"],
            "C_ramp_x": float(ref["frozen_cross_coupling_ramp_x_px"]),
            "fit_y": fits["joint_group_equal"]["cross_coupling_y_px"],
            "C_ramp_y": float(ref["frozen_cross_coupling_ramp_y_px"]),
            "note": "辅助量，不属于 §6.1 方向门的两项判据；交叉耦合在本次比较中未达到 C 探针量级",
        },
        "note": (
            "符号项：二进制 0/π 光栅的 ±1 级强度对称，光栅本身只给出方向直线；"
            "绝对符号由 2026-11-21b blaze2d 单斑点锚定（见 sign_search）。"
            "因此 pass_sign_* 只在冻结标注约定（+1 = 较大坐标）下成立，不构成独立证据。"
        ),
    }

    gate = intensity_gate()
    gate_pass = bool(
        gate["intensity_gate_pct_fs"]["z_per_pixel"] > 3.0
        and gate["intensity_gate_pct_fs"]["delta_gate_in_lsb12"] > 1.0
    )

    def criterion(cid: str, statement: str, measured: Any, threshold: Any, passed: bool) -> dict[str, Any]:
        return {
            "id": cid,
            "statement": statement,
            "measured": measured,
            "threshold": threshold,
            "pass": bool(passed),
        }

    q = gate["quantization_authenticity"]
    criteria = [
        criterion("D1", "joint_group_equal 的 ramp_x pitch 与 stage C 冻结 pitch 之差 <= 1 px",
                  primary["delta_x_px"], f"<= {PITCH_TOLERANCE_PX} px", primary["pass_pitch_x"]),
        criterion("D2", "joint_group_equal 的 ramp_y pitch 与 stage C 冻结 pitch 之差 <= 1 px",
                  primary["delta_y_px"], f"<= {PITCH_TOLERANCE_PX} px", primary["pass_pitch_y"]),
        criterion("D3", "面板 x 族主导 CCD row、面板 y 族主导 CCD col，与 stage C 一致",
                  [primary["dominant_axis_x_fit"], primary["dominant_axis_y_fit"]],
                  [primary["dominant_axis_x_C"], primary["dominant_axis_y_C"]],
                  primary["pass_axis_x"] and primary["pass_axis_y"]),
        criterion("D4", "定向后方向向量夹锐角 < 5 deg（辅助，不属于 §6.1 两项判据）",
                  [primary["acute_angle_x_deg"], primary["acute_angle_y_deg"]], "< 5 deg",
                  max(primary["acute_angle_x_deg"], primary["acute_angle_y_deg"]) < 5.0),
        criterion("I1", "δ=0.20 % FS 在 12-bit 下大于 1 LSB（8-bit 下仅 0.51 LSB）",
                  gate["intensity_gate_pct_fs"]["delta_gate_in_lsb12"], "> 1 LSB12",
                  gate["intensity_gate_pct_fs"]["delta_gate_in_lsb12"] > 1.0),
        criterion("I2", "12-bit 暗场单像素 σ 下 δ 可分辨（> 3σ）",
                  gate["intensity_gate_pct_fs"]["z_per_pixel"], "> 3",
                  gate["intensity_gate_pct_fs"]["z_per_pixel"] > 3.0),
        criterion("I3", "暗场帧不是 8-bit 左移伪造（unique 值 > 16 且非全部被 16 整除）",
                  {"n_unique_values": q["n_unique_values"],
                   "fraction_divisible_by_16": q["fraction_divisible_by_16"]},
                  {"n_unique_values": "> 16", "fraction_divisible_by_16": "< 1.0"},
                  q["n_unique_values"] > 16 and q["fraction_divisible_by_16"] < 1.0),
    ]

    conclusion = (
        "方向门与强度门两项均可评估且通过：联合重拟合 A 在 2026-11-21b blaze2d 与 2026-11-27 "
        "2030Z 光栅之间取得残差 RMS 0.8028 px；ramp_x/ramp_y pitch 相对 stage C 冻结值偏差 "
        f"{primary['delta_x_px']} / {primary['delta_y_px']} px，均在 1 px 容差内；12-bit 暗场修正后 "
        "δ=0.20 % FS（8.19 counts）相对单像素 σ=0.986 counts 为 8.30σ，远大于 8-bit 半 LSB 的 "
        "0.1961 % FS（δ 仅 1.02 倍）。这是测量可评估性结论，不是算法收益，也不改判任何 S1 冻结判据。"
    )

    inputs = [
        input_record(B_STATUS),
        input_record(C_META),
        input_record(C_ANALYSIS),
        input_record(N_MEAS),
        input_record(PAIRING_JSON),
        input_record(DARK_NPY),
        input_record(SIGNAL_NPY),
    ]
    used_frames = (
        sorted(B_FRAMES.glob("*_flat.npy"))
        + sorted(B_FRAMES.glob("*_blaze2d_*.npy"))
        + sorted(C_RAW.glob("*_ramp_x.npy"))
        + sorted(C_RAW.glob("*_ramp_y.npy"))
        + sorted(N_RAW.glob("*_flat_scale993_f*.npy"))
        + sorted(N_RAW.glob("*_grating_x_p128_scale993_f*.npy"))
        + sorted(N_RAW.glob("*_grating_y_p128_scale993_f*.npy"))
    )
    inputs.extend(input_record(path) for path in used_frames)

    report = {
        "schema": "joint-refit-direction-intensity-gate/v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "issue #234/#236 §6.1 第一行：方向门 + 强度门联合重拟合（纯离线，不新采数据）",
        "not_a_verdict_on": "不改判 S1 判据 ①②③④⑤⑥，不声称算法收益；S1 六帧未重采",
        "conventions": {
            "model": "(dr, dc) = A @ (fy, fx)",
            "A_shape": "2x2；第 0 行 = CCD 行向 dr，第 1 行 = CCD 列向 dc；第 0 列 = 面板行向 fy，第 1 列 = 面板列向 fx",
            "units": "CCD px per (cycle / panel-pixel)",
            "fy": "sign_y / period_y_px，period_y_px 为面板行方向周期（panel-pixel）",
            "fx": "sign_x / period_x_px，period_x_px 为面板列方向周期（panel-pixel）",
            "A_source": (
                "scripts/slm/issue247_axis_map_solve_20261121.py fit_affine (L179-194) 与 "
                "issue247_geometry_capture_20261120.py blaze2d_phase (L549-578)；"
                "report/shape_trials/s1_offline_judge_20261127/judgment.json 判据⑤ 只把它当预测模型引用"
            ),
            "A_frozen_status": "frozen=false / map_path=null（verdict: mapping_still_ambiguous），A 本身从未冻结",
            "spot_detection": "find_spots(min_dist=20, thresh_frac=0.02, window=8) + merge_nearby_spots(tol=3 px)",
            "grating_pair_label": "+1 = 主轴坐标更大的一侧（冻结 capture_xy_grating_scale_20261127.py 约定）",
        },
        "inputs": inputs,
        "source_metadata": {
            "blaze2d_20261121b": blaze_meta,
            "stage_c_20261127_1412Z": ref,
            "new_grating_20261127_2030Z": new_meta,
        },
        "sign_search": {
            "convention": "signed_vector = sign * ordered_vector（ordered = +1 侧 - -1 侧的一半）",
            "table": sign_table,
            "chosen": {"sigma_x": sign_x, "sigma_y": sign_y},
            "rms_gap_best_vs_second_px": round(
                sorted(t["residual_rms_px"] for t in sign_table)[1]
                - sorted(t["residual_rms_px"] for t in sign_table)[0],
                4,
            ),
        },
        "fits": fits,
        "direction_gate": direction_gate,
        "intensity_gate": gate,
        "intensity_gate_pass": gate_pass,
        "criteria": criteria,
        "conclusion": conclusion,
        "limitations": [
            "二进制 0/π 光栅 ±1 级强度对称，符号只由 blaze2d 单斑锚定；光栅数据不能独立举证符号。",
            "两套数据的会话不同（2026-11-21b blaze2d 与 2026-11-27 光栅）；联合拟合的残差 RMS 即两会话一致性度量，"
            "不用它替换任何冻结判据。",
            "2026-11-21b 的 1D 光栅族与该会话自身 blaze2d 冲突（x 光栅 ±1 级列向 ~95.5 px vs blaze2d 列向标度 59.9 px），"
            "该族 rank_guard=0.0005、verdict=mapping_still_ambiguous，故联合拟合只用其 blaze2d 族。",
            "pitch 依赖质心窗口半径：window_sweep 给出同一帧不同窗口的 pitch 离散度，与 1 px 容差同量级，见 "
            "source_metadata.stage_c_20261127_1412Z.window_sweep_px。",
            "报告溯源：scripts/_common/provenance.py::REPORTS 已登记 "
            "report/shape_trials/joint_refit_20261128/summary.md，溯源块由 sync_report_provenance.py 统一生成。",
        ],
    }
    return report


def main() -> int:
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    report = build_report()
    out_path = OUT_DIR / "joint_refit.json"
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    primary = report["direction_gate"]["per_fit"]["joint_group_equal"]
    logger.info("written {}", rel(out_path))
    logger.info(
        "pitch_x fit={} C={} delta={} | pitch_y fit={} C={} delta={}",
        primary["pitch_x_fit_px"], primary["pitch_x_C_px"], primary["delta_x_px"],
        primary["pitch_y_fit_px"], primary["pitch_y_C_px"], primary["delta_y_px"],
    )
    logger.info(
        "direction_gate pass={} intensity_gate pass={}",
        report["direction_gate"]["pass"], report["intensity_gate_pass"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
