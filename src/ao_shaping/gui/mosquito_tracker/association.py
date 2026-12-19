"""点目标状态估计、全局关联与疑似合并检测。

状态估计只用于关联门控：卡尔曼预测位置不会作为真实观测输出，
所有输出坐标仍来自当前帧检测结果。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.spot_detector import Spot, to_gray_uint8

try:
    from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
except ImportError:  # pragma: no cover - 无 scipy 环境走纯 numpy 指派
    _scipy_linear_sum_assignment = None

INVALID_COST = 1e9


@dataclass
class AssociationConfig:
    """关联、合并检测与抖动补偿参数。"""

    dt: float = 1.0
    accel_noise: float = 1.0
    measurement_noise: float = 4.0
    init_velocity_var: float = 100.0
    use_mahalanobis: bool = True
    gate_chi2: float = 13.816
    gate_distance: float = 30.0
    prioritize_confirmed: bool = True
    merge_area_ratio: float = 1.7
    merge_max_dist: float = 0.0
    shake_min_response: float = 0.05
    shake_max_shift: float = 80.0


@dataclass
class TrackState:
    """参与关联的轨迹轻量状态（预测位置由 ``kf.state`` 给出）。"""

    track_id: int
    kf: KalmanXY
    confirmed: bool = True
    area_ema: float = 0.0


class KalmanXY:
    """恒速模型卡尔曼滤波，状态 ``[x, y, vx, vy]``，量测 ``[x, y]``。"""

    def __init__(
        self,
        x: float,
        y: float,
        dt: float = 1.0,
        accel_noise: float = 1.0,
        measurement_noise: float = 4.0,
        init_velocity_var: float = 100.0,
    ):
        self.dt = float(dt)
        self.accel_noise = float(accel_noise)
        self.measurement_noise = float(measurement_noise)
        self.init_velocity_var = float(init_velocity_var)
        self.state = np.array([float(x), float(y), 0.0, 0.0], dtype=float)
        self.cov = np.diag(
            [
                self.measurement_noise,
                self.measurement_noise,
                self.init_velocity_var,
                self.init_velocity_var,
            ]
        ).astype(float)

    def _transition(self, dt: float) -> np.ndarray:
        return np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def _process_noise(self, dt: float) -> np.ndarray:
        q = self.accel_noise
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        block = np.array(
            [
                [dt4 / 4.0, dt3 / 2.0],
                [dt3 / 2.0, dt2],
            ],
            dtype=float,
        )
        noise = np.zeros((4, 4), dtype=float)
        for axis in (0, 1):
            idx = [axis, axis + 2]
            for a in range(2):
                for b in range(2):
                    noise[idx[a], idx[b]] = q * block[a, b]
        return noise

    @property
    def predicted_xy(self) -> tuple[float, float]:
        """返回当前状态的位置分量（预测后仅用于关联门控）。"""
        return float(self.state[0]), float(self.state[1])

    def predict(self, dt: float | None = None, noise_scale: float = 1.0) -> None:
        """按恒速模型外推一步并传播协方差。"""
        step = self.dt if dt is None else float(dt)
        transition = self._transition(step)
        self.state = transition @ self.state
        self.cov = (
            transition @ self.cov @ transition.T
            + self._process_noise(step) * float(noise_scale)
        )

    def shift(self, dx: float, dy: float) -> None:
        """全局平移补偿：只移动位置，速度与协方差保持不变。"""
        self.state[0] += float(dx)
        self.state[1] += float(dy)

    def innovation_cov(self) -> np.ndarray:
        """新息协方差 ``S = H P H^T + R``。"""
        return self.cov[:2, :2] + self.measurement_noise * np.eye(2)

    def mahalanobis2(self, mx: float, my: float) -> float:
        """量测点相对当前位置的马氏距离平方。"""
        nu = np.array([float(mx) - self.state[0], float(my) - self.state[1]], dtype=float)
        return float(nu @ np.linalg.solve(self.innovation_cov(), nu))

    def update(self, mx: float, my: float) -> None:
        """用量测坐标更新位置、速度与协方差。"""
        nu = np.array([float(mx) - self.state[0], float(my) - self.state[1]], dtype=float)
        s = self.innovation_cov()
        gain = self.cov[:, :2] @ np.linalg.inv(s)
        self.state = self.state + gain @ nu
        self.cov = self.cov - gain @ self.cov[:2, :]
        self.cov = 0.5 * (self.cov + self.cov.T)


def _hungarian_fallback(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """纯 numpy 匈牙利算法（O(N³) 最小费用指派），矩形矩阵自动转置。"""
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("代价矩阵必须为二维")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
    n, m = cost.shape

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    match_row_to_col = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            match_row_to_col[p[j] - 1] = j - 1

    if transposed:
        orig_rows: list[int] = []
        orig_cols: list[int] = []
        for col_idx, row_idx in enumerate(match_row_to_col):
            if row_idx >= 0:
                orig_rows.append(row_idx)
                orig_cols.append(col_idx)
        order = np.argsort(orig_rows)
        return (
            np.asarray(orig_rows, dtype=int)[order],
            np.asarray(orig_cols, dtype=int)[order],
        )

    rows = [i for i, col in enumerate(match_row_to_col) if col >= 0]
    cols = [col for col in match_row_to_col if col >= 0]
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def solve_assignment(
    cost: np.ndarray, use_scipy: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """求解矩形代价矩阵的最小费用指派；优先 scipy，失败时用纯 numpy 回退。"""
    matrix = np.asarray(cost, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("代价矩阵必须为二维")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    if use_scipy and _scipy_linear_sum_assignment is not None:
        rows, cols = _scipy_linear_sum_assignment(matrix)
        return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
    return _hungarian_fallback(matrix)


@dataclass
class MergeDecision:
    """疑似合并判定：需要冻结的轨迹索引与被合并的检测索引。"""

    frozen_tracks: set[int] = field(default_factory=set)
    merged_detections: set[int] = field(default_factory=set)

    @property
    def tracks_to_freeze(self) -> set[int]:
        return self.frozen_tracks


def associate(
    tracks: Sequence[TrackState],
    detections: Sequence[Spot],
    config: AssociationConfig | None = None,
) -> list[tuple[int, int]]:
    """带硬门限的全局最优关联，返回 ``(轨迹索引, 检测索引)`` 对。

    硬门限在求指派前写入不可行代价；求解后再次剔除不可行匹配。
    默认先对已确认轨迹做全局最优关联，再用剩余检测关联未确认轨迹。
    卡尔曼预测坐标只参与门限计算，不会被写入输出。
    """
    cfg = config or AssociationConfig()
    if not tracks or not detections:
        return []

    det_list = list(detections)
    remaining = list(range(len(det_list)))
    if cfg.prioritize_confirmed:
        groups = [
            [i for i, track in enumerate(tracks) if track.confirmed],
            [i for i, track in enumerate(tracks) if not track.confirmed],
        ]
    else:
        groups = [list(range(len(tracks)))]

    pairs: list[tuple[int, int]] = []
    for group in groups:
        if not group or not remaining:
            continue
        cost = np.full((len(group), len(remaining)), INVALID_COST, dtype=float)
        for row, track_idx in enumerate(group):
            track = tracks[track_idx]
            px, py = track.kf.predicted_xy
            for col, det_idx in enumerate(remaining):
                det = det_list[det_idx]
                if cfg.use_mahalanobis:
                    d2 = track.kf.mahalanobis2(float(det.x), float(det.y))
                    if d2 <= cfg.gate_chi2:
                        cost[row, col] = d2
                else:
                    dist = math.hypot(float(det.x) - px, float(det.y) - py)
                    if dist <= cfg.gate_distance:
                        cost[row, col] = dist

        rows, cols = solve_assignment(cost)
        used_det: set[int] = set()
        for row, col in zip(rows, cols, strict=False):
            if cost[row, col] >= INVALID_COST * 0.5:
                continue
            pairs.append((int(group[row]), int(remaining[col])))
            used_det.add(int(col))
        remaining = [det_idx for pos, det_idx in enumerate(remaining) if pos not in used_det]

    pairs.sort()
    return pairs


def detect_merges(
    tracks: Sequence[TrackState],
    detections: Sequence[Spot],
    config: AssociationConfig | None = None,
) -> MergeDecision:
    """检测候选是否同时靠近至少两条已确认轨迹，返回需冻结的轨迹索引。"""
    cfg = config or AssociationConfig()
    decision = MergeDecision()
    for det_idx, det in enumerate(detections):
        area = float(getattr(det, "area", 0.0) or 0.0)
        if area <= 0.0:
            continue
        if cfg.merge_max_dist > 0:
            radius = float(cfg.merge_max_dist)
        else:
            radius = 1.5 * math.sqrt(area / math.pi) + 4.0
        near: list[int] = []
        for track_idx, track in enumerate(tracks):
            if not track.confirmed or track.area_ema <= 0.0:
                continue
            if area < float(cfg.merge_area_ratio) * track.area_ema:
                continue
            px, py = track.kf.predicted_xy
            dist = math.hypot(px - float(det.x), py - float(det.y))
            if dist <= radius:
                near.append(track_idx)
        if len(near) >= 2:
            decision.merged_detections.add(det_idx)
            decision.frozen_tracks.update(near)
    return decision


def estimate_global_translation(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    min_response: float = 0.05,
    max_shift: float = 80.0,
) -> tuple[float, float]:
    """相位相关估计相邻帧全局平移 ``(dx, dy)``。

    当前帧画面内容相对上一帧移动 ``(dx, dy)``；响应低于 ``min_response``、
    单轴位移超过 ``max_shift`` 或输入尺寸异常时返回 ``(0, 0)``。
    """
    prev = np.asarray(prev_gray)
    curr = np.asarray(curr_gray)
    if prev.shape != curr.shape:
        return 0.0, 0.0
    if prev.ndim == 3:
        prev = to_gray_uint8(prev)
        curr = to_gray_uint8(curr)
    elif prev.ndim != 2:
        return 0.0, 0.0
    h, w = prev.shape[:2]
    if h < 8 or w < 8:
        return 0.0, 0.0
    a = prev.astype(np.float32)
    b = curr.astype(np.float32)
    window = cv2.createHanningWindow((int(w), int(h)), cv2.CV_32F)
    try:
        (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    except cv2.error:
        return 0.0, 0.0
    if not (
        math.isfinite(dx) and math.isfinite(dy) and math.isfinite(response)
    ):
        return 0.0, 0.0
    if response < float(min_response):
        return 0.0, 0.0
    if max_shift and max_shift > 0 and (
        abs(dx) > float(max_shift) or abs(dy) > float(max_shift)
    ):
        return 0.0, 0.0
    return float(dx), float(dy)
