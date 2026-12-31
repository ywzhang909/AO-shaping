from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, shift

#: 位移超过该值的局部拟合可能落到错误极值，仅允许作为限幅回退输入。
MAX_SHIFT_PX = 5.0
#: 同相位重复帧实测残差最高约 0.16，换形状与缺损帧最低约 0.35；先验门限取 0.25。
MAX_MISMATCH = 0.25
#: 拟合内部一致性的不确定度门限（像素）；由噪声协方差与分区一致性共同给出。
MAX_SIGMA_PX = 0.75
#: 越界但残差低时按方向限幅的保守步长（像素）。
FALLBACK_MAX_PX = 2.0
#: 小于该幅值的已确认残差不再叠加相位，避免追逐估计偏差。
DEADBAND_PX = 0.05
#: 自适应停止还要求残余位移落在此范围内；质量门单独通过不足以停止。
STOP_TOLERANCE_PX = 0.35


@dataclass(frozen=True)
class Motion:
    """相对模板的表观运动。不能单凭此量判定光路漂移的物理成因。"""

    dx: float = 0.0
    dy: float = 0.0
    gain: float = 1.0
    background: float = 0.0
    mismatch: float = 1.0
    valid: bool = False
    sigma_px: float = float('inf')

    @property
    def magnitude(self) -> float:
        return float(math.hypot(self.dx, self.dy))

    @property
    def shift_like(self) -> bool:
        """残差低但幅值越界： plausible 为纯平移越界，可作为限幅回退输入。"""
        return bool(
            self.gain > 0
            and math.isfinite(self.mismatch)
            and self.mismatch <= MAX_MISMATCH
            and math.isfinite(self.dx)
            and math.isfinite(self.dy)
            and self.magnitude > 0.0
        )

    def confident(self, sigma_limit: float = MAX_SIGMA_PX) -> bool:
        return bool(
            self.valid
            and math.isfinite(self.sigma_px)
            and self.sigma_px <= sigma_limit
        )


def _covariance_sigma(jac: np.ndarray, residual: np.ndarray) -> float:
    """由最终状态的法方程与残差估计 dx/dy 的联合标准差（像素）。"""
    dof = max(residual.size - jac.shape[1], 1)
    scale = float((residual ** 2).sum() / dof)
    gram = jac.T @ jac
    try:
        cov = scale * np.linalg.pinv(gram)
        value = float(cov[0, 0] + cov[1, 1])
    except np.linalg.LinAlgError:
        return float('inf')
    return float(math.sqrt(max(value, 0.0)))


def _quadrant_spread(jac: np.ndarray, residual: np.ndarray, shape: tuple[int, int], stride: int) -> float:
    """四象限残差修正的一致性：结构变化会令各象限给出不同的位移。"""
    h, w = shape
    cy, cx = h // 2, w // 2
    quads = (
        (slice(0, cy), slice(0, cx)),
        (slice(0, cy), slice(cx, w)),
        (slice(cy, h), slice(0, cx)),
        (slice(cy, h), slice(cx, w)),
    )
    offsets = []
    for sy, sx in quads:
        jq = jac[sy, sx].reshape(-1, jac.shape[-1])
        rq = residual[sy, sx].reshape(-1)
        if jq.shape[0] < jq.shape[1]:
            continue
        offsets.append(np.linalg.lstsq(jq, rq, rcond=None)[0][:2] / stride)
    if len(offsets) < 2:
        return float('inf')
    arr = np.asarray(offsets, dtype=np.float64)
    centred = arr - arr.mean(axis=0)
    return float(math.sqrt(float(np.mean(np.sum(centred ** 2, axis=1)))))


def estimate(
    reference: np.ndarray,
    frame: np.ndarray,
    *,
    photometry: bool = True,
    max_shift_px: float = MAX_SHIFT_PX,
    max_mismatch: float = MAX_MISMATCH,
) -> Motion:
    """粗细两级稳健局部拟合，同时给出位移、光度项与不确定度。以像素为单位，向右、下为正。"""
    ref, obs = (np.asarray(a, dtype=np.float64) for a in (reference, frame))
    if ref.shape != obs.shape or ref.ndim != 2 or min(ref.shape) < 16:
        raise ValueError('Expected matching 2D images at least 16 pixels wide and high')
    if not np.isfinite(ref).all() or not np.isfinite(obs).all() or np.ptp(ref) == 0:
        return Motion()
    xy = np.zeros(2)
    gain, offset = 1.0, 0.0
    sigma_px = float('inf')
    for sigma, stride in ((3.0, 3), (1.0, 1)):
        source, target = (gaussian_filter(a, sigma)[::stride, ::stride] for a in (ref, obs))
        if photometry:
            gain = target.std() / max(source.std(), 1e-12)
            offset = target.mean() - gain * source.mean()
        for _ in range(4):
            moved = shift(source, xy[::-1] / stride, order=1, mode='nearest')
            dy, dx = np.gradient(moved)
            columns = [-gain * dx / stride, -gain * dy / stride]
            if photometry:
                columns.extend([moved, np.ones_like(moved)])
            jac = np.stack(columns, axis=-1).reshape(-1, len(columns))
            residual = (target - gain * moved - offset if photometry else target - gain * moved).reshape(-1)
            step = np.linalg.lstsq(jac, residual, rcond=None)[0]
            xy = np.clip(xy + step[:2], -8, 8)
            if photometry:
                gain += step[2]
                offset += step[3]
            if np.linalg.norm(step[:2]) < 0.005:
                break
        moved = shift(source, xy[::-1] / stride, order=1, mode='nearest')
        dy, dx = np.gradient(moved)
        columns = [-gain * dx / stride, -gain * dy / stride]
        if photometry:
            columns.extend([moved, np.ones_like(moved)])
        jac_map = np.stack(columns, axis=-1)
        resid_map = target - gain * moved - offset if photometry else target - gain * moved
        jac = jac_map.reshape(-1, jac_map.shape[-1])
        residual = resid_map.reshape(-1)
        noise_sigma = _covariance_sigma(jac, residual)
        spread = _quadrant_spread(jac_map, resid_map, source.shape, stride)
        sigma_px = float(math.hypot(noise_sigma, spread))
    predicted = gain * shift(ref, xy[::-1], order=1, mode='nearest') + offset
    mismatch = float(np.sqrt(np.mean((obs - predicted) ** 2)) / max(obs.std(), 1e-12))
    valid = bool(
        gain > 0
        and np.isfinite(mismatch)
        and np.linalg.norm(xy) <= max_shift_px
        and mismatch <= max_mismatch
    )
    return Motion(
        dx=float(xy[0]),
        dy=float(xy[1]),
        gain=float(gain),
        background=float(offset),
        mismatch=float(mismatch),
        valid=valid,
        sigma_px=float(sigma_px),
    )


@dataclass(frozen=True)
class Action:
    """控制器单轮输出：增量倾斜对应的 CCD 位移与决策类型。"""

    dx: float = 0.0
    dy: float = 0.0
    kind: str = 'hold'
    confident: bool = False
    stop: bool = False


@dataclass
class Tracker:
    """串联偏置状态滤波与不确定性驱动的反馈决策。

    同一光路连续使用；切换目标只重置质量确认计数，不丢弃已辨识的光路倾斜状态
    （倾斜状态由调用方维护的累积相位承担）。
    自适应停止需同时满足质量门、估计置信度与残余位移 ``stop_max_px`` 三项条件，
    避免残余漂移仍大时仅凭门控连续通过就提前停机。
    """

    variance: float = 25.0
    process_noise: float = 0.25
    pass_streak: int = 0
    required_streak: int = 2
    sigma_limit: float = MAX_SIGMA_PX
    fallback_max_px: float = FALLBACK_MAX_PX
    deadband_px: float = DEADBAND_PX
    stop_max_px: float = STOP_TOLERANCE_PX

    def update(
        self,
        motion: Motion,
        passed: bool,
        *,
        adaptive: bool,
        switched: bool = False,
        gating: bool = True,
    ) -> Action:
        if switched:
            self.pass_streak = 0
        if motion.valid:
            if not math.isfinite(motion.sigma_px) or motion.sigma_px > self.sigma_limit:
                self.pass_streak = 0
                return Action(kind='hold', confident=False, stop=False)
            prior = self.variance + self.process_noise
            noise = max(float(motion.sigma_px), 1e-6) ** 2
            gain = prior / (prior + noise)
            self.variance = max((1.0 - gain) * prior, 1e-6)
            if motion.magnitude <= self.deadband_px:
                dx = dy = 0.0
            else:
                dx, dy = -gain * motion.dx, -gain * motion.dy
            settled = bool(motion.magnitude <= self.stop_max_px)
            self.pass_streak = self.pass_streak + 1 if (passed and settled) else 0
            stop = bool(adaptive and self.pass_streak >= self.required_streak)
            return Action(
                dx=float(dx),
                dy=float(dy),
                kind='stop' if stop else 'apply',
                confident=True,
                stop=stop,
            )
        self.pass_streak = 0
        self.variance = max(self.variance, 25.0)
        finite = (
            motion.gain > 0
            and math.isfinite(motion.dx)
            and math.isfinite(motion.dy)
            and motion.magnitude > 0.0
        )
        allow_fallback = motion.shift_like or (not gating and finite)
        if allow_fallback and self.fallback_max_px > 0.0:
            mag = motion.magnitude
            take = min(mag, self.fallback_max_px)
            return Action(
                dx=float(-motion.dx / mag * take),
                dy=float(-motion.dy / mag * take),
                kind='fallback',
                confident=False,
                stop=False,
            )
        return Action(kind='hold', confident=False, stop=False)
