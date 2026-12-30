from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, shift

#: 位移超过该值的局部拟合可能落到错误极值，仅允许作为限幅回退输入。
MAX_SHIFT_PX = 5.0
#: 同相位重复帧实测残差最高约 0.16，换形状与缺损帧最低约 0.35；先验门限取 0.25。
MAX_MISMATCH = 0.25


@dataclass(frozen=True)
class Motion:
    """相对模板的表观运动。不能单凭此量判定光路漂移的物理成因。"""

    dx: float = 0.0
    dy: float = 0.0
    gain: float = 1.0
    background: float = 0.0
    mismatch: float = 1.0
    valid: bool = False


def estimate(reference: np.ndarray, frame: np.ndarray, *, photometry: bool = True) -> Motion:
    """粗细两级稳健局部拟合。以像素为单位，向右、下为正。"""
    ref, obs = (np.asarray(a, dtype=np.float64) for a in (reference, frame))
    if ref.shape != obs.shape or ref.ndim != 2 or min(ref.shape) < 16:
        raise ValueError('Expected matching 2D images at least 16 pixels wide and high')
    if not np.isfinite(ref).all() or not np.isfinite(obs).all() or np.ptp(ref) == 0:
        return Motion()
    xy = np.zeros(2)
    gain, offset = 1.0, 0.0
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
            residual = (target - gain * moved - offset).ravel()
            scale = max(1.4826 * np.median(abs(residual)), 0.01 * target.std(), 1e-12)
            weights = np.minimum(1, 1.345 * scale / np.maximum(abs(residual), 1e-12))
            normal = (jac.T * weights) @ jac
            norm = np.sqrt(normal.diagonal())
            if norm.min() == 0 or np.linalg.cond(normal / np.outer(norm, norm)) > 1e6:
                return Motion()
            step = np.linalg.solve(normal, jac.T @ (weights * residual))
            xy += np.clip(step[:2], -4, 4)
            if photometry:
                gain += step[2]
                offset += step[3]
            if np.linalg.norm(step[:2]) < 0.005:
                break
    predicted = gain * shift(ref, xy[::-1], order=1, mode='nearest') + offset
    mismatch = np.sqrt(np.mean((obs - predicted) ** 2)) / max(obs.std(), 1e-12)
    valid = bool(
        gain > 0
        and np.isfinite(mismatch)
        and np.linalg.norm(xy) <= MAX_SHIFT_PX
        and mismatch <= MAX_MISMATCH
    )
    return Motion(*map(float, xy), float(gain), float(offset), float(mismatch), valid)


@dataclass
class Tracker:
    """仅在同一光路连续使用。每次切换目标重新开始质量确认。"""

    x: float = 0.0
    y: float = 0.0
    variance: float = 25.0
    streak: int = 0

    def update(self, motion: Motion, passed: bool, *, inherit: bool, adaptive: bool,
               switched: bool, radius: float) -> tuple[float, float, bool]:
        """返回增量倾斜对应的CCD位移与停止建议。radius来自独立校准。"""
        if switched:
            self.streak = 0
        if not motion.valid or not np.isfinite(radius) or radius < 0:
            self.x = self.y = self.streak = 0
            self.variance = 25.0
            return 0.0, 0.0, False
        prior = self.variance + 0.25
        noise = max(radius**2, 0.01)
        innovation = np.hypot(motion.dx - self.x, motion.dy - self.y)
        weight = prior / (prior + noise) if inherit and innovation < 3 * np.sqrt(prior + noise) else 1.0
        self.x += weight * (motion.dx - self.x)
        self.y += weight * (motion.dy - self.y)
        self.variance = weight * noise
        confident = radius < 1 and innovation <= 3 * np.sqrt(prior + noise)
        self.streak = self.streak + 1 if passed and confident else 0
        if adaptive and (passed or not confident):
            return 0.0, 0.0, self.streak >= 2
        # 调用方施加完整增量后，下一次观测针对校正后的剩余偏移。
        action = (-self.x, -self.y, False)
        self.x = self.y = 0.0
        return action
