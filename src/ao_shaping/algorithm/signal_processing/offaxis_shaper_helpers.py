"""离轴物理整形的无状态上下文与初始相位辅助算子。

本模块承接自定义掩膜的 ROI 目标上下文构建、二阶矩二次初相、平滑二次初相
和解析 CCD 平移相位，供 ``OffAxisPhysicalShaper`` 及离线工具直接复用。
不持有模型状态，零硬件驱动与零 Qt/GUI 依赖。
"""

from __future__ import annotations

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import (
    TargetContext,
    prepare_target_context_from_masks,
    separable_gaussian_blur_torch,
)
from ao_shaping.utils.image.offaxis_roi import (
    TargetSpec,
    build_mask_target_masks_with_evidence,
    roi_border_bg_stats,
)

__all__ = [
    "build_mask_context_for_roi",
    "quadratic_phase_from_target",
    "shift_phase_by_ccd_delta",
    "smooth_quadratic_phase",
    "update_effective_target_citl_numpy",
]


def build_mask_context_for_roi(
    mask: np.ndarray,
    *,
    roi_h: int,
    roi_w: int,
    device: torch.device,
    eval_h: int,
    eval_w: int,
) -> TargetContext:
    """由任意自定义掩膜构建双尺度目标上下文，并透传支持域证据。"""
    expected = (roi_h, roi_w)
    if np.shape(mask) != expected:
        raise ValueError(f"掩膜尺寸必须与 ROI {expected} 一致，实际为 {np.shape(mask)}")
    target_np, core_np, evidence, geometry = build_mask_target_masks_with_evidence(mask)
    return prepare_target_context_from_masks(
        target_np,
        core_np,
        device=device,
        eval_h=eval_h,
        eval_w=eval_w,
        support_evidence=evidence,
        mask_geometry=geometry,
    )


def quadratic_phase_from_target(
    target: np.ndarray,
    *,
    roi_h: int,
    roi_w: int,
    j_inv: np.ndarray,
    pupil_radius: float,
    xn_t: torch.Tensor,
    yn_t: torch.Tensor,
    mask_t: torch.Tensor,
) -> torch.Tensor:
    """由目标强度分布二阶矩解析估计初始二次相位（映射到光瞳控制网格）。"""
    weights = np.asarray(target, dtype=np.float64)
    expected = (roi_h, roi_w)
    if weights.shape != expected:
        raise ValueError(f"目标掩膜尺寸必须与 ROI {expected} 一致，实际为 {weights.shape}")
    if not np.isfinite(weights).all():
        raise ValueError("目标掩膜不得包含非有限值")
    if (weights < 0.0).any():
        raise ValueError("目标掩膜不得包含负值")
    h, w = weights.shape
    x, y = np.arange(w), np.arange(h)
    wx, wy = weights.sum(axis=0), weights.sum(axis=1)
    mass = float(wx.sum())
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("目标掩膜总质量必须为有限正值")
    mx, my = float(wx @ x / mass), float(wy @ y / mass)
    dx, dy = x - mx, y - my
    cross = float(np.einsum("ij,i,j->", weights, dy, dx))
    cov = np.array([[wx @ (dx**2), cross], [cross, wy @ (dy**2)]], dtype=np.float64) / mass
    values, axes = np.linalg.eigh(j_inv @ cov @ j_inv.T)
    # 特征值开方后按主轴旋转得到二次相位矩阵，1/2 系数已折入 2/pupil_radius。
    q = (axes * np.sqrt(values.clip(min=0.0))) @ axes.T * (2.0 / pupil_radius)
    tx, ty = j_inv @ np.array([mx - w / 2.0, my - h / 2.0], dtype=np.float64)
    xs, ys = xn_t * pupil_radius, yn_t * pupil_radius
    quad = q[0, 0] * xs**2 + 2.0 * q[0, 1] * xs * ys + q[1, 1] * ys**2
    return (np.pi * (quad + 2.0 * (tx * xs + ty * ys))) * mask_t


def smooth_quadratic_phase(
    spec: TargetSpec,
    *,
    j_inv: np.ndarray,
    pupil_radius: float,
    xn_t: torch.Tensor,
    yn_t: torch.Tensor,
    mask_t: torch.Tensor,
) -> torch.Tensor:
    """按目标半宽与偏移生成平滑二次初始相位。"""
    df_w = j_inv @ np.array([spec.half_w_px, 0.0], dtype=np.float64)
    df_h = j_inv @ np.array([0.0, spec.half_h_px], dtype=np.float64)
    fx_span = float(np.hypot(df_w[0], df_h[0])) * 1.15
    fy_span = float(np.hypot(df_w[1], df_h[1])) * 1.15
    df_shift = j_inv @ np.array([spec.offset_x_px, spec.offset_y_px], dtype=np.float64)
    x_slm = xn_t * pupil_radius
    y_slm = yn_t * pupil_radius
    quad = np.pi * (
        fx_span / max(pupil_radius, 1.0) * (x_slm**2)
        + fy_span / max(pupil_radius, 1.0) * (y_slm**2)
    )
    tilt = 2.0 * np.pi * (float(df_shift[0]) * x_slm + float(df_shift[1]) * y_slm)
    return ((quad + tilt) * mask_t).detach()


def shift_phase_by_ccd_delta(
    ctrl_phase: torch.Tensor,
    delta_ccd_xy: tuple[float, float],
    *,
    j_inv: np.ndarray,
    pupil_radius: float,
    xn_t: torch.Tensor,
    yn_t: torch.Tensor,
    mask_t: torch.Tensor,
) -> torch.Tensor:
    """按 CCD 位移解析叠加光瞳内的线性倾斜相位。"""
    df = j_inv @ np.array([delta_ccd_xy[0], delta_ccd_xy[1]], dtype=np.float64)
    x_slm = xn_t * pupil_radius
    y_slm = yn_t * pupil_radius
    tilt = 2.0 * np.pi * (float(df[0]) * x_slm + float(df[1]) * y_slm)
    return ((ctrl_phase + tilt) * mask_t).detach()


def update_effective_target_citl_numpy(
    eff_target: np.ndarray,
    desired_target: np.ndarray,
    measured_roi_frame: np.ndarray,
    *,
    device: torch.device,
    gain: float,
    smooth_sigma: float,
    kernel_cache: dict[tuple[float, str], tuple[torch.Tensor, torch.Tensor, int]],
) -> np.ndarray:
    """兼容 NumPy 数组调用的 CITL 乘性负反馈更新入口。"""
    bg, _ = roi_border_bg_stats(measured_roi_frame)
    with torch.no_grad():
        excess_t = torch.clamp_min(
            torch.from_numpy(measured_roi_frame.astype(np.float32)).to(device) - float(bg),
            0.0,
        )
        meas_t = separable_gaussian_blur_torch(excess_t, smooth_sigma, kernel_cache)
        des_t = torch.from_numpy(np.asarray(desired_target, dtype=np.float32)).to(device)
        eff_t = torch.from_numpy(np.asarray(eff_target, dtype=np.float32)).to(device)
        supp = des_t >= (0.15 * float(des_t.max().item()))
        m_sum = float(meas_t[supp].sum().item())
        d_sum = float(des_t[supp].sum().item())
        if m_sum <= 1e-6:
            return eff_target.copy()
        meas_scaled = meas_t * (d_sum / m_sum)
        amp_d = torch.sqrt(torch.clamp_min(des_t, 0.0))
        amp_m = torch.sqrt(torch.clamp_min(meas_scaled, 0.0))
        eps = 0.12 * float(amp_d.max().item())
        ratio = torch.clamp((amp_d + eps) / (amp_m + eps), 0.55, 1.80)
        amp_eff = torch.sqrt(torch.clamp_min(eff_t, 0.0))
        amp_new = torch.where(supp, amp_eff * (ratio**float(gain)), 0.75 * amp_eff)
        inten_new = torch.clamp_min(amp_new, 0.0).square()
        return (inten_new / (inten_new.sum() + 1e-12)).cpu().numpy().astype(np.float32)
