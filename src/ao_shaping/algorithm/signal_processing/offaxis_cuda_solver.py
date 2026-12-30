"""离轴物理正向的高速 GPU 算子库：无搬移双线性 FFT 索引、解析 Wirtinger 步进、CUDA Graph 与 GPU CITL。

本模块归属 ``algorithm/signal_processing/`` 纯数学/算子层（零硬件驱动、零 Qt/GUI 依赖），
把可复用的张量原语从具体闭环会话中解耦，供 ``OffAxisPhysicalShaper``、离线基准脚本、
优化器与训练/采集工具链直接组合复用。
"""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ao_shaping.utils.image.offaxis_roi import (
    FULL_SCALE,
    DynamicShapingMetrics,
    MaskGeometry,
    TargetSpec,
    build_target_mask,
)

__all__ = [
    "BilinearFFTIndex",
    "CUDAGraphPlan",
    "TargetContext",
    "build_bilinear_fft_index",
    "citl_precompensate_torch",
    "cosine_lr_schedule",
    "evaluate_roi_torch",
    "prepare_target_context_torch",
    "prepare_target_context_from_masks",
    "separable_gaussian_blur_torch",
    "wirtinger_adam_step_inplace",
]


@dataclass(frozen=True)
class BilinearFFTIndex:
    """将 CCD ROI 像素经实测 2×2 雅可比直接映射到未搬移 FFT 频谱面的预计算双线性采样表。

    把 ``fftshift`` / ``ifftshift`` / ``F.pad`` 的几何等价性全部折入此表后，
    前向只需一次 ``fft2(..., s=(N,N))`` + 4 路索引加权，反向只需 4 路 ``index_add_`` + ``ifft2``。
    """

    i00: torch.Tensor
    i01: torch.Tensor
    i10: torch.Tensor
    i11: torch.Tensor
    w00: torch.Tensor
    w01: torch.Tensor
    w10: torch.Tensor
    w11: torch.Tensor
    sample_grid_t: torch.Tensor


@dataclass
class TargetContext:
    """每个目标规格预计算一次的 GPU/CPU 复用上下文，避免每轮重复计算掩膜、支撑区与范数。"""

    spec: TargetSpec | None
    target_np: np.ndarray
    core_np: np.ndarray
    target_t: torch.Tensor
    core_f_t: torch.Tensor
    core_count_t: torch.Tensor
    support_f_t: torch.Tensor
    t_centered_t: torch.Tensor
    t_centered_norm: float
    t_norm: float
    d_sum_support: float
    amp_d_t: torch.Tensor
    eps_d: float
    core_128_f_t: torch.Tensor
    core_128_count_t: torch.Tensor
    target_preview: np.ndarray
    support_evidence: dict[str, Any] | None = None
    target_version: str = ""
    mask_geometry: MaskGeometry | None = None
    core_128_count: float | None = None

    def clone(self) -> "TargetContext":
        """复制上下文，避免缓存与当前轮次共享可变张量/数组缓冲。"""
        return replace(
            self,
            target_np=self.target_np.copy(),
            core_np=self.core_np.copy(),
            target_t=self.target_t.clone(),
            core_f_t=self.core_f_t.clone(),
            core_count_t=self.core_count_t.clone(),
            support_f_t=self.support_f_t.clone(),
            t_centered_t=self.t_centered_t.clone(),
            amp_d_t=self.amp_d_t.clone(),
            core_128_f_t=self.core_128_f_t.clone(),
            core_128_count_t=self.core_128_count_t.clone(),
            target_preview=self.target_preview.copy(),
            support_evidence=deepcopy(self.support_evidence),
            mask_geometry=deepcopy(self.mask_geometry),
        )


@dataclass
class CUDAGraphPlan:
    """针对固定迭代步数捕获的零分配 CUDA Graph 求解器状态。"""

    steps: int
    graph: Any
    p: torch.Tensor
    m: torch.Tensor
    v: torch.Tensor
    amp_t: torch.Tensor
    supp_f: torch.Tensor
    c128_f: torch.Tensor
    c128_cnt: torch.Tensor
    lr_vec: torch.Tensor
    aberr: torch.Tensor
    amp_eff: torch.Tensor
    d_inten: torch.Tensor
    d_tv: torch.Tensor
    beta1: float
    beta2: float


def cosine_lr_schedule(steps: int, lr_max: float, min_lr_ratio: float = 0.18) -> list[float]:
    """生成余弦退火学习率表（长度等于 ``steps``）。"""
    if steps <= 1:
        return [float(lr_max)]
    lr_min = float(lr_max) * float(np.clip(min_lr_ratio, 0.01, 1.0))
    return [
        lr_min + 0.5 * (float(lr_max) - lr_min) * (1.0 + math.cos(math.pi * i / (steps - 1)))
        for i in range(steps)
    ]


def separable_gaussian_blur_torch(
    img_t: torch.Tensor,
    sigma: float,
    kernel_cache: dict[tuple[float, str], tuple[torch.Tensor, torch.Tensor, int]] | None = None,
) -> torch.Tensor:
    """PyTorch 端可分离 1D 高斯模糊（2D 张量 → 2D 张量，支持按 ``(sigma, device)`` 复用核）。"""
    if sigma <= 0.5:
        return img_t
    key = (round(float(sigma), 3), str(img_t.device))
    cached = kernel_cache.get(key) if kernel_cache is not None else None
    if cached is None:
        k = max(3, 2 * int(round(2.5 * sigma)) + 1)
        ax = torch.arange(k, dtype=torch.float32, device=img_t.device) - (k - 1) / 2.0
        g1 = torch.exp(-0.5 * (ax / float(sigma)) ** 2)
        g1 = g1 / g1.sum()
        kh = g1.view(1, 1, 1, k)
        kv = g1.view(1, 1, k, 1)
        pad = k // 2
        if kernel_cache is not None:
            kernel_cache[key] = (kh, kv, pad)
    else:
        kh, kv, pad = cached
    x = img_t[None, None]
    x = F.conv2d(x, kh, padding=(0, pad))
    x = F.conv2d(x, kv, padding=(pad, 0))
    return x[0, 0]


def build_bilinear_fft_index(
    *,
    j_inv: np.ndarray,
    shift_ccd_xy: np.ndarray,
    roi_w: int,
    roi_h: int,
    eval_w: int,
    eval_h: int,
    fft_size: int,
    slm_step: float,
    device: torch.device,
) -> BilinearFFTIndex:
    """预计算从 CCD ROI 到未搬移 ``fft2`` 网格的双线性采样索引与权重。"""
    xs = np.linspace(-roi_w / 2.0 + 0.5, roi_w / 2.0 - 0.5, eval_w, dtype=np.float64)
    ys = np.linspace(-roi_h / 2.0 + 0.5, roi_h / 2.0 - 0.5, eval_h, dtype=np.float64)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    dx = gx - float(shift_ccd_xy[0])
    dy = gy - float(shift_ccd_xy[1])
    dfx = j_inv[0, 0] * dx + j_inv[0, 1] * dy
    dfy = j_inv[1, 0] * dx + j_inv[1, 1] * dy
    df_bin = 1.0 / (fft_size * slm_step)
    bin_x = fft_size / 2.0 + dfx / df_bin
    bin_y = fft_size / 2.0 + dfy / df_bin
    norm_x = 2.0 * (bin_x / (fft_size - 1.0)) - 1.0
    norm_y = 2.0 * (bin_y / (fft_size - 1.0)) - 1.0
    grid = np.stack([norm_x, norm_y], axis=-1).astype(np.float32)
    sample_grid_t = torch.from_numpy(grid)[None].to(device)

    half = fft_size // 2
    x0 = np.floor(bin_x).astype(np.int64)
    y0 = np.floor(bin_y).astype(np.int64)
    wx = (bin_x - x0).astype(np.float32)
    wy = (bin_y - y0).astype(np.float32)

    def _corner(cx: np.ndarray, cy: np.ndarray, w: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        valid = (cx >= 0) & (cx < fft_size) & (cy >= 0) & (cy < fft_size)
        ux = (np.clip(cx, 0, fft_size - 1) + half) % fft_size
        uy = (np.clip(cy, 0, fft_size - 1) + half) % fft_size
        idx = torch.from_numpy((uy * fft_size + ux).reshape(-1)).to(device, dtype=torch.long)
        wt = torch.from_numpy((w * valid).reshape(-1).astype(np.float32)).to(device)
        return idx, wt

    i00, w00 = _corner(x0, y0, (1.0 - wx) * (1.0 - wy))
    i01, w01 = _corner(x0 + 1, y0, wx * (1.0 - wy))
    i10, w10 = _corner(x0, y0 + 1, (1.0 - wx) * wy)
    i11, w11 = _corner(x0 + 1, y0 + 1, wx * wy)
    return BilinearFFTIndex(
        i00=i00,
        i01=i01,
        i10=i10,
        i11=i11,
        w00=w00,
        w01=w01,
        w10=w10,
        w11=w11,
        sample_grid_t=sample_grid_t,
    )


@torch.no_grad()
def wirtinger_adam_step_inplace(
    *,
    p: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    amp_t: torch.Tensor,
    supp_f: torch.Tensor,
    c128_f: torch.Tensor,
    c128_cnt: torch.Tensor,
    aberr: torch.Tensor,
    amp_eff: torch.Tensor,
    mask: torch.Tensor,
    mask_dx: torch.Tensor,
    mask_dy: torch.Tensor,
    fft_idx: BilinearFFTIndex,
    psf_kernel: torch.Tensor | None,
    psf_pad: int,
    fft_size: int,
    ctrl_grid: int,
    eval_h: int,
    eval_w: int,
    inv_n_roi: float,
    inv_n_dx: float,
    inv_n_dy: float,
    d_inten: torch.Tensor,
    d_tv: torch.Tensor,
    lr_scalar: torch.Tensor | float,
    step_i: int,
    beta1: float,
    beta2: float,
    residual_target: torch.Tensor | None = None,
) -> None:
    """单步精确解析 Wirtinger 梯度 + 原地 Adam 更新（数值等价 Autograd，完全兼容 CUDA Graph）。"""
    total_p = (p + aberr) * mask
    field = torch.polar(amp_eff, total_p)
    spec = torch.fft.fft2(field, s=(fft_size, fft_size), norm="ortho")
    inten_flat = (spec.real.square() + spec.imag.square()).reshape(-1)
    roi_raw = (
        inten_flat[fft_idx.i00] * fft_idx.w00
        + inten_flat[fft_idx.i01] * fft_idx.w01
        + inten_flat[fft_idx.i10] * fft_idx.w10
        + inten_flat[fft_idx.i11] * fft_idx.w11
    ).view(1, 1, eval_h, eval_w)
    roi_blur = (
        F.conv2d(roi_raw, psf_kernel, padding=psf_pad)[0, 0] if psf_kernel is not None else roi_raw[0, 0]
    )

    s_roi = roi_blur.sum() + 1e-12
    pred = roi_blur / s_roi

    if residual_target is not None:
        # ||sqrt(W) (I(p) - [D - M + I(p_prev)])||²，W在核心区为3，其他为1。
        g_pred = 2.0 * (1.0 + 2.0 * c128_f) * (pred - residual_target)
    else:
        amp_p = torch.sqrt(pred + 1e-12)
        g_pred = (2.0e4 * inv_n_roi) * (amp_p - amp_t) / amp_p
        ee = (pred * supp_f).sum()
        g_pred = g_pred + (-3.0 * (1.0 - ee)) * supp_f

        c_mean = (pred * c128_f).sum() / c128_cnt
        diff_c = pred - c_mean
        c_var = (diff_c.square() * c128_f).sum() / c128_cnt
        c_std = torch.sqrt(c_var + 1e-12)
        denom_c = c_mean + 1e-9
        g_pred = g_pred + (0.35 / c128_cnt) * (diff_c / (denom_c * c_std) - c_std / (denom_c * denom_c)) * c128_f

    g_roi_blur = (g_pred - (g_pred * pred).sum()) / s_roi
    g_roi_raw = (
        F.conv2d(g_roi_blur[None, None], psf_kernel, padding=psf_pad).reshape(-1)
        if psf_kernel is not None
        else g_roi_blur.reshape(-1)
    )

    d_inten.zero_()
    d_inten.index_add_(0, fft_idx.i00, g_roi_raw * fft_idx.w00)
    d_inten.index_add_(0, fft_idx.i01, g_roi_raw * fft_idx.w01)
    d_inten.index_add_(0, fft_idx.i10, g_roi_raw * fft_idx.w10)
    d_inten.index_add_(0, fft_idx.i11, g_roi_raw * fft_idx.w11)

    g_spec = spec * (2.0 * d_inten.view(fft_size, fft_size))
    g_field = torch.fft.ifft2(g_spec, norm="ortho")[:ctrl_grid, :ctrl_grid]
    g_p = (field.real * g_field.imag - field.imag * g_field.real) * mask

    if residual_target is not None:
        # 残差分支使用无偏置校正的矩估计，不叠加开环TV项。
        m.lerp_(g_p, 1.0 - beta1)
        v.mul_(beta2).addcmul_(g_p, g_p, value=1.0 - beta2)
        p.sub_(lr_scalar * m / (v.sqrt() + 1e-14))
        return

    d_tv.zero_()
    gx = (4e-3 * inv_n_dx) * (p[:, 1:] - p[:, :-1]) * mask_dx
    d_tv[:, 1:] += gx
    d_tv[:, :-1] -= gx
    gy = (4e-3 * inv_n_dy) * (p[1:, :] - p[:-1, :]) * mask_dy
    d_tv[1:, :] += gy
    d_tv[:-1, :] -= gy
    g_p = g_p + d_tv

    m.mul_(beta1).add_(g_p, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(g_p, g_p, value=1.0 - beta2)
    bc1 = 1.0 - (beta1**step_i)
    bc2 = 1.0 - (beta2**step_i)
    denom = (v.sqrt() * (1.0 / math.sqrt(bc2))).add_(1e-8)
    if isinstance(lr_scalar, torch.Tensor):
        p.sub_(m.div(denom).mul_(lr_scalar / bc1))
    else:
        p.addcdiv_(m, denom, value=-(lr_scalar / bc1))


@torch.no_grad()
def prepare_target_context_torch(
    spec: TargetSpec,
    roi_h: int,
    roi_w: int,
    *,
    eval_h: int = 128,
    eval_w: int = 128,
    device: torch.device,
) -> TargetContext:
    """预构建目标规格在双尺度（全 ROI 与 128×128 计算窗）下的张量上下文。"""
    target_np, core_np = build_target_mask(spec, roi_h, roi_w)
    return prepare_target_context_from_masks(
        target_np, core_np, device=device, eval_h=eval_h, eval_w=eval_w, spec=spec
    )


def prepare_target_context_from_masks(
    target_np: np.ndarray,
    core_np: np.ndarray,
    *,
    device: torch.device,
    eval_h: int = 128,
    eval_w: int = 128,
    spec: TargetSpec | None = None,
    support_evidence: dict[str, Any] | None = None,
    mask_geometry: MaskGeometry | None = None,
) -> TargetContext:
    """由已生成的平滑目标与核心掩膜构建 GPU/CPU 复用上下文。"""
    if support_evidence is not None and not isinstance(support_evidence, dict):
        raise ValueError("support_evidence 必须为字典或 None")
    if mask_geometry is not None and not isinstance(mask_geometry, MaskGeometry):
        raise ValueError("mask_geometry 必须为 MaskGeometry 或 None")
    try:
        eval_h_int = int(eval_h)
        eval_w_int = int(eval_w)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"eval_h/eval_w 必须为正整数: {eval_h!r}, {eval_w!r}") from exc
    if eval_h_int <= 0 or eval_w_int <= 0 or eval_h_int != eval_h or eval_w_int != eval_w:
        raise ValueError(f"eval_h/eval_w 必须为正整数: {eval_h!r}, {eval_w!r}")
    target_arr = np.asarray(target_np)
    core_arr = np.asarray(core_np)
    if (
        target_arr.ndim != 2
        or core_arr.shape != target_arr.shape
        or target_arr.dtype.kind not in "buif"
        or core_arr.dtype.kind not in "buif"
        or not np.isfinite(target_arr).all()
        or (target_arr < 0).any()
        or float(target_arr.max()) <= 0.0
        or not core_arr.any()
        or (core_arr.dtype.kind != "b" and not np.isfinite(core_arr).all())
    ):
        raise ValueError("目标掩膜或核心掩膜形状、数值范围无效")
    target_np = np.ascontiguousarray(target_arr, dtype=np.float32)
    core_np = np.ascontiguousarray(core_arr, dtype=np.bool_)
    digest = hashlib.sha256()
    digest.update(target_np.tobytes())
    digest.update(core_np.tobytes())
    if spec is not None:
        digest.update(repr(spec).encode("utf-8"))
    target_version = digest.hexdigest()[:16]
    target_t = torch.from_numpy(target_np).to(device)
    core_f_t = torch.from_numpy(core_np.astype(np.float32)).to(device)
    core_count_t = core_f_t.sum().clamp_min(1.0)
    t_max = float(target_t.max().item())
    support_f_t = (target_t >= (0.15 * t_max)).to(torch.float32)
    t_centered_t = target_t - target_t.mean()
    amp_d_t = torch.sqrt(torch.clamp_min(target_t, 0.0))
    c128_f = (
        F.interpolate(core_f_t[None, None], size=(eval_h_int, eval_w_int), mode="nearest")[0, 0]
        > 0.5
    ).to(torch.float32)
    c128_cnt = c128_f.sum().clamp_min(1.0)
    scalar_vals = torch.stack(
        (
            t_centered_t.norm(),
            target_t.norm(),
            (target_t * support_f_t).sum(),
            amp_d_t.max(),
            c128_cnt,
        )
    ).tolist()
    t_centered_norm = float(scalar_vals[0])
    t_norm = float(scalar_vals[1])
    d_sum_support = float(scalar_vals[2])
    eps_d = 0.12 * float(scalar_vals[3])
    core_128_count = float(scalar_vals[4])
    t_prev = F.interpolate(
        target_t[None, None], size=(eval_h_int, eval_w_int), mode="area"
    )[0, 0].cpu().numpy()
    return TargetContext(
        spec=spec,
        target_np=target_np,
        core_np=core_np,
        target_t=target_t,
        core_f_t=core_f_t,
        core_count_t=core_count_t,
        support_f_t=support_f_t,
        t_centered_t=t_centered_t,
        t_centered_norm=t_centered_norm,
        t_norm=t_norm,
        d_sum_support=d_sum_support,
        amp_d_t=amp_d_t,
        eps_d=eps_d,
        core_128_f_t=c128_f,
        core_128_count_t=c128_cnt,
        target_preview=np.ascontiguousarray(t_prev, dtype=np.float32),
        support_evidence=support_evidence,
        target_version=target_version,
        mask_geometry=mask_geometry,
        core_128_count=core_128_count,
    )


@torch.no_grad()
def evaluate_roi_torch(
    frame_u16: np.ndarray,
    ctx: TargetContext,
    *,
    device: torch.device,
    need_preview: bool = True,
) -> tuple[DynamicShapingMetrics, torch.Tensor, np.ndarray | None]:
    """单次 H2D 传输同时完成台基估计、全部主判据与 128×128 预览下采样。"""
    frame_arr = np.asarray(frame_u16)
    if frame_arr.dtype == np.uint16 and frame_arr.flags.c_contiguous:
        fr_t = torch.from_numpy(frame_arr).to(device).to(torch.float32)
    else:
        fr_t = torch.from_numpy(np.asarray(frame_u16, dtype=np.int32)).to(device, dtype=torch.float32)
    h, w = fr_t.shape
    b = min(32, h // 6, w // 6)
    ring = torch.cat(
        [
            fr_t[:b, :].reshape(-1),
            fr_t[-b:, :].reshape(-1),
            fr_t[:, :b].reshape(-1),
            fr_t[:, -b:].reshape(-1),
        ]
    )
    bg_t = torch.median(ring)
    mad_t = torch.median(torch.abs(ring - bg_t))

    excess_t = torch.clamp_min(fr_t - bg_t, 0.0)
    total_ex_t = excess_t.sum()
    box_ex_t = (excess_t * ctx.support_f_t).sum()

    xm = excess_t - excess_t.mean()
    xm_norm_t = xm.norm()
    dot_t = (xm * ctx.t_centered_t).sum()

    core_mean_t = (excess_t * ctx.core_f_t).sum() / ctx.core_count_t
    core_var_t = ((excess_t - core_mean_t).square() * ctx.core_f_t).sum() / ctx.core_count_t
    core_std_t = torch.sqrt(torch.clamp_min(core_var_t, 0.0))

    peak_t = fr_t.max()
    sat_t = (fr_t >= float(FULL_SCALE)).sum().to(torch.float32)
    scalar_vals = torch.stack(
        (
            bg_t,
            mad_t,
            total_ex_t,
            box_ex_t,
            xm_norm_t,
            dot_t,
            core_mean_t,
            core_std_t,
            peak_t,
            sat_t,
        )
    ).tolist()
    bg = float(scalar_vals[0])
    sigma = float(max(1.4826 * float(scalar_vals[1]), 0.5))
    total_ex = float(scalar_vals[2])
    box_ex = float(scalar_vals[3])
    ee_window = box_ex / max(total_ex, 1e-9)
    denom = float(scalar_vals[4]) * ctx.t_centered_norm
    pearson = float(scalar_vals[5] / denom) if denom > 1e-12 else 0.0
    core_mean = float(scalar_vals[6])
    core_std = float(scalar_vals[7])
    core_cv = core_std / core_mean if core_mean > 1e-6 else 99.0
    roi_snr = core_mean / max(sigma, 0.5)
    peak = float(scalar_vals[8])
    sat_px = int(scalar_vals[9])

    e_norm = excess_t / max(total_ex, 1e-9)
    rel_l2 = float((e_norm - ctx.target_t).norm().item() / max(ctx.t_norm, 1e-12))

    preview: np.ndarray | None = None
    if need_preview:
        prev_h, prev_w = int(ctx.target_preview.shape[0]), int(ctx.target_preview.shape[1])
        prev_t = F.interpolate(excess_t[None, None], size=(prev_h, prev_w), mode="area")[0, 0]
        preview = np.ascontiguousarray(prev_t.cpu().numpy(), dtype=np.float32)

    metrics = DynamicShapingMetrics(
        bg_median=bg,
        bg_sigma=sigma,
        peak=peak,
        saturated_px=sat_px,
        total_excess=total_ex,
        ee_window=ee_window,
        target_pearson_roi=pearson,
        core_mean_bgsub=core_mean,
        core_cv_bgsub=core_cv,
        roi_snr=roi_snr,
        rel_l2=rel_l2,
    )
    return metrics, excess_t, preview


@torch.no_grad()
def citl_precompensate_torch(
    eff_target_t: torch.Tensor,
    ctx: TargetContext,
    excess_t: torch.Tensor,
    *,
    gain: float = 0.58,
    smooth_sigma: float = 3.0,
    kernel_cache: dict[tuple[float, str], tuple[torch.Tensor, torch.Tensor, int]] | None = None,
) -> torch.Tensor:
    """GPU 端可分离 1D 高斯平滑 + 实测 CCD 乘性负反馈目标预补偿（CITL-IFTA）。"""
    meas = separable_gaussian_blur_torch(excess_t, smooth_sigma, kernel_cache)
    m_sum = float((meas * ctx.support_f_t).sum().item())
    if m_sum <= 1e-6:
        return eff_target_t.clone()
    meas_scaled = meas * (ctx.d_sum_support / m_sum)
    amp_m = torch.sqrt(torch.clamp_min(meas_scaled, 0.0))
    ratio = torch.clamp((ctx.amp_d_t + ctx.eps_d) / (amp_m + ctx.eps_d), 0.55, 1.80)
    amp_eff = torch.sqrt(torch.clamp_min(eff_target_t, 0.0))
    amp_new = torch.where(ctx.support_f_t > 0.5, amp_eff * (ratio**float(gain)), 0.75 * amp_eff)
    inten_new = torch.clamp_min(amp_new, 0.0).square()
    return inten_new / (inten_new.sum() + 1e-12)
