"""离线基准：PytorchComplexOps / 原生 torch.complex autograd 能否加速本仓库 Wirtinger 微分。

默认 ``--mode selfcheck`` 只跑最小规模与少量迭代，不触碰任何光学硬件，也不写报告；
``--mode bench`` 才运行完整分档基准并把 JSON 写到 data/debug 目录。

负载与 ``OffAxisPhysicalShaper`` 的单步一致：
    复光场 -> 光瞳门控 -> fft2 传播 -> 双线性 ROI 采样 -> PSF 模糊
    -> 目标强度/EE/均匀性损失 -> 对光瞳相位的梯度（含 TV 正则）。

实现的路径：
    analytic_eager       : 复刻 wirtinger_adam_step_inplace 的解析 fwd+bwd（无 Adam、无图）
    analytic_step_eager  : 仓库现有 wirtinger_adam_step_inplace（含原地 Adam）
    analytic_graph_*     : 现有 CUDA Graph 捕获/回放（1 步与多步）
    native_complex64/128 : torch.complex 原生 autograd
    realimag_explicit    : 显式 real/imag 双通道构造 + torch.view_as_complex 的 autograd
    complexops_asis      : PytorchComplexOps 自定义 Function（ComplexExp/ComplexMul/ComplexAbs2）
    complexops_patched   : 同上但强度用 x^2+y^2（绕过其 ComplexAbs2 的 2 倍梯度误差）
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import (  # noqa: E402
    wirtinger_adam_step_inplace,
)
from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (  # noqa: E402
    OffAxisPhysicalShaper,
)
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "debug" / "wirtinger_pytorchcomplexops_20261225"
DEFAULT_COMPLEXOPS = DATA_DIR / "repo"
DEFAULT_OUT = DATA_DIR / "results_selfcheck.json"

SIZES: dict[str, dict[str, Any]] = {
    "small": {"ctrl_grid": 128, "fft_size": 256, "eval_size": (64, 64)},
    "medium": {"ctrl_grid": 256, "fft_size": 512, "eval_size": (128, 128)},
    "large": {"ctrl_grid": 512, "fft_size": 1024, "eval_size": (128, 128)},
}


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
def make_fixture(size_name: str, device: torch.device) -> dict[str, Any]:
    cfg = SIZES[size_name]
    cal = Stage1Calibration.default_simulated()
    shaper = OffAxisPhysicalShaper(
        cal,
        ctrl_grid=cfg["ctrl_grid"],
        fft_size=cfg["fft_size"],
        device=str(device),
        use_cuda_graph=False,
        eval_size=cfg["eval_size"],
        psf_sigma_px=1.5,
    )
    gen = torch.Generator(device="cpu").manual_seed(20261225)
    p0 = (torch.randn(shaper.mask_t.shape, generator=gen, dtype=torch.float32) * 0.25).to(device) * shaper.mask_t
    eh, ew = shaper.eval_h, shaper.eval_w
    amp_t = torch.full((eh, ew), 1.0 / math.sqrt(float(eh * ew)), dtype=torch.float32, device=device)
    supp_f = torch.ones((eh, ew), dtype=torch.float32, device=device)
    c128_f = torch.ones((eh, ew), dtype=torch.float32, device=device)
    c128_cnt = torch.tensor(float(eh * ew), dtype=torch.float32, device=device)
    return {
        "shaper": shaper,
        "device": device,
        "size": size_name,
        "p0": p0,
        "p_work": p0.clone(),
        "m": torch.zeros_like(p0),
        "v": torch.zeros_like(p0),
        "aberr": shaper._aberration_phase_t,
        "amp_eff": shaper._amp_eff_t,
        "mask": shaper.mask_t,
        "mask_dx": shaper._mask_dx_t,
        "mask_dy": shaper._mask_dy_t,
        "fft_idx": shaper._fft_idx,
        "psf_kernel": shaper._psf_kernel_t,
        "psf_pad": shaper._psf_pad,
        "fft_size": shaper.fft_size,
        "ctrl_grid": shaper.ctrl_grid,
        "eval_h": eh,
        "eval_w": ew,
        "inv_n_roi": shaper._inv_n_roi,
        "inv_n_dx": shaper._inv_n_dx,
        "inv_n_dy": shaper._inv_n_dy,
        "amp_t": amp_t,
        "supp_f": supp_f,
        "c128_f": c128_f,
        "c128_cnt": c128_cnt,
        "d_inten": torch.zeros(shaper.fft_size * shaper.fft_size, dtype=torch.float32, device=device),
        "d_tv": torch.zeros_like(p0),
        "lr": 0.2,
        "beta1": 0.85,
        "beta2": 0.98,
    }


def _conv_kernel(fx: dict[str, Any], dtype: torch.dtype) -> torch.Tensor | None:
    k = fx["psf_kernel"]
    return None if k is None else k.to(dtype)


def _loss_from_pred(
    pred: torch.Tensor,
    fx: dict[str, Any],
    dtype: torch.dtype,
    amp_p: torch.Tensor | None = None,
) -> torch.Tensor:
    amp_t = fx["amp_t"].to(dtype)
    supp_f = fx["supp_f"].to(dtype)
    c128_f = fx["c128_f"].to(dtype)
    c128_cnt = fx["c128_cnt"].to(dtype)
    dh = 1e-12 if dtype == torch.float32 else 1e-15
    if amp_p is None:
        amp_p = torch.sqrt(pred + dh)
    loss = (2.0e4 * fx["inv_n_roi"]) * (amp_p - amp_t).square().sum()
    ee = (pred * supp_f).sum()
    loss = loss + 1.5 * ee * ee - 3.0 * ee
    c_mean = (pred * c128_f).sum() / c128_cnt
    diff_c = pred - c_mean
    c_var = (diff_c.square() * c128_f).sum() / c128_cnt
    c_std = torch.sqrt(c_var + dh)
    loss = loss + 0.35 * c_std / (c_mean + 1e-9)
    return loss


def _tv_loss(p: torch.Tensor, fx: dict[str, Any]) -> torch.Tensor:
    dpdx = (p[:, 1:] - p[:, :-1]) * fx["mask_dx"]
    dpdy = (p[1:, :] - p[:-1, :]) * fx["mask_dy"]
    return 2.0e-3 * (
        fx["inv_n_dx"] * dpdx.square().sum() + fx["inv_n_dy"] * dpdy.square().sum()
    )


@torch.no_grad()
def analytic_forward_backward(
    fx: dict[str, Any], p: torch.Tensor, *, include_tv: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """与 wirtinger_adam_step_inplace 相同的解析 fwd+bwd（不含 Adam 更新）。"""
    N = fx["fft_size"]
    cg = fx["ctrl_grid"]
    eh, ew = fx["eval_h"], fx["eval_w"]
    total_p = (p + fx["aberr"]) * fx["mask"]
    field = torch.polar(fx["amp_eff"], total_p)
    spec = torch.fft.fft2(field, s=(N, N), norm="ortho")
    inten_flat = (spec.real.square() + spec.imag.square()).reshape(-1)
    idx = fx["fft_idx"]
    roi_raw = (
        inten_flat[idx.i00] * idx.w00
        + inten_flat[idx.i01] * idx.w01
        + inten_flat[idx.i10] * idx.w10
        + inten_flat[idx.i11] * idx.w11
    ).view(1, 1, eh, ew)
    if fx["psf_kernel"] is not None:
        roi_blur = F.conv2d(roi_raw, fx["psf_kernel"], padding=fx["psf_pad"])[0, 0]
    else:
        roi_blur = roi_raw[0, 0]

    s_roi = roi_blur.sum() + 1e-12
    pred = roi_blur / s_roi
    amp_p = torch.sqrt(pred + 1e-12)
    loss = _loss_from_pred(pred, fx, torch.float32, amp_p)

    amp_t = fx["amp_t"]
    supp_f = fx["supp_f"]
    c128_f = fx["c128_f"]
    c128_cnt = fx["c128_cnt"]
    g_pred = (2.0e4 * fx["inv_n_roi"]) * (amp_p - amp_t) / amp_p
    ee = (pred * supp_f).sum()
    g_pred = g_pred + (-3.0 * (1.0 - ee)) * supp_f
    c_mean = (pred * c128_f).sum() / c128_cnt
    diff_c = pred - c_mean
    c_var = (diff_c.square() * c128_f).sum() / c128_cnt
    c_std = torch.sqrt(c_var + 1e-12)
    denom_c = c_mean + 1e-9
    g_pred = g_pred + (0.35 / c128_cnt) * (
        diff_c / (denom_c * c_std) - c_std / (denom_c * denom_c)
    ) * c128_f

    g_roi_blur = (g_pred - (g_pred * pred).sum()) / s_roi
    if fx["psf_kernel"] is not None:
        g_roi_raw = F.conv2d(g_roi_blur[None, None], fx["psf_kernel"], padding=fx["psf_pad"]).reshape(-1)
    else:
        g_roi_raw = g_roi_blur.reshape(-1)
    d_inten = fx["d_inten"]
    d_inten.zero_()
    d_inten.index_add_(0, idx.i00, g_roi_raw * idx.w00)
    d_inten.index_add_(0, idx.i01, g_roi_raw * idx.w01)
    d_inten.index_add_(0, idx.i10, g_roi_raw * idx.w10)
    d_inten.index_add_(0, idx.i11, g_roi_raw * idx.w11)

    g_spec = spec * (2.0 * d_inten.view(N, N))
    g_field = torch.fft.ifft2(g_spec, norm="ortho")[:cg, :cg]
    g_p = (field.real * g_field.imag - field.imag * g_field.real) * fx["mask"]
    if include_tv:
        g_tv = fx["d_tv"]
        g_tv.zero_()
        gx = (4.0e-3 * fx["inv_n_dx"]) * (p[:, 1:] - p[:, :-1]) * fx["mask_dx"]
        g_tv[:, 1:] += gx
        g_tv[:, :-1] -= gx
        gy = (4.0e-3 * fx["inv_n_dy"]) * (p[1:, :] - p[:-1, :]) * fx["mask_dy"]
        g_tv[1:, :] += gy
        g_tv[:-1, :] -= gy
        g_p = g_p + g_tv
    return loss, g_p


# ---------------------------------------------------------------------------
# Autograd forward/loss paths
# ---------------------------------------------------------------------------
def _roi_and_loss_from_inten(
    inten_flat: torch.Tensor,
    fx: dict[str, Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    N = fx["fft_size"]
    eh, ew = fx["eval_h"], fx["eval_w"]
    idx = fx["fft_idx"]
    w00 = idx.w00.to(dtype)
    w01 = idx.w01.to(dtype)
    w10 = idx.w10.to(dtype)
    w11 = idx.w11.to(dtype)
    roi_raw = (
        inten_flat[idx.i00] * w00
        + inten_flat[idx.i01] * w01
        + inten_flat[idx.i10] * w10
        + inten_flat[idx.i11] * w11
    ).view(1, 1, eh, ew)
    kernel = _conv_kernel(fx, dtype)
    if kernel is not None:
        roi_blur = F.conv2d(roi_raw, kernel, padding=fx["psf_pad"])[0, 0]
    else:
        roi_blur = roi_raw[0, 0]
    pred = roi_blur / (roi_blur.sum() + (1e-12 if dtype == torch.float32 else 1e-15))
    return _loss_from_pred(pred, fx, dtype)


def autograd_loss(
    fx: dict[str, Any],
    p: torch.Tensor,
    *,
    dtype: torch.dtype = torch.complex64,
    realimag_explicit: bool = False,
) -> torch.Tensor:
    """torch.complex 原生 autograd 前向；p 为 float32/64 相位叶子。"""
    N = fx["fft_size"]
    cg = fx["ctrl_grid"]
    rdtype = torch.complex128 if dtype == torch.complex128 else torch.complex64
    fdtype = torch.float64 if rdtype == torch.complex128 else torch.float32
    phase = (p.to(fdtype) + fx["aberr"].to(fdtype)) * fx["mask"].to(fdtype)
    amp_eff = fx["amp_eff"].to(fdtype)
    if realimag_explicit:
        re = amp_eff * torch.cos(phase)
        im = amp_eff * torch.sin(phase)
        field = torch.complex(re, im)
    else:
        field = torch.polar(amp_eff, phase)
    spec = torch.fft.fft2(field, s=(N, N), norm="ortho")
    inten = spec.real.square() + spec.imag.square()
    loss = _roi_and_loss_from_inten(inten.reshape(-1), fx, fdtype)
    loss = loss + _tv_loss(p.to(fdtype), {**fx, "mask_dx": fx["mask_dx"].to(fdtype), "mask_dy": fx["mask_dy"].to(fdtype)})
    return loss


def complexops_loss(
    fx: dict[str, Any],
    p: torch.Tensor,
    cop: Any,
    *,
    patched_intensity: bool = False,
) -> torch.Tensor:
    """PytorchComplexOps 替换点乘/相位/强度算子，FFT 仍走 torch.fft（库未提供）。"""
    N = fx["fft_size"]
    phase = (p + fx["aberr"]) * fx["mask"]
    zero = torch.zeros_like(phase)
    phase_pair = torch.stack((zero, phase), dim=-1)
    phasor = cop.ComplexExp.apply(phase_pair)
    amp = fx["amp_eff"]
    amp_pair = torch.stack((amp, torch.zeros_like(amp)), dim=-1)
    field_pair = cop.ComplexMul.apply(amp_pair, phasor)
    field = torch.view_as_complex(field_pair.contiguous())
    spec = torch.fft.fft2(field, s=(N, N), norm="ortho")
    spec_pair = torch.view_as_real(spec)
    if patched_intensity:
        inten = spec_pair[..., 0].square() + spec_pair[..., 1].square()
    else:
        inten = cop.ComplexAbs2.apply(spec_pair)
    loss = _roi_and_loss_from_inten(inten.reshape(-1), fx, torch.float32)
    loss = loss + _tv_loss(p, fx)
    return loss


# ---------------------------------------------------------------------------
# Timing / memory
# ---------------------------------------------------------------------------
def _stats_ms(samples: list[float]) -> dict[str, float]:
    a = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "min_ms": float(a.min()),
        "p90_ms": float(np.percentile(a, 90)),
        "n": int(a.size),
    }


def time_fn(fn: Callable[[], Any], warmup: int, iters: int, device: torch.device) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    batch_samples: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        samples = [starts[i].elapsed_time(ends[i]) for i in range(iters)]
        # back-to-back batch (amortizes event / Python replay-launch overhead)
        for _ in range(7):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                fn()
            e1.record()
            torch.cuda.synchronize()
            batch_samples.append(e0.elapsed_time(e1) / float(iters))
    else:
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1e3)
        for _ in range(7):
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            batch_samples.append((time.perf_counter() - t0) * 1e3 / float(iters))
    st = _stats_ms(samples)
    bs = _stats_ms(batch_samples)
    st["batch_mean_ms"] = bs["mean_ms"]
    st["batch_median_ms"] = bs["median_ms"]
    st["batch_min_ms"] = bs["min_ms"]
    return st


def time_autograd_fn(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    p0: torch.Tensor,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[str, Any]:
    def one() -> None:
        pl = p0.detach().clone().requires_grad_(True)
        loss = forward_fn(pl)
        loss.backward()

    for _ in range(warmup):
        one()
    batch_total: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
        evs = []
        for _ in range(iters):
            pl = p0.detach().clone().requires_grad_(True)
            e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            e0.record()
            loss = forward_fn(pl)
            e1.record()
            loss.backward()
            e2.record()
            evs.append((e0, e1, e2))
        torch.cuda.synchronize()
        fwd = [a.elapsed_time(b) for a, b, _ in evs]
        bwd = [b.elapsed_time(c) for _, b, c in evs]
        tot = [a.elapsed_time(c) for a, _, c in evs]
        for _ in range(7):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                one()
            e1.record()
            torch.cuda.synchronize()
            batch_total.append(e0.elapsed_time(e1) / float(iters))
    else:
        fwd, bwd, tot = [], [], []
        for _ in range(iters):
            pl = p0.detach().clone().requires_grad_(True)
            t0 = time.perf_counter()
            loss = forward_fn(pl)
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()
            fwd.append((t1 - t0) * 1e3)
            bwd.append((t2 - t1) * 1e3)
            tot.append((t2 - t0) * 1e3)
        for _ in range(7):
            t0 = time.perf_counter()
            for _ in range(iters):
                one()
            batch_total.append((time.perf_counter() - t0) * 1e3 / float(iters))
    tot_st = _stats_ms(tot)
    _bt = _stats_ms(batch_total)
    tot_st["batch_mean_ms"] = _bt["mean_ms"]
    tot_st["batch_median_ms"] = _bt["median_ms"]
    tot_st["batch_min_ms"] = _bt["min_ms"]
    return {"forward": _stats_ms(fwd), "backward": _stats_ms(bwd), "total": tot_st}


def measure_mem(fn: Callable[[], Any], device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"available": False}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    s0 = torch.cuda.memory_stats(device)
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device)
    s1 = torch.cuda.memory_stats(device)
    return {
        "available": True,
        "peak_delta_bytes": int(peak - base),
        "peak_allocated_bytes": int(peak),
        "alloc_count_delta": int(s1.get("allocation.all.allocated", 0) - s0.get("allocation.all.allocated", 0)),
    }


def grad_compare(g_auto: torch.Tensor, g_ref: torch.Tensor) -> dict[str, float]:
    a = g_auto.detach().to(torch.float64).reshape(-1)
    r = g_ref.detach().to(torch.float64).reshape(-1)
    diff = (a - r).abs()
    rn = float(torch.linalg.vector_norm(r).item())
    return {
        "max_abs": float(diff.max().item()) if a.numel() else 0.0,
        "rel_l2": float((torch.linalg.vector_norm(a - r) / max(rn, 1e-30)).item()),
        "rel_max": float((diff.max() / max(float(r.abs().max().item()), 1e-30)).item()),
        "cosine": float(torch.dot(a, r).item() / max(float(torch.linalg.vector_norm(a) * torch.linalg.vector_norm(r)), 1e-30)),
    }


# ---------------------------------------------------------------------------
# Operator micro-check for PytorchComplexOps
# ---------------------------------------------------------------------------
def complexops_microcheck(cop: Any, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(7)
    n = 512
    out: dict[str, Any] = {}

    def pair_from_xy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.stack((x, y), dim=-1)

    def native_mul_grads(z_re, z_im, w_re, w_im, gr, gi):
        x = z_re.detach().clone().requires_grad_(True)
        y = z_im.detach().clone().requires_grad_(True)
        zc = torch.complex(x, y)
        wc = torch.complex(w_re, w_im)
        outc = zc * wc
        loss = (outc.real * gr + outc.imag * gi).sum()
        loss.backward()
        return pair_from_xy(x.grad, y.grad)

    z_re = torch.randn(n, device=device)
    z_im = torch.randn(n, device=device)
    w_re = torch.randn(n, device=device)
    w_im = torch.randn(n, device=device)
    gr = torch.randn(n, device=device)
    gi = torch.randn(n, device=device)
    ref_mul = native_mul_grads(z_re, z_im, w_re, w_im, gr, gi)
    z = pair_from_xy(z_re, z_im).clone().requires_grad_(True)
    w = pair_from_xy(w_re, w_im)
    out_mul = cop.ComplexMul.apply(z, w)
    ((out_mul[..., 0] * gr + out_mul[..., 1] * gi).sum()).backward()
    out["ComplexMul"] = grad_compare(z.grad, ref_mul)

    # ComplexExp: holomorphic f=exp(z), compare against torch.complex exp
    x = z_re.clone().requires_grad_(True)
    y = z_im.clone().requires_grad_(True)
    zc = torch.complex(x, y)
    outc = torch.exp(zc)
    ((outc.real * gr + outc.imag * gi).sum()).backward()
    ref_exp = pair_from_xy(x.grad, y.grad)
    z2 = pair_from_xy(z_re, z_im).clone().requires_grad_(True)
    out_exp = cop.ComplexExp.apply(z2)
    ((out_exp[..., 0] * gr + out_exp[..., 1] * gi).sum()).backward()
    out["ComplexExp"] = grad_compare(z2.grad, ref_exp)

    # ComplexAbs: real output, loss=sum(out*g)
    x = z_re.clone().requires_grad_(True)
    y = z_im.clone().requires_grad_(True)
    zc = torch.complex(x, y)
    loss_abs = (torch.abs(zc) * gr).sum()
    loss_abs.backward()
    ref_abs = pair_from_xy(x.grad, y.grad)
    z3 = pair_from_xy(z_re, z_im).clone().requires_grad_(True)
    out_abs = cop.ComplexAbs.apply(z3)
    (out_abs * gr).sum().backward()
    out["ComplexAbs"] = grad_compare(z3.grad, ref_abs)

    # ComplexAbs2: real output, loss=sum(out*g)
    x = z_re.clone().requires_grad_(True)
    y = z_im.clone().requires_grad_(True)
    zc = torch.complex(x, y)
    loss_abs2 = ((zc.real.square() + zc.imag.square()) * gr).sum()
    loss_abs2.backward()
    ref_abs2 = pair_from_xy(x.grad, y.grad)
    z4 = pair_from_xy(z_re, z_im).clone().requires_grad_(True)
    out_abs2 = cop.ComplexAbs2.apply(z4)
    (out_abs2 * gr).sum().backward()
    out["ComplexAbs2"] = grad_compare(z4.grad, ref_abs2)

    # torch.complex convention sanity: grad of |z|^2 vs 2*z
    out["torch_complex_grad_note"] = {
        "abs2_grad_ratio_vs_library_expected": 2.0,
    }
    return out


# ---------------------------------------------------------------------------
# CUDA Graph capture
# ---------------------------------------------------------------------------
def torchoptics_probe(device: torch.device, warmup: int, iters: int, size: int = 512) -> dict[str, Any]:
    """torchoptics 可行性/最小实测：它只是 torch.fft + complex autograd 的封装。"""
    try:
        import torchoptics  # type: ignore

        old_dtype = torchoptics.get_default_dtype()
        torchoptics.set_default_dtype(torch.float32)
        try:
            def one() -> None:
                x = torch.randn(size, size, dtype=torch.complex64, device=device, requires_grad=True)
                sp = torch.tensor([0.1, 0.1], dtype=torch.float32, device=device)
                wl = torch.tensor(0.5, dtype=torch.float32, device=device)
                off = torch.zeros(2, dtype=torch.float32, device=device)
                field = torchoptics.Field(x, wavelength=wl, z=0, spacing=sp, offset=off)
                out = field.propagate_to_z(1.0, propagation_method="ASM", asm_pad=(0, 0))
                loss = out.data.abs().square().sum()
                loss.backward()

            timing = time_autograd_fn(
                lambda x: (
                    lambda sp, wl, off: (
                        torchoptics.Field(x, wavelength=wl, z=0, spacing=sp, offset=off)
                        .propagate_to_z(1.0, propagation_method="ASM", asm_pad=(0, 0))
                        .data.abs()
                        .square()
                        .sum()
                    )
                )(
                    torch.tensor([0.1, 0.1], dtype=torch.float32, device=device),
                    torch.tensor(0.5, dtype=torch.float32, device=device),
                    torch.zeros(2, dtype=torch.float32, device=device),
                ),
                torch.randn(size, size, dtype=torch.complex64, device=device),
                warmup,
                iters,
                device,
            )
            for _ in range(warmup):
                one()
            if device.type == "cuda":
                torch.cuda.synchronize()
            return {
                "ran": True,
                "version": getattr(torchoptics, "__version__", "unknown"),
                "shape": [size, size],
                "timing_total": timing["total"],
                "note": "ASM propagation via torch.fft; pure wrapper over complex autograd",
            }
        finally:
            torchoptics.set_default_dtype(old_dtype)
    except Exception as exc:  # noqa: BLE001
        return {"ran": False, "error_type": type(exc).__name__, "error": str(exc)[:400]}


def try_capture_autograd(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    p0: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    if device.type != "cuda":
        return {"captured": False, "reason": "not cuda"}
    try:
        # eager reference gradient for the same input
        pl_ref = p0.detach().clone().requires_grad_(True)
        loss_ref = forward_fn(pl_ref)
        loss_ref.backward()
        torch.cuda.synchronize()
        g_ref = pl_ref.grad.detach().clone()

        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(side):
            for _ in range(3):
                pl = p0.detach().clone().requires_grad_(True)
                loss = forward_fn(pl)
                loss.backward()
        torch.cuda.current_stream(device=device).wait_stream(side)
        torch.cuda.synchronize()

        pl = p0.detach().clone().requires_grad_(True)
        pl.grad = torch.zeros_like(pl)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pl.grad.zero_()
            loss = forward_fn(pl)
            loss.backward()

        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()

        graph_replay_check = grad_compare(pl.grad, g_ref)
        evs = []
        for _ in range(iters):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            graph.replay()
            e1.record()
            evs.append((e0, e1))
        torch.cuda.synchronize()
        samples = [a.elapsed_time(b) for a, b in evs]
        batch_samples = []
        for _ in range(7):
            be0, be1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            be0.record()
            for _ in range(iters):
                graph.replay()
            be1.record()
            torch.cuda.synchronize()
            batch_samples.append(be0.elapsed_time(be1) / float(iters))
        st = _stats_ms(samples)
        bs = _stats_ms(batch_samples)
        st["batch_mean_ms"] = bs["mean_ms"]
        st["batch_median_ms"] = bs["median_ms"]
        st["batch_min_ms"] = bs["min_ms"]
        mem = measure_mem(lambda: graph.replay(), device)
        return {
            "captured": True,
            "replay": st,
            "memory": mem,
            "grad_replay": graph_replay_check,
        }
    except Exception as exc:  # noqa: BLE001
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        return {
            "captured": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
            "trace_tail": traceback.format_exc().splitlines()[-3:],
        }


def try_capture_analytic_graph(
    fx: dict[str, Any], device: torch.device, warmup: int, iters: int, steps: int
) -> dict[str, Any]:
    if device.type != "cuda":
        return {"captured": False, "reason": "not cuda"}
    try:
        shaper: OffAxisPhysicalShaper = fx["shaper"]
        plan = shaper._get_or_capture_cuda_graph(steps=steps, beta1=fx["beta1"], beta2=fx["beta2"])
        for _ in range(warmup):
            plan.graph.replay()
        torch.cuda.synchronize()
        evs = []
        for _ in range(iters):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            plan.graph.replay()
            e1.record()
            evs.append((e0, e1))
        torch.cuda.synchronize()
        samples = [a.elapsed_time(b) for a, b in evs]
        batch_samples = []
        for _ in range(7):
            be0, be1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            be0.record()
            for _ in range(iters):
                plan.graph.replay()
            be1.record()
            torch.cuda.synchronize()
            batch_samples.append(be0.elapsed_time(be1) / float(iters))
        st = _stats_ms(samples)
        bs = _stats_ms(batch_samples)
        st["batch_mean_ms"] = bs["mean_ms"]
        st["batch_median_ms"] = bs["median_ms"]
        st["batch_min_ms"] = bs["min_ms"]
        st["steps_per_replay"] = steps
        st["per_step_ms"] = st["median_ms"] / float(steps)
        st["batch_per_step_ms"] = bs["mean_ms"] / float(steps)
        mem = measure_mem(lambda: plan.graph.replay(), device)
        return {"captured": True, "replay": st, "memory": mem}
    except Exception as exc:  # noqa: BLE001
        return {
            "captured": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
            "trace_tail": traceback.format_exc().splitlines()[-3:],
        }


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------
def load_complexops(path: Path) -> Any:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import pytorch_complex_ops as cop  # type: ignore

    return cop


def run_size(fx: dict[str, Any], args: argparse.Namespace, cop: Any) -> dict[str, Any]:
    device: torch.device = fx["device"]
    p0 = fx["p0"]
    out: dict[str, Any] = {
        "size": fx["size"],
        "ctrl_grid": fx["ctrl_grid"],
        "fft_size": fx["fft_size"],
        "eval_h": fx["eval_h"],
        "eval_w": fx["eval_w"],
        "device": str(device),
    }

    # reference analytic gradient/loss
    loss_ref, grad_ref = analytic_forward_backward(fx, p0)
    out["analytic_ref"] = {"loss": float(loss_ref.item())}

    # ---- analytic eager fwd+bwd (no Adam) ----
    mem = measure_mem(lambda: analytic_forward_backward(fx, p0), device)
    out["analytic_eager"] = {
        "timing": time_fn(lambda: analytic_forward_backward(fx, p0), args.warmup, args.iters, device),
        "memory": mem,
    }

    # ---- existing wirtinger_adam_step_inplace ----
    def analytic_step() -> None:
        wirtinger_adam_step_inplace(
            p=fx["p_work"],
            m=fx["m"],
            v=fx["v"],
            amp_t=fx["amp_t"],
            supp_f=fx["supp_f"],
            c128_f=fx["c128_f"],
            c128_cnt=fx["c128_cnt"],
            aberr=fx["aberr"],
            amp_eff=fx["amp_eff"],
            mask=fx["mask"],
            mask_dx=fx["mask_dx"],
            mask_dy=fx["mask_dy"],
            fft_idx=fx["fft_idx"],
            psf_kernel=fx["psf_kernel"],
            psf_pad=fx["psf_pad"],
            fft_size=fx["fft_size"],
            ctrl_grid=fx["ctrl_grid"],
            eval_h=fx["eval_h"],
            eval_w=fx["eval_w"],
            inv_n_roi=fx["inv_n_roi"],
            inv_n_dx=fx["inv_n_dx"],
            inv_n_dy=fx["inv_n_dy"],
            d_inten=fx["d_inten"],
            d_tv=fx["d_tv"],
            lr_scalar=fx["lr"],
            step_i=1,
            beta1=fx["beta1"],
            beta2=fx["beta2"],
        )

    mem = measure_mem(analytic_step, device)
    out["analytic_step_eager"] = {
        "timing": time_fn(analytic_step, args.warmup, args.iters, device),
        "memory": mem,
    }

    # ---- analytic CUDA Graph ----
    out["analytic_graph_1step"] = try_capture_analytic_graph(fx, device, args.warmup, args.iters, 1)
    out["analytic_graph_20step"] = try_capture_analytic_graph(fx, device, args.warmup, args.iters, 20)

    # ---- autograd variants ----
    auto_specs: list[tuple[str, Callable[[torch.Tensor], torch.Tensor], bool]] = [
        (
            "native_complex64",
            lambda p: autograd_loss(fx, p, dtype=torch.complex64),
            False,
        ),
        (
            "native_complex128",
            lambda p: autograd_loss(fx, p, dtype=torch.complex128),
            False,
        ),
        (
            "realimag_explicit",
            lambda p: autograd_loss(fx, p, dtype=torch.complex64, realimag_explicit=True),
            False,
        ),
    ]
    if cop is not None:
        auto_specs.append(
            (
                "complexops_asis",
                lambda p: complexops_loss(fx, p, cop, patched_intensity=False),
                False,
            )
        )
        auto_specs.append(
            (
                "complexops_patched",
                lambda p: complexops_loss(fx, p, cop, patched_intensity=True),
                True,
            )
        )

    for name, fn, capture in auto_specs:
        entry: dict[str, Any] = {}
        # numerical check
        try:
            pl = p0.detach().clone().requires_grad_(True)
            loss = fn(pl)
            loss.backward()
            entry["loss"] = float(loss.detach().item())
            entry["loss_abs_diff_vs_analytic"] = float(abs(float(loss.detach().item()) - out["analytic_ref"]["loss"]))
            entry["grad"] = grad_compare(pl.grad, grad_ref)
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["timing"] = time_autograd_fn(fn, p0, args.warmup, args.iters, device)
        entry["memory"] = measure_mem(
            lambda fn=fn: (
                lambda pl: (fn(pl).backward())
            )(p0.detach().clone().requires_grad_(True))
            ,
            device,
        )
        entry["cuda_graph"] = try_capture_autograd(fn, p0, device, max(1, args.warmup // 2), args.iters)
        out[name] = entry

    # ---- rel speeds ----
    base = out["analytic_step_eager"]["timing"]["median_ms"]
    for key in ["analytic_eager", "analytic_step_eager"]:
        out[key]["speedup_vs_step"] = base / out[key]["timing"]["median_ms"]
    if out.get("analytic_graph_1step", {}).get("captured"):
        ms = out["analytic_graph_1step"]["replay"]["median_ms"]
        out["analytic_graph_1step"]["speedup_vs_step"] = base / ms
    for name in [k for k, _, _ in auto_specs]:
        t = out.get(name, {}).get("timing", {}).get("total", {}).get("median_ms")
        if t is not None:
            out[name]["speedup_vs_step"] = base / t
        grapht = out.get(name, {}).get("cuda_graph", {})
        if grapht.get("captured"):
            grapht["speedup_vs_step"] = base / grapht["replay"]["median_ms"]

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["selfcheck", "bench"], default="selfcheck")
    parser.add_argument("--sizes", default=None, help="逗号分隔: small,medium,large")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--complexops-path", type=Path, default=DEFAULT_COMPLEXOPS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "selfcheck":
        sizes = args.sizes.split(",") if args.sizes else ["small"]
        args.warmup = 2 if args.warmup is None else args.warmup
        args.iters = 5 if args.iters is None else args.iters
    else:
        sizes = args.sizes.split(",") if args.sizes else ["small", "medium", "large"]
        args.warmup = 8 if args.warmup is None else args.warmup
        args.iters = 30 if args.iters is None else args.iters

    out_path = args.out or (DATA_DIR / f"results_{args.mode}.json")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        # GPU clock ramp warmup so the first measured implementation is not penalized
        w = torch.randn(2048, 2048, device=device, dtype=torch.float32)
        for _ in range(20):
            _ = w @ w
        torch.cuda.synchronize()
        del w

    report: dict[str, Any] = {
        "mode": args.mode,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "device": str(device),
        "warmup": args.warmup,
        "iters": args.iters,
        "libs": {},
        "sizes": {},
    }

    cop = None
    try:
        cop = load_complexops(args.complexops_path)
        report["libs"]["pytorch_complex_ops"] = {
            "imported": True,
            "path": str(args.complexops_path),
            "operator_microcheck": complexops_microcheck(cop, device),
        }
    except Exception as exc:  # noqa: BLE001
        report["libs"]["pytorch_complex_ops"] = {
            "imported": False,
            "path": str(args.complexops_path),
            "error": f"{type(exc).__name__}: {exc}",
        }

    # optional torchoptics import feasibility
    torchoptics_path = DATA_DIR / "torchoptics_libs"
    try:
        if torchoptics_path.exists():
            if str(torchoptics_path) not in sys.path:
                sys.path.insert(0, str(torchoptics_path))
        import torchoptics  # type: ignore

        report["libs"]["torchoptics"] = {
            "imported": True,
            "version": getattr(torchoptics, "__version__", "unknown"),
        }
    except Exception as exc:  # noqa: BLE001
        report["libs"]["torchoptics"] = {
            "imported": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    if report["libs"].get("torchoptics", {}).get("imported"):
        report["libs"]["torchoptics"]["probe"] = torchoptics_probe(
            device, max(1, args.warmup // 2), max(3, args.iters // 2)
        )

    for size in sizes:
        print(f"[bench] running size={size} ...", flush=True)
        fx = make_fixture(size, device)
        report["sizes"][size] = run_size(fx, args, cop)
        del fx
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench] wrote {out_path}")

    # compact stdout summary
    for size, res in report["sizes"].items():
        base = res["analytic_step_eager"]["timing"]["median_ms"]
        print(f"size={size} api_step_median_ms={base:.4f}")
        for k, v in res.items():
            if isinstance(v, dict) and "timing" in v:
                timing = v["timing"]
                t = timing["total"]["median_ms"] if "total" in timing else timing["median_ms"]
                g = v.get("grad", {})
                print(
                    f"  {k:20s} total={t:.4f} ms speedup={base / t:.2f}x "
                    f"rel_l2={g.get('rel_l2', float('nan')):.3e} loss_diff={v.get('loss_abs_diff_vs_analytic', float('nan')):.3e}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
