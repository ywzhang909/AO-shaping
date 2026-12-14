"""CITL 式 nuisance 在线标定：只用一对观测（探测相位 + 该相位下的 CCD 帧）。

现场可测的量只有这一对；把强度侧增益/台基/零级斑/PSF 宽度与一个低阶离焦当作
 nuisance，用梯度下降拟合，使虚拟台架在该探测相位下复现实测帧。拟合结果再交给
相位反演/网络做条件——这就是"用少量实测适配物理光路误差"的可执行形式。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from target_phase_net_20261214 import core

#: 拟合的原始变量（无约束，映射到物理量后交给 :class:`core.Nuisance`）。
FIT_FIELDS = ("log_gain", "pedestal", "zero_amp", "zero_dx", "zero_dy",
              "log_zero_sigma", "log_psf_sigma", "defocus_rad")

BOUNDS = {
    "log_gain": (-1.5, 1.5),
    "pedestal": (0.0, 200.0),
    "zero_amp": (0.0, 8000.0),
    "zero_dx": (-40.0, 40.0),
    "zero_dy": (-40.0, 40.0),
    "log_zero_sigma": (np.log(1.0), np.log(20.0)),
    "log_psf_sigma": (np.log(0.4), np.log(4.0)),
    "defocus_rad": (-1.5, 1.5),
}


def initial_nuisance(exposure_ms: float) -> core.Nuisance:
    """未标定的起点：增益 1、无台基、零级斑按窗口经验幅度、PSF 1.6 采样。"""
    return core.Nuisance(exposure_ms=float(exposure_ms), relative_gain=1.0, pedestal=4.6,
                         zero_amp=1200.0, zero_xy_offset=(0.0, 0.0),
                         zero_sigma_samples=5.0, psf_sigma_samples=1.6, defocus_rad=0.0)


def _to_nuisance(raw: torch.Tensor, exposure_ms: float) -> core.Nuisance:
    v = raw.detach().cpu().numpy()
    return core.Nuisance(
        exposure_ms=float(exposure_ms),
        relative_gain=float(np.exp(v[0])),
        pedestal=float(max(v[1], 0.0)),
        zero_amp=float(max(v[2], 0.0)),
        zero_xy_offset=(float(v[3]), float(v[4])),
        zero_sigma_samples=float(np.exp(v[5])),
        psf_sigma_samples=float(np.exp(v[6])),
        defocus_rad=float(v[7]),
    )


def _render_fit(forward, probe_t: torch.Tensor, raw: torch.Tensor, *, params,
                grid: int, exposure_ms: float, device: str) -> torch.Tensor:
    """可微虚拟台架：与 :func:`core.render` 同一公式，但 fitted 变量保持梯度。

    ``core.render`` 对 nuisance 标量调 ``float()``（对 0 维张量会断开梯度），
    故拟合循环必须直接构造。exposure_ms 固定（不在 FIT_FIELDS），视为已知量。
    """
    gain = torch.exp(raw[0])
    ped = torch.clamp(raw[1], min=0.0)
    za = torch.clamp(raw[2], min=0.0)
    zdx, zdy = raw[3], raw[4]
    zs = torch.clamp(torch.exp(raw[5]), min=1e-2)
    psf = torch.clamp(torch.exp(raw[6]), min=0.0)

    # 低阶离焦（复制 core.defocus_command，保持 amount 可微）。
    r = np.linspace(-1.0, 1.0, grid, dtype=np.float32)
    rr, cc = np.meshgrid(r, r)
    z4 = torch.as_tensor((2.0 * (rr ** 2 + cc ** 2) - 1.0).astype(np.float32), device=device)
    focus = z4 * raw[7]

    out = forward.predict(probe_t, focus_phase=focus, exposure_ms=float(exposure_ms))[0]
    bg = float(params.background)
    bias = float(getattr(params, "bias_counts", 0.0)) / max(float(exposure_ms), 1e-6)
    img = (out - bg - bias) * gain + bg + bias + ped

    if za.abs() > 0:
        xy = np.asarray(forward.camera_xy)
        step = float(xy[0, 1, 0] - xy[0, 0, 0])
        cx = (core.ZERO_ORDER_CENTRE_XY[0] + zdx - xy[0, 0, 0]) / step
        cy = (core.ZERO_ORDER_CENTRE_XY[1] + zdy - xy[0, 0, 1]) / step
        gy = torch.arange(img.shape[0], dtype=img.dtype, device=device) - cy
        gx = torch.arange(img.shape[1], dtype=img.dtype, device=device) - cx
        img = img + za * torch.exp(-0.5 * (gy[:, None] ** 2 + gx[None, :] ** 2) / (zs * zs))

    if float(psf) > 1e-3:
        rr_ = int(np.ceil(3.0 * float(psf)))
        g = torch.arange(-rr_, rr_ + 1, dtype=img.dtype, device=device)
        k = torch.exp(-0.5 * (g / psf) ** 2)
        k = (k / k.sum())[None, None, None, :]
        x = img[None, None]
        x = torch.nn.functional.pad(x, (rr_, rr_, 0, 0), mode="replicate")
        x = torch.nn.functional.conv2d(x, k)
        x = torch.nn.functional.pad(x, (0, 0, rr_, rr_), mode="replicate")
        x = torch.nn.functional.conv2d(x, k.transpose(-1, -2))
        img = x[0, 0]

    return torch.clamp(img, min=0.0)


def fit_nuisance(observation: np.ndarray, probe: np.ndarray, *, forward, params,
                 grid: int, exposure_ms: float, steps: int = 400, lr: float = 0.05,
                 init: core.Nuisance | None = None,
                 device: str = "cuda") -> dict:
    """拟合 nuisance；返回 ``{"nuisance", "loss_start", "loss_end", "history"}``。"""
    init = init or initial_nuisance(exposure_ms)
    start = np.array([np.log(init.relative_gain), init.pedestal, init.zero_amp,
                      init.zero_xy_offset[0], init.zero_xy_offset[1],
                      np.log(init.zero_sigma_samples), np.log(init.psf_sigma_samples),
                      init.defocus_rad], dtype=np.float32)
    raw = torch.tensor(start, device=device, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    probe_t = torch.as_tensor(np.asarray(probe, dtype=np.float32), device=device)
    measured = torch.as_tensor(np.asarray(observation, dtype=np.float32), device=device)
    measured = measured / measured.max().clamp_min(1e-6)

    history: list[float] = []
    for step in range(int(steps) + 1):
        nu = _to_nuisance(raw, exposure_ms)
        image = _render_fit(forward, probe_t, raw, params=params, grid=grid,
                            exposure_ms=exposure_ms, device=device)
        pred = image / image.max().clamp_min(1e-6)
        loss = (pred - measured).abs().mean()
        if step == 0:
            history.append(float(loss.detach()))
        if step == int(steps):
            history.append(float(loss.detach()))
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for i, name in enumerate(FIT_FIELDS):
                lo, hi = BOUNDS[name]
                raw[i].clamp_(float(lo), float(hi))
        if step % max(1, int(steps) // 8) == 0:
            history.append(float(loss.detach()))
    return {"nuisance": _to_nuisance(raw, exposure_ms),
            "loss_start": history[0], "loss_end": history[-1], "history": history,
            "raw": raw.detach().cpu().numpy().tolist()}


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CITL nuisance 标定自检（虚拟台架）")
    p.add_argument("--exposure-ms", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--grid", type=int, default=240)
    p.add_argument("--camera-grid", type=int, default=192)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--out", type=str, default="data/debug/target_phase_net_20261214/calib.json")
    a = p.parse_args(argv)

    params = core.load_base_parameters()
    xy = core.camera_window(grid=a.camera_grid)
    forward = core.build_forward(params, xy, device="cuda")
    rng = np.random.default_rng(a.seed)
    truth = core.sample_nuisance(rng, exposure_ms=a.exposure_ms)
    frame, probe = core.observe(forward, truth, params=params, grid=a.grid,
                                noise_counts=3.0, rng=rng)
    fit = fit_nuisance(frame, probe, forward=forward, params=params, grid=a.grid,
                       exposure_ms=a.exposure_ms, steps=a.steps)
    record = {"truth": truth.__dict__, "fitted": fit["nuisance"].__dict__,
              "loss_start": fit["loss_start"], "loss_end": fit["loss_end"],
              "exposure_ms": a.exposure_ms, "steps": a.steps}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
