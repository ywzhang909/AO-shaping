"""离线训练用的控制网格栅格化与样本装配（2026-12-14）。

控制网格与相机软件窗分辨率不同（等距 240 vs 等距 192，跨度分别为面板与
800 CCD px），因此目标掩膜、观测帧都需要一次显式重采样。这里只做面积平均
（可逆、无插值振铃），并把重采样口径写进报告，避免网络吃到未声明的尺度差。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from target_phase_net_20261214 import core


def resample(image: np.ndarray | torch.Tensor, size: int) -> torch.Tensor:
    """面积重采样到 ``size×size``（输入 ``(h, w)`` 或带通道 ``(c, h, w)``）。"""
    t = image if isinstance(image, torch.Tensor) else torch.as_tensor(np.asarray(image, dtype=np.float32))
    squeeze = t.ndim == 2
    if squeeze:
        t = t[None, None]
    elif t.ndim == 3:
        t = t[None]
    out = F.adaptive_avg_pool2d(t.float(), int(size))
    return out[0, 0] if squeeze else out[0]


@dataclass(frozen=True)
class Batch:
    """一次训练/评估用的条件通道与目标栅格。"""

    target_control: torch.Tensor      # (g, g) 目标掩膜（控制网格）
    target_camera: torch.Tensor       # (G, G) 目标掩膜（相机软件窗）
    nuisance_vector: torch.Tensor     # (nuisance_dim,) 归一化 nuisance
    probe_phasor: torch.Tensor        # (2, g, g) 探测相位 (cos, sin)
    observation: torch.Tensor         # (1, g, g) 归一化观测帧
    nuisance: core.Nuisance = None    # type: ignore[assignment]


def observation_pool(forward, params, *, grid: int, count: int, exposure_ms: float,
                     seed: int, noise_counts: float = 0.0) -> list[tuple[core.Nuisance, np.ndarray, np.ndarray]]:
    """预生成 ``count`` 对观测（探测相位下的一帧）。

    观测与目标无关（只取决于探测相位与 nuisance），因此训练时无需每步重算前向，
    直接从池里抽一组即可；这样每步只付一次带梯度的前向。
    """
    rng = np.random.default_rng(seed)
    out: list[tuple[core.Nuisance, np.ndarray, np.ndarray]] = []
    for _ in range(int(count)):
        nu = core.sample_nuisance(rng, exposure_ms=exposure_ms)
        frame, probe = core.observe(forward, nu, params=params, grid=grid,
                                    noise_counts=noise_counts, rng=rng)
        out.append((nu, frame, probe))
    return out


def condition_stack(batch: Batch) -> torch.Tensor:
    """把条件拼成 ``(in_channels, g, g)``：目标 + nuisance 广播 + 探测相位 + 观测。"""
    g = batch.target_control.shape[-1]
    nu = batch.nuisance_vector[:, None, None].expand(-1, g, g)
    return torch.cat([batch.target_control[None], nu, batch.probe_phasor,
                      batch.observation], dim=0)


def build_batch(shape: str, nu: core.Nuisance, *, grid: int, camera_grid: int,
                centre: tuple[float, float], side: float,
                probe: np.ndarray | None = None,
                observation: np.ndarray | None = None,
                noise_counts: float = 0.0, rng: np.random.Generator | None = None,
                forward=None, params=None) -> Batch:
    """装配一个样本：目标双栅格 + nuisance + 观测对（观测可预生成后传入）。"""
    xy = core.camera_window(centre=centre, grid=camera_grid)
    target_cam = torch.as_tensor(core.make_target(xy, shape, centre=centre, side=side))
    target_ctl = resample(target_cam, grid)
    probe_np = core.probe_phase(grid).detach().cpu().numpy() if probe is None else np.asarray(probe)
    probe_t = torch.as_tensor(np.asarray(probe_np, dtype=np.float32))
    phasor = torch.stack([torch.cos(probe_t), torch.sin(probe_t)])
    if observation is None:
        if forward is None or params is None:
            params = core.load_base_parameters()
            forward = core.build_forward(params, xy)
        frame, _ = core.observe(forward, nu, params=params, grid=grid,
                                noise_counts=noise_counts, rng=rng)
        observation = frame
    obs = resample(np.asarray(observation, dtype=np.float32), grid)
    if obs.ndim == 2:
        obs = obs[None]
    scale = float(obs.max()) if float(obs.max()) > 0 else 1.0
    obs = torch.clamp(obs / scale, 0.0, 1.0)
    return Batch(target_control=target_ctl, target_camera=target_cam,
                 nuisance_vector=torch.as_tensor(nu.to_vector()),
                 probe_phasor=phasor, observation=obs, nuisance=nu)
