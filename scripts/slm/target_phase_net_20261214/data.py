"""离线训练/一次预测用的控制网格栅格化与样本装配（2026-12-14；2026-12-28 更新）。

控制网格与相机软件窗分辨率不同（等距 240 vs 等距 192，跨度分别为面板与
800 CCD px），因此目标掩膜、观测帧都需要一次显式重采样。这里只做面积平均
（可逆、无插值振铃），并把重采样口径写进报告，避免网络吃到未声明的尺度差。

条件通道口径（13 通道，与 ``model.IN_CHANNELS`` 对齐）：

* 通道 0：目标掩膜（控制网格）；
* 通道 1–9：nuisance 归一化向量（空间广播）；
* 通道 10–11：**当前 SLM 相位盘**的 cos / sin 编码；
* 通道 12：该相位盘下相机的远场帧（面积重采样后按帧峰值归一化到 [0, 1]）。

旧版把 10–11 记作"探测相位"相量、12 记作"探测相位下的帧"。两者本来就描述
同一台架状态（同一个相位盘与它产生的像），本文件把命名与默认口径统一为
"当前 SLM 相位盘 + 它产生的远场帧"；``probe=`` 关键字仍作为旧调用方的别名
保留（旧代码传入的探测相位就是当时加载在 SLM 上的相位盘）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from target_phase_net_20261214 import core

#: 13 个条件通道的名称与顺序（第 1–9 位为 nuisance 向量逐元素广播）。
CHANNEL_ORDER: tuple[str, ...] = (
    "target_mask",
    *(f"nuisance_{i}" for i in range(9)),
    "current_phase_cos",
    "current_phase_sin",
    "far_field_frame",
)


def _to_numpy(value: np.ndarray | torch.Tensor) -> np.ndarray:
    """张量/数组统一成 CPU float32 numpy（避免对 CUDA 张量调 ``np.asarray``）。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(np.float32)
    return np.asarray(value, dtype=np.float32)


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


def phase_phasor(phase: np.ndarray | torch.Tensor) -> torch.Tensor:
    """相位盘 → ``(2, g, g)`` 的 (cos, sin) 相量编码。"""
    p = torch.as_tensor(_to_numpy(phase))
    return torch.stack([torch.cos(p), torch.sin(p)])


def render_current_phase(forward, phase: np.ndarray | torch.Tensor, nu: core.Nuisance, *,
                         params, grid: int, noise_counts: float = 0.0,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """给定**当前相位盘**渲染其远场帧（与 ``core.observe`` 的区别：不固定探测相位）。"""
    p = torch.as_tensor(_to_numpy(phase), device=getattr(forward, "device", None))
    if p.ndim != 2 or tuple(p.shape) != (int(grid), int(grid)):
        raise ValueError(f"当前相位盘形状必须为 ({grid}, {grid})，收到 {tuple(p.shape)}")
    with torch.no_grad():
        frame = core.render(forward, p, nu, params=params, grid=grid)
    frame_np = frame.detach().cpu().numpy().astype(np.float64)
    if noise_counts > 0:
        gen = rng or np.random.default_rng(0)
        frame_np = np.clip(frame_np + gen.normal(0.0, noise_counts, frame_np.shape), 0.0, None)
    return frame_np.astype(np.float32)


@dataclass(frozen=True)
class Batch:
    """一次训练/评估/一次预测用的条件通道与目标栅格。"""

    target_control: torch.Tensor      # (g, g) 目标掩膜（控制网格）
    target_camera: torch.Tensor       # (G, G) 目标掩膜（相机软件窗）
    nuisance_vector: torch.Tensor     # (nuisance_dim,) 归一化 nuisance
    current_phasor: torch.Tensor      # (2, g, g) 当前 SLM 相位盘 (cos, sin)
    observation: torch.Tensor         # (1, g, g) 该相位盘下远场帧（归一化）
    nuisance: core.Nuisance = None    # type: ignore[assignment]


def observation_pool(forward, params, *, grid: int, count: int, exposure_ms: float,
                     seed: int, noise_counts: float = 0.0) -> list[tuple[core.Nuisance, np.ndarray, np.ndarray]]:
    """预生成 ``count`` 对观测（固定探测相位这一"当前相位盘"下的一帧）。

    观测与目标无关（只取决于相位盘与 nuisance），因此训练时无需每步重算前向，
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
    """把条件拼成 ``(in_channels, g, g)``：目标 + nuisance 广播 + 当前相位相量 + 观测。"""
    g = batch.target_control.shape[-1]
    nu = batch.nuisance_vector[:, None, None].expand(-1, g, g)
    return torch.cat([batch.target_control[None], nu, batch.current_phasor,
                      batch.observation], dim=0)


def batch_from_target(target_cam: np.ndarray | torch.Tensor, nu: core.Nuisance, *,
                      grid: int, current_phase: np.ndarray | torch.Tensor | None = None,
                      observation: np.ndarray | torch.Tensor | None = None,
                      noise_counts: float = 0.0, rng: np.random.Generator | None = None,
                      forward=None, params=None) -> Batch:
    """由相机窗目标掩膜装配一个样本。

    ``current_phase`` 缺省为零相位盘（SLM 未加载相位时的平盘）；``observation``
    缺省按该当前相位盘渲染（虚拟台架，不涉及设备）。
    """
    target_t = torch.as_tensor(_to_numpy(target_cam))
    target_ctl = resample(target_t, grid)
    if current_phase is None:
        phase_t = torch.zeros(int(grid), int(grid))
    else:
        phase_t = torch.as_tensor(_to_numpy(current_phase))
    phasor = phase_phasor(phase_t)
    if observation is None:
        if forward is None or params is None:
            params = core.load_base_parameters()
            forward = core.build_forward(
                params, core.camera_window(grid=int(target_t.shape[-1])))
        observation = render_current_phase(forward, phase_t, nu, params=params, grid=grid,
                                           noise_counts=noise_counts, rng=rng)
    obs = resample(_to_numpy(observation), grid)
    if obs.ndim == 2:
        obs = obs[None]
    scale = float(obs.max()) if float(obs.max()) > 0 else 1.0
    obs = torch.clamp(obs / scale, 0.0, 1.0)
    return Batch(target_control=target_ctl, target_camera=target_t,
                 nuisance_vector=torch.as_tensor(nu.to_vector()),
                 current_phasor=phasor, observation=obs, nuisance=nu)


def build_batch(shape: str, nu: core.Nuisance, *, grid: int, camera_grid: int,
                centre: tuple[float, float], side: float,
                current_phase: np.ndarray | torch.Tensor | None = None,
                probe: np.ndarray | torch.Tensor | None = None,
                observation: np.ndarray | torch.Tensor | None = None,
                noise_counts: float = 0.0, rng: np.random.Generator | None = None,
                forward=None, params=None,
                target_camera: np.ndarray | torch.Tensor | None = None) -> Batch:
    """装配一个样本：目标双栅格 + nuisance + 当前相位盘相量 + 其远场帧。

    ``probe=`` 为旧调用方别名（等价于 ``current_phase=probe``）；两者都缺省时
    当前相位盘取零相位（平盘）。``target_camera`` 可传入已栅格化的目标掩膜
    （用于仓库标准形状表之外的留出家族，如六边形）。
    """
    if current_phase is None and probe is not None:
        current_phase = probe
    if target_camera is None:
        xy = core.camera_window(centre=centre, grid=camera_grid)
        target_camera = torch.as_tensor(core.make_target(xy, shape, centre=centre, side=side))
    return batch_from_target(target_camera, nu, grid=grid, current_phase=current_phase,
                             observation=observation, noise_counts=noise_counts, rng=rng,
                             forward=forward, params=params)
