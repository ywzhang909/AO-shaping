"""条件相位生成器：目标 + nuisance + 观测对 → 控制网格相位（2026-12-14）。

网络主体复用仓库既有 ``ml.shaping.models.PhasorUNet``（相量输出，避免 2π 分支
处的梯度断裂），只把输入通道换成"观测条件"：目标掩膜、nuisance 向量、探测相位
相量、观测帧。输出经 ``atan2`` 变成弧度相位，直接交给冻结前向。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ml.shaping.models import unit_phasor

__all__ = ["PhaseGenerator", "build_generator"]

#: 条件通道数：目标 1 + nuisance 9 + 探测相量 2 + 观测帧 1。
IN_CHANNELS = 13


class PhaseGenerator(nn.Module):
    """``(in_channels, g, g)`` 条件 → ``(g, g)`` 弧度相位。"""

    def __init__(self, grid: int = 240, features: tuple[int, ...] = (32, 64, 128),
                 in_channels: int = IN_CHANNELS) -> None:
        super().__init__()
        from ml.shaping.models import PhasorUNet

        self.body = PhasorUNet(in_channels=in_channels, features=list(features), grid=grid)
        self.grid = int(grid)
        # 物理先验载波（固定、不训练）：blaze 把光搬进目标框，离焦把点扩成面。
        # 零起点下目标框全暗、形状项梯度消失（诊断 diag_carrier.py），故网络只学残差。
        self.register_buffer("carrier", carrier_phase(self.grid), persistent=False)
        # 残差零初始化：输出相量恒为 (1, 0) → 残差相位 0，第 1 步即等于载波；
        # 权重梯度不为零，网络仍可学习。
        with torch.no_grad():
            self.body.final_conv.weight.zero_()
            self.body.final_conv.bias.copy_(torch.tensor([1.0, 0.0]))

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        """``condition``: ``(in_channels, g, g)`` → 相位 ``(g, g)``（弧度，含载波，未加探测项）。"""
        phasor = unit_phasor(self.body(condition[None]))[0]
        return torch.atan2(phasor[1], phasor[0]) + self.carrier


#: 载波参数（diag_carrier.py 扫描所得）：x 向 blaze 斜率（rad/px，控制网格 8 px/格）与离焦量。
CARRIER_BLAZE = 0.05
CARRIER_DEFOCUS = 80.0


def carrier_phase(grid: int = 240, device: str = "cpu") -> torch.Tensor:
    from target_phase_net_20261214 import core

    c = torch.arange(grid, dtype=torch.float32)[None, :].expand(grid, grid)
    blaze = 2 * torch.pi * CARRIER_BLAZE * c * 8.0
    return (blaze + core.defocus_command(grid, CARRIER_DEFOCUS, device="cpu").float().cpu()).to(device).contiguous()


def build_generator(grid: int = 240, device: str = "cuda",
                    features: tuple[int, ...] = (24, 48, 96, 192)) -> PhaseGenerator:
    return PhaseGenerator(grid=grid, features=features).to(device)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
