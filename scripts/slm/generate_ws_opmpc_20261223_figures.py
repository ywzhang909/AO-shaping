"""生成 CV 论文标准的 WS-OPMPC 模型结构图、模型预测 vs 实测对比图、收敛消融图与动态结果图（纯离线只读）。"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.utils.image.offaxis_roi import (
    TargetSpec,
    build_target_mask,
)
from ao_shaping.utils.slm.offaxis_calibration import (
    ENCODING_SCALE,
    Stage1Calibration,
)
from scripts.slm.dynamic_closed_loop_ws_opmpc_20261223 import (
    STATIC_SHAPES,
    _roi_bg_stats,
)

S1_DIR = ROOT / "data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z"
S234_DIR = ROOT / "data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z"
FIG_DIR = ROOT / "report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/figures"


def _bgsub(frame: np.ndarray) -> np.ndarray:
    bg, _ = _roi_bg_stats(frame)
    return np.maximum(frame.astype(np.float64) - bg, 0.0)


@torch.no_grad()
def _extract_ctrl_phase(shaper: OffAxisPhysicalShaper, gray_u16: np.ndarray) -> np.ndarray:
    """从下发的 uint16 面板灰度图反解光瞳控制相位 φ_ctrl ∈ [-π, π) (256×256)。"""
    two_pi = float(2.0 * np.pi)
    total_rad = torch.from_numpy(gray_u16.astype(np.float32)).to(shaper.device) * (two_pi / ENCODING_SCALE)
    ctrl_panel = torch.remainder(total_rad - shaper.panel_carrier_t, two_pi)
    patch = torch.zeros(
        (shaper.patch_slm_px, shaper.patch_slm_px),
        dtype=torch.float32,
        device=shaper.device,
    )
    patch[shaper._py0_l : shaper._py1_l, shaper._px0_l : shaper._px1_l] = ctrl_panel[
        shaper._sy0 : shaper._sy1, shaper._sx0 : shaper._sx1
    ]
    g = shaper.ctrl_grid
    c_r = F.interpolate(torch.cos(patch)[None, None], size=(g, g), mode="area")[0, 0]
    c_i = F.interpolate(torch.sin(patch)[None, None], size=(g, g), mode="area")[0, 0]
    return (torch.atan2(c_i, c_r) * shaper.mask_t).cpu().numpy()


def _layer_frame(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    badge: str,
    fc: str,
    ec: str,
) -> None:
    """绘制 CV 论文常见的带角标分层虚线容器框。"""
    frame = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.3,
        linestyle="--",
    )
    ax.add_patch(frame)
    ax.text(
        x + 0.008,
        y + h - 0.006,
        badge,
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.22", fc=ec, ec="none"),
    )


def _diamond(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#fffbeb",
    ec: str = "#b45309",
    fs: float = 8.0,
) -> None:
    """绘制算法流程图中的条件判定菱形节点。"""
    pts = np.array([
        [cx, cy + h / 2.0],
        [cx + w / 2.0, cy],
        [cx, cy - h / 2.0],
        [cx - w / 2.0, cy],
    ])
    poly = mpatches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.4)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#102a43")


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    sub: str = "",
    fc: str = "#eef5ff",
    ec: str = "#2b5c8f",
    lw: float = 1.4,
    tfs: float = 8.8,
    sfs: float = 7.3,
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    if sub:
        ax.text(x + w / 2.0, y + h * 0.72, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color="#102a43")
        ax.text(x + w / 2.0, y + h * 0.31, sub, ha="center", va="center", fontsize=sfs, color="#334e68", linespacing=1.28)
    else:
        ax.text(x + w / 2.0, y + h / 2.0, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color="#102a43")


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#334e68",
    ls: str = "-",
    lw: float = 1.5,
    rad: float = 0.0,
    label: str = "",
    lpos: tuple[float, float] | None = None,
) -> None:
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.35",
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )
    if label and lpos is not None:
        ax.text(
            lpos[0],
            lpos[1],
            label,
            fontsize=7.5,
            color=color,
            ha="center",
            va="center",
            fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
        )


def draw_fig0_architecture() -> None:
    """图 1: 深度神经基线演进与 WS-OPMPC 四层可微物理闭环模型层次结构图（全中文 CV 论文风格）。"""
    fig, ax = plt.subplots(figsize=(16.0, 9.6), dpi=180)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.978,
        "图 1  既有深度神经基线演进与 WS-OPMPC 四层可微物理闭环模型层次结构",
        ha="center",
        va="top",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )

    # ==================== 上半区 (a): Audited Deep Models vs Role ====================
    top_bg = mpatches.FancyBboxPatch(
        (0.015, 0.675), 0.97, 0.275,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2,
    )
    ax.add_patch(top_bg)
    ax.text(
        0.025, 0.935,
        "(a) 既有深度神经模型架构与 1064 nm 真机台架瓶颈对照（离线留出与实机联合门槛审计）",
        fontsize=10.0, fontweight="bold", color="#1e293b",
    )

    _box(ax, 0.028, 0.70, 0.22, 0.20,
         "1. 端到端逆向编码-解码网络",
         "代表：PhasorUNet / TargetPhaseNet\n"
         "结构：U-Net [2->64..1024] + 1x1卷积\n"
         "输出：单位相量 $(\\cos\\phi, \\sin\\phi)\\to\\phi$\n"
         "真机：缺实测监督对，联合胜 0/10（不采纳）",
         fc="#fff1f2", ec="#be123c", tfs=8.6, sfs=7.1)

    _box(ax, 0.272, 0.70, 0.22, 0.20,
         "2. 深度展开与条件相位恢复",
         "代表：FourierGSNet / Deep-CDI / SiSPRNet\n"
         "结构：展开 GS + ConditionUNet + FiLM($\\gamma,\\beta$)\n"
         "表现：仿真 MAE=0.025；真机 0/6 胜零相位\n"
         "瓶颈：实测输入不敏感，$256^2$峰均比失配",
         fc="#fff7ed", ec="#c2410c", tfs=8.6, sfs=7.1)

    _box(ax, 0.516, 0.70, 0.22, 0.20,
         "3. 残差物理混合正向代理",
         "代表：Hybrid (H/L) / PINN 物理残差\n"
         "结构：物理传播 $\\mathcal{F}$ + Noll 4-20 MLP\n"
         "约束：$|\\delta\\phi|\\leq 0.5$ rad；0.98均图+0.02采样\n"
         "真机：留出 NRMSE 2.03-2.13 未胜纯物理 2.02",
         fc="#fefce8", ec="#a16207", tfs=8.6, sfs=7.1)

    _box(ax, 0.76, 0.70, 0.212, 0.20,
         "4. 本文洞察：WS-OPMPC 双环体系",
         "仅用 N=2 样本纯物理即恢复 $r=0.834$\n"
         "核心机制：工作光瞳扩至 $r=420$ px\n"
         "+ 离轴 $2\\times2$ 载波 $J$ + CITL 实测负反馈\n"
         "真机突破：Pearson 达 0.92-0.97",
         fc="#ecfdf5", ec="#047857", lw=1.8, tfs=8.6, sfs=7.1)

    _arrow(ax, (0.250, 0.80), (0.270, 0.80), color="#64748b", ls="--")
    _arrow(ax, (0.494, 0.80), (0.514, 0.80), color="#64748b", ls="--")
    _arrow(ax, (0.738, 0.80), (0.758, 0.80), color="#047857", lw=1.8)

    # ==================== 下半区 (b): 四层分层架构 ====================
    bot_bg = mpatches.FancyBboxPatch(
        (0.015, 0.025), 0.97, 0.63,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#ffffff", edgecolor="#94a3b8", linewidth=1.3,
    )
    ax.add_patch(bot_bg)
    ax.text(
        0.025, 0.638,
        "(b) WS-OPMPC 四层分层模型架构（先验与热启动 -> GPU 可微衍射优化 -> 全板合成与光路 -> CITL 负反馈守护）",
        fontsize=10.0, fontweight="bold", color="#0f172a",
    )

    # 四层虚线边框（顶部留出 y=0.595..0.625 通道供 L4->L2 反馈线无遮挡穿过）
    _layer_frame(ax, 0.025, 0.045, 0.20, 0.538, "层级 L1：物理先验与热启动层", "#f8fafc", "#1d4ed8")
    _layer_frame(ax, 0.245, 0.045, 0.305, 0.538, "层级 L2：GPU 可微物理与优化层", "#f5f7ff", "#4338ca")
    _layer_frame(ax, 0.57, 0.045, 0.20, 0.538, "层级 L3：全板合成与光路层", "#f0fdfa", "#0e7490")
    _layer_frame(ax, 0.79, 0.045, 0.185, 0.538, "层级 L4：CITL 反馈与守护层", "#fffdf2", "#b45309")

    # L1 内部模块
    _box(ax, 0.036, 0.345, 0.178, 0.185,
         "Stage 1 离线标定先验",
         "光瞳 $M_p$: (868.0, 597.6), $R_p$=420px\n"
         "实测 $2\\times2$ 载波 $J$ (RMS=1.62px)\n"
         "+1级 512x512 硬件 ROI (90.4fps)\n"
         "低阶静态像差先验 $Z_{4..8}$",
         fc="#eff6ff", ec="#1d4ed8", tfs=8.4, sfs=7.0)

    _box(ax, 0.036, 0.065, 0.178, 0.235,
         "动态目标与无涡旋热启动器",
         "目标规格 $T^*_t$: (形状,$\\Delta x,\\Delta y,w,h$)\n"
         "分支A（同形平移）：\n"
         "  $\\phi_0 = \\phi^*_{t-1} + 2\\pi(J^{-1}\\Delta\\mathbf{x})^T\\mathbf{r}$\n"
         "分支B（新形突变）：\n"
         "  无涡旋二次球面初相位 $\\phi_{quad}$\n"
         "（可选：TargetPhaseNet 10ms 先验）",
         fc="#f0fdf4", ec="#15803d", tfs=8.4, sfs=6.9)

    # L2 内部模块
    _box(ax, 0.258, 0.265, 0.28, 0.265,
         "可微物理衍射前向核 $\\mathcal{F}_\\theta(\\phi_{ctrl})$",
         "1) 光瞳相位：$\\phi_{tot}=(\\phi_{ctrl}^{[256^2]}+\\sum c_i Z_i)\\cdot M_p$\n"
         "2) 截断高斯复场：$U=e^{-1.1r^2}\\exp(j\\phi_{tot})$\n"
         "3) 零填充正交 FFT：$[512^2]\\to|\\mathrm{fftshift}(\\mathcal{F}_2\\{U\\})|^2$\n"
         "4) $J^{-1}$ 仿射重采样：bilinear $\\to [128^2]$ ROI\n"
         "5) 高斯 PSF ($\\sigma=1.5$px) 与 L1 归一 $\\to \\hat{I}$",
         fc="#ffffff", ec="#4338ca", lw=1.6, tfs=8.6, sfs=7.1)

    _box(ax, 0.258, 0.065, 0.28, 0.145,
         "多目标复合损失与 GPU 自动微分",
         "$\\mathcal{L}=2.0\\mathcal{L}_{amp}+1.5\\mathcal{L}_{EE}+0.35\\mathrm{CV}_{core}+2\\mathrm{e-}3\\mathcal{L}_{TV}$\n"
         "Adam (lr=0.18–0.25, 18-35步) $\\to \\partial\\mathcal{L}/\\partial\\phi_{ctrl}$",
         fc="#faf5ff", ec="#7e22ce", tfs=8.4, sfs=7.0)

    # L3 内部模块
    _box(ax, 0.582, 0.335, 0.176, 0.195,
         "GPU 全板相位合成器",
         "$\\cos/\\sin$ 双线性插值 $\\to [1008^2]$\n"
         "叠加闪耀光栅 $(y+1, p=16\\mathrm{px})$\n"
         "光瞳外严格置零抑制零级串扰\n"
         "$2\\pi\\to 993$ 量化为 $[1200\\times 1920]$ uint16",
         fc="#ffffff", ec="#0e7490", tfs=8.4, sfs=7.0)

    _box(ax, 0.582, 0.065, 0.176, 0.215,
         "1064 nm 真实光学硬件台架",
         "Santec SLM-200 (#1, 22030108)\n"
         "$\\to +1$ 级分离（距零级 473.2 px）\n"
         "Daheng 512x512 ROI (90.4 fps)\n"
         "扣32px四边台基 $\\to I_{meas}$ [512^2]",
         fc="#fef2f2", ec="#b91c1c", lw=1.6, tfs=8.4, sfs=7.0)

    # L4 内部模块
    _box(ax, 0.80, 0.255, 0.165, 0.275,
         "CITL 乘性目标预补偿",
         "支撑区 $S$ 尺度能量对齐：\n"
         "$\\tilde{I} = I_{meas}\\cdot(\\sum_S T^*/\\sum_S I_{meas})$\n"
         "乘性预补偿更新：\n"
         "$T_{eff}^{(k+1)} = \\mathcal{N}([\\sqrt{T_{eff}^{(k)}}\\cdot\\mathrm{clip}(\\ldots)^\\gamma]^2)$\n"
         "停滞时自适应衰减 $\\gamma\\leftarrow 0.65\\gamma$",
         fc="#ffffff", ec="#b45309", lw=1.6, tfs=8.4, sfs=7.0)

    _box(ax, 0.80, 0.065, 0.165, 0.145,
         "达标早停与数据飞轮",
         "门限：P$\\geq 0.75$ & CV$\\leq 0.35$\n"
         "达标转 Hold 监测；漂移唤醒\n"
         "Qt 第5页 + 异步 $.npy$ 留档",
         fc="#f1f5f9", ec="#475569", tfs=8.3, sfs=6.9)

    # 连线与张量标注
    _arrow(ax, (0.215, 0.435), (0.256, 0.435), color="#1d4ed8", label="$J, M_p$", lpos=(0.236, 0.462))
    _arrow(ax, (0.215, 0.185), (0.256, 0.30), color="#15803d", label="$\\phi_0, T^*$", lpos=(0.235, 0.275))
    _arrow(ax, (0.365, 0.263), (0.365, 0.212), color="#4338ca", label="$\\hat{I} [128^2]$", lpos=(0.325, 0.238))
    _arrow(ax, (0.435, 0.212), (0.435, 0.263), color="#7e22ce", ls="--", label="$\\nabla\\phi_{ctrl}$", lpos=(0.478, 0.238))
    _arrow(ax, (0.540, 0.435), (0.580, 0.435), color="#0e7490", label="$\\phi^* [256^2]$", lpos=(0.560, 0.462))
    _arrow(ax, (0.670, 0.333), (0.670, 0.282), color="#b91c1c", label="uint16 $[1200\\times 1920]$", lpos=(0.670, 0.308))
    _arrow(ax, (0.760, 0.175), (0.798, 0.32), color="#b91c1c", label="$I_{meas}$", lpos=(0.782, 0.225))
    _arrow(ax, (0.882, 0.253), (0.882, 0.212), color="#475569", ls=":")

    # 顶层回传路径：L4 -> L2 (T_eff^(k+1)) 走 y=0.610 专用通道，完全避开层级角标
    ax.plot([0.935, 0.935, 0.398], [0.532, 0.610, 0.610], color="#b45309", lw=1.7, ls="-")
    _arrow(ax, (0.398, 0.610), (0.398, 0.532), color="#b45309", lw=1.7)
    ax.text(
        0.66, 0.610,
        "CITL 外环反馈预补偿目标 $T_{eff}^{(k+1)} [128\\times 128]$",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#b45309",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#fcd34d", lw=0.8),
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig0_ws_opmpc_deep_architecture.png", dpi=180)
    plt.close(fig)


def draw_fig0b_algorithm_flow() -> None:
    """图 2: 全中文 CV 论文风格算法流程图（左）与标准三线表算法伪代码（右）。"""
    fig, ax = plt.subplots(figsize=(16.0, 8.8), dpi=180)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.976,
        "图 2  WS-OPMPC 动态闭环在线算法流程与标准 CV 论文伪代码",
        ha="center", va="top", fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    # ==================== 左栏 (a): 算法流程图 ====================
    left_bg = mpatches.FancyBboxPatch(
        (0.015, 0.025), 0.515, 0.92,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2,
    )
    ax.add_patch(left_bg)
    ax.text(0.028, 0.926, "(a) 动态热切换与双环反馈运行时序流程图", fontsize=10.2, fontweight="bold", color="#0f172a")

    # 1. 输入目标流
    _box(ax, 0.06, 0.825, 0.25, 0.072,
         "接收实时目标规格 $T^*_t$",
         "($\\mathrm{shape}_t,\\ \\Delta x_t,\\ \\Delta y_t,\\ w_t,\\ h_t$)",
         fc="#eff6ff", ec="#1d4ed8", tfs=8.6, sfs=7.2)

    # 2. 判定1：目标是否改变
    _diamond(ax, 0.185, 0.725, 0.21, 0.088, "目标 $T^*_t$ 是否变化？", fc="#fefce8", ec="#a16207", fs=8.3)

    # 3a. 右支：无涡旋热启动分支
    _box(ax, 0.335, 0.665, 0.18, 0.12,
         "双分支无涡旋热启动",
         "同形：解析倾斜 $2\\pi(J^{-1}\\Delta\\mathbf{x})^T\\mathbf{r}$\n"
         "新形：二次球面相位 $\\phi_{quad}$\n"
         "$T_{eff}\\leftarrow T^*,\\ \\gamma\\leftarrow 0.50$",
         fc="#f0fdf4", ec="#15803d", tfs=8.3, sfs=6.9)

    # 3b. 下支：判定2 是否处于 Hold 态
    _diamond(ax, 0.185, 0.575, 0.21, 0.088, "处于达标 Hold 态？", fc="#f1f5f9", ec="#475569", fs=8.2)

    # 3c. 左支/中下：Hold 漂移监测
    _box(ax, 0.03, 0.42, 0.155, 0.105,
         "轻量 Hold 漂移监测",
         "轮询采帧并评估 $m$\n"
         "若 $\\Delta P<-0.03$ 或\n"
         "$\\Delta\\mathrm{CV}>+0.04$ 唤醒闭环",
         fc="#f1f5f9", ec="#475569", tfs=8.1, sfs=6.8)

    # 3d. 中右：CITL 乘性预补偿
    _box(ax, 0.21, 0.42, 0.165, 0.105,
         "CITL 乘性目标预补偿",
         "对齐支撑区 $S$ 尺度 $\\tilde{I}$\n"
         "更新 $T_{eff}^{(k+1)}$\n"
         "停滞时衰减 $\\gamma\\leftarrow 0.65\\gamma$",
         fc="#fffbeb", ec="#b45309", tfs=8.1, sfs=6.8)

    # 4. 内环 GPU Adam 求解
    _box(ax, 0.13, 0.28, 0.36, 0.095,
         "内环：GPU 可微衍射优化（Adam 18–35 步）",
         "前向 $\\mathcal{F}_\\theta(\\phi)\\to\\hat{I}$ | 最小化 $\\mathcal{L}=2.0\\mathcal{L}_{amp}+1.5\\mathcal{L}_{EE}+0.35\\mathrm{CV}+2\\mathrm{e-}3\\mathcal{L}_{TV}$",
         fc="#eef2ff", ec="#4338ca", lw=1.6, tfs=8.5, sfs=7.1)

    # 5. 全板合成与真机测量
    _box(ax, 0.13, 0.155, 0.36, 0.09,
         "GPU 全板合成与 1064 nm 真机 ROI 采集",
         "$\\cos/\\sin$ 插值 + 闪耀载波 + $420\\mathrm{px}$ 门控 $\\to$ SLM $\\to$ $+1$ 级 512x512 $I_{meas}$",
         fc="#ecfeff", ec="#0e7490", lw=1.5, tfs=8.5, sfs=7.0)

    # 6. 判定3：达标早停门
    _diamond(ax, 0.31, 0.075, 0.30, 0.078, "满足 $P\\geq 0.75$ 且 $\\mathrm{CV}_{core}\\leq 0.35$？", fc="#ecfdf5", ec="#047857", fs=8.0)

    # 流程图箭头
    _arrow(ax, (0.185, 0.823), (0.185, 0.771), color="#1e293b")
    _arrow(ax, (0.292, 0.725), (0.333, 0.725), color="#15803d", label="是", lpos=(0.312, 0.745))
    _arrow(ax, (0.425, 0.663), (0.425, 0.377), color="#15803d")
    _arrow(ax, (0.185, 0.679), (0.185, 0.621), color="#475569", label="否", lpos=(0.203, 0.652))
    _arrow(ax, (0.105, 0.575), (0.105, 0.527), color="#475569", label="是", lpos=(0.088, 0.555))
    _arrow(ax, (0.255, 0.545), (0.292, 0.527), color="#b45309", label="否", lpos=(0.285, 0.552))
    _arrow(ax, (0.292, 0.418), (0.292, 0.377), color="#b45309")
    # Hold 监测唤醒回到输入/外环
    ax.plot([0.03, 0.022, 0.022, 0.058], [0.472, 0.472, 0.86, 0.86], color="#64748b", lw=1.3, ls="--")
    _arrow(ax, (0.045, 0.86), (0.058, 0.86), color="#64748b", ls="--")
    ax.text(0.032, 0.69, "触发重校准 /\n等待下一帧", ha="center", va="center", fontsize=6.8, color="#475569", rotation=90)

    _arrow(ax, (0.31, 0.278), (0.31, 0.247), color="#4338ca")
    _arrow(ax, (0.31, 0.153), (0.31, 0.116), color="#0e7490")

    # 判定3 分流：是 -> 锁存最优置Hold；否 -> 回流外环继续CITL
    ax.plot([0.462, 0.51, 0.51, 0.312], [0.075, 0.075, 0.86, 0.86], color="#b45309", lw=1.4)
    _arrow(ax, (0.33, 0.86), (0.312, 0.86), color="#b45309", lw=1.4)
    ax.text(0.508, 0.48, "否：记录最优 $(\\phi^*, m^*)$，进入下一轮外环 CITL", ha="center", va="center", fontsize=7.0, color="#b45309", rotation=90,
            bbox=dict(boxstyle="round,pad=0.14", fc="#fffbeb", ec="none"))

    ax.plot([0.158, 0.072, 0.072], [0.075, 0.075, 0.418], color="#047857", lw=1.5, ls="-.")
    _arrow(ax, (0.072, 0.38), (0.072, 0.418), color="#047857", lw=1.5)
    ax.text(0.072, 0.21, "是：锁存 $\\phi^*$\n转入 Hold 态", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#047857",
            bbox=dict(boxstyle="round,pad=0.15", fc="#ecfdf5", ec="#6ee7b7", lw=0.7))

    # ==================== 右栏 (b): CV 论文三线表风格算法伪代码 ====================
    right_bg = mpatches.FancyBboxPatch(
        (0.545, 0.025), 0.44, 0.92,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2,
    )
    ax.add_patch(right_bg)
    ax.text(0.558, 0.926, "(b) CV 论文三线表格式算法伪代码", fontsize=10.2, fontweight="bold", color="#0f172a")

    # 顶粗线
    ax.plot([0.558, 0.972], [0.892, 0.892], color="#0f172a", lw=2.2)
    ax.text(0.562, 0.870, "算法 1：WS-OPMPC 离轴动态闭环光束整形算法", fontsize=9.6, fontweight="bold", color="#0f172a", va="center")
    # 栏线 1
    ax.plot([0.558, 0.972], [0.848, 0.848], color="#0f172a", lw=1.1)

    ax.text(0.562, 0.824, "输入：Stage 1 物理标定 $\\{c_p, R_p, J, f_c, \\mathrm{ROI}\\}$；实时目标流 $\\{T^*_t\\}$", fontsize=8.0, color="#1e293b", va="center")
    ax.text(0.562, 0.794, "输出：最优控制相位 $\\phi^*$ 与闭环实测光场 $I_{meas}$", fontsize=8.0, color="#1e293b", va="center")
    # 栏线 2
    ax.plot([0.558, 0.972], [0.772, 0.772], color="#334155", lw=1.0)

    algo_lines = [
        ("1:",  "初始化 512×512 硬件 ROI；执行 Stage 2A +1 级焦点亚像素对齐", False),
        ("2:",  "当 闭环会话运行 中 循环", True),
        ("3:",  "  若 收到新目标规格 $T^*_t$ 则   // 运行中随时触发热切换", True),
        ("4:",  "    在 ROI 网格构造归一化目标 $T^*$ 与内缩 15% 核心掩膜 $C$", False),
        ("5:",  "    若 与上一目标同形 则 $\\phi \\leftarrow \\phi^*_{t-1} + 2\\pi(J^{-1}\\Delta\\mathbf{x})^T\\mathbf{r}$", False),
        ("6:",  "    否则 $\\phi \\leftarrow \\mathrm{SmoothQuadraticInit}(T^*_t)$   // 无涡旋防奇点", False),
        ("7:",  "    重置 $T_{eff} \\leftarrow T^*$，$\\gamma \\leftarrow 0.50$，Hold $\\leftarrow$ 假", False),
        ("8:",  "    $\\phi \\leftarrow \\mathrm{GPU\\_Adam}(\\mathcal{F}_\\theta, \\phi, T_{eff}, \\mathrm{steps}=35)$", False),
        ("9:",  "  否则若 Hold = 真 则   // 达标后轻量监测抗漂移", True),
        ("10:", "    轮询采帧 $I_{meas}$ 并计算实测指标 $m=(P, \\mathrm{CV}, \\mathrm{EE}, \\mathrm{SNR})$", False),
        ("11:", "    若 $m.P < m^*.P - 0.03$ 或 $m.\\mathrm{CV} > m^*.\\mathrm{CV} + 0.04$ 则 Hold $\\leftarrow$ 假", False),
        ("12:", "  否则   // 活跃 CITL 乘性预补偿反馈轮", True),
        ("13:", "    $T_{eff} \\leftarrow \\mathrm{CITL\\_Precompensate}(T_{eff}, T^*, I_{meas}, \\gamma)$", False),
        ("14:", "    $\\phi \\leftarrow \\mathrm{GPU\\_Adam}(\\mathcal{F}_\\theta, \\phi, T_{eff}, \\mathrm{steps}=18)$", False),
        ("15:", "  结束条件", True),
        ("16:", "  GPU全板合成 $(\\phi, f_c, M_p)\\to$ 写 SLM；采帧 $I_{meas}$ 并评估 $m$", False),
        ("17:", "  若 $m$ 优于 $m^*$ 则更新 $(\\phi^*, m^*)$；否则连续停滞衰减 $\\gamma$", False),
        ("18:", "  若 $m.P \\geq 0.75$ 且 $m.\\mathrm{CV} \\leq 0.35$ 且 $m.\\mathrm{SNR} \\geq 10$ 则 Hold $\\leftarrow$ 真", False),
        ("19:", "结束循环", True),
    ]

    y0 = 0.742
    dy = 0.0355
    for idx, (ln, txt, is_kw) in enumerate(algo_lines):
        yy = y0 - idx * dy
        if idx % 2 == 1:
            strip = mpatches.Rectangle((0.558, yy - 0.016), 0.414, dy, facecolor="#f8fafc", edgecolor="none")
            ax.add_patch(strip)
        ax.text(0.562, yy, ln, fontsize=7.6, color="#64748b", va="center", fontweight="semibold")
        ax.text(
            0.590, yy, txt,
            fontsize=7.8,
            color="#0f172a" if is_kw else "#1e293b",
            fontweight="bold" if is_kw else "normal",
            va="center",
        )

    # 底粗线
    ax.plot([0.558, 0.972], [0.072, 0.072], color="#0f172a", lw=2.2)
    ax.text(
        0.765, 0.048,
        "注：内环全部梯度计算与 1200×1920 面板合成均在 GPU 端完成，单次硬件采帧仅读取 512×512 +1 级 ROI。",
        ha="center", va="center", fontsize=7.2, color="#475569",
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig0b_ws_opmpc_algorithm_flow.png", dpi=180)
    plt.close(fig)


def draw_fig1_model_vs_measured() -> None:
    """图 1: 真实台架模型结果全景图 —— Target / 模型预测 F_theta(phi*) / 开环 / WS-OPMPC 闭环 / 相位 / 1D 剖面。"""
    cal = Stage1Calibration.from_record_file(S1_DIR / "record.json")
    shaper = OffAxisPhysicalShaper(cal, device="cpu")
    s234 = json.loads((S234_DIR / "record.json").read_text("utf-8"))
    raw = S234_DIR / "raw"

    # 用纯载波实测焦点对齐采样网格（与 Stage 2A 一致）
    spot_shift = s234["stage2_static"]["spot_shift_ccd_xy"]
    shaper.set_spot_shift(spot_shift[0], spot_shift[1])

    fig, axes = plt.subplots(4, 6, figsize=(18.0, 12.2), dpi=160)
    fig.suptitle(
        "图 3  模型前向预测 vs. 1064 nm 真机 CCD 实测对比（Stage 2 A-B-B-A，512×512 ROI，零饱和）",
        fontsize=13,
        fontweight="bold",
    )
    crop = slice(128, 384)
    crop_128 = slice(32, 96)

    for r_i, sh in enumerate(STATIC_SHAPES):
        info = s234["stage2_static"]["shapes"][sh]
        spec = TargetSpec(shape=sh, half_w_px=75.0, half_h_px=75.0)
        t_img, _ = build_target_mask(spec, 512, 512)
        f_open = _bgsub(np.load(raw / f"s2_{sh}_abba_A1.npy"))
        f_closed = _bgsub(np.load(raw / f"s2_{sh}_abba_B1.npy"))
        gray_best = np.load(raw / f"s2_{sh}_best_gray.npy")

        ctrl_p = _extract_ctrl_phase(shaper, gray_best)
        with torch.no_grad():
            pred_128 = shaper.forward_roi_128(torch.from_numpy(ctrl_p)).numpy()
        # 计算模型预测与实测闭环间的相关性
        m_crop = F.interpolate(torch.from_numpy(f_closed.astype(np.float32))[None, None], size=(128, 128), mode="area")[0, 0].numpy()
        xm = pred_128.ravel() - pred_128.mean()
        ym = m_crop.ravel() - m_crop.mean()
        model_meas_r = float(np.dot(xm, ym) / max(np.linalg.norm(xm) * np.linalg.norm(ym), 1e-12))

        vmax_real = max(float(np.percentile(f_open, 99.6)), float(np.percentile(f_closed, 99.6)), 1.0)
        vmax_pred = max(float(np.percentile(pred_128, 99.6)), 1e-9)

        # Col 0: Target
        axes[r_i, 0].imshow(t_img[crop, crop], cmap="inferno")
        axes[r_i, 0].set_title(f"{sh.upper()} Target T*", fontsize=9.5, fontweight="bold")

        # Col 1: Model Forward Prediction
        axes[r_i, 1].imshow(pred_128[crop_128, crop_128], cmap="inferno", vmin=0, vmax=vmax_pred)
        axes[r_i, 1].set_title(f"Physics Model F(phi*)\nCorr(Model, Real)={model_meas_r:.3f}", fontsize=9.0)

        # Col 2: Open-Loop Real CCD
        o = info["abba_open_median"]
        axes[r_i, 2].imshow(f_open[crop, crop], cmap="inferno", vmin=0, vmax=vmax_real)
        axes[r_i, 2].set_title(f"Open-Loop CCD\nP={o['pearson']:.3f}, CV={o['core_cv']:.3f}", fontsize=9.0)

        # Col 3: WS-OPMPC Closed-Loop Real CCD
        c = info["abba_closed_median"]
        axes[r_i, 3].imshow(f_closed[crop, crop], cmap="inferno", vmin=0, vmax=vmax_real)
        axes[r_i, 3].set_title(
            f"WS-OPMPC Closed (-{info['cv_reduction_pct']:.1f}% CV)\nP={c['pearson']:.3f}, CV={c['core_cv']:.3f}",
            fontsize=9.0,
            color="#047857",
            fontweight="bold",
        )

        # Col 4: Learned Pupil Phase
        p_disp = np.where(shaper.pupil_mask_np > 0.5, np.mod(ctrl_p, 2.0 * np.pi), np.nan)
        axes[r_i, 4].imshow(p_disp, cmap="twilight", vmin=0.0, vmax=2.0 * np.pi)
        axes[r_i, 4].set_title("Control Phase phi* [0, 2pi)\n(Vortex-Free, Pupil-Gated)", fontsize=9.0)

        for c_i in range(5):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

        # Col 5: 1D Cross-Section Intensity Profile (y = 256, x in [128..384])
        ax_p = axes[r_i, 5]
        xs_roi = np.arange(128, 384) - 256.0
        row_t = t_img[256, crop] / max(float(t_img[256, crop].max()), 1e-9)
        row_open = f_open[256, crop] / max(float(np.mean(f_open[246:266, 236:276])), 1e-9)
        row_closed = f_closed[256, crop] / max(float(np.mean(f_closed[246:266, 236:276])), 1e-9)
        # Model 1D interpolated to 256 px
        pred_256 = F.interpolate(torch.from_numpy(pred_128[crop_128, crop_128])[None, None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()
        row_pred = pred_256[128, :] / max(float(np.mean(pred_256[118:138, 108:148])), 1e-9)

        ax_p.plot(xs_roi, row_t, "k--", lw=1.3, label="Target")
        ax_p.plot(xs_roi, row_pred, color="#2563eb", lw=1.2, alpha=0.85, label="Model")
        ax_p.plot(xs_roi, row_open, color="#f59e0b", lw=1.2, alpha=0.8, label="Open")
        ax_p.plot(xs_roi, row_closed, color="#b91c1c", lw=1.7, label="Closed")
        ax_p.set_ylim(0.0, max(1.6, float(np.percentile(row_open, 99)) * 1.08))
        ax_p.set_xlim(-120, 120)
        ax_p.grid(True, alpha=0.25)
        ax_p.set_title("1D Center Slice (y=0)", fontsize=9.0)
        if r_i == 0:
            ax_p.legend(fontsize=7.2, loc="upper right", ncol=2)
        if r_i == 3:
            ax_p.set_xlabel("ROI x offset (CCD px)", fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "fig1_model_vs_measured_and_phases.png", dpi=160)
    plt.close(fig)


def draw_fig2_convergence_and_ablation() -> None:
    """图 2: CITL 收敛轨迹、跨范式定量对照与分阶段耗时拆解。"""
    s234 = json.loads((S234_DIR / "record.json").read_text("utf-8"))
    s2 = s234["stage2_static"]["shapes"]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=170)
    fig.suptitle(
        "图 4  WS-OPMPC 优化收敛轨迹、跨范式实测对照与每轮耗时拆解",
        fontsize=13,
        fontweight="bold",
    )
    colors = {"square": "#2563eb", "circle": "#059669", "cross": "#d97706", "star": "#dc2626"}

    # (a) Pearson vs round
    for sh in STATIC_SHAPES:
        info = s2[sh]
        rs = [0] + [x["round"] for x in info["rounds"]]
        ps = [info["abba_open_median"]["pearson"]] + [x["target_pearson_roi"] for x in info["rounds"]]
        ax1.plot(rs, ps, "o-", color=colors[sh], lw=2.0, markersize=4.5, label=sh)
    ax1.axhline(0.75, color="#334155", ls="--", lw=1.2, label="Gate (0.75)")
    ax1.set_title("(a) Real-Bench Target Pearson vs. CITL Round")
    ax1.set_xlabel("CITL Feedback Round k")
    ax1.set_ylabel("Target Pearson (ROI, bg-sub)")
    ax1.set_ylim(0.70, 0.98)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, ncol=2)

    # (b) Core CV vs round
    for sh in STATIC_SHAPES:
        info = s2[sh]
        rs = [0] + [x["round"] for x in info["rounds"]]
        cvs = [info["abba_open_median"]["core_cv"]] + [x["core_cv_bgsub"] for x in info["rounds"]]
        ax2.plot(rs, cvs, "s-", color=colors[sh], lw=2.0, markersize=4.5, label=sh)
    ax2.axhline(0.35, color="#dc2626", ls="--", lw=1.2, label="Gate (<=0.35)")
    ax2.set_title("(b) Real-Bench Core Uniformity (CV) vs. CITL Round")
    ax2.set_xlabel("CITL Feedback Round k")
    ax2.set_ylabel("Core CV (lower is better)")
    ax2.set_ylim(0.20, 0.72)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, ncol=2)

    # (c) Cross-paradigm comparison on real 1064nm bench
    methods = [
        "Axial Transfer v4\n(2026-12-14)",
        "Axial TargetPhaseNet\n(2026-12-14 net_tto)",
        "Axial Gate Stage3\n(2026-12-23 r=230)",
        "WS-OPMPC Open\n(Physics Init)",
        "WS-OPMPC Closed\n(CITL Stage 2)",
    ]
    pearsons = [
        0.000,   # transfer v4 -0.038 clamped to 0 for bar display (annotated)
        0.5348,
        0.000,   # -0.011 to -0.025
        float(np.mean([s2[sh]["abba_open_median"]["pearson"] for sh in STATIC_SHAPES])),
        float(np.mean([s2[sh]["abba_closed_median"]["pearson"] for sh in STATIC_SHAPES])),
    ]
    raw_p_labels = ["-0.038", "0.535", "-0.017", f"{pearsons[3]:.3f}", f"{pearsons[4]:.3f}"]
    x_pos = np.arange(len(methods))
    bar_colors = ["#94a3b8", "#f59e0b", "#64748b", "#60a5fa", "#059669"]
    bars = ax3.bar(x_pos, pearsons, color=bar_colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)
    ax3.axhline(0.75, color="#0f172a", ls="--", lw=1.1, label="Dynamic Gate (0.75)")
    for b, lbl in zip(bars, raw_p_labels):
        ax3.text(b.get_x() + b.get_width() / 2.0, max(b.get_height(), 0.02) + 0.02, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(methods, fontsize=8.0)
    ax3.set_ylim(0.0, 1.08)
    ax3.set_ylabel("Measured Target Pearson")
    ax3.set_title("(c) Real-Bench Shaping Fidelity Across Paradigms")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=8.2)

    # (d) Per-round latency ablation (ms)
    configs = [
        "Legacy MIL\n(Full-Frame + Sync IO)",
        "WS-OPMPC Stage 2\n(CPU Interp, Obs.)",
        "WS-OPMPC Stage 3\n(512 ROI Hardware)",
        "WS-OPMPC Integrated\n(GPU Compose, Est.)",
    ]
    solve_ms = np.array([30.0, 370.2, 0.0, 200.0])
    compose_ms = np.array([150.0, 160.3, 0.0, 15.0])
    slm_settle_ms = np.array([800.0, 554.1, 505.0, 505.0])
    cam_io_ms = np.array([5020.0, 17.5, 18.6, 18.0])

    xc = np.arange(len(configs))
    ax4.bar(xc, solve_ms, width=0.52, label="GPU Optimization", color="#6366f1")
    ax4.bar(xc, compose_ms, width=0.52, bottom=solve_ms, label="Panel Synthesis & Quant", color="#06b6d4")
    ax4.bar(xc, slm_settle_ms, width=0.52, bottom=solve_ms + compose_ms, label="SLM Write + Settle", color="#f59e0b")
    ax4.bar(xc, cam_io_ms, width=0.52, bottom=solve_ms + compose_ms + slm_settle_ms, label="CCD Read + IO", color="#ef4444")
    totals = solve_ms + compose_ms + slm_settle_ms + cam_io_ms
    for i, tot in enumerate(totals):
        ax4.text(i, tot + 120, f"{tot:.0f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax4.set_xticks(xc)
    ax4.set_xticklabels(configs, fontsize=8.0)
    ax4.set_ylim(0, 6800)
    ax4.set_ylabel("Wall-Clock Time per Round (ms)")
    ax4.set_title("(d) Per-Round Latency Breakdown (6000ms -> 524ms / 718ms)")
    ax4.grid(True, axis="y", alpha=0.3)
    ax4.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "fig2_convergence_and_ablation.png", dpi=170)
    plt.close(fig)


def draw_fig3_stage4_dynamic() -> None:
    """图 3: Stage 4 动态闭环结果图 —— D1 8路径点连续轨迹 + D2 6形状突变切换（实测与学习相位）。"""
    cal = Stage1Calibration.from_record_file(S1_DIR / "record.json")
    shaper = OffAxisPhysicalShaper(cal, device="cpu")
    s234 = json.loads((S234_DIR / "record.json").read_text("utf-8"))
    raw = S234_DIR / "raw"

    fig = plt.figure(figsize=(16.5, 11.2), dpi=160)
    fig.suptitle(
        "图 5  Stage 4 真实设备动态闭环结果：D1 连续轨迹与 D2 六形状突发切换",
        fontsize=13,
        fontweight="bold",
    )
    gs = fig.add_gridspec(3, 8, height_ratios=[1.05, 1.0, 1.0], hspace=0.32, wspace=0.14)

    # Row 0: D1 8 waypoints
    d1_list = s234["stage4_dynamic"]["d1_continuous"]
    crop_d1 = slice(96, 416)
    for i, item in enumerate(d1_list):
        ax = fig.add_subplot(gs[0, i])
        fr = _bgsub(np.load(raw / f"s4_d1_wp{i}.npy"))
        vmax = max(float(np.percentile(fr, 99.6)), 1.0)
        ax.imshow(fr[crop_d1, crop_d1], cmap="inferno", vmin=0, vmax=vmax)
        wx, wy, whw, whh = item["target"]
        rect = mpatches.Rectangle(
            (wx - whw - 96, wy - whh - 96), 2 * whw, 2 * whh,
            fill=False, edgecolor="#38bdf8", linewidth=1.1, linestyle="--",
        )
        ax.add_patch(rect)
        ax.set_title(
            f"D1 wp{i} ({item['switch_wall_s']:.1f}s)\nP={item['target_pearson_roi']:.3f} CV={item['core_cv_bgsub']:.3f}",
            fontsize=8.0,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 1 & 2: D2 6 shapes (Open, Closed, Phase) placed across columns 0..5 + Summary in cols 6..7
    d2_list = s234["stage4_dynamic"]["d2_abrupt_switch"]
    crop = slice(128, 384)
    for col_i, item in enumerate(d2_list):
        sh = item["shape"]
        idx = item["idx"]
        f_o = _bgsub(np.load(raw / f"s4_d2_{idx}_{sh}_open.npy"))
        f_c = _bgsub(np.load(raw / f"s4_d2_{idx}_{sh}_closed.npy"))
        g_c = np.load(raw / f"s4_d2_{idx}_{sh}_phase_gray.npy")
        ctrl_p = _extract_ctrl_phase(shaper, g_c)
        vmax = max(float(np.percentile(f_o, 99.6)), float(np.percentile(f_c, 99.6)), 1.0)

        ax_top = fig.add_subplot(gs[1, col_i])
        ax_top.imshow(f_o[crop, crop], cmap="inferno", vmin=0, vmax=vmax)
        ax_top.set_title(f"{sh} Open\nP={item['open_pearson']:.3f} CV={item['open_cv']:.3f}", fontsize=8.3)
        ax_top.set_xticks([])
        ax_top.set_yticks([])

        ax_bot = fig.add_subplot(gs[2, col_i])
        ax_bot.imshow(f_c[crop, crop], cmap="inferno", vmin=0, vmax=vmax)
        dcv = 100.0 * (item["open_cv"] - item["closed_cv"]) / max(item["open_cv"], 1e-9)
        ok_color = "#047857" if item["closed_cv"] <= 0.35 else "#b45309"
        ax_bot.set_title(
            f"{sh} Closed (-{dcv:.0f}% CV)\nP={item['closed_pearson']:.3f} CV={item['closed_cv']:.3f}",
            fontsize=8.3,
            color=ok_color,
            fontweight="bold",
        )
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

        # Inset tiny phase thumbnail in top-right of closed panel
        ins = ax_bot.inset_axes([0.66, 0.03, 0.31, 0.31])
        ins.imshow(np.where(shaper.pupil_mask_np > 0.5, np.mod(ctrl_p, 2.0 * np.pi), np.nan), cmap="twilight")
        ins.set_xticks([])
        ins.set_yticks([])

    # Columns 6..7 rows 1..2: D2 quantitative comparison bar chart (put y-ticks on right to avoid image overlap)
    ax_bar = fig.add_subplot(gs[1:, 6:])
    pos_b = ax_bar.get_position()
    ax_bar.set_position([pos_b.x0 + 0.02, pos_b.y0, pos_b.width - 0.06, pos_b.height])
    sh_names = [x["shape"] for x in d2_list]
    y_pos = np.arange(len(sh_names))
    open_cvs = [x["open_cv"] for x in d2_list]
    closed_cvs = [x["closed_cv"] for x in d2_list]
    ax_bar.barh(y_pos + 0.18, open_cvs, height=0.34, color="#f59e0b", label="Open-Loop CV")
    ax_bar.barh(y_pos - 0.18, closed_cvs, height=0.34, color="#059669", label="WS-OPMPC Closed CV")
    ax_bar.axvline(0.35, color="#dc2626", ls="--", lw=1.3, label="Gate (<=0.35)")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(sh_names, fontsize=8.8)
    ax_bar.yaxis.tick_right()
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Core Uniformity CV (lower is better)", fontsize=8.8)
    ax_bar.set_title("D2 Abrupt Switch CV Gain\n(5/6 Pass Gate, 6/6 Improved)", fontsize=9.2, fontweight="bold")
    ax_bar.grid(True, axis="x", alpha=0.3)
    ax_bar.legend(fontsize=7.8, loc="lower right")

    fig.subplots_adjust(left=0.03, right=0.98, top=0.91, bottom=0.06)
    fig.savefig(FIG_DIR / "fig3_stage4_d1_d2_dynamic_results.png", dpi=160, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def draw_fig4_calib_and_hold() -> None:
    """图 4: Stage 1 物理标定基础（同心圆光阑 + 2×2 载波 Jacobian）与 Stage 4 D3 300s 保持。"""
    s1 = json.loads((S1_DIR / "record.json").read_text("utf-8"))
    s234 = json.loads((S234_DIR / "record.json").read_text("utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=170)
    fig.suptitle(
        "图 6  Stage 1 物理标定基础（光阑扫描与 2×2 载波）及 Stage 4 D3 300s 抗漂移保持",
        fontsize=12.5,
        fontweight="bold",
    )

    # (a) Concentric Blazed Aperture
    disc_rows = s1["stage1b_pupil"]["concentric_disc"]["rows"]
    rs = [row["radius_px"] for row in disc_rows]
    e1 = [row["E128_first_order"] / 1e5 for row in disc_rows]
    z0 = [row["zero_core_excess"] / 1e5 for row in disc_rows]
    ax1.plot(rs, e1, "o-", color="#2563eb", lw=1.8, label="+1 Order Energy (x1e5)")
    ax1.plot(rs, z0, "s--", color="#dc2626", lw=1.8, label="0th Order Residual (x1e5)")
    ax1.axvline(234.0, color="#64748b", ls=":", lw=1.4, label="r50=234px (Knife R_16_84)")
    ax1.axvline(420.0, color="#059669", ls="-.", lw=1.6, label="r_work=420px (Gate Used)")
    ax1.set_title("(a) Pupil Aperture Energy Scan (Stage 1B)")
    ax1.set_xlabel("Pupil Gate Radius on SLM (px)")
    ax1.set_ylabel("Excess Counts (x1e5)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.6)

    # (b) 2x2 Carrier Jacobian
    c_rows = s1["stage1c_carrier_roi"]["carrier_rows"]
    jac = np.asarray(s1["stage1c_carrier_roi"]["jacobian"]["jacobian_ccd_px_per_cyc_per_slm_px"], dtype=np.float64)
    meas_dx = [r["dx_px"] for r in c_rows]
    meas_dy = [r["dy_px"] for r in c_rows]
    pred_xy = np.array([jac @ np.array([r["fx_cyc_per_px"], r["fy_cyc_per_px"]]) for r in c_rows])
    ax2.scatter(meas_dx, meas_dy, s=55, c="#2563eb", label="Measured +1 Order Shift")
    ax2.scatter(pred_xy[:, 0], pred_xy[:, 1], s=55, marker="x", c="#dc2626", linewidths=1.8, label="2x2 Jacobian Fit (RMS=1.62px)")
    ax2.scatter([0], [0], s=80, marker="*", c="#0f172a", label="0th Order (1373, 929)")
    roi_box = mpatches.Rectangle((-15.6 - 256, 473.0 - 256), 512, 512, fill=False, edgecolor="#059669", lw=1.5, ls="--", label="512x512 Hardware ROI")
    ax2.add_patch(roi_box)
    ax2.set_title("(b) Off-Axis 2x2 Carrier Jacobian & ROI Isolation")
    ax2.set_xlabel("dx from 0th Order (CCD px)")
    ax2.set_ylabel("dy from 0th Order (CCD px)")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.3, loc="upper left")

    # (c) D3 300s Hold
    d3_s = s234["stage4_dynamic"]["d3_hold"]["samples"]
    ts = [x["elapsed_s"] for x in d3_s]
    ps = [x["pearson"] for x in d3_s]
    cvs = [x["core_cv"] for x in d3_s]
    trigs = [x["elapsed_s"] for x in d3_s if x["triggered"]]
    ax3.plot(ts, ps, color="#2563eb", lw=1.5, label="Target Pearson (med=0.884)")
    ax3.plot(ts, cvs, color="#dc2626", lw=1.4, label="Core CV (med=0.364)")
    for idx_t, t_tr in enumerate(trigs):
        ax3.axvline(t_tr, color="#f59e0b", alpha=0.55, ls="--", label="CITL Auto-Correction (x6)" if idx_t == 0 else None)
    ax3.axhline(0.75, color="#2563eb", ls=":", alpha=0.6)
    ax3.axhline(0.35, color="#dc2626", ls=":", alpha=0.6)
    ax3.set_title("(c) Stage 4 D3 300s Hold (285 Frames, 0 Sat)")
    ax3.set_xlabel("Elapsed Time (s)")
    ax3.set_ylabel("Metric Value")
    ax3.set_ylim(0.0, 1.02)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=7.5, loc="center right")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG_DIR / "fig4_stage1_calib_and_d3_hold.png", dpi=170)
    plt.close(fig)


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def draw_real_farfield_gifs() -> None:
    """从 Stage 2 与 Stage 4 冻结实测 .npy 帧生成真实远场光斑对比 GIF 动图。"""
    cal = Stage1Calibration.from_record_file(S1_DIR / "record.json")
    shaper = OffAxisPhysicalShaper(cal, device="cpu")
    s234 = json.loads((S234_DIR / "record.json").read_text("utf-8"))
    raw = S234_DIR / "raw"

    # 1) Stage 2 四静态形状开环 vs 闭环动图
    s2_frames: list[Image.Image] = []
    crop = slice(128, 384)
    for sh in STATIC_SHAPES:
        info = s234["stage2_static"]["shapes"][sh]
        o = info["abba_open_median"]
        c = info["abba_closed_median"]
        spec = TargetSpec(shape=sh, half_w_px=75.0, half_h_px=75.0)
        t_img, _ = build_target_mask(spec, 512, 512)
        f_open = _bgsub(np.load(raw / f"s2_{sh}_abba_A1.npy"))
        f_closed = _bgsub(np.load(raw / f"s2_{sh}_abba_B1.npy"))
        ctrl_p = _extract_ctrl_phase(shaper, np.load(raw / f"s2_{sh}_best_gray.npy"))
        vmax = max(float(np.percentile(f_open, 99.6)), float(np.percentile(f_closed, 99.6)), 1.0)

        fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8))
        fig.suptitle(
            f"WS-OPMPC Stage 2 真实 1064 nm 台架实测（512×512 +1 级 ROI）— {sh.upper()}  |  "
            f"CV 降幅 -{info['cv_reduction_pct']:.1f}%  |  EE_window={c['ee_window']:.3f}",
            fontsize=11.0,
            fontweight="bold",
        )
        axes[0].imshow(t_img[crop, crop], cmap="inferno")
        axes[0].set_title(f"目标轮廓 T*\n({sh}, 150×150 px)", fontsize=9.5)
        axes[1].imshow(f_open[crop, crop], cmap="inferno", vmin=0, vmax=vmax)
        axes[1].set_title(f"开环初值实测 CCD\nPearson={o['pearson']:.3f}, CV={o['core_cv']:.3f}", fontsize=9.5)
        axes[2].imshow(f_closed[crop, crop], cmap="inferno", vmin=0, vmax=vmax)
        axes[2].set_title(
            f"WS-OPMPC 闭环实测 CCD\nPearson={c['pearson']:.3f}, CV={c['core_cv']:.3f}",
            fontsize=9.5,
            color="#047857",
            fontweight="bold",
        )
        p_disp = np.where(shaper.pupil_mask_np > 0.5, np.mod(ctrl_p, 2.0 * np.pi), np.nan)
        axes[3].imshow(p_disp, cmap="twilight", vmin=0.0, vmax=2.0 * np.pi)
        axes[3].set_title("下发控制相位 φ* [0, 2π)\n(r_work=420 px 门控)", fontsize=9.5)
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        s2_frames.append(_fig_to_pil(fig))

    s2_frames[0].save(
        FIG_DIR / "ws_opmpc_stage2_hw_farfield.gif",
        save_all=True,
        append_images=s2_frames[1:],
        duration=1500,
        loop=0,
    )

    # 2) Stage 4 D1 连续轨迹 + D2 六形状突发切换动图
    s4_frames: list[Image.Image] = []
    d1_list = s234["stage4_dynamic"]["d1_continuous"]
    crop_d1 = slice(96, 416)
    for i, item in enumerate(d1_list):
        fr = _bgsub(np.load(raw / f"s4_d1_wp{i}.npy"))
        vmax = max(float(np.percentile(fr, 99.6)), 1.0)
        wx, wy, whw, whh = item["target"]
        spec = TargetSpec(
            shape="rect",
            half_w_px=float(whw),
            half_h_px=float(whh),
            offset_x_px=float(wx - 256.0),
            offset_y_px=float(wy - 256.0),
        )
        t_img, _ = build_target_mask(spec, 512, 512)

        fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.1))
        fig.suptitle(
            f"WS-OPMPC Stage 4 D1 连续动态轨迹实测 — wp{i}/7（切换 {item['switch_wall_s']:.1f} s）",
            fontsize=10.5,
            fontweight="bold",
        )
        axes[0].imshow(t_img[crop_d1, crop_d1], cmap="inferno")
        axes[0].set_title(f"动态目标位置与尺寸\n半宽 {whw:.0f}×{whh:.0f} px", fontsize=9.2)
        axes[1].imshow(fr[crop_d1, crop_d1], cmap="inferno", vmin=0, vmax=vmax)
        rect = mpatches.Rectangle(
            (wx - whw - 96, wy - whh - 96),
            2 * whw,
            2 * whh,
            fill=False,
            edgecolor="#38bdf8",
            linewidth=1.4,
            linestyle="--",
        )
        axes[1].add_patch(rect)
        axes[1].set_title(
            f"1064 nm 实测 CCD 远场\nPearson={item['target_pearson_roi']:.3f}, CV={item['core_cv_bgsub']:.3f}",
            fontsize=9.2,
            color="#047857" if item["core_cv_bgsub"] <= 0.35 else "#1e293b",
            fontweight="bold",
        )
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        s4_frames.append(_fig_to_pil(fig))

    d2_list = s234["stage4_dynamic"]["d2_abrupt_switch"]
    crop_d2 = slice(128, 384)
    for item in d2_list:
        sh = item["shape"]
        idx = item["idx"]
        f_o = _bgsub(np.load(raw / f"s4_d2_{idx}_{sh}_open.npy"))
        f_c = _bgsub(np.load(raw / f"s4_d2_{idx}_{sh}_closed.npy"))
        vmax = max(float(np.percentile(f_o, 99.6)), float(np.percentile(f_c, 99.6)), 1.0)
        dcv = 100.0 * (item["open_cv"] - item["closed_cv"]) / max(item["open_cv"], 1e-9)

        fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.1))
        fig.suptitle(
            f"WS-OPMPC Stage 4 D2 突发换形实测 [{idx+1}/6]: {sh.upper()}  |  CV 降 -{dcv:.1f}%",
            fontsize=10.5,
            fontweight="bold",
        )
        axes[0].imshow(f_o[crop_d2, crop_d2], cmap="inferno", vmin=0, vmax=vmax)
        axes[0].set_title(
            f"开环实测 CCD\nPearson={item['open_pearson']:.3f}, CV={item['open_cv']:.3f}",
            fontsize=9.2,
        )
        axes[1].imshow(f_c[crop_d2, crop_d2], cmap="inferno", vmin=0, vmax=vmax)
        axes[1].set_title(
            f"WS-OPMPC 闭环实测 CCD\nPearson={item['closed_pearson']:.3f}, CV={item['closed_cv']:.3f}",
            fontsize=9.2,
            color="#047857" if item["closed_cv"] <= 0.35 else "#b45309",
            fontweight="bold",
        )
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        s4_frames.append(_fig_to_pil(fig))

    s4_frames[0].save(
        FIG_DIR / "ws_opmpc_stage4_dynamic_hw.gif",
        save_all=True,
        append_images=s4_frames[1:],
        duration=[900] * len(d1_list) + [1300] * len(d2_list),
        loop=0,
    )


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False

    # 清理旧命名图，生成新的 CV 论文标准核心图与实测 GIF
    for old_name in ("fig1_stage2_abba_shapes.png", "fig2_stage4_d2_dynamic_6shapes.png", "fig3_stage1_pupil_and_stage4_hold.png"):
        p = FIG_DIR / old_name
        if p.exists():
            p.unlink()

    draw_fig0_architecture()
    draw_fig0b_algorithm_flow()
    draw_fig1_model_vs_measured()
    draw_fig2_convergence_and_ablation()
    draw_fig3_stage4_dynamic()
    draw_fig4_calib_and_hold()
    draw_real_farfield_gifs()

    sizes = {
        p.name: round(p.stat().st_size / 1e6, 3)
        for p in sorted(list(FIG_DIR.glob("*.png")) + list(FIG_DIR.glob("*.gif")))
    }
    print("FIGURES_OK:", sizes, "TOTAL_MB:", round(sum(sizes.values()), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
