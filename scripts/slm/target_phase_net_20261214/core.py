"""离线 target→相位网络：共享的几何、前向、nuisance 与目标采样（2026-12-14）。

本模块只做一件事：把**已冻结的物理前向**（``FrozenDefocusForward`` + 光瞳门控）与
**强度侧 nuisance 层**（曝光增益 / 台基 / 零级 / PSF）组合成一个可微的"虚拟台架"，
让网络训练与现场适配使用完全同一套口径。不新增第二套 FFT。

口径（冻结，写死在本文件顶部，改动即视为换口径）：

* 相机窗：192×192 采样，跨度 800 CCD px，中心 ``TARGET_CENTRE``；目标边长 600 px。
* 控制网格：沿用检查点 ``grid_size=240``（面板 8 px/单元）。
* 光瞳门控：``PUPIL_CENTRE`` / ``PUPIL_RADIUS_PX``（2026-12-02 实测）。
* 训练目标族：训练形状与留出形状严格分开（``TRAIN_SHAPES`` / ``HOLDOUT_SHAPES``）。
* 指标：与搬光判定同一冻结口径（EE_ROI / 核心 CV / 目标 Pearson），见
  :func:`frozen_metrics`；所有比较都在同一曝光、同一分母下进行。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    target_at,
    target_pearson,
)
from ao_shaping.utils.wavefront.pupil_gate import PupilGate

# --------------------------------------------------------------------------- 冻结口径
ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "data/slm_models/22030108/latest/frozen_parameters.json"
TARGET_CENTRE = (1654.8, 1107.1)
TARGET_SIDE_PX = 600.0
WINDOW_SPAN_PX = 800.0
CAMERA_GRID = 192
PUPIL_CENTRE = (1050.0, 712.5)
PUPIL_RADIUS_PX = 262.0
ZERO_ORDER_CENTRE_XY = (1257.0, 1146.0)
CCD_SHAPE = (1944, 2592)
PANEL_SHAPE = (1200, 1920)

TRAIN_SHAPES = ("square", "pentagon", "circle", "annular", "grid", "rectangle", "gaussian")
HOLDOUT_SHAPES = ("cross", "star", "triangle")

#: 强度侧 nuisance 的标称尺度（归一化用；现场拟合值落在此带内属正常）。
NUISANCE_SCALE = {
    "exposure_ms": 0.1,
    "relative_gain": 1.0,
    "pedestal": 20.0,
    "zero_amp": 1000.0,
    "zero_xy_offset": 20.0,
    "zero_sigma_samples": 5.0,
    "psf_sigma_samples": 1.6,
    "defocus_rad": 0.5,
}
NUISANCE_FIELDS = tuple(NUISANCE_SCALE)


@dataclass(frozen=True)
class Nuisance:
    """一个采样点上的强度侧 + 低阶像差 nuisance（全部为可微标量/二元组）。

    语义与 ``scripts/slm/target_phase_inversion_20261210.Nuisance`` 对齐，但工作在
    **计数空间**：``predict`` 已经含检查点的 gain/background/bias，因此这里只表达
    *相对标定的偏差*。
    """

    exposure_ms: float = 0.1
    relative_gain: float = 1.0
    pedestal: float = 0.0
    zero_amp: float = 0.0
    zero_xy_offset: tuple[float, float] = (0.0, 0.0)
    zero_sigma_samples: float = 5.0
    psf_sigma_samples: float = 1.6
    defocus_rad: float = 0.0

    def to_vector(self) -> np.ndarray:
        """归一化 nuisance 向量（网络条件通道）。"""
        v = np.array([
            np.log(max(self.exposure_ms, 1e-3) / NUISANCE_SCALE["exposure_ms"]),
            np.log(max(self.relative_gain, 1e-3)),
            self.pedestal / NUISANCE_SCALE["pedestal"],
            self.zero_amp / NUISANCE_SCALE["zero_amp"],
            self.zero_xy_offset[0] / NUISANCE_SCALE["zero_xy_offset"],
            self.zero_xy_offset[1] / NUISANCE_SCALE["zero_xy_offset"],
            np.log(max(self.zero_sigma_samples, 1e-2) / NUISANCE_SCALE["zero_sigma_samples"]),
            np.log(max(self.psf_sigma_samples, 1e-2) / NUISANCE_SCALE["psf_sigma_samples"]),
            self.defocus_rad / NUISANCE_SCALE["defocus_rad"],
        ], dtype=np.float32)
        return v

    @property
    def vector_dim(self) -> int:
        return 9


@dataclass(frozen=True)
class Sample:
    """一个离线训练/评估样本：目标掩膜、nuisance、观测对。"""

    shape: str
    target: np.ndarray            # (G, G) float32, 0/1 掩膜
    nuisance: Nuisance
    observation_frame: np.ndarray  # (G, G) float32 计数
    observation_phase: np.ndarray  # (g, g) float32 弧度


# --------------------------------------------------------------------------- 前向
def load_base_parameters(checkpoint: Path | None = None) -> FrozenDefocusParameters:
    path = Path(checkpoint or CHECKPOINT)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return FrozenDefocusParameters.from_dicts(
        raw, raw["ramp_matrix"], grid_size=int(raw["grid_size"]),
        fft_size=int(raw["fft_size"]), pixel_samples=int(raw["pixel_samples"]),
    ).effective_parameters()


def camera_window(centre: tuple[float, float] = TARGET_CENTRE,
                  span_px: float = WINDOW_SPAN_PX,
                  grid: int = CAMERA_GRID) -> np.ndarray:
    """相机软件窗采样坐标 ``(G, G, 2)``（CCD xy，含目标框与零级）。"""
    xs = np.linspace(centre[0] - span_px / 2, centre[0] + span_px / 2, int(grid))
    ys = np.linspace(centre[1] - span_px / 2, centre[1] + span_px / 2, int(grid))
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([xx, yy], axis=-1)


def build_forward(params: FrozenDefocusParameters, xy: np.ndarray, *,
                  radius_px: float = PUPIL_RADIUS_PX, device: str = "cuda") -> FrozenDefocusForward:
    gate = PupilGate(centre_xy_px=PUPIL_CENTRE, radius_px=float(radius_px))
    return FrozenDefocusForward(params, xy, device=device, pupil_gate=gate, amplitude_gate=gate)


def defocus_command(grid: int, amount: float, *, device: str = "cuda") -> torch.Tensor:
    """控制网格上的 Z4 型离焦命令项（单位归一化半径的 (2r²−1)）。"""
    c = (grid - 1) / 2.0
    r = np.linspace(-1.0, 1.0, grid, dtype=np.float32)
    rr, cc = np.meshgrid(r, r)
    z4 = (2.0 * (rr ** 2 + cc ** 2) - 1.0).astype(np.float32)
    del c
    return torch.as_tensor(z4 * float(amount), device=device)


def _zero_gauss(h: int, w: int, xy: np.ndarray, amp: torch.Tensor,
                sigma_samples: float, offset: tuple[float, float]) -> torch.Tensor:
    """窗口采样网格上的零级高斯斑（采样坐标）。"""
    step = float(xy[0, 1, 0] - xy[0, 0, 0])
    cx = (ZERO_ORDER_CENTRE_XY[0] + offset[0] - xy[0, 0, 0]) / step
    cy = (ZERO_ORDER_CENTRE_XY[1] + offset[1] - xy[0, 0, 1]) / step
    gy = torch.arange(h, dtype=torch.float32, device=xy.device) - cy
    gx = torch.arange(w, dtype=torch.float32, device=xy.device) - cx
    s = max(float(sigma_samples), 1e-2)
    return amp * torch.exp(-0.5 * (gy[:, None] ** 2 + gx[None, :] ** 2) / (s * s))


def _blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """可分离高斯模糊（计数空间，边缘反射填充）。"""
    if sigma <= 1e-3:
        return image
    r = int(np.ceil(3.0 * sigma))
    g = torch.arange(-r, r + 1, dtype=image.dtype, device=image.device)
    k = torch.exp(-0.5 * (g / sigma) ** 2)
    k = (k / k.sum())[None, None, None, :]
    x = image[None, None]
    x = torch.nn.functional.pad(x, (r, r, 0, 0), mode="replicate")
    x = torch.nn.functional.conv2d(x, k)
    x = torch.nn.functional.pad(x, (0, 0, r, r), mode="replicate")
    x = torch.nn.functional.conv2d(x, k.transpose(-1, -2))
    return x[0, 0]


def render(forward: FrozenDefocusForward, phase: torch.Tensor, nu: Nuisance, *,
           params: FrozenDefocusParameters, grid: int) -> torch.Tensor:
    """虚拟台架：控制相位 → 相机窗计数（对 ``phase`` 可微）。

    ``predict`` 已含检查点 gain/background/bias；本层只加**相对标定的偏差**：
    信号相对增益、附加台基、零级斑、PSF 模糊、低阶离焦命令。
    """
    focus = defocus_command(grid, nu.defocus_rad, device=phase.device) if nu.defocus_rad else None
    out = forward.predict(phase, focus_phase=focus, exposure_ms=float(nu.exposure_ms))[0]
    bias = float(getattr(params, "bias_counts", 0.0)) / max(float(nu.exposure_ms), 1e-6)
    bg = float(params.background)
    signal = out - bg - bias
    img = signal * float(nu.relative_gain) + bg + bias + float(nu.pedestal)
    if nu.zero_amp:
        cam = torch.as_tensor(np.asarray(forward.camera_xy), dtype=img.dtype, device=img.device)
        img = img + _zero_gauss(img.shape[0], img.shape[1], cam,
                                torch.as_tensor(float(nu.zero_amp), device=img.device),
                                nu.zero_sigma_samples, nu.zero_xy_offset)
    img = _blur(img, float(nu.psf_sigma_samples))
    return torch.clamp(img, min=0.0)


# --------------------------------------------------------------------------- 目标
def make_target(xy: np.ndarray, shape: str, *, centre: tuple[float, float] = TARGET_CENTRE,
                side: float = TARGET_SIDE_PX) -> np.ndarray:
    return np.asarray(target_at(xy, shape, (float(centre[0]), float(centre[1])), float(side)),
                      dtype=np.float32)


def objective(target: np.ndarray, *, formation: bool = True) -> ShapeObjective:
    return ShapeObjective(np.asarray(target, dtype=np.float32), formation=formation)


def sample_targets(rng: np.random.Generator, xy: np.ndarray, count: int, *,
                   shapes: Iterable[str] = TRAIN_SHAPES,
                   sides: tuple[float, float] = (560.0, 640.0),
                   jitter_px: float = 24.0) -> list[tuple[str, np.ndarray, tuple[float, float], float]]:
    """随机目标族：形状 × 边长 × 中心抖动（保持目标完整落在软件窗内）。"""
    shapes = tuple(shapes)
    out: list[tuple[str, np.ndarray, tuple[float, float], float]] = []
    for _ in range(int(count)):
        shape = str(shapes[int(rng.integers(0, len(shapes)))])
        side = float(rng.uniform(*sides))
        centre = (TARGET_CENTRE[0] + float(rng.uniform(-jitter_px, jitter_px)),
                  TARGET_CENTRE[1] + float(rng.uniform(-jitter_px, jitter_px)))
        target = make_target(xy, shape, centre=centre, side=side)
        if target.mean() <= 0:
            continue
        out.append((shape, target, centre, side))
    return out


def sample_nuisance(rng: np.random.Generator, *, exposure_ms: float | None = None) -> Nuisance:
    """训练用 nuisance 先验：覆盖现场可拟合的五个量 + 一个低阶离焦。"""
    return Nuisance(
        exposure_ms=float(exposure_ms if exposure_ms is not None
                          else 10 ** rng.uniform(np.log10(0.03), np.log10(0.6))),
        relative_gain=float(10 ** rng.uniform(-0.25, 0.25)),
        pedestal=float(rng.uniform(0.0, 40.0)),
        # 零级幅度先验：真实 12-14 观测的 CITL 拟合 zero_level=0.0（物理零级已由
        # predict 产生，render 的零级高斯是叠加而非复现）；diag_zero_sweep 显示
        # Pearson 天花板在 zero_amp>250 时塌缩，故先验取小残差带 0-30 counts。
        zero_amp=float(rng.uniform(0.0, 30.0)),
        zero_xy_offset=(float(rng.uniform(-10.0, 10.0)), float(rng.uniform(-10.0, 10.0))),
        zero_sigma_samples=float(10 ** rng.uniform(np.log10(2.0), np.log10(10.0))),
        psf_sigma_samples=float(10 ** rng.uniform(np.log10(0.8), np.log10(2.6))),
        defocus_rad=float(rng.uniform(-0.6, 0.6)),
    )


def probe_phase(grid: int, *, device: str = "cuda") -> torch.Tensor:
    """现场观测对的探测相位：固定已知结构（低阶 Zernike 混合），可复现。"""
    r = np.linspace(-1.0, 1.0, grid, dtype=np.float32)
    yy, xx = np.meshgrid(r, r)
    rho = np.clip(np.sqrt(xx ** 2 + yy ** 2), 0.0, 1.0)
    theta = np.arctan2(yy, xx)
    z4 = 2.0 * rho ** 2 - 1.0
    z5 = rho ** 2 * np.cos(2 * theta)
    z6 = rho ** 2 * np.sin(2 * theta)
    z7 = (3 * rho ** 3 - 2 * rho) * np.cos(theta)
    z8 = (3 * rho ** 3 - 2 * rho) * np.sin(theta)
    phase = 0.8 * z4 + 0.5 * z5 - 0.4 * z6 + 0.6 * z7 + 0.3 * z8
    phase = np.where(rho <= 1.0, phase, 0.0)
    return torch.as_tensor(phase.astype(np.float32), device=device)


def observe(forward: FrozenDefocusForward, nu: Nuisance, *, params: FrozenDefocusParameters,
            grid: int, noise_counts: float = 0.0,
            rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """生成一对观测：``(探测相位下的帧, 探测相位)``，模拟现场单次采样。"""
    probe = probe_phase(grid, device=str(forward.device))
    with torch.no_grad():
        frame = render(forward, probe, nu, params=params, grid=grid)
    frame_np = frame.detach().cpu().numpy().astype(np.float64)
    if noise_counts > 0:
        gen = rng or np.random.default_rng(0)
        frame_np = np.clip(frame_np + gen.normal(0.0, noise_counts, frame_np.shape), 0.0, None)
    return frame_np.astype(np.float32), probe.detach().cpu().numpy().astype(np.float32)


# --------------------------------------------------------------------------- 指标
def pedestal_of(params: FrozenDefocusParameters, nu: Nuisance) -> float:
    """渲染图里的常数台基（计数/像素）：检查点 background+bias 加本次拟合的附加台基。"""
    bias = float(getattr(params, "bias_counts", 0.0)) / max(float(nu.exposure_ms), 1e-6)
    return float(params.background) + bias + float(nu.pedestal)


def target_masks(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """目标掩膜 → (框, 核心)；细线目标腐蚀为空时退到框，退化在结果里披露。"""
    target_np = np.asarray(target, dtype=np.float32)
    try:
        obj = ShapeObjective(target_np)
        return obj.box, obj.core
    except ValueError:
        box = target_np > 0.5
        return box, box


def frozen_metrics(image: np.ndarray, target: np.ndarray, *, denominator: float,
                   core_denominator: float | None = None,
                   pedestal: float = 0.0,
                   light_denominator: float | None = None) -> dict[str, float]:
    """冻结三指标（裁定口径 = **未扣减**，与机上判定协议一致）。

    同 12-14 机上判定（``target_phase_inversion_bench_capture_20261211``）：
    EE 分子分母、CV 分子分母都不扣台基；CV 分母是**逐形状冻结**的平场核心均值
    （``core_std / flat_core_mean_per_shape``），不是逐帧自归一。

    - ``ee_roi``    = 框内**未扣减**能量 / 参考平场**未扣减**全帧能量（``denominator``）。
    - ``core_cv``   = 核心区**未扣减**标准差 / 平场核心均值（``core_denominator``）。
    - ``target_pearson`` = 全窗像素与目标的光强 Pearson（平移/常数不变，两口径同值）。

    扣台基的净光版本（``ee_roi_light`` / ``core_cv_light``）只作诊断列，**不翻案**；
    ``light_denominator`` 为平场**净光**能量，缺省则跳过净光 EE 诊断。
    """
    box_mask, core_mask = target_masks(target)
    values = np.asarray(image, dtype=np.float64)
    sig = np.maximum(values - float(pedestal), 0.0)
    if denominator <= 0 or (core_denominator is not None and float(core_denominator) <= 0):
        raise ValueError("冻结分母必须为正（EE=未扣减全帧能量；CV=平场核心均值）")
    core_raw = values[core_mask]
    n_target = np.asarray(target, dtype=np.float32)
    out: dict[str, float] = {
        "ee_roi": float(values[box_mask].sum() / float(denominator)),
        "core_cv": (float(core_raw.std() / float(core_denominator)) if core_denominator
                    else float(core_raw.std() / core_raw.mean())),
        "target_pearson": float(target_pearson(values, n_target)),
        "pedestal": float(pedestal),
    }
    core_sig = sig[core_mask]
    if float(core_sig.mean()) > 0:
        out["core_cv_light"] = float(core_sig.std() / float(core_sig.mean()))
    if light_denominator is not None and float(light_denominator) > 0:
        out["ee_roi_light"] = float(sig[box_mask].sum() / float(light_denominator))
    return out


def joins_win(net: dict[str, float], base: dict[str, float]) -> bool:
    """三指标联合同向：EE↑ 且 CV↓ 且 Pearson↑。"""
    return (net["ee_roi"] > base["ee_roi"] and net["core_cv"] < base["core_cv"]
            and net["target_pearson"] > base["target_pearson"])


def nuisance_record(nu: Nuisance) -> dict[str, Any]:
    return asdict(nu)
