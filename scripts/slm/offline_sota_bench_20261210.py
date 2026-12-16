"""离线 SOTA 反演层对比基准（模型空间，不占 SLM / CCD / 激光）。2026-12-10。

目标
----
把候选「反演层」方法做成可跑、可比、可复现的**离线**基准：对同一冻结前向
:class:`FrozenDefocusForward`、同一 nuisance、同一目标掩膜，比较若干反演方法
输出的 SLM 相位盘在模型空间的三指标（EE_ROI / 核心区 CV / 目标 Pearson），
并给相对既有 transfer 相位盘的 Δ。

方法（``METHODS`` 注册表，签名与 ``tpi.invert_phase`` 一致）
------------------------------------------------------------
* ``baseline_adam``  —— 复用 ``target_phase_inversion_20261210.invert_phase``
  （Adam 反传冻结前向，即本仓库既有反演层）。
* ``unrolled_tv``    —— 展开式交替：每步「一次前向 + 反传梯度步」后紧跟一个
  TV 近端步（Chambolle 对偶迭代，各向同性 ROF 近端算子）。**不新增 FFT**：
  每步仍只有一次 ``fwd.predict``，FFT 调用数与 baseline 相同。
* ``prior_sweep``    —— 对 Tikhonov(L2) / TV(L1) 权重做小扫描（含权重 0 锚点），
  逐点记录三指标与数据项损失；按**数据项损失**（不含正则项）选点，避免用报告
  指标本身选点造成选择偏差。

数据口径
--------
* 目标掩膜与相位：``data/debug/target_phase_bench_capture_20261209/phases/
  {cross,star}_final.npz``（``target`` 221²，221² 相机窗、步长 2.0 CCD px）。
* 反演初始化：同目录 ``{shape}_seed.npz`` 的 ``model_phase``（384² 控制网格）。
* 前向参数：``data/slm_models/22030108/latest/frozen_parameters.json``。
* nuisance 与 PSF：**复用** ``phases_bench_psf/R*/manifest.json`` 里 few-shot
  拟合好的 ``nuisance`` 与实测 PSF sigma（6.79/5.94 CCD px，已换算到抽稀网格
  tap）；不为本基准重新拟合，也不改任何原始数据。
* transfer 模型空间基线：``phases_bench_psf/R*/{shape}_transfer_phase_rad.npy``
  原样加载（1200×1920 raw 弧度）→ 还原到 384² 控制网格 → 同一前向、同一
  nuisance 下评测。还原是 ``to_panel`` 的严格逆（每个控制格放大 5×5），并与
  manifest 记录的 transfer 指标做逐位复现校验。

判读边界
--------
全部为**模型空间离线推断**，不构成任何硬件证明；三指标一律在未扣台基、未扣
零级的强度上计算（与 ``tpi`` 冻结判读口径一致）。

用法（仓库根，项目 .venv）::

    .\\.venv\\Scripts\\python.exe scripts/slm/offline_sota_bench_20261210.py --device cuda

产物：``data/debug/offline_sota_bench_20261210/``（results.json + phases/ 下
384² 控制网格相位 npy，均不入库）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# 兄弟脚本同目录导入：复用反演层与前向/强度侧层实现，不复制一份算法。
sys.path.insert(0, str(Path(__file__).resolve().parent))

import target_phase_inversion_20261210 as tpi
import target_phase_inversion_20261210_bench_plates as bench_plates

from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
)
from ao_shaping.tools.slm.transfer.capture import to_panel
from ao_shaping.utils.slm.bench_constants import SLM_PANEL_H, SLM_PANEL_W

# --------------------------------------------------------------------------- 常量
BENCH_ROOT = tpi.OUT_DIR / "phases_bench_psf"
OUT_DIR = ROOT / "data/debug/offline_sota_bench_20261210"
SHAPES = ("cross", "star")
RADII = (135.0, 262.0, 487.0)
DEFAULT_STEPS = 220  # 与 phases_bench_psf 的 invert_steps 一致，便于复现校验
METRIC_KEYS = ("ee_roi", "cv", "target_pearson")

#: unrolled_tv 的 TV 近端参数。固定先验取值（不是逐格调参）：0.02 rad/px 约为
#: 典型 2π 相位台阶的 0.3%，6 次对偶迭代是「部分收敛」的展开步数（Chambolle 2004
#: 算法 1 在 τ=1/8 下单调下降，见 tests 里的近端算子自检）。该取值来自
#: ``--tv-sweep`` 的 5 点灵敏度（0.01/0.02/0.05/0.1/0.2）中**最弱的一档**，
#: 随后固定用于全部半径与形状；灵敏度表随结果一起产出，可复核。
TV_PROX_WEIGHT = 0.02
TV_PROX_ITERS = 6
#: ``--tv-sweep`` 的 TV 权重网格（近端步权重，单位 rad/px）。
TV_SWEEP_WEIGHTS = (0.01, 0.02, 0.05, 0.1, 0.2)

#: prior_sweep 的权重网格。``none``/0 项是锚点（等价于同预算 baseline），
#: 其余为 Tikhonov(L2) 与 TV(L1) 的软罚项权重（加在 ShapeObjective 损失上）。
PRIOR_GRID: tuple[tuple[str, float], ...] = (
    ("none", 0.0),
    ("tikhonov", 1e-3),
    ("tikhonov", 1e-2),
    ("tv", 0.05),
    ("tv", 0.2),
)

MethodFn = Callable[..., dict[str, Any]]


# --------------------------------------------------------------------------- 工具
def radius_tag(radius: float) -> str:
    """``135.0 -> "R135"``（与 phases_bench_psf 子目录命名一致）。"""
    return f"R{float(radius):g}"


def _objective(target: np.ndarray) -> ShapeObjective:
    return ShapeObjective(np.asarray(target, dtype=np.float32))


def resolve_checkpoint_for_manifest(
    manifest: dict[str, Any], manifest_path: Path
) -> Path:
    """定位生成该 manifest 的冻结前向 checkpoint（按 ``checkpoint_sha256``）。

    ``phases_bench_psf/R*/`` 的 transfer 相位盘由 2026-12-10 的生成脚本以
    ``data/debug/slm_transfer/20261124_200949/fit``（grid_size=384，pitch=5 平铺）
    生成；此后 ``data/slm_models/22030108/latest`` 被更新为
    grid_size=240 的 checkpoint。若沿用默认 ``latest``，面板→网格还原会因
    口径失配（384 网格 vs 240 网格）而失败（往返偏差 7.55715 rad）。因此按
    manifest 固化的 ``checkpoint_sha256`` 定位实际生成时所用的参数文件；找不到
    时给出明确错误，而不是静默用错 checkpoint。
    """
    target = manifest.get("checkpoint_sha256")
    if not target:
        # 每个半径目录的 manifest 不含 checkpoint_sha256；该值固化在本轮生成
        # 的顶层 manifest（OUT_DIR/manifest.json）里，全部半径共用同一 checkpoint。
        parent = tpi.OUT_DIR / "manifest.json"
        if parent.exists():
            target = json.loads(parent.read_text(encoding="utf-8")).get("checkpoint_sha256")
    if not target:
        raise ValueError(
            f"{manifest_path} 与 {tpi.OUT_DIR / 'manifest.json'} 均缺少 "
            f"checkpoint_sha256，无法确定 transfer 盘的前向口径"
        )
    default = tpi.CHECKPOINT
    if default.exists() and tpi._sha256(default) == target:
        return default
    for p in (ROOT / "data").rglob("frozen_parameters.json"):
        try:
            if tpi._sha256(p) == target:
                return p
        except OSError:
            continue
    raise ValueError(
        f"未找到 checkpoint_sha256={target} 对应的 frozen_parameters.json"
        f"（已扫 {ROOT / 'data'} 与默认 {default}）；"
        f"请确认该 manifest 对应的前向参数仍在仓库 data/ 内"
    )


def panel_to_grid(panel: np.ndarray, grid_size: int = 384) -> np.ndarray:
    """把 1200×1920 面板相位还原成 ``grid_size²`` 控制网格（``to_panel`` 的逆）。

    ``to_panel`` 把每个控制格复制成 ``pitch×pitch`` 再取前 1200 行，所以面板
    的每个 ``pitch`` 采样点就是控制格本身；面板只覆盖前 ``1200/pitch`` 个控制行
    （剩下的是 1200 行裁切掉的部分，实测全部落在光瞳门控之外）。还原后做一次
    严格往返校验：``to_panel(grid)`` 必须与输入面板逐元素相等。
    """
    plate = np.asarray(panel, dtype=np.float64)
    if plate.shape != (SLM_PANEL_H, SLM_PANEL_W):
        raise ValueError(f"面板形状 {plate.shape} 不等于 {(SLM_PANEL_H, SLM_PANEL_W)}")
    pitch = SLM_PANEL_W // int(grid_size)
    if pitch * int(grid_size) != SLM_PANEL_W or SLM_PANEL_H % pitch:
        raise ValueError("控制网格尺寸不能整除面板")
    rows = SLM_PANEL_H // pitch
    grid = np.zeros((int(grid_size), int(grid_size)), dtype=np.float64)
    grid[:rows] = plate[::pitch, ::pitch][:rows]
    roundtrip = np.asarray(to_panel(grid), dtype=np.float64)
    if not np.array_equal(roundtrip, plate):
        raise ValueError(
            f"面板→网格往返不严格相等（最大偏差 {np.max(np.abs(roundtrip - plate)):g}）"
        )
    return grid


def _diff_y(u: torch.Tensor) -> torch.Tensor:
    d = torch.zeros_like(u)
    d[:-1] = u[1:] - u[:-1]
    return d


def _diff_x(u: torch.Tensor) -> torch.Tensor:
    d = torch.zeros_like(u)
    d[:, :-1] = u[:, 1:] - u[:, :-1]
    return d


def _adj_y(p: torch.Tensor) -> torch.Tensor:
    """``_diff_y`` 的伴随（零边界），也即 ``-div_y``。"""
    a = torch.zeros_like(p)
    a[1:] += p[:-1]
    a[:-1] -= p[:-1]
    return a


def _adj_x(p: torch.Tensor) -> torch.Tensor:
    a = torch.zeros_like(p)
    a[:, 1:] += p[:, :-1]
    a[:, :-1] -= p[:, :-1]
    return a


def prox_tv(x: torch.Tensor, weight: float, iters: int = TV_PROX_ITERS) -> torch.Tensor:
    """各向同性 TV 的近端算子 ``argmin_u 0.5||u-x||² + weight·TV(u)``。

    Chambolle (2004, JMIV) 的对偶投影迭代：``u = x - w·div p``，``|p| ≤ 1``。
    迭代从对偶零初值开始并固定次数，所以拿到的是「部分收敛」的展开步 —— 这正是
    展开式反演要的形态，而不是一个内层求解器；收敛性由 τ=1/8 保证（各向同性
    前向差分的算子范数平方 ≤ 8）。
    """
    if weight <= 0 or iters <= 0:
        return x
    tau = 1.0 / 8.0
    py = torch.zeros_like(x)
    px = torch.zeros_like(x)
    scaled = x / weight
    for _ in range(int(iters)):
        r = -(_adj_y(py) + _adj_x(px)) - scaled
        ny = py + tau * _diff_y(r)
        nx = px + tau * _diff_x(r)
        norm = torch.sqrt(ny * ny + nx * nx).clamp_min(1.0)
        py = ny / norm
        px = nx / norm
    return x + weight * (_adj_y(py) + _adj_x(px))


def _regularizer(phase: torch.Tensor, kind: str, weight: float) -> torch.Tensor:
    """软罚正则项（加在 ShapeObjective 损失上）；``none`` 恒为 0。"""
    zero = torch.zeros((), dtype=phase.dtype, device=phase.device)
    if kind == "none" or weight <= 0:
        return zero
    dy = _diff_y(phase)
    dx = _diff_x(phase)
    if kind == "tikhonov":
        return weight * (dy.pow(2).mean() + dx.pow(2).mean())
    if kind == "tv":
        return weight * (dy.abs().mean() + dx.abs().mean())
    raise ValueError(f"未知正则类型 {kind!r}")


# --------------------------------------------------------------------------- 数据
class Case:
    """一个光瞳半径下的前向 + nuisance 组合（全部从既有产物复用）。"""

    def __init__(self, radius: float, device: str) -> None:
        self.radius = float(radius)
        self.tag = radius_tag(radius)
        self.dir = BENCH_ROOT / self.tag
        manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        meta = manifest["meta"]
        if abs(float(meta["selected_radius"]) - self.radius) > 1e-9:
            raise ValueError(
                f"{self.tag} manifest 的 selected_radius={meta['selected_radius']} 与请求不符"
            )
        if not meta.get("psf"):
            raise ValueError(f"{self.tag} manifest 缺少 PSF 口径，无法复现前向")
        self.manifest = manifest
        self.meta = meta
        # 面板→网格往返口径：transfer 相位盘按 manifest 固化 checkpoint
        # （grid_size=384，pitch=5）生成，必须用同一 checkpoint 重建前向，
        # 否则 240 网格与 384 平铺失配，往返校验失败（偏差 7.55715 rad）。
        self.checkpoint = resolve_checkpoint_for_manifest(manifest, self.dir / "manifest.json")
        raw = json.loads(self.checkpoint.read_text(encoding="utf-8"))
        base_params = tpi.FrozenDefocusParameters.from_dicts(
            raw, raw["ramp_matrix"], grid_size=raw["grid_size"],
            fft_size=raw["fft_size"], pixel_samples=raw["pixel_samples"],
        ).effective_parameters()
        self.xy = np.load(tpi.PHASES_DIR / "camera_xy.npy")
        self.params, self.psf_info = bench_plates._psf_aware_params(
            base_params, self.xy, tuple(float(v) for v in meta["psf"]["sigma_ccd_px"])
        )
        self.fwd = tpi.build_forward(self.params, self.xy, self.radius, device)
        self.theta = tpi.Nuisance(**{k: float(v) for k, v in meta["nuisance"].items()})
        self.zero_xy = (float(meta["zero_xy"][0]), float(meta["zero_xy"][1]))
        self.grid_size = int(self.params.grid_size)

    def provenance(self) -> dict[str, Any]:
        return dict(
            tag=self.tag,
            radius_panel_px=self.radius,
            manifest=str(self.dir / "manifest.json"),
            checkpoint=str(self.checkpoint),
            checkpoint_sha256=self.manifest.get("checkpoint_sha256"),
            grid_size=self.grid_size,
            nuisance=dict(self.theta.__dict__),
            nuisance_source=self.meta.get("nuisance_source"),
            psf=self.psf_info,
            zero_xy=list(self.zero_xy),
            pupil_area_fraction=float(self.fwd.pupil_gate.area_fraction()),
        )


def load_transfer_grid(case: Case, shape: str) -> tuple[np.ndarray, dict[str, Any]]:
    """加载既有 transfer 相位盘并还原到控制网格（严格往返校验）。"""
    path = case.dir / f"{shape}_transfer_phase_rad.npy"
    panel = np.load(path, allow_pickle=False)
    grid = panel_to_grid(panel, case.grid_size)
    return grid, dict(
        path=str(path),
        panel_shape=list(panel.shape),
        dtype=str(np.asarray(panel).dtype),
    )


def metrics_for_grid(
    fwd,
    params,
    grid_phase: np.ndarray,
    obj: ShapeObjective,
    theta,
    zero_xy: tuple[float, float],
    device: str,
) -> tuple[dict[str, Any], np.ndarray]:
    """同一前向 + 同一 nuisance 下的模型空间三指标（未扣减口径）。"""
    pred = tpi.render_predicted(
        fwd, params, grid_phase, theta, zero_xy, device, gate_on=True
    )
    return image_metrics(pred, obj), pred


# --------------------------------------------------------------------------- 方法层
def _gd_loop(
    fwd,
    params,
    target: np.ndarray,
    phase_in: np.ndarray,
    theta,
    zero_xy: tuple[float, float],
    device: str,
    steps: int,
    *,
    lr: float = 0.06,
    reg_kind: str = "none",
    reg_weight: float = 0.0,
    prox_weight: float = 0.0,
    prox_iters: int = TV_PROX_ITERS,
) -> dict[str, Any]:
    """共享梯度循环：每步一次 ``fwd.predict``（一次 FFT）+ 可选近端步。

    ``data_loss`` 记录**不含正则项**的 ShapeObjective 损失，供 prior_sweep 在
    不同权重之间做可比选点；正则项只影响参数更新。
    """
    obj = _objective(target)
    phase = (
        torch.as_tensor(np.asarray(phase_in, dtype=np.float32), device=device)
        .clone()
        .requires_grad_(True)
    )
    opt = torch.optim.Adam([phase], lr=lr)
    gain0, bg0 = float(params.gain), float(params.background)
    trace: list[dict[str, float]] = []
    data_loss = float("nan")
    t0 = time.time()
    for i in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        ip = fwd.predict(phase)[0]
        ip = torch.clamp((ip - bg0) / gain0, min=0.0)
        img = torch.clamp(tpi.render_torch(ip, theta, zero_xy, device), min=0.0)
        loss, parts = obj.evaluate(img, phase)
        (loss + _regularizer(phase, reg_kind, reg_weight)).backward()
        opt.step()
        if prox_weight > 0:
            with torch.no_grad():
                phase.data.copy_(prox_tv(phase.data, prox_weight, prox_iters))
        data_loss = float(loss.detach())
        if i % 40 == 0 or i == int(steps) - 1:
            trace.append(
                dict(
                    step=i, data_loss=data_loss, ee_roi=float(parts.get("ee_roi", 0.0))
                )
            )
    final = phase.detach().cpu().numpy().astype(np.float64)
    metrics, image = metrics_for_grid(fwd, params, final, obj, theta, zero_xy, device)
    return dict(
        phase_model=final,
        image=image,
        metrics=metrics,
        seconds=time.time() - t0,
        data_loss=data_loss,
        fft_calls=int(steps),
        loss_trace=trace,
    )


def method_baseline_adam(
    fwd, params, target, phase_in, theta, zero_xy, device, steps: int = DEFAULT_STEPS
) -> dict[str, Any]:
    """既有反演层：Adam 反传冻结前向（``tpi.invert_phase``，直接复用）。"""
    out = tpi.invert_phase(
        fwd, params, target, phase_in, theta, zero_xy, device, steps=int(steps)
    )
    out["fft_calls"] = int(steps)
    out["data_loss"] = (
        float(out["loss_trace"][-1]["loss"]) if out.get("loss_trace") else float("nan")
    )
    out["method_note"] = "reuse tpi.invert_phase (Adam, lr=0.06)"
    return out


def method_unrolled_tv(
    fwd,
    params,
    target,
    phase_in,
    theta,
    zero_xy,
    device,
    steps: int = DEFAULT_STEPS,
    *,
    tv_weight: float = TV_PROX_WEIGHT,
    prox_iters: int = TV_PROX_ITERS,
) -> dict[str, Any]:
    """展开式「梯度步 + TV 近端步」反演；FFT 调用数与 baseline 相同。"""
    out = _gd_loop(
        fwd,
        params,
        target,
        phase_in,
        theta,
        zero_xy,
        device,
        steps,
        prox_weight=float(tv_weight),
        prox_iters=int(prox_iters),
    )
    out["method_note"] = (
        f"Adam(lr=0.06) + prox_tv(w={tv_weight:g} rad, iters={prox_iters})"
        " each step, 1 FFT/step"
    )
    return out


def method_prior_sweep(
    fwd,
    params,
    target,
    phase_in,
    theta,
    zero_xy,
    device,
    steps: int = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Tikhonov/TV 权重小扫描；按不含正则项的数据项损失选点。"""
    per_point = max(1, int(steps) // 2)
    points: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    t0 = time.time()
    for kind, weight in PRIOR_GRID:
        out = _gd_loop(
            fwd,
            params,
            target,
            phase_in,
            theta,
            zero_xy,
            device,
            per_point,
            reg_kind=kind,
            reg_weight=float(weight),
        )
        points.append(
            dict(
                kind=kind,
                weight=float(weight),
                steps=per_point,
                data_loss=out["data_loss"],
                metrics=out["metrics"],
                seconds=out["seconds"],
            )
        )
        if best is None or out["data_loss"] < best["data_loss"]:
            best = out
    assert best is not None
    best["sweep"] = points
    best["fft_calls"] = per_point * len(PRIOR_GRID)
    best["seconds"] = time.time() - t0
    best["method_note"] = (
        f"sweep {len(PRIOR_GRID)} prior points x {per_point} steps, "
        "pick by data-only loss"
    )
    return best


METHODS: dict[str, MethodFn] = {
    "baseline_adam": method_baseline_adam,
    "unrolled_tv": method_unrolled_tv,
    "prior_sweep": method_prior_sweep,
}


def call_method(
    name: str,
    case: "Case",
    target: np.ndarray,
    phase_in: np.ndarray,
    device: str,
    steps: int,
) -> dict[str, Any]:
    """按注册表统一签名调用一个方法（八个位置参数与 ``tpi.invert_phase`` 一致）。"""
    return METHODS[name](
        case.fwd,
        case.params,
        target,
        phase_in,
        case.theta,
        case.zero_xy,
        device,
        steps=steps,
    )


def _tv_weight_sweep(
    case: "Case",
    shape: str,
    target: np.ndarray,
    phase_in: np.ndarray,
    device: str,
    steps: int,
    transfer_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """unrolled_tv 的 TV 权重灵敏度（``--tv-sweep``）；只诊断，不参与选点。"""
    rows: list[dict[str, Any]] = []
    for weight in TV_SWEEP_WEIGHTS:
        out = method_unrolled_tv(
            case.fwd,
            case.params,
            target,
            phase_in,
            case.theta,
            case.zero_xy,
            device,
            steps,
            tv_weight=float(weight),
        )
        metrics = out["metrics"]
        rows.append(
            dict(
                weight=float(weight),
                metrics=metrics,
                delta_vs_transfer=_delta(metrics, transfer_metrics),
                joint_win=_joint_win(metrics, transfer_metrics),
                seconds=float(out["seconds"]),
            )
        )
        print(
            f"[{case.tag}/{shape}] tv-sweep w={weight:g} "
            f"EE={metrics['ee_roi']:.4f} CV={metrics['cv']:.4f} "
            f"P={metrics['target_pearson']:.4f}"
        )
    return rows


# --------------------------------------------------------------------------- 汇总
def _delta(metrics: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in METRIC_KEYS:
        a, b = metrics.get(key), ref.get(key)
        out[key] = None if a is None or b is None else float(a) - float(b)
    return out


def _joint_win(metrics: dict[str, Any], ref: dict[str, Any]) -> bool:
    """三指标联合：EE_ROI↑ 且 核心 CV↓ 且 目标 Pearson↑（全部严格优于）。"""
    if any(metrics.get(k) is None or ref.get(k) is None for k in METRIC_KEYS):
        return False
    return (
        metrics["ee_roi"] > ref["ee_roi"]
        and metrics["cv"] < ref["cv"]
        and metrics["target_pearson"] > ref["target_pearson"]
    )


def run_bench(
    *,
    radii: tuple[float, ...] = RADII,
    shapes: tuple[str, ...] = SHAPES,
    methods: tuple[str, ...] = tuple(METHODS),
    steps: int = DEFAULT_STEPS,
    device: str = "cuda",
    out_dir: Path = OUT_DIR,
    save_phases: bool = True,
    tv_sweep: bool = False,
) -> dict[str, Any]:
    """跑完整基准并落盘；返回结果字典（同时写 ``results.json``）。"""
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(f"未注册方法 {unknown}")
    device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phase_dir = out_dir / "phases"
    if save_phases:
        phase_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[setup] device={device} steps={steps} methods={list(methods)} "
        f"radii={[radius_tag(r) for r in radii]}"
    )

    cells: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []
    case_records: list[dict[str, Any]] = []
    for radius in radii:
        case = Case(radius, device)
        case_records.append(case.provenance())
        print(
            f"[case] {case.tag} nuisance={case.theta.__dict__} "
            f"pupil_area_fraction={case.fwd.pupil_gate.area_fraction():.4f}"
        )
        for shape in shapes:
            phase_in, target = tpi.phase_grid(shape, "seed")
            obj = _objective(target)
            transfer_grid, transfer_src = load_transfer_grid(case, shape)
            transfer_metrics, _ = metrics_for_grid(
                case.fwd,
                case.params,
                transfer_grid,
                obj,
                case.theta,
                case.zero_xy,
                device,
            )
            manifest_metrics = case.manifest["per_shape"][shape]["transfer_shaping"][
                "metrics"
            ]
            repro = max(
                abs(float(transfer_metrics[k]) - float(manifest_metrics[k]))
                for k in METRIC_KEYS
                if transfer_metrics.get(k) is not None
            )
            print(
                f"[cell] {case.tag}/{shape} transfer EE={transfer_metrics['ee_roi']:.4f} "
                f"CV={transfer_metrics['cv']:.4f} P={transfer_metrics['target_pearson']:.4f} "
                f"(manifest Δmax={repro:.2e})"
            )

            cell: dict[str, Any] = dict(
                radius_panel_px=case.radius,
                tag=case.tag,
                shape=shape,
                transfer=dict(
                    metrics=transfer_metrics,
                    source=transfer_src,
                    manifest_metrics=manifest_metrics,
                    reproduction_max_abs_diff=float(repro),
                ),
                methods={},
            )
            table.append(
                dict(
                    row=case.tag,
                    shape=shape,
                    method="transfer_reference",
                    **{k: transfer_metrics.get(k) for k in METRIC_KEYS},
                    d_ee_roi=0.0,
                    d_cv=0.0,
                    d_target_pearson=0.0,
                    joint_win=False,
                    seconds=0.0,
                )
            )

            for name in methods:
                out = call_method(name, case, target, phase_in, device, steps)
                metrics = out["metrics"]
                delta = _delta(metrics, transfer_metrics)
                win = _joint_win(metrics, transfer_metrics)
                record = dict(
                    metrics=metrics,
                    delta_vs_transfer=delta,
                    joint_win=win,
                    seconds=float(out["seconds"]),
                    fft_calls=int(out.get("fft_calls", 0)),
                    data_loss=float(out.get("data_loss", float("nan"))),
                    panel_rms_rad=float(np.std(to_panel(out["phase_model"]))),
                    method_note=out.get("method_note"),
                )
                if "sweep" in out:
                    record["sweep"] = out["sweep"]
                cell["methods"][name] = record
                table.append(
                    dict(
                        row=case.tag,
                        shape=shape,
                        method=name,
                        **{k: metrics.get(k) for k in METRIC_KEYS},
                        d_ee_roi=delta["ee_roi"],
                        d_cv=delta["cv"],
                        d_target_pearson=delta["target_pearson"],
                        joint_win=win,
                        seconds=record["seconds"],
                    )
                )
                if save_phases:
                    rel = phase_dir / case.tag
                    rel.mkdir(parents=True, exist_ok=True)
                    np.save(
                        rel / f"{shape}_{name}_phase_rad.npy",
                        np.asarray(out["phase_model"], dtype=np.float64),
                        allow_pickle=False,
                    )
                print(
                    f"[{case.tag}/{shape}] {name:14s} EE={metrics['ee_roi']:.4f} "
                    f"CV={metrics['cv']:.4f} P={metrics['target_pearson']:.4f} | "
                    f"Δ(EE {delta['ee_roi']:+.4f}, CV {delta['cv']:+.4f}, "
                    f"P {delta['target_pearson']:+.4f}) joint={win} "
                    f"({record['seconds']:.1f}s, {record['fft_calls']} FFT)"
                )
            if tv_sweep:
                cell["tv_sweep"] = _tv_weight_sweep(
                    case, shape, target, phase_in, device, steps, transfer_metrics
                )
            cells.append(cell)

    joint_counts = {
        name: int(sum(c["methods"][name]["joint_win"] for c in cells))
        for name in methods
    }
    summary = dict(
        joint_wins=joint_counts,
        cells=len(cells),
        best_by_ee={
            f"{c['tag']}/{c['shape']}": max(
                methods, key=lambda m: _score(c["methods"][m]["metrics"], "ee_roi")
            )
            for c in cells
        },
    )
    result = dict(
        meta=dict(
            script=Path(__file__).name,
            device=device,
            steps=int(steps),
            methods=list(methods),
            radii=[float(r) for r in radii],
            shapes=list(shapes),
            tv_prox=dict(weight=TV_PROX_WEIGHT, iters=TV_PROX_ITERS),
            prior_grid=[list(p) for p in PRIOR_GRID],
            checkpoint=str(tpi.CHECKPOINT),
            checkpoint_sha256=tpi._sha256(tpi.CHECKPOINT),
            bench_root=str(BENCH_ROOT),
            data_phases=str(tpi.PHASES_DIR),
            metric_keys=list(METRIC_KEYS),
            metric_sign=dict(
                ee_roi="higher_better",
                cv="lower_better",
                target_pearson="higher_better",
            ),
            delta_definition="candidate - transfer (delta_cv negative is better)",
            note="模型空间离线推断；未扣台基/零级；不构成硬件证明。",
        ),
        cases=case_records,
        cells=cells,
        table=table,
        summary=summary,
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (out_dir / "results.json").write_text(
        json.dumps(tpi._jsonable(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[summary] joint wins: {joint_counts}")
    print(f"[done] 产物写入 {out_dir}")
    return result


def _score(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key)
    return float("-inf") if value is None else float(value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="每个方法的 FFT 步数（prior_sweep 每点取其一半）",
    )
    ap.add_argument("--radii", type=float, nargs="+", default=list(RADII))
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument(
        "--methods", nargs="+", default=list(METHODS), choices=sorted(METHODS)
    )
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--no-save-phases", action="store_true")
    ap.add_argument(
        "--tv-sweep",
        action="store_true",
        help="附加 unrolled_tv 的 TV 权重灵敏度扫描（只诊断，不参与选点）",
    )
    args = ap.parse_args(argv)
    run_bench(
        radii=tuple(args.radii),
        shapes=tuple(args.shapes),
        methods=tuple(args.methods),
        steps=args.steps,
        device=args.device,
        out_dir=args.out_dir,
        save_phases=not args.no_save_phases,
        tv_sweep=bool(args.tv_sweep),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
