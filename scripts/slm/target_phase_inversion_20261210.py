"""离线 target→phase：相机在环 nuisance 适配 + 校准模型梯度反演（2026-12-10）。

三层（全部离线，不占 SLM / CCD / 激光）：

1. 物理前向层：既有 :class:`FrozenDefocusForward` 上叠加
   ``PupilGate``（光瞳内命令门控 + 照明门控，零新增 FFT）与强度侧后处理层
   （台基 / 曝光增益 / 零级水平 / PSF 尺度）。有效光瞳半径 R 是 few-shot
   在线适配参数，在候选锚点上扫描并报告不敏感性。
2. few-shot 适配层：以 (当前加载相位, 该相位下实测 CCD 远场) 为锚，
   只拟合 FrozenDefocusForward 之上的 nuisance，不训练任何 (远场,相位,目标)→相位 网络。
3. 梯度反演层：用适配后的可微前向 + ShapeObjective 目标反传梯度，
   优化新目标对应的 SLM 控制相位；输出全帧 1200×1920 弧度相位盘。

选型与文献调研一致（report/shape_trials/target_phase_literature_20261210）：
沿用相机在环（CITL）只拟合前向 nuisance + 校准模型反传梯度反演；
不做端到端网络，不引入第二套 FFT 传播。

判读口径（冻结、未扣减）：EE_ROI / core CV / target_pearson 一律在未扣台基、
未扣零级的强度上计算；扣减只写入诊断表。位移用峰值位置或已扣零级质心。

用法（仓库根，项目 .venv）：
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_inversion_20261210.py \
        --holdout cross --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, zoom as ndi_zoom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
)
from ao_shaping.tools.slm.transfer.capture import to_panel
from ao_shaping.utils.slm.bench_constants import SLM_PANEL_H, SLM_PANEL_W
from ao_shaping.utils.wavefront.pupil_gate import PupilGate

# --------------------------------------------------------------------------- 路径
PHASES_DIR = ROOT / "data/debug/target_phase_bench_capture_20261209/phases"
RUN_DIR = ROOT / "data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z"
CHECKPOINT = ROOT / "data/slm_models/22030108/latest/frozen_parameters.json"
KNEE_FILE = ROOT / "data/capture/hwverify_s2a_run_20261210T095540/knee/knee_summary.json"
OUT_DIR = ROOT / "data/debug/target_phase_inversion_20261210"
PHASE_OUT = OUT_DIR / "phases"

SHAPES = ("square", "triangle", "circle", "star", "cross")
VARIANTS = ("seed", "final")
# E(r)/E(0) 扫描锚点（面板 px）+ 2026-12-02 实测光瞳 R=262。
# 扫描曲线证据：hwverify 09:55；降 50% 半径 >420、一阶差分峰位置 ~90–135。
RADIUS_ANCHORS = (90.0, 135.0, 180.0, 220.0, 262.0, 300.0, 360.0, 420.0, 460.0, 487.0)
PHYSICAL_RADIUS = 262.0
PUPIL_CENTRE = (1050.0, 712.5)
TWO_PI_GRAY_1064 = 993           # 物理 2π 灰度读数 @1064nm（设备诊断口径）
DRIVER_GRAY_SCALE = 1023         # 驱动 rad→gray 编码标度（配置缺省，与 993 严格区分）

# 灰度编码约定：相位盘以 raw 弧度 float64 落盘，create_phase_from_array 以
# 配置标度 1023 编码；物理 2π=993 只作设备读数诊断。gray_993 = mod(phi/(2π)*993, 994)。


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    return v


def _dump(name: str, obj: Any) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    p.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- 数据加载
def load_checkpoint(device: str) -> tuple[FrozenDefocusParameters, np.ndarray]:
    raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    params = FrozenDefocusParameters.from_dicts(
        raw, raw["ramp_matrix"], grid_size=raw["grid_size"],
        fft_size=raw["fft_size"], pixel_samples=raw["pixel_samples"],
    ).effective_parameters()
    xy = np.load(PHASES_DIR / "camera_xy.npy")
    return params, xy


def build_forward(params: FrozenDefocusParameters, xy: np.ndarray,
                  radius: float, device: str) -> FrozenDefocusForward:
    gate = PupilGate(centre_xy_px=PUPIL_CENTRE, radius_px=float(radius))
    fwd = FrozenDefocusForward(params, xy, device=device,
                               pupil_gate=gate, amplitude_gate=gate)
    return fwd


def load_manifest() -> list[dict[str, Any]]:
    d = json.loads((RUN_DIR / "capture_manifest.json").read_text(encoding="utf-8"))
    return d["frames"]


_EXPOSURE_CACHE: dict[str, float] = {}


def load_exposure_ms() -> float:
    """冻结采集清单里的 shaping 曝光（ms）；带 bias_counts 的 checkpoint 必须传入。"""
    if "ms" not in _EXPOSURE_CACHE:
        d = json.loads((RUN_DIR / "capture_manifest.json").read_text(encoding="utf-8"))
        ms = float(d["exposure_window"]["exposure_ms"])
        if not np.isfinite(ms) or ms <= 0:
            raise ValueError(f"清单曝光非法: {ms}")
        _EXPOSURE_CACHE["ms"] = ms
    return _EXPOSURE_CACHE["ms"]


def sample_window(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.asarray(frame, dtype=np.float64)[xy[..., 1].astype(int), xy[..., 0].astype(int)]


def frame_for_label(frames: list[dict[str, Any]], label: str) -> np.ndarray:
    hits = [f for f in frames if f["label"] == label and f.get("role") in ("self", "transfer", "zero", "flat")]
    if not hits:
        raise KeyError(f"manifest 找不到 label={label}")
    # 两次重复取第一帧（复现口径固定）
    f = sorted(hits, key=lambda r: r["path"])[0]
    return np.load(RUN_DIR / f["path"])


def phase_grid(shape: str, variant: str, grid_size: int | None = None) -> np.ndarray:
    """返回 (控制相位, 目标)。若给定 grid_size，按复指数线性插值把历史 384
    控制网格重采样到 checkpoint 的控制网格，避免命令网格与 frozen 前向网格不一致。"""
    z = np.load(PHASES_DIR / f"{shape}_{variant}.npz")
    phase = np.asarray(z["model_phase"], dtype=np.float64)
    if grid_size is not None:
        size = int(grid_size)
        if size < 2:
            raise ValueError(f"grid_size 须 ≥2，实际 {size}")
        if phase.shape[0] != size or phase.shape[1] != size:
            scale = size / float(phase.shape[0])
            # 在复指数上插值，正确处理 2π 包裹相位，避免跨 ±π 跳变。
            complex_grid = ndi_zoom(np.exp(1j * phase), (scale, scale),
                                    order=1, mode="nearest")
            phase = np.angle(complex_grid)
    return phase, np.asarray(z["target"], dtype=np.float32)


def physical_intensity(fwd: FrozenDefocusForward, phase: np.ndarray,
                       gain0: float, bg0: float,
                       exposure_ms: float | None = None) -> np.ndarray:
    """predict → 去掉 checkpoint 固化的 gain/bg，回到纯物理强度（≥0）。"""
    t = torch.as_tensor(np.asarray(phase, dtype=np.float32), device=fwd.device)
    exp = load_exposure_ms() if exposure_ms is None else float(exposure_ms)
    with torch.no_grad():
        out = fwd.predict(t, exposure_ms=exp)
    im = out[0].detach().cpu().numpy().astype(np.float64)
    return np.clip((im - bg0) / gain0, 0.0, None)


# --------------------------------------------------------------------------- 强度侧层
@dataclass
class Nuisance:
    exposure_gain: float = 1.0
    pedestal: float = 0.0
    zero_level: float = 0.0
    psf_sigma: float = 0.0


def _gaussian_kernel2d(sigma: float, device: str, dtype: torch.dtype) -> torch.Tensor:
    if sigma <= 0:
        return None
    r = int(np.ceil(3 * sigma))
    g = torch.arange(-r, r + 1, dtype=dtype, device=device)
    k = torch.exp(-0.5 * (g / sigma) ** 2)
    k = k / k.sum()
    return (k[:, None] * k[None, :])[None, None]


def render_torch(ip: torch.Tensor, theta: Nuisance, zero_xy: tuple[float, float],
                 device: str) -> torch.Tensor:
    """强度侧后处理（可微）：纯物理强度 → 曝光/台基/零级/PSF → 未扣减强度。"""
    h, w = ip.shape[-2], ip.shape[-1]
    img = ip * theta.exposure_gain + theta.pedestal
    if theta.zero_level > 0:
        gy = torch.arange(h, dtype=ip.dtype, device=device) - zero_xy[1]
        gx = torch.arange(w, dtype=ip.dtype, device=device) - zero_xy[0]
        z = theta.zero_level * torch.exp(-0.5 * (
            gy[:, None] ** 2 + gx[None, :] ** 2) / (18.0 ** 2))
        img = img + z
    if theta.psf_sigma > 0:
        k = _gaussian_kernel2d(theta.psf_sigma, device, ip.dtype)
        img = torch.nn.functional.conv2d(img[None, None], k, padding=k.shape[-1] // 2)[0, 0]
    return img


ZERO_SIGMA_WIN_PX = 18.0          # 零级模型固定宽度（窗口 px），不是拟合参数
PSF_SIGMA_GRID = (0.0, 2.0, 4.0, 6.0, 9.0, 12.0)  # 窗口 px


def _zero_gauss(h: int, w: int, zero_xy: tuple[float, float]) -> np.ndarray:
    gy = np.arange(h, dtype=np.float64) - zero_xy[1]
    gx = np.arange(w, dtype=np.float64) - zero_xy[0]
    return np.exp(-0.5 * (gy[:, None] ** 2 + gx[None, :] ** 2) / ZERO_SIGMA_WIN_PX ** 2)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    av = (a - a.mean()).reshape(-1)
    bv = (b - b.mean()).reshape(-1)
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float((av * bv).sum() / denom) if denom > 1e-9 else 0.0


def fit_nuisance(phys_cache: dict[str, np.ndarray], measured: dict[str, np.ndarray],
                 zero_xy: tuple[float, float], device: str, steps: int = 0,
                 psf_sigma_grid: tuple[float, ...] | None = None,
                 enforce_nonnegative: bool = True) -> tuple[Nuisance, dict[str, Any]]:
    """few-shot 拟合强度侧 nuisance；只吃 (相位→物理强度, 实测远场) 锚点。

    ``exposure_gain`` / ``pedestal`` / ``zero_level`` 对强度是线性的，直接解一个
    联合最小二乘（比 Adam 从 gain=1 爬到 ~1e3 稳定且可复现）；``psf_sigma`` 非
    线性，在固定小网格上扫描，取未扣减 Pearson 最大者。``steps`` 保留仅为兼容
    旧命令行，不参与计算。``psf_sigma_grid`` 可显式覆盖扫描网格：PSF-aware 变体
    在冻结前向已含实测低通后传 ``(0.0,)``，避免强度侧二次模糊。
    默认 ``enforce_nonnegative=True`` 使用非负最小二乘；置 False 可复现旧的
    无约束最小二乘（仅作诊断对照，其负增益结果不得进入冻结判定）。
    """
    from scipy.optimize import nnls

    keys = sorted(set(phys_cache) & set(measured))
    if not keys:
        raise ValueError("few-shot 锚点为空")
    h, w = phys_cache[keys[0]].shape
    zg = _zero_gauss(h, w, zero_xy)
    ys = [np.asarray(measured[k], dtype=np.float64).reshape(-1) for k in keys]
    y_all = np.concatenate(ys)

    grid = PSF_SIGMA_GRID if psf_sigma_grid is None else tuple(float(v) for v in psf_sigma_grid)
    if not grid:
        raise ValueError("psf_sigma_grid 不能为空")
    best: tuple[float, Nuisance] | None = None
    for sig in grid:
        ones = np.ones((h, w), dtype=np.float64)
        if sig > 0:
            ones_blur = gaussian_filter(ones, sig, truncate=3.0, mode="constant", cval=0.0)
        else:
            ones_blur = ones
        cols = []
        for key in keys:
            phys = np.asarray(phys_cache[key], dtype=np.float64)
            if sig > 0:
                # 与 render_torch 的合成顺序一致：模糊作用于各加性分量。
                phys = gaussian_filter(phys, sig, truncate=3.0, mode="constant", cval=0.0)
                zg_blur = gaussian_filter(zg, sig, truncate=3.0, mode="constant", cval=0.0)
            else:
                zg_blur = zg
            cols.append(np.stack([phys.reshape(-1), ones_blur.reshape(-1),
                                  zg_blur.reshape(-1)], axis=1))
        X = np.concatenate(cols, axis=0)
        if enforce_nonnegative:
            coef, _ = nnls(X, y_all)
        else:
            coef, *_ = np.linalg.lstsq(X, y_all, rcond=None)
        gain, ped, zero = float(coef[0]), float(coef[1]), float(coef[2])
        theta = Nuisance(exposure_gain=gain, pedestal=ped,
                         zero_level=max(zero, 0.0), psf_sigma=float(sig))
        prs = []
        for key in keys:
            pred = render_torch(
                torch.as_tensor(np.asarray(phys_cache[key], dtype=np.float64), device=device),
                theta, zero_xy, device).detach().cpu().numpy().astype(np.float64)
            prs.append(_pearson(pred, np.asarray(measured[key], dtype=np.float64)))
        score = float(np.mean(prs))
        if best is None or score > best[0]:
            best = (score, theta)

    theta = best[1]  # type: ignore[index]
    qual = {}
    for key in keys:
        pred = render_torch(
            torch.as_tensor(np.asarray(phys_cache[key], dtype=np.float64), device=device),
            theta, zero_xy, device).detach().cpu().numpy().astype(np.float64)
        m = np.asarray(measured[key], dtype=np.float64)
        qual[key] = dict(pearson=_pearson(pred, m), total_ratio=float(pred.sum() / m.sum()))
    # 可辨识性诊断（并列诊断，不改写冻结判据）
    sig = float(theta.psf_sigma)
    diag_cols = []
    ones_d = np.ones((h, w), dtype=np.float64)
    if sig > 0:
        ones_d = gaussian_filter(ones_d, sig, truncate=3.0, mode="constant", cval=0.0)
    for key in keys:
        phys = np.asarray(phys_cache[key], dtype=np.float64)
        if sig > 0:
            phys = gaussian_filter(phys, sig, truncate=3.0, mode="constant", cval=0.0)
            zg_d = gaussian_filter(zg, sig, truncate=3.0, mode="constant", cval=0.0)
        else:
            zg_d = zg
        diag_cols.append(np.stack([phys.reshape(-1), ones_d.reshape(-1), zg_d.reshape(-1)], axis=1))
    Xd = np.concatenate(diag_cols, axis=0)
    sv = np.linalg.svd(Xd, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else float("inf")
    col_norm = np.maximum(np.linalg.norm(Xd, axis=0), 1e-12)
    corr = (Xd / col_norm).T @ (Xd / col_norm)
    off = [abs(float(corr[i, j])) for i in range(3) for j in range(i + 1, 3)
           if np.isfinite(corr[i, j])]
    max_corr = max(off) if off else 0.0
    gain_ok = bool(theta.exposure_gain > 1e-9)
    identifiable = bool(gain_ok and np.isfinite(cond) and cond <= 1e4)
    pedestal_zero_collinear = bool(max_corr > 0.99)
    return theta, dict(keys=list(keys), quality=qual,
                       params=dict(exposure_gain=theta.exposure_gain, pedestal=theta.pedestal,
                                   zero_level=theta.zero_level, psf_sigma=theta.psf_sigma),
                       psf_sigma_grid=list(grid),
                       identifiability=dict(cond=cond, max_abs_corr=max_corr,
                                            gain_positive=gain_ok, identifiable=identifiable,
                                            pedestal_zero_collinear=pedestal_zero_collinear,
                                            enforce_nonnegative=enforce_nonnegative,
                                            solver="nnls" if enforce_nonnegative else "lstsq"),
                       method="非负最小二乘(gain/pedestal/zero) + PSF 网格扫描 Pearson")


# --------------------------------------------------------------------------- 梯度反演
def invert_phase(fwd: FrozenDefocusForward, params: FrozenDefocusParameters,
                 target: np.ndarray, init_phase: np.ndarray, theta: Nuisance,
                 zero_xy: tuple[float, float], device: str, steps: int = 260,
                 lr: float = 0.06) -> dict[str, Any]:
    """以适配后的可微前向反传梯度，优化目标对应的控制相位。"""
    obj = ShapeObjective(np.asarray(target, dtype=np.float32))
    phase = torch.as_tensor(np.asarray(init_phase, dtype=np.float32), device=device).clone().requires_grad_(True)
    opt = torch.optim.Adam([phase], lr=lr)
    gain0, bg0 = float(params.gain), float(params.background)
    exposure_ms = load_exposure_ms()
    trace: list[dict[str, float]] = []
    t0 = time.time()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        ip = fwd.predict(phase, exposure_ms=exposure_ms)[0]
        ip = torch.clamp((ip - bg0) / gain0, min=0.0)  # 纯物理强度
        img = torch.clamp(render_torch(ip, theta, zero_xy, device), min=0.0)
        loss, parts = obj.evaluate(img, phase)
        loss.backward()
        opt.step()
        if i % 40 == 0 or i == steps - 1:
            trace.append(dict(step=i, loss=float(loss.detach()),
                              ee_roi=float(parts.get("ee_roi", 0.0))))
    final = phase.detach().cpu().numpy().astype(np.float64)
    with torch.no_grad():
        ip = fwd.predict(phase.detach().requires_grad_(False), exposure_ms=exposure_ms)[0]
        ip = torch.clamp((ip - bg0) / gain0, min=0.0)
        img = torch.clamp(render_torch(ip, theta, zero_xy, device), min=0.0)
    img_np = img.detach().cpu().numpy().astype(np.float64)
    return dict(phase_model=final, image=img_np, metrics=image_metrics(img_np, obj),
                loss_trace=trace, seconds=time.time() - t0)


def render_predicted(fwd: FrozenDefocusForward, params: FrozenDefocusParameters,
                     phase: np.ndarray, theta: Nuisance,
                     zero_xy: tuple[float, float], device: str,
                     gate_on: bool = True, native: bool = False) -> np.ndarray:
    """给定加载相位预测未扣减远场帧。

    ``gate_on=False`` 用无门控 checkpoint 前向；``native=True`` 直接取 checkpoint
    原始 ``predict`` 输出（不剥 gain/bg，不套强度侧层），是“未适配”基线。
    """
    if gate_on:
        src = fwd
    else:
        src = FrozenDefocusForward(params, np.asarray(fwd.camera_xy), device=device)
    if native:
        with torch.no_grad():
            img = src.predict(
                torch.as_tensor(np.asarray(phase, dtype=np.float32), device=device),
                exposure_ms=load_exposure_ms())[0]
        return img.detach().cpu().numpy().astype(np.float64)
    ip = physical_intensity(src, phase, float(params.gain), float(params.background))
    with torch.no_grad():
        img = torch.clamp(render_torch(
            torch.as_tensor(ip, dtype=torch.float32, device=device), theta, zero_xy, device), min=0.0)
    return img.detach().cpu().numpy().astype(np.float64)


def forward_fidelity(pred: np.ndarray, meas: np.ndarray) -> dict[str, float]:
    """前向对实测的拟合质量：未扣减 Pearson + 总量比（冻结判读口径）。"""
    pv = (pred - pred.mean()).reshape(-1)
    mv = (meas - meas.mean()).reshape(-1)
    denom = float(np.linalg.norm(pv) * np.linalg.norm(mv))
    return dict(pearson=float((pv * mv).sum() / denom) if denom > 1e-9 else 0.0,
                total_ratio=float(pred.sum() / meas.sum()))


# --------------------------------------------------------------------------- 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout", default="cross", choices=SHAPES)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fit-steps", type=int, default=240)
    ap.add_argument("--invert-steps", type=int, default=260)
    ap.add_argument("--fewshot-shapes", default=None,
                    help="逗号分隔的适配形状（不得含留出形状）；缺省取前 3 个非留出形状")
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PHASE_OUT.mkdir(parents=True, exist_ok=True)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    params, xy = load_checkpoint(device)
    gain0, bg0 = float(params.gain), float(params.background)
    grid_size = int(params.grid_size)
    frames = load_manifest()
    knee = json.loads(KNEE_FILE.read_text(encoding="utf-8"))

    # 零级位置：平场质心（实测），窗口坐标由 camera_xy 反推
    flat = frame_for_label(frames, "flat_pre")
    flat_c = np.asarray(flat, dtype=np.float64)
    fy, fx = np.unravel_index(int(np.argmax(flat_c)), flat_c.shape)
    # 最近 camera_xy 采样点作为 zero_xy（窗口像素坐标）
    d = (xy[..., 0] - fx) ** 2 + (xy[..., 1] - fy) ** 2
    zi, zj = np.unravel_index(int(np.argmin(d)), d.shape)
    zero_xy = (float(zj), float(zi))
    print(f"[setup] device={device} gain0={gain0:.3f} bg0={bg0:.3f} zero_xy(win)={zero_xy}")

    # few-shot 锚点：(相位, 实测 self 帧)。留出形状用 seed 相位作反演初始化，
    # 但它的实测帧不参与 nuisance 拟合（严格留出）。
    if args.fewshot_shapes:
        adapt_shapes = [s.strip() for s in args.fewshot_shapes.split(",") if s.strip()]
        if args.holdout in adapt_shapes or any(s not in SHAPES for s in adapt_shapes):
            raise ValueError(f"--fewshot-shapes 非法或含留出形状: {adapt_shapes}")
    else:
        adapt_shapes = [s for s in SHAPES if s != args.holdout][:3]
    fewshot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in adapt_shapes:
        mp, _ = phase_grid(s, "seed", grid_size)
        fewshot[s] = (mp, sample_window(frame_for_label(frames, f"{s}_seed_self"), xy))
    print(f"[few-shot] 适配形状={adapt_shapes}，留出={args.holdout}")

    # ---- 层 1+2：R 锚点扫描 + few-shot 适配
    scan: list[dict[str, Any]] = []
    best: tuple[float, Nuisance, dict[str, Any], FrozenDefocusForward, float] | None = None
    for R in RADIUS_ANCHORS:
        t0 = time.time()
        fwd = build_forward(params, xy, R, device)
        phys = {k: physical_intensity(fwd, p, gain0, bg0) for k, (p, _) in fewshot.items()}
        meas = {k: m for k, (_, m) in fewshot.items()}
        theta, info = fit_nuisance(phys, meas, zero_xy, device, steps=args.fit_steps)
        pear = np.mean([info["quality"][k]["pearson"] for k in info["keys"]])
        tr = np.mean([info["quality"][k]["total_ratio"] for k in info["keys"]])
        row = dict(radius_panel_px=R, mean_pearson=float(pear), mean_total_ratio=float(tr),
                   seconds=time.time() - t0, nuisance=info)
        scan.append(row)
        print(f"[scan] R={R:6.1f}  pearson={pear:.4f}  total_ratio={tr:.3f}  "
              f"exp_gain={theta.exposure_gain:.1f} ped={theta.pedestal:.2f} "
              f"zero={theta.zero_level:.2f} psf={theta.psf_sigma:.3f}")
        if best is None or pear > best[0]:
            best = (pear, theta, info, fwd, R)

    _, theta, adapt_info, fwd, best_R = best  # type: ignore[misc]
    _dump("radius_scan.json", dict(
        anchors=list(RADIUS_ANCHORS), physical_radius=PHYSICAL_RADIUS,
        scan=scan, selected_radius=best_R,
        knee_evidence=dict(radii=knee["knee"]["radii"], e_ratio=knee["knee"]["e_ratio"],
                           r_50_px=knee["knee"]["r_50_px"], r_diff_px=knee["knee"]["r_diff_px"],
                           classification=knee["knee"]["classification"]),
        note="R 为 few-shot 在线适配参数；扫描曲线为实测 E(r)/E(0)，降 50% 半径>420、一阶差分峰位置~90-135；"
             "降 50% 半径为 NaN(>扫描上限)，不能据此估计 R。选定 R 依据 few-shot 远场 Pearson。",
    ))

    # ---- 层 2 验证：留出形状的前向保真度（before=raw checkpoint 无门控无 nuisance，
    # after=适配后前向）。留出帧从未参与 nuisance 拟合，构成真正的留出检验。
    hold_mp, hold_target = phase_grid(args.holdout, "seed", grid_size)
    hold_meas = sample_window(frame_for_label(frames, f"{args.holdout}_seed_self"), xy)
    before = forward_fidelity(
        render_predicted(fwd, params, hold_mp, Nuisance(), zero_xy, device,
                         gate_on=False, native=True), hold_meas)
    after = forward_fidelity(
        render_predicted(fwd, params, hold_mp, theta, zero_xy, device, gate_on=True), hold_meas)
    print(f"[holdout-forward] {args.holdout}: before P={before['pearson']:.4f} "
          f"ratio={before['total_ratio']:.3f} | after P={after['pearson']:.4f} "
          f"ratio={after['total_ratio']:.3f}")

    # ---- 层 3：反演。留出目标 + 若干已见目标作对照，均只输出离线模型指标。
    baselines = {}
    for label, phase_in, target in [
        (f"{args.holdout}_seed", hold_mp, hold_target),
    ]:
        inv = invert_phase(fwd, params, target, phase_in, theta, zero_xy, device,
                           steps=args.invert_steps)
        baselines[label] = inv
        grid = inv["phase_model"]
        panel = np.ascontiguousarray(to_panel(grid), dtype=np.float64)
        assert panel.shape == (SLM_PANEL_H, SLM_PANEL_W)
        np.save(PHASE_OUT / f"{label}_inverted_phase_rad.npy", panel, allow_pickle=False)
        gray993 = np.mod(np.rint(panel / (2 * np.pi) * TWO_PI_GRAY_1064), TWO_PI_GRAY_1064 + 1).astype(np.uint16)
        np.save(PHASE_OUT / f"{label}_inverted_gray993.npy", gray993, allow_pickle=False)
        print(f"[invert] {label}: EE_ROI={inv['metrics']['ee_roi']:.4f} "
              f"CV={inv['metrics']['cv']:.4f} P={inv['metrics']['target_pearson']:.4f} "
              f"({inv['seconds']:.1f}s)")

    # 半径锚点不敏感性：在 3 个候选 R 上用各自 few-shot nuisance 反演同一留出目标，
    # 比较模型指标离散度（说明选定 R 不是孤点）。
    radius_sensitivity = []
    for R in sorted({PHYSICAL_RADIUS, float(best_R), 360.0}):
        fwd_r = build_forward(params, xy, R, device)
        phys_r = {k: physical_intensity(fwd_r, p, gain0, bg0) for k, (p, _) in fewshot.items()}
        theta_r, _ = fit_nuisance(phys_r, {k: m for k, (_, m) in fewshot.items()},
                                  zero_xy, device, steps=args.fit_steps)
        inv_r = invert_phase(fwd_r, params, hold_target, hold_mp, theta_r, zero_xy, device,
                             steps=args.invert_steps)
        radius_sensitivity.append(dict(radius_panel_px=R,
                                       nuisance=theta_r.__dict__.copy(),
                                       metrics=inv_r["metrics"]))
        print(f"[R-sens] R={R:.0f}: EE={inv_r['metrics']['ee_roi']:.4f} "
              f"CV={inv_r['metrics']['cv']:.4f} P={inv_r['metrics']['target_pearson']:.4f}")

    # 对照：未适配前向（R=262、无强度侧微调）对同一留出目标的反演；0 相位；transfer 帧。
    fwd_raw = build_forward(params, xy, PHYSICAL_RADIUS, device)
    theta_raw = Nuisance()
    inv_raw = invert_phase(fwd_raw, params, hold_target, hold_mp, theta_raw, zero_xy, device,
                           steps=args.invert_steps)
    obj_h = ShapeObjective(np.asarray(hold_target, dtype=np.float32))

    # 对照 1：0 相位 far-field（适配前向，未扣减，模型空间）
    z0 = np.zeros((grid_size, grid_size), dtype=np.float64)
    ip0 = physical_intensity(fwd, z0, gain0, bg0)
    with torch.no_grad():
        img0 = torch.clamp(render_torch(
            torch.as_tensor(ip0, dtype=torch.float32, device=device), theta, zero_xy, device), min=0.0)
    m0 = image_metrics(img0.detach().cpu().numpy().astype(np.float64), obj_h)

    # 对照 2：真正的 transfer shaping 基线——迁移优化器同一冻结前向下的 ``final``
    # 相位，经同一适配前向/同一强度侧层预测（模型空间，同曝光归一口径）。
    # 注意：采集批次里标签 ``*_transfer`` 的帧是 32 周期 blaze 几何对照，不是
    # transfer shaping 算法输出，绝不能当 shaping 基线（见采集报告 §10.1）。
    transfer_final, _ = phase_grid(args.holdout, "final", grid_size)
    transfer_pred = render_predicted(fwd, params, transfer_final, theta, zero_xy, device,
                                     gate_on=True, native=False)
    m_transfer = image_metrics(transfer_pred, obj_h)

    # 对照 3：采集批次的 blaze 几何对照帧（实测，未扣减），仅作几何对照，不作 shaping 基线。
    blaze = sample_window(frame_for_label(frames, f"{args.holdout}_seed_transfer"), xy)
    m_blaze = image_metrics(blaze, obj_h)

    _dump("validation.json", dict(
        holdout=args.holdout,
        selected_radius=best_R,
        adaptation=adapt_info,
        heldout_forward_fidelity=dict(
            before_unadapted=before, after_adapted=after,
            note="留出形状 seed 帧从未进入 nuisance 拟合；before=checkpoint 无门控+无强度侧层，"
                 "after=选定 R 门控+拟合强度侧层；冻结判读未扣减。"),
        inverted=baselines,
        radius_sensitivity=radius_sensitivity,
        raw_forward=dict(metrics=inv_raw["metrics"], loss_trace=inv_raw["loss_trace"]),
        zero_phase=dict(metrics=m0),
        transfer_shaping=dict(metrics=m_transfer,
                              note="迁移优化器 final 相位经同一适配前向预测（模型空间）；"
                                   "真正的 transfer shaping 算法基线。"),
        blaze_geometric_control=dict(metrics=m_blaze,
                                     note="采集批次 *_transfer 标签帧，实为 32 周期水平 blaze 几何对照，"
                                          "非 transfer shaping 输出，仅作几何对照不参与成形判定。"),
        diagnostics=dict(
            note="扣台基/扣零级只进诊断表；判定用未扣减 EE_ROI/core CV/Pearson。",
            pedestal=theta.pedestal, zero_level=theta.zero_level,
            psf_sigma=theta.psf_sigma, exposure_gain=theta.exposure_gain,
        ),
        phase_encoding=dict(
            phase_dtype="float64", phase_shape=[SLM_PANEL_H, SLM_PANEL_W],
            physical_two_pi_gray_1064nm=TWO_PI_GRAY_1064,
            driver_gray_scale=DRIVER_GRAY_SCALE,
            gray993_formula="mod(round(phase_rad/(2*pi)*993), 994)",
            note="相位盘为 raw 弧度；加载走 create_phase_from_array（编码标度 1023）；"
                 "993 为设备读数诊断口径，二者不得混用。",
        ),
        device=device,
    ))

    # 输出文件清单
    phash = {}
    for p in sorted(PHASE_OUT.glob("*.npy")):
        phash[p.name] = dict(sha256=_sha256(p), bytes=p.stat().st_size)
    _dump("manifest.json", dict(
        checkpoint_sha256=_sha256(CHECKPOINT),
        phases=phash,
        scripts=dict(self=Path(__file__).name),
        fft_source="FrozenDefocusForward.predict only; no second FFT",
        offline=True,
    ))
    print("[done] 全部产物写入", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
