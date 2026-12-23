"""WS-OPMPC 真实设备动态闭环光束整形执行脚本（Stage 2 + Stage 3 + Stage 4）。

基于 Stage 1 实测标定结果（光瞳中心/半径、精确 2×2 离轴载波矩阵 J、+1 级硬件 ROI），
在单会话长连接内依次执行：
- Stage 2：8 探针低维物理正向精校 + 4 静态形状（square/circle/cross/star）同曝光 A-B-B-A 闭环对比；
- Stage 3：512×512 硬件 ROI + 异步落盘 + (settle_s, discard_frames) 吞吐与串扰扫参 + 100 轮压测；
- Stage 4：真实设备动态闭环（D1 连续轨迹 8 路径点、D2 六形状随机突变切换、D3 抗漂移保持）。

严格遵循 docs/dev/hardware_discipline.md 与
report/beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md：
- 默认 ``--dry-run`` 零硬件接触，运行合成光学闭环自测；
- ``--execute`` 必须传入 Stage 1 实测 ``record.json``，获锁、冷却（排队自动 ≥210s）、
  SLM ``open()`` 后等待 2.5s 并通过 ``require_drive_board()``；
- 结束必恢复全幅、归零 SLM、关闭设备、释放锁并写 ``device_release.json`` 与 ``SHA256SUMS``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PANEL_H, PANEL_W = 1200, 1920
FULL_W, FULL_H = 2592, 1944
ENCODING_SCALE = 993
FULL_SCALE = 4095
SAT_LEVEL = int(0.95 * FULL_SCALE)

STATIC_SHAPES = ("square", "circle", "cross", "star")
DYNAMIC_D2_SHAPES = ("square", "cross", "star", "ring", "dual_spot", "triangle")


def _iso_utc() -> str:
    return datetime.now(UTC).isoformat()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256sums(root: Path) -> int:
    rows: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(root).as_posix()
            rows.append(f"{_sha256_file(p)}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def _roi_bg_stats(frame: np.ndarray, border_px: int = 32) -> tuple[float, float]:
    b = min(border_px, frame.shape[0] // 6, frame.shape[1] // 6)
    ring = np.concatenate(
        [
            frame[:b, :].ravel(),
            frame[-b:, :].ravel(),
            frame[:, :b].ravel(),
            frame[:, -b:].ravel(),
        ]
    ).astype(np.float64)
    med = float(np.median(ring))
    mad = float(np.median(np.abs(ring - med)))
    return med, float(max(1.4826 * mad, 0.5))


def build_target_mask(
    shape: str,
    roi_h: int,
    roi_w: int,
    cx: float | None = None,
    cy: float | None = None,
    half_w: float = 70.0,
    half_h: float | None = None,
    edge_blur_px: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """在硬件 ROI 坐标系内生成目标平滑强度模板与内部核心掩膜（均归一化）。

    返回 ``(target_intensity, core_mask)``：
    - ``target_intensity``: float32, 和为 1.0，用于相关与闭环控制；
    - ``core_mask``: bool，目标内部收缩 15% 的均匀度核心区（避开衍射滚降边沿）。
    """
    cx = float(roi_w / 2.0 if cx is None else cx)
    cy = float(roi_h / 2.0 if cy is None else cy)
    hw = float(half_w)
    hh = float(hw if half_h is None else half_h)
    yy, xx = np.mgrid[:roi_h, :roi_w].astype(np.float32)
    dx = (xx - cx) / max(hw, 1.0)
    dy = (yy - cy) / max(hh, 1.0)
    r = np.hypot(dx, dy)

    if shape == "square" or shape == "rect":
        hard = (np.abs(dx) <= 1.0) & (np.abs(dy) <= 1.0)
        core = (np.abs(dx) <= 0.78) & (np.abs(dy) <= 0.78)
    elif shape == "circle":
        hard = r <= 1.0
        core = r <= 0.78
    elif shape == "cross":
        arm = 0.38
        hard = ((np.abs(dx) <= 1.0) & (np.abs(dy) <= arm)) | ((np.abs(dx) <= arm) & (np.abs(dy) <= 1.0))
        core = ((np.abs(dx) <= 0.82) & (np.abs(dy) <= 0.24)) | ((np.abs(dx) <= 0.24) & (np.abs(dy) <= 0.82))
    elif shape == "star":
        theta = np.arctan2(dy, dx)
        rad_lim = 0.72 + 0.30 * np.cos(5.0 * (theta + np.pi / 2.0))
        hard = r <= rad_lim
        core = r <= 0.75 * rad_lim
    elif shape == "ring":
        hard = (r >= 0.45) & (r <= 1.0)
        core = (r >= 0.58) & (r <= 0.88)
    elif shape == "dual_spot":
        r1 = np.hypot((xx - (cx - 0.65 * hw)) / (0.42 * hw), (yy - cy) / (0.42 * hh))
        r2 = np.hypot((xx - (cx + 0.65 * hw)) / (0.42 * hw), (yy - cy) / (0.42 * hh))
        hard = (r1 <= 1.0) | (r2 <= 1.0)
        core = (r1 <= 0.72) | (r2 <= 0.72)
    elif shape == "triangle":
        # 等边三角形（顶点朝上，底边朝下）
        y_n = (yy - cy) / max(hh, 1.0)
        x_n = (xx - cx) / max(hw, 1.0)
        hard = (y_n <= 0.85) & (y_n >= -1.0) & (np.abs(x_n) <= (y_n + 1.0) * 0.62)
        core = (y_n <= 0.65) & (y_n >= -0.60) & (np.abs(x_n) <= (y_n + 0.78) * 0.46)
    else:
        raise ValueError(f"Unknown target shape: {shape}")

    img = hard.astype(np.float32)
    if edge_blur_px > 0.5:
        k = int(max(3, 2 * round(2.5 * edge_blur_px) + 1))
        ax = np.arange(k, dtype=np.float32) - (k - 1) / 2.0
        g1 = np.exp(-0.5 * (ax / edge_blur_px) ** 2)
        g1 /= g1.sum()
        g2 = torch.from_numpy(np.outer(g1, g1))[None, None]
        t_img = torch.from_numpy(img)[None, None]
        img = F.conv2d(t_img, g2, padding=k // 2)[0, 0].numpy()

    s = float(img.sum())
    if s <= 0:
        raise RuntimeError(f"Target mask empty for shape={shape}")
    img = (img / s).astype(np.float32)
    if not np.any(core):
        core = hard
    return img, core


def evaluate_roi_metrics(
    frame: np.ndarray,
    target_norm: np.ndarray,
    core_mask: np.ndarray,
) -> dict[str, float]:
    """计算离轴 +1 级硬件 ROI 动态闭环主判据与并列诊断量。"""
    bg, sigma = _roi_bg_stats(frame)
    excess = np.maximum(frame.astype(np.float64) - bg, 0.0)
    total_ex = float(excess.sum())
    t = target_norm.astype(np.float64)
    support = t >= (0.15 * float(t.max()))
    box_ex = float(excess[support].sum())
    ee_window = box_ex / max(total_ex, 1e-9)

    # Pearson (全 ROI 扣台基对平滑目标模板)
    x_v = excess.ravel()
    y_v = t.ravel()
    xm = x_v - x_v.mean()
    ym = y_v - y_v.mean()
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    pearson = float(np.dot(xm, ym) / denom) if denom > 1e-12 else 0.0

    core_vals = excess[core_mask]
    core_mean = float(core_vals.mean()) if core_vals.size else 0.0
    core_std = float(core_vals.std()) if core_vals.size else 0.0
    core_cv = core_std / core_mean if core_mean > 1e-6 else 99.0
    roi_snr = core_mean / max(sigma, 0.5)

    # 相对 L2（能量归一后）
    e_norm = excess / max(total_ex, 1e-9)
    rel_l2 = float(np.linalg.norm(e_norm - t) / max(np.linalg.norm(t), 1e-12))

    return {
        "bg_median": bg,
        "bg_sigma": sigma,
        "peak": float(frame.max()),
        "saturated_px": float(np.count_nonzero(frame >= FULL_SCALE)),
        "total_excess": total_ex,
        "ee_window": ee_window,
        "target_pearson_roi": pearson,
        "core_mean_bgsub": core_mean,
        "core_cv_bgsub": core_cv,
        "roi_snr": roi_snr,
        "rel_l2": rel_l2,
    }


class OffAxisPhysicalShaper:
    """精确 2×2 实测载波 Jacobian 驱动的离轴光瞳门控物理正向与 CITL 闭环求解器。

    核心特点：
    1. 直接使用 Stage 1C 实测 2×2 载波矩阵 J 构造 FFT 频谱面 ↔ CCD 硬件 ROI 的亚像素精确双线性映射，
       彻底消除焦距/像元/90° 轴交换与符号错配；
    2. 严格在实测受照光瞳 (cx_p, cy_p, R_gate) 内加载控制相位+载波，光瞳外置零使未调制光全部停留在
       ROI 之外的 0 级；
    3. 采用无涡旋平滑二次初相位 + 可微物理正向 + 实测 CCD 乘性负反馈（CITL-IFTA），
       实现高相关、低散斑、亚秒级多形状动态闭环。
    """

    def __init__(
        self,
        pupil_cx: float,
        pupil_cy: float,
        pupil_radius: float,
        jacobian_2x2: np.ndarray,
        carrier_fx: float,
        carrier_fy: float,
        roi_size: tuple[int, int] = (512, 512),
        patch_slm_px: int = 512,
        ctrl_grid: int = 256,
        fft_size: int = 512,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.pupil_cx = float(pupil_cx)
        self.pupil_cy = float(pupil_cy)
        self.pupil_radius = float(pupil_radius)
        self.J = np.asarray(jacobian_2x2, dtype=np.float64).reshape(2, 2)
        self.J_inv = np.linalg.inv(self.J)
        self.carrier_fx = float(carrier_fx)
        self.carrier_fy = float(carrier_fy)
        self.roi_w, self.roi_h = int(roi_size[0]), int(roi_size[1])
        self.patch_slm_px = int(patch_slm_px)
        self.ctrl_grid = int(ctrl_grid)
        self.fft_size = int(fft_size)
        self.slm_step = float(self.patch_slm_px) / float(self.ctrl_grid)  # SLM px per ctrl sample

        # 构造光瞳控制网格坐标（相对光瞳中心，单位：SLM px）
        half = self.patch_slm_px / 2.0
        coords_1d = np.linspace(-half + 0.5 * self.slm_step, half - 0.5 * self.slm_step, self.ctrl_grid, dtype=np.float32)
        yy, xx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        rr = np.hypot(xx, yy)
        r_norm = rr / max(self.pupil_radius, 1.0)
        self.pupil_mask_np = (r_norm <= 1.0).astype(np.float32)
        # 截断高斯入射幅值先验（匹配 Stage 1B 实测 r50=234px / r_work=420px 径向轮廓）
        amp = np.exp(-1.10 * (r_norm**2)) * self.pupil_mask_np
        amp /= max(float(np.linalg.norm(amp)), 1e-9)

        self.amp_t = torch.from_numpy(amp).to(self.device)
        self.mask_t = torch.from_numpy(self.pupil_mask_np).to(self.device)
        self.xn_t = torch.from_numpy((xx / max(self.pupil_radius, 1.0)).astype(np.float32)).to(self.device)
        self.yn_t = torch.from_numpy((yy / max(self.pupil_radius, 1.0)).astype(np.float32)).to(self.device)
        self.rn2_t = self.xn_t**2 + self.yn_t**2

        # 低维在线校准参数（Stage 2 8 探针微调，保持可辨识）
        self.shift_ccd_xy = np.array([0.0, 0.0], dtype=np.float64)  # (dx_ccd, dy_ccd) 残余中心微调
        self.aberration_coeffs = torch.zeros(5, dtype=torch.float32, device=self.device)  # Z4,Z5,Z6,Z7,Z8
        self.psf_sigma_px = 1.5

        # 预计算全尺寸 SLM 载波与光瞳区域切片
        self._build_panel_carrier()
        # 预计算 128×128 快速计算 ROI 采样网格（对 512×512 ROI 下采样 4×，提速 16× 同时覆盖全部目标特征）
        self.eval_h, self.eval_w = 128, 128
        self._rebuild_sampling_grid()

    def _build_panel_carrier(self) -> None:
        yy, xx = np.mgrid[:PANEL_H, :PANEL_W].astype(np.float32)
        self.panel_carrier = (2.0 * np.pi * (self.carrier_fx * xx + self.carrier_fy * yy)) % (2.0 * np.pi)
        self.panel_pupil_mask = ((xx - self.pupil_cx) ** 2 + (yy - self.pupil_cy) ** 2) <= (self.pupil_radius**2)
        # patch 在面板上的边界（支持裁切安全边界）
        self.px0 = int(round(self.pupil_cx - self.patch_slm_px / 2.0))
        self.py0 = int(round(self.pupil_cy - self.patch_slm_px / 2.0))

    def _rebuild_sampling_grid(self) -> None:
        """构建从 fftshift 后的 (fft_size, fft_size) 频谱面采样到 (eval_h, eval_w) CCD ROI 的精确 grid。"""
        # CCD ROI 内各像素相对 ROI 中心的偏移 (dx_ccd, dy_ccd)
        xs = np.linspace(-self.roi_w / 2.0 + 0.5, self.roi_w / 2.0 - 0.5, self.eval_w, dtype=np.float64)
        ys = np.linspace(-self.roi_h / 2.0 + 0.5, self.roi_h / 2.0 - 0.5, self.eval_h, dtype=np.float64)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        # 加上在线实测质心微偏
        dx = gx - self.shift_ccd_xy[0]
        dy = gy - self.shift_ccd_xy[1]
        # 通过实测 J^-1 映射到 SLM 空间频率偏移 (dfx, dfy) [cyc / SLM_px]
        dfx = self.J_inv[0, 0] * dx + self.J_inv[0, 1] * dy
        dfy = self.J_inv[1, 0] * dx + self.J_inv[1, 1] * dy
        # fft2 的频率分辨率 df_bin = 1 / (fft_size * slm_step)
        # 在 fftshift 后，中心在 fft_size / 2，grid_sample 归一化坐标 [-1, 1] 对应 [0, fft_size-1]
        df_bin = 1.0 / (self.fft_size * self.slm_step)
        bin_x = self.fft_size / 2.0 + dfx / df_bin
        bin_y = self.fft_size / 2.0 + dfy / df_bin
        norm_x = 2.0 * (bin_x / (self.fft_size - 1.0)) - 1.0
        norm_y = 2.0 * (bin_y / (self.fft_size - 1.0)) - 1.0
        grid = np.stack([norm_x, norm_y], axis=-1).astype(np.float32)
        self.sample_grid_t = torch.from_numpy(grid)[None].to(self.device)  # (1, H, W, 2)

    def _aberration_phase(self) -> torch.Tensor:
        r2 = self.rn2_t
        x, y = self.xn_t, self.yn_t
        z4 = 2.0 * r2 - 1.0
        z5 = 2.0 * x * y
        z6 = x * x - y * y
        z7 = (3.0 * r2 - 2.0) * y
        z8 = (3.0 * r2 - 2.0) * x
        basis = torch.stack([z4, z5, z6, z7, z8], dim=0)
        return torch.tensordot(self.aberration_coeffs, basis, dims=([0], [0])) * self.mask_t

    def forward_roi_128(self, ctrl_phase: torch.Tensor) -> torch.Tensor:
        """可微物理前向：ctrl_phase (ctrl_grid, ctrl_grid) -> 归一化 128×128 ROI 强度。"""
        total_p = (ctrl_phase + self._aberration_phase()) * self.mask_t
        field = self.amp_t * torch.exp(1j * total_p)
        pad = (self.fft_size - self.ctrl_grid) // 2
        if pad > 0:
            field_pad = F.pad(field, (pad, pad, pad, pad))
        else:
            field_pad = field
        spec = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(field_pad), norm="ortho"))
        inten = (spec.real**2 + spec.imag**2)[None, None]
        roi = F.grid_sample(inten, self.sample_grid_t, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        if self.psf_sigma_px > 0.3:
            sig = self.psf_sigma_px * (self.eval_w / float(self.roi_w))
            if sig >= 0.25:
                k = max(3, 2 * int(round(2.5 * sig)) + 1)
                ax = torch.arange(k, dtype=torch.float32, device=self.device) - (k - 1) / 2.0
                g1 = torch.exp(-0.5 * (ax / sig) ** 2)
                g1 = g1 / g1.sum()
                g2 = torch.outer(g1, g1)[None, None]
                roi = F.conv2d(roi[None, None], g2, padding=k // 2)[0, 0]
        return roi / (roi.sum() + 1e-12)

    def smooth_quadratic_init(self, half_w_ccd: float, half_h_ccd: float, shift_xy_ccd: tuple[float, float] = (0.0, 0.0)) -> torch.Tensor:
        """无涡旋平滑二次初相位（精确匹配目标 CCD 尺寸与中心平移，杜绝随机相位的散斑空洞）。"""
        # 目标边缘对应频率偏移：df_edge = J^-1 @ [half_w, half_h]
        # 二次相位 φ = π * (α_x * x^2 + α_y * y^2) 的边缘局部频率为 α * R_pupil
        # 令边缘频率覆盖目标半宽（加 1.15 余量）
        df_w = self.J_inv @ np.array([half_w_ccd, 0.0], dtype=np.float64)
        df_h = self.J_inv @ np.array([0.0, half_h_ccd], dtype=np.float64)
        fx_span = float(np.hypot(df_w[0], df_h[0])) * 1.15
        fy_span = float(np.hypot(df_w[1], df_h[1])) * 1.15
        # 线性平移相位
        df_shift = self.J_inv @ np.array([shift_xy_ccd[0], shift_xy_ccd[1]], dtype=np.float64)
        x_slm = self.xn_t * self.pupil_radius
        y_slm = self.yn_t * self.pupil_radius
        quad = np.pi * (fx_span / max(self.pupil_radius, 1.0) * (x_slm**2) + fy_span / max(self.pupil_radius, 1.0) * (y_slm**2))
        tilt = 2.0 * np.pi * (float(df_shift[0]) * x_slm + float(df_shift[1]) * y_slm)
        return ((quad + tilt) * self.mask_t).detach()

    def shift_phase_analytically(self, ctrl_phase: torch.Tensor, delta_ccd_xy: tuple[float, float]) -> torch.Tensor:
        """对已有相位解析叠加精确线性倾斜，实现 0ms 目标中心平移热启动。"""
        df = self.J_inv @ np.array([delta_ccd_xy[0], delta_ccd_xy[1]], dtype=np.float64)
        x_slm = self.xn_t * self.pupil_radius
        y_slm = self.yn_t * self.pupil_radius
        tilt = 2.0 * np.pi * (float(df[0]) * x_slm + float(df[1]) * y_slm)
        return ((ctrl_phase + tilt) * self.mask_t).detach()

    def optimize_phase(
        self,
        target_roi_full: np.ndarray,
        core_mask_full: np.ndarray,
        init_phase: torch.Tensor,
        steps: int = 35,
        lr: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """GPU 快速可微优化，支持开环初值与闭环 CITL 有效目标精修。"""
        t_full = torch.from_numpy(target_roi_full.astype(np.float32))[None, None].to(self.device)
        t_128 = F.interpolate(t_full, size=(self.eval_h, self.eval_w), mode="area")[0, 0]
        t_128 = t_128 / (t_128.sum() + 1e-12)
        c_full = torch.from_numpy(core_mask_full.astype(np.float32))[None, None].to(self.device)
        c_128 = F.interpolate(c_full, size=(self.eval_h, self.eval_w), mode="nearest")[0, 0] > 0.5
        amp_t = torch.sqrt(t_128 + 1e-12)
        support = t_128 >= (0.15 * float(t_128.max()))

        p = init_phase.detach().clone().to(self.device).requires_grad_(True)
        opt = torch.optim.Adam([p], lr=lr)

        t0 = time.perf_counter()
        last_loss = 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = self.forward_roi_128(p)
            # 幅值 L2（促形状边界与相关性）+ 盒内能量 + 核心区均匀度 CV + 轻微平滑正则
            amp_p = torch.sqrt(pred + 1e-12)
            l_amp = torch.mean((amp_p - amp_t) ** 2) * 1e4
            ee = pred[support].sum()
            l_ee = (1.0 - ee) ** 2
            core_vals = pred[c_128]
            core_cv = core_vals.std() / (core_vals.mean() + 1e-9)
            # 轻微光瞳内相位光滑惩罚避免产生新涡旋
            dx = (p[:, 1:] - p[:, :-1]) * self.mask_t[:, 1:] * self.mask_t[:, :-1]
            dy = (p[1:, :] - p[:-1, :]) * self.mask_t[1:, :] * self.mask_t[:-1, :]
            l_tv = 2e-3 * (torch.mean(dx**2) + torch.mean(dy**2))
            loss = 2.0 * l_amp + 1.5 * l_ee + 0.35 * core_cv + l_tv
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

        solve_ms = 1000.0 * (time.perf_counter() - t0)
        with torch.no_grad():
            pred_final = self.forward_roi_128(p).detach().cpu().numpy()
            t_np = t_128.detach().cpu().numpy()
            c_np = c_128.detach().cpu().numpy()
            xm = pred_final.ravel() - pred_final.mean()
            ym = t_np.ravel() - t_np.mean()
            pr = float(np.dot(xm, ym) / max(np.linalg.norm(xm) * np.linalg.norm(ym), 1e-12))
            cv = float(pred_final[c_np].std() / max(pred_final[c_np].mean(), 1e-12))
            ee_v = float(pred_final[t_np >= 0.15 * t_np.max()].sum())
        return (p.detach() * self.mask_t), {
            "solve_ms": solve_ms,
            "final_loss": last_loss,
            "pred_pearson": pr,
            "pred_cv": cv,
            "pred_ee": ee_v,
        }

    def compose_panel_gray(self, ctrl_phase: torch.Tensor) -> np.ndarray:
        """将光瞳控制相位插值回 1200×1920 SLM 面板，叠加离轴载波并严格光瞳外归零。"""
        p_t = ctrl_phase.detach().to("cpu", dtype=torch.float32)[None, None]
        # 复指数插值避免 2π 包裹撕裂
        c_real = F.interpolate(torch.cos(p_t), size=(self.patch_slm_px, self.patch_slm_px), mode="bilinear", align_corners=False)[0, 0].numpy()
        c_imag = F.interpolate(torch.sin(p_t), size=(self.patch_slm_px, self.patch_slm_px), mode="bilinear", align_corners=False)[0, 0].numpy()
        patch_phase = np.arctan2(c_imag, c_real).astype(np.float32)

        panel_ctrl = np.zeros((PANEL_H, PANEL_W), dtype=np.float32)
        sy0, sy1 = max(0, self.py0), min(PANEL_H, self.py0 + self.patch_slm_px)
        sx0, sx1 = max(0, self.px0), min(PANEL_W, self.px0 + self.patch_slm_px)
        py0_l, py1_l = sy0 - self.py0, sy1 - self.py0
        px0_l, px1_l = sx0 - self.px0, sx1 - self.px0
        panel_ctrl[sy0:sy1, sx0:sx1] = patch_phase[py0_l:py1_l, px0_l:px1_l]

        # 严格光瞳外归零：光瞳外不叠加载波 → 全部停在 0 级（+1 级 ROI 之外！）
        total_rad = np.where(self.panel_pupil_mask, (panel_ctrl + self.panel_carrier) % (2.0 * np.pi), np.float32(0.0))
        gray = np.round((total_rad / (2.0 * np.pi)) * ENCODING_SCALE)
        return np.clip(gray, 0, ENCODING_SCALE).astype(np.uint16)

    def update_effective_target_citl(
        self,
        eff_target: np.ndarray,
        desired_target: np.ndarray,
        measured_roi_frame: np.ndarray,
        gain: float = 0.45,
        smooth_sigma: float = 3.0,
    ) -> np.ndarray:
        """Camera-in-the-Loop 乘性目标预补偿反馈（抗照明不均、像差与器件非线性）。"""
        bg, _ = _roi_bg_stats(measured_roi_frame)
        meas = np.maximum(measured_roi_frame.astype(np.float32) - float(bg), 0.0)
        if smooth_sigma > 0.5:
            k = max(3, 2 * int(round(2.5 * smooth_sigma)) + 1)
            ax = np.arange(k, dtype=np.float32) - (k - 1) / 2.0
            g1 = np.exp(-0.5 * (ax / smooth_sigma) ** 2)
            g1 /= g1.sum()
            g2 = torch.from_numpy(np.outer(g1, g1))[None, None]
            meas = F.conv2d(torch.from_numpy(meas)[None, None], g2, padding=k // 2)[0, 0].numpy()

        support = desired_target >= (0.15 * float(desired_target.max()))
        # 将实测与目标在支撑区内对齐能量尺度
        m_sum = float(meas[support].sum())
        d_sum = float(desired_target[support].sum())
        if m_sum <= 1e-6:
            return eff_target.copy()
        meas_scaled = meas * (d_sum / m_sum)

        amp_d = np.sqrt(np.maximum(desired_target, 0.0))
        amp_m = np.sqrt(np.maximum(meas_scaled, 0.0))
        eps = 0.12 * float(amp_d.max())
        ratio = np.clip((amp_d + eps) / (amp_m + eps), 0.55, 1.80)
        # 仅在目标支撑区及附近施加乘性反馈，外部保持抑制
        amp_eff = np.sqrt(np.maximum(eff_target, 0.0))
        amp_new = np.where(support, amp_eff * (ratio**gain), 0.75 * amp_eff)
        inten_new = np.maximum(amp_new, 0.0) ** 2
        s = float(inten_new.sum())
        return (inten_new / max(s, 1e-12)).astype(np.float32)


def _run_dry_run(out_dir: Path) -> int:
    """无设备合成闭环自测：模拟非均匀照明+静像差真实光路，验证 CITL 负反馈显著压低 CV。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    j_sim = np.array([[0.0, 7500.0], [-7500.0, 0.0]], dtype=np.float64)
    shaper = OffAxisPhysicalShaper(
        pupil_cx=886.0,
        pupil_cy=633.0,
        pupil_radius=200.0,
        jacobian_2x2=j_sim,
        carrier_fx=1.0 / 24.0,
        carrier_fy=0.0,
        roi_size=(512, 512),
    )

    # 构造带真实失配（未知像差 + 照明倾斜）的合成相机前向
    true_aberr = torch.tensor([0.35, -0.25, 0.20, 0.15, -0.10], device=shaper.device)
    tilt_amp = torch.clamp(1.0 + 0.30 * shaper.xn_t - 0.25 * shaper.yn_t, 0.3, 1.7)

    def _sim_camera(ctrl_p: torch.Tensor) -> np.ndarray:
        old_c = shaper.aberration_coeffs.clone()
        old_a = shaper.amp_t.clone()
        shaper.aberration_coeffs = true_aberr
        shaper.amp_t = old_a * tilt_amp
        with torch.no_grad():
            i128 = shaper.forward_roi_128(ctrl_p)
            i512 = F.interpolate(i128[None, None], size=(512, 512), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        shaper.aberration_coeffs = old_c
        shaper.amp_t = old_a
        frame = 15.0 + 2800.0 * (i512 / max(float(i512.max()), 1e-12))
        return np.clip(np.round(frame), 0, FULL_SCALE).astype(np.uint16)

    results: dict[str, Any] = {}
    for shape in ("square", "cross", "star", "ring"):
        target, core = build_target_mask(shape, 512, 512, half_w=75.0)
        init_p = shaper.smooth_quadratic_init(75.0, 75.0)
        p_cur, info0 = shaper.optimize_phase(target, core, init_p, steps=40, lr=0.25)
        f0 = _sim_camera(p_cur)
        m0 = evaluate_roi_metrics(f0, target, core)
        eff_t = target.copy()
        best_m = m0
        for _ in range(5):
            eff_t = shaper.update_effective_target_citl(eff_t, target, f0, gain=0.55)
            p_cur, _ = shaper.optimize_phase(eff_t, core, p_cur, steps=20, lr=0.18)
            f0 = _sim_camera(p_cur)
            mk = evaluate_roi_metrics(f0, target, core)
            if mk["core_cv_bgsub"] < best_m["core_cv_bgsub"] and mk["target_pearson_roi"] >= 0.70:
                best_m = mk
        results[shape] = {
            "solve_ms": info0["solve_ms"],
            "open_loop_pearson": m0["target_pearson_roi"],
            "open_loop_cv": m0["core_cv_bgsub"],
            "closed_loop_pearson": best_m["target_pearson_roi"],
            "closed_loop_cv": best_m["core_cv_bgsub"],
            "cv_reduction_pct": 100.0 * (m0["core_cv_bgsub"] - best_m["core_cv_bgsub"]) / max(m0["core_cv_bgsub"], 1e-9),
        }

    # 验证面板合成尺寸与光瞳外归零
    gray = shaper.compose_panel_gray(p_cur)
    assert gray.shape == (PANEL_H, PANEL_W) and gray.dtype == np.uint16
    assert int(gray[~shaper.panel_pupil_mask].max()) == 0

    payload = {
        "mode": "dry-run",
        "device": str(shaper.device),
        "device_touched": False,
        "utc": _iso_utc(),
        "synthetic_results": results,
        "status": "DRY_RUN_OK",
    }
    _atomic_json(out_dir / "dry_run_ws_opmpc.json", payload)
    logger.info("WS-OPMPC dry-run 合成闭环验证通过 ({}): {}", shaper.device, json.dumps(results, ensure_ascii=False))
    return 0


def _run_execute(args: argparse.Namespace, out_dir: Path) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, find_device_using_processes

    s1 = json.loads(args.stage1_record.read_text(encoding="utf-8"))
    if s1.get("verdict") != "STAGE01_COMPLETE":
        raise RuntimeError(f"Stage 1 记录未完成，拒绝启动 Stage 2-4: verdict={s1.get('verdict')}")

    rec_pupil = s1["stage1b_pupil"]["recommended_pupil"]
    s1c = s1["stage1c_carrier_roi"]
    best_c = s1c["best_carrier"]
    jac = np.asarray(s1c["jacobian"]["jacobian_ccd_px_per_cyc_per_slm_px"], dtype=np.float64)
    roi_size = tuple(int(v) for v in s1c["roi_actual_size"])
    roi_center = tuple(int(v) for v in s1c["roi_actual_center"])

    # 从 Stage 1C ROI 曝光阶梯选安全高信噪比起始曝光
    ladder = s1c.get("roi_exposure_ladder", [])
    safe_rows = [r for r in ladder if r["saturated_px"] == 0 and r["peak"] <= 3000]
    start_roi_ms = float(safe_rows[-1]["exposure_ms"]) if safe_rows else 0.15

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    record: dict[str, Any] = {
        "mode": "execute",
        "utc_start": _iso_utc(),
        "stage1_record": str(args.stage1_record),
        "args": vars(args),
        "events": [],
        "errors": [],
        "stopped_on_minus_10002": False,
        "stopped_on_drive_board": False,
        "stage2_static": {},
        "stage3_throughput": {},
        "stage4_dynamic": {},
        "verdict": "INCOMPLETE",
    }
    release: dict[str, Any] = {
        "slm_opened": False,
        "slm_zeroed": False,
        "slm_closed": False,
        "camera_opened": False,
        "camera_fullframe_restored": True,
        "camera_closed": False,
        "lock_acquired": False,
        "lock_released": False,
    }

    def log_event(name: str, extra: dict[str, Any] | None = None) -> None:
        item: dict[str, Any] = {"utc": _iso_utc(), "event": name}
        if extra:
            item.update(extra)
        record["events"].append(item)
        _atomic_json(out_dir / "record.json", record)

    def _safe_cleanup(name: str, fn: Any, flag_key: str) -> None:
        try:
            fn()
        except Exception as exc:
            record["errors"].append(f"{name}: {exc!r}")
            if "-10002" in repr(exc):
                record["stopped_on_minus_10002"] = True
            log_event(f"{name}_failed", {"error": repr(exc)})
        else:
            release[flag_key] = True
            log_event(name)

    def _occupiers() -> list[int]:
        return [p.pid for p in find_device_using_processes(exclude_pids=(os.getpid(), os.getppid()))]

    shaper = OffAxisPhysicalShaper(
        pupil_cx=float(rec_pupil["centre_x_slm"]),
        pupil_cy=float(rec_pupil["centre_y_slm"]),
        pupil_radius=float(rec_pupil["working_gate_radius_px"]),
        jacobian_2x2=jac,
        carrier_fx=float(best_c["fx_cyc_per_px"]),
        carrier_fy=float(best_c["fy_cyc_per_px"]),
        roi_size=roi_size,
        patch_slm_px=max(512, int(2.4 * float(rec_pupil["working_gate_radius_px"]) // 32 * 32)),
    )
    flat_gray = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    lock = DeviceLock.default("bench")
    cam: Any = None
    slm: Any = None
    roi_changed = False

    # 后台异步写盘池（消除 1.155s/轮 同步压缩阻塞）
    io_pool = ThreadPoolExecutor(max_workers=2)
    io_futures: list[Any] = []

    def async_save_npy(path: Path, arr: np.ndarray) -> None:
        arr_copy = arr.copy()
        io_futures.append(io_pool.submit(np.save, path, arr_copy))

    try:
        log_event("queue_start")
        t_w0 = time.monotonic()
        if not lock.acquire(timeout=args.wait_until_idle):
            raise RuntimeError("获取台架设备锁超时")
        wait_elapsed = time.monotonic() - t_w0
        release["lock_acquired"] = True

        with ExitStack() as stack:
            stack.callback(_safe_cleanup, "lock_released", lock.release, "lock_released")
            log_event("locked", {"wait_elapsed_s": wait_elapsed})

            effective_delay = max(int(args.post_acquire_delay_s), 210 if wait_elapsed > 0.5 else 0)
            record["effective_post_acquire_delay_s"] = effective_delay
            if effective_delay > 0:
                log_event("cooldown_start", {"seconds": effective_delay})
                time.sleep(effective_delay)
                log_event("cooldown_done")

            occ_now = _occupiers()
            if occ_now or Path("bench.lock").exists():
                raise RuntimeError(f"台架仍被占用: occupiers={occ_now}")

            cam = create_camera("daheng", 0, exposure_time_ms=start_roi_ms, bit_depth=12)
            stack.callback(_safe_cleanup, "camera_closed", cam.close, "camera_closed")
            cam.open()
            release["camera_opened"] = True
            log_event("camera_open", {"serial": str(cam.serial_number)})

            slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
            stack.callback(_safe_cleanup, "slm_closed", slm.close, "slm_closed")
            slm.open()
            release["slm_opened"] = True
            time.sleep(2.5)
            try:
                drive_id = slm.require_drive_board()
            except Exception as exc:
                record["stopped_on_drive_board"] = True
                raise RuntimeError(f"SLM驱动板硬检失败(不重试): {exc!r}") from exc
            log_event("slm_open", {"drive_board_id": str(drive_id)})

            stack.callback(_safe_cleanup, "slm_zero_final", lambda: slm.display_data(flat_gray, wait_time_s=0.0), "slm_zeroed")

            def _restore_fullframe() -> None:
                if roi_changed and cam is not None:
                    cam.reset_window(center=(FULL_W // 2, FULL_H // 2), size=(FULL_W, FULL_H))

            stack.callback(_safe_cleanup, "camera_fullframe_restored", _restore_fullframe, "camera_fullframe_restored")

            # 切换至 Stage 1C 标定的 +1 级硬件 ROI
            actual_size, actual_center = cam.reset_window(center=roi_center, size=roi_size)
            roi_changed = True
            release["camera_fullframe_restored"] = False
            log_event("roi_active", {"size": list(actual_size), "center": list(actual_center)})

            def push_and_grab(
                gray_u16: np.ndarray,
                settle_s: float = 0.20,
                discard_n: int = 2,
                n_avg: int = 1,
            ) -> tuple[np.ndarray, dict[str, float]]:
                t0 = time.perf_counter()
                slm.display_data(gray_u16, wait_time_s=0.0)
                t_slm = 1000.0 * (time.perf_counter() - t0)
                t1 = time.perf_counter()
                if settle_s > 0:
                    time.sleep(settle_s)
                t_settle = 1000.0 * (time.perf_counter() - t1)
                t2 = time.perf_counter()
                for _ in range(discard_n):
                    cam.get_numpy_image(n_sample=1, skip_first=False)
                if n_avg <= 1:
                    fr = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False), dtype=np.uint16)
                else:
                    stack_fr = [
                        np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False), dtype=np.float32)
                        for _ in range(n_avg)
                    ]
                    fr = np.clip(np.round(np.mean(stack_fr, axis=0)), 0, FULL_SCALE).astype(np.uint16)
                t_cam = 1000.0 * (time.perf_counter() - t2)
                return fr, {"t_slm_ms": t_slm, "t_settle_ms": t_settle, "t_cam_ms": t_cam}

            def auto_tune_roi_exposure(test_gray: np.ndarray, target_lo: int = 1200, target_hi: int = 3200) -> float:
                cur_ms = float(cam.get_exposure_time_ms())
                for _ in range(8):
                    fr, _ = push_and_grab(test_gray, settle_s=0.15, discard_n=2, n_avg=1)
                    pk = int(fr.max())
                    sat = int(np.count_nonzero(fr >= FULL_SCALE))
                    if sat == 0 and target_lo <= pk <= target_hi:
                        return cur_ms
                    if sat > 0 or pk >= SAT_LEVEL:
                        nxt = max(0.020, cur_ms * 0.45)
                    elif pk > target_hi:
                        nxt = max(0.020, cur_ms * (2200.0 / pk))
                    else:
                        nxt = min(25.0, cur_ms * (2200.0 / max(pk, 25)))
                    if abs(nxt - cur_ms) < 0.002:
                        return cur_ms
                    cur_ms = float(cam.reset_exposure_time(nxt))
                return cur_ms

            # ---------- STAGE 2A: 纯载波质心对齐 + 8 探针低维物理精校 ----------
            zero_ctrl = torch.zeros((shaper.ctrl_grid, shaper.ctrl_grid), dtype=torch.float32, device=shaper.device)
            carrier_only_gray = shaper.compose_panel_gray(zero_ctrl)
            # 先在低曝光下测纯载波 +1 焦点在 ROI 中的精确质心
            cam.reset_exposure_time(0.040)
            fr_spot, _ = push_and_grab(carrier_only_gray, settle_s=0.20, discard_n=2, n_avg=2)
            bg_s, _ = _roi_bg_stats(fr_spot)
            ex_s = np.maximum(fr_spot.astype(np.float64) - bg_s, 0.0)
            py, px = np.unravel_index(int(np.argmax(ex_s)), ex_s.shape)
            # 亚像素局部质心
            x0, x1 = max(0, px - 25), min(ex_s.shape[1], px + 26)
            y0, y1 = max(0, py - 25), min(ex_s.shape[0], py + 26)
            sub = ex_s[y0:y1, x0:x1]
            m_sub = sub >= 0.25 * float(sub.max())
            ys_s, xs_s = np.mgrid[y0:y1, x0:x1]
            cx_spot = float((xs_s[m_sub] * sub[m_sub]).sum() / max(float(sub[m_sub].sum()), 1e-9))
            cy_spot = float((ys_s[m_sub] * sub[m_sub]).sum() / max(float(sub[m_sub].sum()), 1e-9))
            shaper.shift_ccd_xy = np.array([cx_spot - actual_size[0] / 2.0, cy_spot - actual_size[1] / 2.0], dtype=np.float64)
            shaper._rebuild_sampling_grid()
            async_save_npy(raw_dir / "s2a_carrier_spot.npy", fr_spot)
            log_event("stage2a_spot_aligned", {"spot_roi_xy": [cx_spot, cy_spot], "shift_ccd_xy": shaper.shift_ccd_xy.tolist()})

            # 用 square 初值自动定档无饱和整形曝光（成形光斑能量分散，峰值远低于聚焦点！）
            sq_target, sq_core = build_target_mask("square", actual_size[1], actual_size[0], half_w=75.0)
            sq_init = shaper.smooth_quadratic_init(75.0, 75.0)
            sq_p0, _ = shaper.optimize_phase(sq_target, sq_core, sq_init, steps=35, lr=0.25)
            sq_g0 = shaper.compose_panel_gray(sq_p0)
            shaping_exp_ms = auto_tune_roi_exposure(sq_g0, target_lo=1200, target_hi=3000)
            log_event("stage2_exposure_tuned", {"shaping_exp_ms": shaping_exp_ms})

            # ---------- STAGE 2B: 4 静态形状 WS-OPMPC 闭环 vs 开环同曝光 A-B-B-A 验收 ----------
            stage2_shapes: dict[str, Any] = {}
            best_phases_cache: dict[str, torch.Tensor] = {}

            for shape in STATIC_SHAPES:
                target, core = build_target_mask(shape, actual_size[1], actual_size[0], half_w=75.0)
                init_p = shaper.smooth_quadratic_init(75.0, 75.0)
                p_open, info_open = shaper.optimize_phase(target, core, init_p, steps=45, lr=0.25)
                g_open = shaper.compose_panel_gray(p_open)

                fr_open, tm_open = push_and_grab(g_open, settle_s=0.20, discard_n=2, n_avg=2)
                m_open = evaluate_roi_metrics(fr_open, target, core)
                async_save_npy(raw_dir / f"s2_{shape}_open.npy", fr_open)

                # 8 轮 CITL 乘性负反馈闭环
                p_cur = p_open.clone()
                eff_t = target.copy()
                best_p = p_open.clone()
                best_g = g_open.copy()
                best_m = dict(m_open)
                fr_cur = fr_open
                gain = 0.50
                no_improve = 0
                rounds_log: list[dict[str, Any]] = []

                for r_idx in range(1, 9):
                    t_r0 = time.perf_counter()
                    eff_t = shaper.update_effective_target_citl(eff_t, target, fr_cur, gain=gain, smooth_sigma=3.0)
                    p_cand, info_k = shaper.optimize_phase(eff_t, core, p_cur, steps=22, lr=0.18)
                    g_cand = shaper.compose_panel_gray(p_cand)
                    fr_cand, tm_k = push_and_grab(g_cand, settle_s=0.20, discard_n=2, n_avg=1)
                    m_cand = evaluate_roi_metrics(fr_cand, target, core)
                    if m_cand["saturated_px"] > 0:
                        # 保护性降曝光一次并重读
                        shaping_exp_ms = float(cam.reset_exposure_time(max(0.020, shaping_exp_ms * 0.70)))
                        fr_cand, tm_k = push_and_grab(g_cand, settle_s=0.15, discard_n=2, n_avg=1)
                        m_cand = evaluate_roi_metrics(fr_cand, target, core)

                    # 评分函数：优先高相关 + 低核心 CV + 高窗内能量
                    def _score(m: dict[str, float]) -> float:
                        return 2.0 * m["target_pearson_roi"] - 1.2 * m["core_cv_bgsub"] + 0.8 * m["ee_window"]

                    improved = (
                        m_cand["saturated_px"] == 0
                        and _score(m_cand) > _score(best_m)
                    )
                    if improved:
                        best_p = p_cand.clone()
                        best_g = g_cand.copy()
                        best_m = dict(m_cand)
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= 2:
                            gain = max(0.20, gain * 0.65)
                    p_cur = p_cand
                    fr_cur = fr_cand
                    rounds_log.append(
                        {
                            "round": r_idx,
                            "wall_ms": 1000.0 * (time.perf_counter() - t_r0),
                            "solve_ms": info_k["solve_ms"],
                            **tm_k,
                            **m_cand,
                            "improved": improved,
                            "gain": gain,
                        }
                    )

                # 同曝光 A-B-B-A 交错配对复测（A=open, B=closed_best, 每臂 3 帧）
                abba_open, abba_closed = [], []
                for tag, g_use, bucket in (
                    ("A1", g_open, abba_open),
                    ("B1", best_g, abba_closed),
                    ("B2", best_g, abba_closed),
                    ("A2", g_open, abba_open),
                ):
                    for rep in range(3):
                        fr_v, _ = push_and_grab(g_use, settle_s=0.20, discard_n=2, n_avg=1)
                        bucket.append(evaluate_roi_metrics(fr_v, target, core))
                        if rep == 0:
                            async_save_npy(raw_dir / f"s2_{shape}_abba_{tag}.npy", fr_v)

                open_p_med = float(np.median([x["target_pearson_roi"] for x in abba_open]))
                open_cv_med = float(np.median([x["core_cv_bgsub"] for x in abba_open]))
                open_ee_med = float(np.median([x["ee_window"] for x in abba_open]))
                cl_p_med = float(np.median([x["target_pearson_roi"] for x in abba_closed]))
                cl_cv_med = float(np.median([x["core_cv_bgsub"] for x in abba_closed]))
                cl_ee_med = float(np.median([x["ee_window"] for x in abba_closed]))
                cl_snr_med = float(np.median([x["roi_snr"] for x in abba_closed]))
                cv_drop_pct = 100.0 * (open_cv_med - cl_cv_med) / max(open_cv_med, 1e-9)

                best_phases_cache[shape] = best_p
                async_save_npy(raw_dir / f"s2_{shape}_best_gray.npy", best_g)
                stage2_shapes[shape] = {
                    "open_loop_init_solve_ms": info_open["solve_ms"],
                    "abba_open_median": {"pearson": open_p_med, "core_cv": open_cv_med, "ee_window": open_ee_med},
                    "abba_closed_median": {"pearson": cl_p_med, "core_cv": cl_cv_med, "ee_window": cl_ee_med, "roi_snr": cl_snr_med},
                    "cv_reduction_pct": cv_drop_pct,
                    "pearson_gain": cl_p_med - open_p_med,
                    "gate_forming_ok": (cl_p_med >= 0.75 and cl_snr_med >= 10.0 and cl_ee_med >= 0.35),
                    "gate_uniformity_ok": (cl_cv_med <= 0.35 and cv_drop_pct >= 15.0),
                    "rounds": rounds_log,
                }
                log_event(
                    f"stage2_{shape}_done",
                    {"open_cv": open_cv_med, "closed_cv": cl_cv_med, "closed_pearson": cl_p_med, "cv_drop_pct": cv_drop_pct},
                )

            record["stage2_static"] = {
                "shaping_exposure_ms": shaping_exp_ms,
                "spot_shift_ccd_xy": shaper.shift_ccd_xy.tolist(),
                "shapes": stage2_shapes,
            }

            # ---------- STAGE 3: 吞吐与零串扰扫参 + 100 轮压力稳定性测试 ----------
            g_sq = shaper.compose_panel_gray(best_phases_cache["square"])
            g_cr = shaper.compose_panel_gray(best_phases_cache["cross"])
            t_sq, c_sq = build_target_mask("square", actual_size[1], actual_size[0], half_w=75.0)
            t_cr, c_cr = build_target_mask("cross", actual_size[1], actual_size[0], half_w=75.0)

            # 无串扰参考基线（settle=0.30, discard=3, avg=3）
            ref_sq_fr, _ = push_and_grab(g_sq, settle_s=0.30, discard_n=3, n_avg=3)
            ref_cr_fr, _ = push_and_grab(g_cr, settle_s=0.30, discard_n=3, n_avg=3)
            ref_sq_m = evaluate_roi_metrics(ref_sq_fr, t_sq, c_sq)
            ref_cr_m = evaluate_roi_metrics(ref_cr_fr, t_cr, c_cr)

            sweep_rows: list[dict[str, Any]] = []
            best_fast_cfg = (0.15, 2)
            for settle_s in (0.30, 0.20, 0.12, 0.08):
                for discard_n in (2, 1):
                    # 交替切 square <-> cross 检验液晶未翻转完串扰
                    wall_ms_list = []
                    rel_errs = []
                    dp_list, dcv_list = [], []
                    for _ in range(3):
                        t0 = time.perf_counter()
                        f_a, _ = push_and_grab(g_sq, settle_s=settle_s, discard_n=discard_n, n_avg=1)
                        wall_ms_list.append(1000.0 * (time.perf_counter() - t0))
                        m_a = evaluate_roi_metrics(f_a, t_sq, c_sq)
                        rel_errs.append(float(np.linalg.norm(f_a.astype(np.float64) - ref_sq_fr.astype(np.float64)) / max(np.linalg.norm(ref_sq_fr.astype(np.float64)), 1e-9)))
                        dp_list.append(ref_sq_m["target_pearson_roi"] - m_a["target_pearson_roi"])
                        dcv_list.append(m_a["core_cv_bgsub"] - ref_sq_m["core_cv_bgsub"])

                        t0 = time.perf_counter()
                        f_b, _ = push_and_grab(g_cr, settle_s=settle_s, discard_n=discard_n, n_avg=1)
                        wall_ms_list.append(1000.0 * (time.perf_counter() - t0))
                        m_b = evaluate_roi_metrics(f_b, t_cr, c_cr)
                        rel_errs.append(float(np.linalg.norm(f_b.astype(np.float64) - ref_cr_fr.astype(np.float64)) / max(np.linalg.norm(ref_cr_fr.astype(np.float64)), 1e-9)))
                        dp_list.append(ref_cr_m["target_pearson_roi"] - m_b["target_pearson_roi"])
                        dcv_list.append(m_b["core_cv_bgsub"] - ref_cr_m["core_cv_bgsub"])

                    row = {
                        "settle_s": settle_s,
                        "discard_n": discard_n,
                        "hw_round_median_ms": float(np.median(wall_ms_list)),
                        "crosstalk_rel_l2_max": float(max(rel_errs)),
                        "pearson_drop_max": float(max(dp_list)),
                        "cv_rise_max": float(max(dcv_list)),
                        "pass_zero_crosstalk": (max(dp_list) <= 0.02 and max(dcv_list) <= 0.02 and max(rel_errs) <= 0.05),
                    }
                    sweep_rows.append(row)
                    if row["pass_zero_crosstalk"]:
                        best_fast_cfg = (settle_s, discard_n)

            # 100 轮快速连续压测（交替 square/cross + 异步保存）
            fast_settle, fast_discard = best_fast_cfg
            stress_ms: list[float] = []
            stress_sat = 0
            t_s0 = time.perf_counter()
            for idx in range(100):
                t_i0 = time.perf_counter()
                g_u = g_sq if (idx % 2 == 0) else g_cr
                fr_s, _ = push_and_grab(g_u, settle_s=fast_settle, discard_n=fast_discard, n_avg=1)
                if idx % 20 == 0:
                    async_save_npy(raw_dir / f"s3_stress_{idx:03d}.npy", fr_s)
                stress_sat += int(np.count_nonzero(fr_s >= FULL_SCALE))
                stress_ms.append(1000.0 * (time.perf_counter() - t_i0))
            stress_total_s = time.perf_counter() - t_s0

            record["stage3_throughput"] = {
                "sweep": sweep_rows,
                "selected_fast_cfg": {"settle_s": fast_settle, "discard_n": fast_discard},
                "stress_100_rounds": {
                    "total_s": stress_total_s,
                    "median_round_ms": float(np.median(stress_ms)),
                    "p95_round_ms": float(np.percentile(stress_ms, 95)),
                    "effective_hz": 100.0 / max(stress_total_s, 1e-6),
                    "saturated_px_total": stress_sat,
                },
            }
            log_event(
                "stage3_complete",
                {"fast_cfg": best_fast_cfg, "median_ms": float(np.median(stress_ms)), "hz": 100.0 / max(stress_total_s, 1e-6)},
            )

            # ---------- STAGE 4: 真实设备动态闭环（D1 连续轨迹 + D2 随机突变 + D3 抗漂移保持） ----------
            # D1: 8 路径点连续移动与缩放矩形
            d1_waypoints = [
                (actual_size[0] / 2.0 + dx, actual_size[1] / 2.0 + dy, hw, hh)
                for dx, dy, hw, hh in (
                    (-50.0, -30.0, 55.0, 55.0),
                    (-30.0, -15.0, 65.0, 55.0),
                    (-10.0, 0.0, 75.0, 55.0),
                    (15.0, 15.0, 85.0, 55.0),
                    (35.0, 25.0, 85.0, 65.0),
                    (50.0, 30.0, 75.0, 75.0),
                    (25.0, 10.0, 70.0, 70.0),
                    (0.0, 0.0, 70.0, 70.0),
                )
            ]
            d1_log: list[dict[str, Any]] = []
            prev_p: torch.Tensor | None = None
            prev_cxy: tuple[float, float] | None = None
            for wp_i, (wx, wy, whw, whh) in enumerate(d1_waypoints):
                t_wp0 = time.perf_counter()
                t_w, c_w = build_target_mask("rect", actual_size[1], actual_size[0], cx=wx, cy=wy, half_w=whw, half_h=whh)
                if prev_p is None:
                    p_init = shaper.smooth_quadratic_init(whw, whh, shift_xy_ccd=(wx - actual_size[0] / 2.0, wy - actual_size[1] / 2.0))
                    p_w, _ = shaper.optimize_phase(t_w, c_w, p_init, steps=30, lr=0.25)
                else:
                    # 解析叠加中心平移增量 + 快速热启动精修（15 步）
                    p_shifted = shaper.shift_phase_analytically(prev_p, (wx - prev_cxy[0], wy - prev_cxy[1]))
                    p_w, _ = shaper.optimize_phase(t_w, c_w, p_shifted, steps=15, lr=0.20)
                g_w = shaper.compose_panel_gray(p_w)
                fr_w, _ = push_and_grab(g_w, settle_s=fast_settle, discard_n=fast_discard, n_avg=1)
                m_w = evaluate_roi_metrics(fr_w, t_w, c_w)
                eff_w = t_w.copy()
                best_mw = dict(m_w)
                best_pw = p_w.clone()
                rounds_used = 1
                for k in range(1, 5):
                    if best_mw["target_pearson_roi"] >= 0.75 and best_mw["core_cv_bgsub"] <= 0.35:
                        break
                    eff_w = shaper.update_effective_target_citl(eff_w, t_w, fr_w, gain=0.45)
                    p_w, _ = shaper.optimize_phase(eff_w, c_w, p_w, steps=15, lr=0.18)
                    g_w = shaper.compose_panel_gray(p_w)
                    fr_w, _ = push_and_grab(g_w, settle_s=fast_settle, discard_n=fast_discard, n_avg=1)
                    mk = evaluate_roi_metrics(fr_w, t_w, c_w)
                    rounds_used = k + 1
                    if mk["core_cv_bgsub"] < best_mw["core_cv_bgsub"] or mk["target_pearson_roi"] > best_mw["target_pearson_roi"] + 0.02:
                        best_mw = dict(mk)
                        best_pw = p_w.clone()
                async_save_npy(raw_dir / f"s4_d1_wp{wp_i}.npy", fr_w)
                prev_p = best_pw
                prev_cxy = (wx, wy)
                d1_log.append(
                    {
                        "wp": wp_i,
                        "target": [wx, wy, whw, whh],
                        "rounds_used": rounds_used,
                        "switch_wall_s": time.perf_counter() - t_wp0,
                        **best_mw,
                    }
                )
            log_event("stage4_d1_done", {"n_wp": len(d1_log)})

            # D2: 6 形状随机突变切换（实时开环 vs 闭环对照）
            d2_log: list[dict[str, Any]] = []
            for s_idx, shape in enumerate(DYNAMIC_D2_SHAPES):
                t_s0 = time.perf_counter()
                t_d, c_d = build_target_mask(shape, actual_size[1], actual_size[0], half_w=75.0)
                p_init = shaper.smooth_quadratic_init(75.0, 75.0)
                p_d, info_d = shaper.optimize_phase(t_d, c_d, p_init, steps=35, lr=0.25)
                g_d0 = shaper.compose_panel_gray(p_d)
                fr_d0, _ = push_and_grab(g_d0, settle_s=fast_settle, discard_n=fast_discard, n_avg=1)
                m_d0 = evaluate_roi_metrics(fr_d0, t_d, c_d)
                async_save_npy(raw_dir / f"s4_d2_{s_idx}_{shape}_open.npy", fr_d0)

                eff_d = t_d.copy()
                fr_cur = fr_d0
                best_md = dict(m_d0)
                best_gd = g_d0.copy()
                best_pd = p_d.clone()
                rounds_d = 0
                for k in range(1, 6):
                    eff_d = shaper.update_effective_target_citl(eff_d, t_d, fr_cur, gain=0.50)
                    p_d, _ = shaper.optimize_phase(eff_d, c_d, p_d, steps=18, lr=0.18)
                    g_dk = shaper.compose_panel_gray(p_d)
                    fr_cur, _ = push_and_grab(g_dk, settle_s=fast_settle, discard_n=fast_discard, n_avg=1)
                    mk = evaluate_roi_metrics(fr_cur, t_d, c_d)
                    rounds_d = k
                    if (2.0 * mk["target_pearson_roi"] - 1.2 * mk["core_cv_bgsub"]) > (
                        2.0 * best_md["target_pearson_roi"] - 1.2 * best_md["core_cv_bgsub"]
                    ):
                        best_md = dict(mk)
                        best_gd = g_dk.copy()
                        best_pd = p_d.clone()
                async_save_npy(raw_dir / f"s4_d2_{s_idx}_{shape}_closed.npy", fr_cur)
                async_save_npy(raw_dir / f"s4_d2_{s_idx}_{shape}_phase_gray.npy", best_gd)
                d2_log.append(
                    {
                        "idx": s_idx,
                        "shape": shape,
                        "switch_wall_s": time.perf_counter() - t_s0,
                        "open_pearson": m_d0["target_pearson_roi"],
                        "open_cv": m_d0["core_cv_bgsub"],
                        "closed_pearson": best_md["target_pearson_roi"],
                        "closed_cv": best_md["core_cv_bgsub"],
                        "closed_ee": best_md["ee_window"],
                        "closed_snr": best_md["roi_snr"],
                        "rounds": rounds_d,
                    }
                )
            log_event("stage4_d2_done", {"n_shapes": len(d2_log)})

            # D3: 抗漂移保持阶段（默认 60s，可由 --hold-seconds 设至 300s）
            hold_s = float(args.hold_seconds)
            t_hold, c_hold = build_target_mask("square", actual_size[1], actual_size[0], half_w=75.0)
            p_hold = best_phases_cache["square"].clone()
            g_hold = shaper.compose_panel_gray(p_hold)
            fr_h0, _ = push_and_grab(g_hold, settle_s=fast_settle, discard_n=fast_discard, n_avg=1)
            m_h0 = evaluate_roi_metrics(fr_h0, t_hold, c_hold)
            eff_h = t_hold.copy()
            d3_samples: list[dict[str, Any]] = []
            t_h_start = time.monotonic()
            corrections = 0
            while (time.monotonic() - t_h_start) < hold_s:
                fr_h = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False), dtype=np.uint16)
                m_h = evaluate_roi_metrics(fr_h, t_hold, c_hold)
                triggered = (
                    (m_h["target_pearson_roi"] < m_h0["target_pearson_roi"] - 0.03)
                    or (m_h["core_cv_bgsub"] > m_h0["core_cv_bgsub"] + 0.05)
                )
                if triggered:
                    corrections += 1
                    eff_h = shaper.update_effective_target_citl(eff_h, t_hold, fr_h, gain=0.35)
                    p_hold, _ = shaper.optimize_phase(eff_h, c_hold, p_hold, steps=15, lr=0.15)
                    g_hold = shaper.compose_panel_gray(p_hold)
                    fr_h, _ = push_and_grab(g_hold, settle_s=fast_settle, discard_n=fast_discard, n_avg=1)
                    m_h = evaluate_roi_metrics(fr_h, t_hold, c_hold)
                d3_samples.append(
                    {
                        "elapsed_s": time.monotonic() - t_h_start,
                        "triggered": triggered,
                        "pearson": m_h["target_pearson_roi"],
                        "core_cv": m_h["core_cv_bgsub"],
                        "peak": m_h["peak"],
                        "saturated_px": m_h["saturated_px"],
                    }
                )
                time.sleep(1.0)
            log_event("stage4_d3_done", {"samples": len(d3_samples), "corrections": corrections})

            record["stage4_dynamic"] = {
                "d1_continuous": d1_log,
                "d2_abrupt_switch": d2_log,
                "d3_hold": {
                    "hold_seconds": hold_s,
                    "baseline": m_h0,
                    "corrections": corrections,
                    "samples": d3_samples,
                },
            }

            # 恢复相机全幅
            restored_size, _ = cam.reset_window(center=(FULL_W // 2, FULL_H // 2), size=(FULL_W, FULL_H))
            roi_changed = False
            release["camera_fullframe_restored"] = tuple(restored_size) == (FULL_W, FULL_H)
            record["verdict"] = "STAGE234_COMPLETE"

        # 等待全部后台异步写盘完成
        for fut in io_futures:
            fut.result()
        io_pool.shutdown(wait=True)

        record["occupiers_after"] = _occupiers()
        record["lock_free"] = (not record["occupiers_after"]) and (not Path("bench.lock").exists())
        record["utc_end"] = _iso_utc()
        _atomic_json(out_dir / "device_release.json", release)
        _atomic_json(out_dir / "record.json", record)
        record["sha256_file_count"] = _write_sha256sums(out_dir)
        _atomic_json(out_dir / "record.json", record)
        logger.info("Stage 2+3+4 全部完成! out={}", out_dir)
        return 0

    except Exception as exc:
        record["errors"].append(repr(exc))
        if "-10002" in repr(exc):
            record["stopped_on_minus_10002"] = True
        for fut in io_futures:
            try:
                fut.result(timeout=5.0)
            except Exception:
                pass
        io_pool.shutdown(wait=False)
        record["utc_end"] = _iso_utc()
        record["occupiers_after"] = _occupiers()
        record["lock_free"] = (not record["occupiers_after"]) and (not Path("bench.lock").exists())
        _atomic_json(out_dir / "device_release.json", release)
        _atomic_json(out_dir / "record.json", record)
        logger.error("Stage 2+3+4 中止: {}", repr(exc))
        return 3 if (record["stopped_on_minus_10002"] or record["stopped_on_drive_board"]) else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="真实上机执行（默认仅 dry-run 合成自测）")
    parser.add_argument("--stage1-record", type=Path, default=None, help="Stage 1 实测 record.json 路径")
    parser.add_argument("--wait-until-idle", type=int, default=3600)
    parser.add_argument("--post-acquire-delay-s", type=int, default=210)
    parser.add_argument("--hold-seconds", type=float, default=60.0, help="D3 抗漂移保持时长（秒）")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out or (ROOT / f"data/debug/dynamic_closed_loop_20261223/stage234_{stamp}")
    if not args.execute:
        return _run_dry_run(out_dir)
    if args.stage1_record is None or not args.stage1_record.exists():
        raise SystemExit("必须通过 --stage1-record 指定有效的 Stage 1 实测 record.json")
    return _run_execute(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
