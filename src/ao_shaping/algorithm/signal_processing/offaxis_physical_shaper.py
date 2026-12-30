"""离轴光瞳门控物理正向与高速 CITL-IFTA 求解器（纯算法层，零硬件/零 Qt 依赖）。

本模块组合 ``offaxis_cuda_solver`` 中的解析 Wirtinger、CUDA Graph、GPU 评估与 CITL 算子，
提供统一的 ``OffAxisPhysicalShaper`` 引擎，可供优化器、CLI 工具、仿真台架、离线脚本与 GUI 共用。
"""

from __future__ import annotations

from functools import lru_cache
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import (
    CUDAGraphPlan,
    TargetContext,
    build_bilinear_fft_index,
    citl_precompensate_torch,
    cosine_lr_schedule,
    evaluate_roi_torch,
    prepare_target_context_torch,
    wirtinger_adam_step_inplace,
)
from ao_shaping.algorithm.signal_processing.offaxis_shaper_helpers import (
    build_mask_context_for_roi,
    quadratic_phase_from_target,
    shift_phase_by_ccd_delta,
    smooth_quadratic_phase,
    update_effective_target_citl_numpy,
)
from ao_shaping.utils.image.offaxis_roi import (
    DynamicShapingMetrics,
    TargetSpec,
)
from ao_shaping.utils.slm.offaxis_calibration import (
    ENCODING_SCALE,
    PANEL_H,
    PANEL_W,
    Stage1Calibration,
)

__all__ = ["OffAxisPhysicalShaper"]

#: 在线精校的严格单调提交门槛：候选相关性须比当前模型高出该量才被接受。
_REFINE_COMMIT_EPS = 0.002


@lru_cache(maxsize=1)
def _panel_carrier(fx: float, fy: float) -> np.ndarray:
    """缓存最近一次载波，各实例取独立副本。"""
    xx = np.arange(PANEL_W, dtype=np.float32)[None, :]
    yy = np.arange(PANEL_H, dtype=np.float32)[:, None]
    return (2.0 * np.pi * (fx * xx + fy * yy)) % (2.0 * np.pi)


class OffAxisPhysicalShaper:
    """GPU 加速的离轴光瞳门控物理正向、相位求解器、全板合成器与在线残差辨识器。"""

    def __init__(
        self,
        calibration: Stage1Calibration,
        *,
        ctrl_grid: int = 256,
        fft_size: int = 512,
        device: str | None = None,
        use_cuda_graph: bool = True,
        roi_size: tuple[int, int] | None = None,
        eval_size: tuple[int, int] | None = None,
        patch_slm_px: int | None = None,
        psf_sigma_px: float = 1.5,
    ) -> None:
        if roi_size is not None:
            calibration = calibration.with_roi(roi_size)
        self.calibration = calibration
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_cuda_graph = bool(use_cuda_graph) and self.device.type == "cuda"
        self.pupil_cx = calibration.pupil_cx_slm
        self.pupil_cy = calibration.pupil_cy_slm
        self.pupil_radius = calibration.working_gate_radius_px
        self.J = np.asarray(calibration.jacobian_2x2, dtype=np.float64).reshape(2, 2)
        self.J_inv = np.linalg.inv(self.J)
        self.carrier_fx = calibration.carrier_fx_cyc_per_px
        self.carrier_fy = calibration.carrier_fy_cyc_per_px
        self.roi_w, self.roi_h = calibration.roi_size
        if patch_slm_px is None:
            self.patch_slm_px = max(512, int(2.4 * self.pupil_radius // 32 * 32))
        else:
            self.patch_slm_px = int(patch_slm_px)
        if self.patch_slm_px <= 0:
            raise ValueError(f"patch_slm_px 必须为正: {patch_slm_px!r}")
        self.ctrl_grid = int(ctrl_grid)
        self.fft_size = int(fft_size)
        if self.ctrl_grid <= 0 or self.fft_size <= 0:
            raise ValueError(f"ctrl_grid/fft_size 必须为正: {ctrl_grid!r}, {fft_size!r}")
        self.slm_step = float(self.patch_slm_px) / float(self.ctrl_grid)

        half = self.patch_slm_px / 2.0
        coords_1d = np.linspace(
            -half + 0.5 * self.slm_step,
            half - 0.5 * self.slm_step,
            self.ctrl_grid,
            dtype=np.float32,
        )
        yy, xx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        r_norm = np.hypot(xx, yy) / max(self.pupil_radius, 1.0)
        self.pupil_mask_np = (r_norm <= 1.0).astype(np.float32)
        amp = np.exp(-1.10 * (r_norm**2)) * self.pupil_mask_np
        amp /= max(float(np.linalg.norm(amp)), 1e-9)

        self._amp_base_t = torch.from_numpy(amp).to(self.device)
        self._tilt_xy = torch.zeros(2, dtype=torch.float32, device=self.device)
        self.mask_t = torch.from_numpy(self.pupil_mask_np).to(self.device)
        self.xn_t = torch.from_numpy((xx / max(self.pupil_radius, 1.0)).astype(np.float32)).to(self.device)
        self.yn_t = torch.from_numpy((yy / max(self.pupil_radius, 1.0)).astype(np.float32)).to(self.device)
        self.rn2_t = self.xn_t**2 + self.yn_t**2

        r2 = self.rn2_t
        x, y = self.xn_t, self.yn_t
        self._zernike_basis_t = torch.stack(
            [
                (2.0 * r2 - 1.0) * self.mask_t,
                (2.0 * x * y) * self.mask_t,
                (x * x - y * y) * self.mask_t,
                ((3.0 * r2 - 2.0) * y) * self.mask_t,
                ((3.0 * r2 - 2.0) * x) * self.mask_t,
            ],
            dim=0,
        )
        self._mask_dx_t = self.mask_t[:, 1:] * self.mask_t[:, :-1]
        self._mask_dy_t = self.mask_t[1:, :] * self.mask_t[:-1, :]
        self._inv_n_dx = 1.0 / float(self._mask_dx_t.numel())
        self._inv_n_dy = 1.0 / float(self._mask_dy_t.numel())

        self.shift_ccd_xy = np.array([0.0, 0.0], dtype=np.float64)
        self._aberration_coeffs = torch.zeros(5, dtype=torch.float32, device=self.device)
        self._aberration_phase_t = torch.zeros_like(self.mask_t)
        self._amp_eff_t = self._amp_base_t.clone()
        self.psf_sigma_px = float(psf_sigma_px)
        if eval_size is None:
            self.eval_w, self.eval_h = 128, 128
        else:
            if len(eval_size) != 2 or int(eval_size[0]) <= 0 or int(eval_size[1]) <= 0:
                raise ValueError(f"eval_size 必须为正的 (width, height): {eval_size!r}")
            self.eval_w, self.eval_h = int(eval_size[0]), int(eval_size[1])
        self._inv_n_roi = 1.0 / float(self.eval_h * self.eval_w)

        self._gauss_cache: dict[tuple[float, str], tuple[torch.Tensor, torch.Tensor, int]] = {}
        self._cuda_graphs: dict[tuple[int, bool], CUDAGraphPlan] = {}
        self._d_inten_buf = torch.zeros(self.fft_size * self.fft_size, dtype=torch.float32, device=self.device)
        self._d_tv_buf = torch.zeros_like(self.mask_t)

        # 在线残差模型的版本与最近一次精校诊断，供闭环证据关联"哪一版模型参与了求解"。
        self._bench_model_version = 0
        self._last_refine_base_corr = float("nan")
        self._last_refine_skipped = False

        self._init_psf_kernel()
        self._init_panel_tensors()
        self._rebuild_sampling_grid()

    @property
    def amp_t(self) -> torch.Tensor:
        return self._amp_eff_t

    @amp_t.setter
    def amp_t(self, value: torch.Tensor) -> None:
        self._refine_graph = None
        self._amp_base_t = value.to(self.device, dtype=torch.float32)
        self._refresh_amp_eff()

    @property
    def aberration_coeffs(self) -> torch.Tensor:
        return self._aberration_coeffs

    @aberration_coeffs.setter
    def aberration_coeffs(self, value: torch.Tensor) -> None:
        self._aberration_coeffs = value.to(self.device, dtype=torch.float32)
        self._refresh_aberration_phase()

    def _refresh_aberration_phase(self) -> None:
        with torch.no_grad():
            self._aberration_phase_t = torch.tensordot(
                self._aberration_coeffs, self._zernike_basis_t, dims=([0], [0])
            )

    def _refresh_amp_eff(self) -> None:
        with torch.no_grad():
            tx, ty = self._tilt_xy[0], self._tilt_xy[1]
            if float(tx.abs() + ty.abs()) < 1e-7:
                self._amp_eff_t = self._amp_base_t
                return
            mod = torch.clamp(1.0 + tx * self.xn_t + ty * self.yn_t, 0.25, 1.85)
            raw = self._amp_base_t * mod
            self._amp_eff_t = raw / (raw.norm() + 1e-12)

    def reset_online_bench_model(self) -> None:
        """重新对准焦点后复位在线学习的光路残差参数。"""
        self._aberration_coeffs.zero_()
        self._tilt_xy.zero_()
        self._refresh_aberration_phase()
        self._refresh_amp_eff()
        self._bench_model_version = 0
        self._last_refine_base_corr = float("nan")
        self._last_refine_skipped = False

    def _init_psf_kernel(self) -> None:
        if self.psf_sigma_px > 0.3:
            sig = self.psf_sigma_px * (self.eval_w / float(self.roi_w))
            if sig >= 0.25:
                k = max(3, 2 * int(round(2.5 * sig)) + 1)
                ax = torch.arange(k, dtype=torch.float32, device=self.device) - (k - 1) / 2.0
                g1 = torch.exp(-0.5 * (ax / sig) ** 2)
                g1 = g1 / g1.sum()
                self._psf_kernel_t: torch.Tensor | None = torch.outer(g1, g1)[None, None]
                self._psf_pad = k // 2
                return
        self._psf_kernel_t = None
        self._psf_pad = 0

    def _init_panel_tensors(self) -> None:
        xx = np.arange(PANEL_W, dtype=np.float32)[None, :]
        yy = np.arange(PANEL_H, dtype=np.float32)[:, None]
        carrier = _panel_carrier(self.carrier_fx, self.carrier_fy).copy()
        pupil_mask = ((xx - self.pupil_cx) ** 2 + (yy - self.pupil_cy) ** 2) <= (self.pupil_radius**2)
        self.panel_pupil_mask_np = pupil_mask
        self.panel_carrier_t = torch.from_numpy(carrier).to(self.device)
        self.panel_pupil_mask_t = torch.from_numpy(pupil_mask).to(self.device)

        self.px0 = int(round(self.pupil_cx - self.patch_slm_px / 2.0))
        self.py0 = int(round(self.pupil_cy - self.patch_slm_px / 2.0))
        self._sy0 = max(0, self.py0)
        self._sy1 = min(PANEL_H, self.py0 + self.patch_slm_px)
        self._sx0 = max(0, self.px0)
        self._sx1 = min(PANEL_W, self.px0 + self.patch_slm_px)
        self._py0_l = self._sy0 - self.py0
        self._py1_l = self._sy1 - self.py0
        self._px0_l = self._sx0 - self.px0
        self._px1_l = self._sx1 - self.px0

        ys_nz = np.flatnonzero(pupil_mask.any(axis=1))
        xs_nz = np.flatnonzero(pupil_mask.any(axis=0))
        if ys_nz.size > 0:
            self._by0 = max(self._sy0, int(ys_nz.min()))
            self._by1 = min(self._sy1, int(ys_nz.max()) + 1)
            self._bx0 = max(self._sx0, int(xs_nz.min()))
            self._bx1 = min(self._sx1, int(xs_nz.max()) + 1)
        else:
            self._by0, self._by1, self._bx0, self._bx1 = self._sy0, self._sy1, self._sx0, self._sx1

        self._box_py0 = self._by0 - self.py0
        self._box_py1 = self._by1 - self.py0
        self._box_px0 = self._bx0 - self.px0
        self._box_px1 = self._bx1 - self.px0
        self._box_carrier_t = self.panel_carrier_t[self._by0 : self._by1, self._bx0 : self._bx1].contiguous()
        self._box_pupil_mask_t = self.panel_pupil_mask_t[self._by0 : self._by1, self._bx0 : self._bx1].contiguous()
        self._box_zero_i16 = torch.zeros((), dtype=torch.int16, device=self.device)
        box_h = self._by1 - self._by0
        box_w = self._bx1 - self._bx0
        self._pinned_box_i16: torch.Tensor | None = (
            torch.empty((box_h, box_w), dtype=torch.int16, pin_memory=True)
            if self.device.type == "cuda"
            else None
        )
        self._panel_bufs = [
            np.zeros((PANEL_H, PANEL_W), dtype=np.uint16),
            np.zeros((PANEL_H, PANEL_W), dtype=np.uint16),
        ]
        self._panel_buf_idx = 0

    def _rebuild_sampling_grid(self) -> None:
        self._fft_idx = build_bilinear_fft_index(
            j_inv=self.J_inv,
            shift_ccd_xy=self.shift_ccd_xy,
            roi_w=self.roi_w,
            roi_h=self.roi_h,
            eval_w=self.eval_w,
            eval_h=self.eval_h,
            fft_size=self.fft_size,
            slm_step=self.slm_step,
            device=self.device,
        )
        self.sample_grid_t = self._fft_idx.sample_grid_t
        self._cuda_graphs.clear()
        self._refine_graph: tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def set_spot_shift(self, dx_ccd: float, dy_ccd: float) -> None:
        self.shift_ccd_xy = np.array([float(dx_ccd), float(dy_ccd)], dtype=np.float64)
        self._rebuild_sampling_grid()

    def _aberration_phase(self) -> torch.Tensor:
        return self._aberration_phase_t

    def forward_roi_128(self, ctrl_phase: torch.Tensor) -> torch.Tensor:
        """离轴物理衍射前向传播（返回归一化 eval 尺寸 ROI 强度；方法名保留兼容）。"""
        total_p = (ctrl_phase + self._aberration_phase_t) * self.mask_t
        field = torch.polar(self._amp_eff_t, total_p)
        spec = torch.fft.fft2(field, s=(self.fft_size, self.fft_size), norm="ortho")
        inten_flat = (spec.real.square() + spec.imag.square()).reshape(-1)
        idx = self._fft_idx
        roi = (
            inten_flat[idx.i00] * idx.w00
            + inten_flat[idx.i01] * idx.w01
            + inten_flat[idx.i10] * idx.w10
            + inten_flat[idx.i11] * idx.w11
        ).view(1, 1, self.eval_h, self.eval_w)
        if self._psf_kernel_t is not None:
            roi = F.conv2d(roi, self._psf_kernel_t, padding=self._psf_pad)
        roi2d = roi[0, 0]
        return roi2d / (roi2d.sum() + 1e-12)

    def prepare_mask_context(self, mask: np.ndarray) -> TargetContext:
        """由任意自定义掩膜构建双尺度目标上下文，并透传支持域证据。"""
        return build_mask_context_for_roi(
            mask, roi_h=self.roi_h, roi_w=self.roi_w,
            device=self.device, eval_h=self.eval_h, eval_w=self.eval_w,
        )

    def mask_quadratic_init(self, target: np.ndarray) -> torch.Tensor:
        """由目标强度分布二阶矩解析估计初始二次相位（映射到光瞳控制网格）。"""
        return quadratic_phase_from_target(
            target, roi_h=self.roi_h, roi_w=self.roi_w,
            j_inv=self.J_inv, pupil_radius=self.pupil_radius,
            xn_t=self.xn_t, yn_t=self.yn_t, mask_t=self.mask_t,
        )

    def smooth_quadratic_init(self, spec: TargetSpec) -> torch.Tensor:
        return smooth_quadratic_phase(
            spec, j_inv=self.J_inv, pupil_radius=self.pupil_radius,
            xn_t=self.xn_t, yn_t=self.yn_t, mask_t=self.mask_t,
        )

    def shift_phase_analytically(
        self, ctrl_phase: torch.Tensor, delta_ccd_xy: tuple[float, float]
    ) -> torch.Tensor:
        return shift_phase_by_ccd_delta(
            ctrl_phase, delta_ccd_xy, j_inv=self.J_inv, pupil_radius=self.pupil_radius,
            xn_t=self.xn_t, yn_t=self.yn_t, mask_t=self.mask_t,
        )

    def _step_kwargs(self) -> dict[str, object]:
        return {
            "mask": self.mask_t,
            "mask_dx": self._mask_dx_t,
            "mask_dy": self._mask_dy_t,
            "fft_idx": self._fft_idx,
            "psf_kernel": self._psf_kernel_t,
            "psf_pad": self._psf_pad,
            "fft_size": self.fft_size,
            "ctrl_grid": self.ctrl_grid,
            "eval_h": self.eval_h,
            "eval_w": self.eval_w,
            "inv_n_roi": self._inv_n_roi,
            "inv_n_dx": self._inv_n_dx,
            "inv_n_dy": self._inv_n_dy,
        }

    @torch.no_grad()
    def _get_or_capture_cuda_graph(self, steps: int, beta1: float, beta2: float, *, residual: bool = False) -> CUDAGraphPlan:
        key = (steps, residual)
        plan = self._cuda_graphs.get(key)
        if plan is not None and abs(plan.beta1 - beta1) < 1e-6 and abs(plan.beta2 - beta2) < 1e-6:
            return plan

        dev = self.device
        p = torch.zeros_like(self.mask_t)
        m = torch.zeros_like(self.mask_t)
        v = torch.zeros_like(self.mask_t)
        amp_t = torch.full((self.eval_h, self.eval_w), 1.0 / math.sqrt(self.eval_h * self.eval_w), device=dev)
        supp_f = torch.ones((self.eval_h, self.eval_w), device=dev)
        c128_f = torch.ones((self.eval_h, self.eval_w), device=dev)
        c128_cnt = torch.tensor(float(self.eval_h * self.eval_w), device=dev)
        lr_vec = torch.full((steps,), 0.2, dtype=torch.float32, device=dev)
        aberr = self._aberration_phase_t.clone()
        amp_eff = self._amp_eff_t.clone()
        d_inten = torch.zeros(self.fft_size * self.fft_size, dtype=torch.float32, device=dev)
        d_tv = torch.zeros_like(self.mask_t)
        common = self._step_kwargs()

        side_stream = torch.cuda.Stream(device=dev)
        side_stream.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(side_stream):
            for s_i in range(1, min(4, steps + 1)):
                wirtinger_adam_step_inplace(
                    p=p, m=m, v=v, amp_t=amp_t, supp_f=supp_f, c128_f=c128_f, c128_cnt=c128_cnt,
                    aberr=aberr, amp_eff=amp_eff, d_inten=d_inten, d_tv=d_tv,
                    residual_target=amp_t if residual else None,
                    lr_scalar=lr_vec[s_i - 1], step_i=s_i, beta1=beta1, beta2=beta2, **common,  # type: ignore[arg-type]
                )
        torch.cuda.current_stream(device=dev).wait_stream(side_stream)

        p.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            m.zero_()
            v.zero_()
            for s_i in range(1, steps + 1):
                wirtinger_adam_step_inplace(
                    p=p, m=m, v=v, amp_t=amp_t, supp_f=supp_f, c128_f=c128_f, c128_cnt=c128_cnt,
                    aberr=aberr, amp_eff=amp_eff, d_inten=d_inten, d_tv=d_tv,
                    residual_target=amp_t if residual else None,
                    lr_scalar=lr_vec[s_i - 1], step_i=s_i, beta1=beta1, beta2=beta2, **common,  # type: ignore[arg-type]
                )
            p.mul_(self.mask_t)

        plan = CUDAGraphPlan(
            steps=steps, graph=graph, p=p, m=m, v=v, amp_t=amp_t, supp_f=supp_f,
            c128_f=c128_f, c128_cnt=c128_cnt, lr_vec=lr_vec, aberr=aberr, amp_eff=amp_eff,
            d_inten=d_inten, d_tv=d_tv, beta1=beta1, beta2=beta2,
        )
        self._cuda_graphs[key] = plan
        return plan

    @torch.no_grad()
    def solve_feedback_residual(
        self, ctx: TargetContext, phase: torch.Tensor, excess: torch.Tensor, *, steps: int, lr: float,
    ) -> torch.Tensor:
        """在最新精校模型上只预测强度增量，绝对强度锚定到上一帧。"""
        size = (self.eval_h, self.eval_w)
        desired = ctx.target_t
        geometry = ctx.mask_geometry
        if geometry is not None and geometry.holes:
            # 仅在求解时压低封闭孔中的模糊目标，并额外扣除一次孔内实测强度。
            # 在降采样前处理边界，保留原始评价目标与精校输入。
            labels = [hole["index"] for hole in geometry.holes]
            hole_mask = torch.as_tensor(
                np.isin(geometry.background_labels, labels), device=excess.device
            )
            desired = desired.masked_fill(hole_mask, 0)
            excess = excess + excess * hole_mask
        measured = F.interpolate(
            excess.detach()[None, None], size=size, mode="bilinear", align_corners=False
        )[0, 0]
        target = F.interpolate(desired[None, None], size=size, mode="area")[0, 0]
        measured = measured / measured.sum().clamp_min(1e-12)
        target = target / target.sum().clamp_min(1e-12)
        p = phase.detach().clone()
        pred = self.forward_roi_128(p)
        # 目标锐边经 PSF 后的核心通量低于锐目标本身；把实测与目标的核心通量对齐到
        # 当前模型预测，残差只驱动核心形状改善而不再追逐模型达不到的通量台阶。
        core = ctx.core_128_f_t
        flux = (pred * core).sum()
        measured = measured * (flux / (measured * core).sum().clamp_min(1e-12))
        target = target * (flux / (target * core).sum().clamp_min(1e-12))
        residual_target = target + pred - measured
        if self.use_cuda_graph and self.device.type == "cuda":
            plan = self._get_or_capture_cuda_graph(steps, 0.8, 0.95, residual=True)
            # 图只缓存执行结构；每帧重装相位、精校模型和带符号的目标强度。
            plan.p.copy_(p)
            plan.amp_t.copy_(residual_target)
            plan.c128_f.copy_(ctx.core_128_f_t)
            plan.aberr.copy_(self._aberration_phase_t)
            plan.amp_eff.copy_(self._amp_eff_t)
            plan.lr_vec.copy_(torch.linspace(lr, lr * (0.1 + 0.9 / steps), steps, device=self.device))
            plan.graph.replay()
            torch.cuda.synchronize(self.device)
            return plan.p.clone()
        momentum = torch.zeros_like(p)
        variance = torch.zeros_like(p)
        common = self._step_kwargs()
        for step in range(steps):
            wirtinger_adam_step_inplace(
                p=p, m=momentum, v=variance, amp_t=ctx.amp_d_t, supp_f=ctx.support_f_t,
                c128_f=ctx.core_128_f_t, c128_cnt=ctx.core_128_count_t,
                aberr=self._aberration_phase_t, amp_eff=self._amp_eff_t,
                d_inten=self._d_inten_buf, d_tv=self._d_tv_buf,
                lr_scalar=lr * (1.0 - 0.9 * step / steps), step_i=step + 1,
                beta1=0.8, beta2=0.95, residual_target=residual_target, **common,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return p

    @torch.no_grad()
    def optimize_phase(
        self,
        target_roi_full: np.ndarray | torch.Tensor,
        core_mask_full: np.ndarray | torch.Tensor,
        init_phase: torch.Tensor,
        *,
        steps: int = 24,
        lr: float = 0.35,
        min_lr_ratio: float = 0.18,
        beta1: float = 0.85,
        beta2: float = 0.98,
        core_128_cached: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, float]:
        """解析 Wirtinger + 余弦退火 LR 求解光瞳相位（CUDA 端自动走零分配 CUDA Graph）。"""
        steps = max(1, int(steps))
        t0 = time.perf_counter()

        if isinstance(target_roi_full, torch.Tensor):
            t_full = target_roi_full.to(self.device, dtype=torch.float32)[None, None]
        else:
            t_full = torch.from_numpy(np.asarray(target_roi_full, dtype=np.float32))[None, None].to(self.device)
        t_128 = F.interpolate(t_full, size=(self.eval_h, self.eval_w), mode="area")[0, 0]
        t_128 = t_128 / (t_128.sum() + 1e-12)
        amp_t = torch.sqrt(t_128 + 1e-12)
        supp_f = (t_128 >= (0.15 * t_128.max())).to(torch.float32)

        if core_128_cached is not None:
            c128_f, c128_cnt = core_128_cached
        else:
            if isinstance(core_mask_full, torch.Tensor):
                c_full = core_mask_full.to(self.device, dtype=torch.float32)[None, None]
            else:
                c_full = torch.from_numpy(np.asarray(core_mask_full, dtype=np.float32))[None, None].to(self.device)
            c128_f = (F.interpolate(c_full, size=(self.eval_h, self.eval_w), mode="nearest")[0, 0] > 0.5).to(
                torch.float32
            )
            c128_cnt = c128_f.sum().clamp_min(1.0)

        lrs = cosine_lr_schedule(steps, lr, min_lr_ratio)

        if self.use_cuda_graph and self.device.type == "cuda":
            plan = self._get_or_capture_cuda_graph(steps, beta1, beta2)
            plan.p.copy_(init_phase.detach().to(self.device, dtype=torch.float32))
            plan.amp_t.copy_(amp_t)
            plan.supp_f.copy_(supp_f)
            plan.c128_f.copy_(c128_f)
            plan.c128_cnt.copy_(c128_cnt)
            plan.aberr.copy_(self._aberration_phase_t)
            plan.amp_eff.copy_(self._amp_eff_t)
            plan.lr_vec.copy_(torch.tensor(lrs, dtype=torch.float32, device=self.device))
            plan.graph.replay()
            torch.cuda.synchronize(self.device)
            out_phase = plan.p.clone()
        else:
            p = init_phase.detach().clone().to(self.device, dtype=torch.float32)
            m = torch.zeros_like(p)
            v = torch.zeros_like(p)
            common = self._step_kwargs()
            for s_i, lr_val in enumerate(lrs, start=1):
                wirtinger_adam_step_inplace(
                    p=p, m=m, v=v, amp_t=amp_t, supp_f=supp_f, c128_f=c128_f, c128_cnt=c128_cnt,
                    aberr=self._aberration_phase_t, amp_eff=self._amp_eff_t,
                    d_inten=self._d_inten_buf, d_tv=self._d_tv_buf,
                    lr_scalar=lr_val, step_i=s_i, beta1=beta1, beta2=beta2, **common,  # type: ignore[arg-type]
                )
            p.mul_(self.mask_t)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            out_phase = p

        return out_phase, 1000.0 * (time.perf_counter() - t0)

    @torch.no_grad()
    def compose_panel_gray(self, ctrl_phase: torch.Tensor) -> tuple[np.ndarray, float]:
        """GPU 紧致光瞳包围盒合成：融合 cos/sin 插值 + int16 锁页拷贝 + 双缓冲 uint16 面板。"""
        t0 = time.perf_counter()
        p_t = ctrl_phase.detach().to(self.device, dtype=torch.float32)
        cs = torch.stack((torch.cos(p_t), torch.sin(p_t)), dim=0)[None]
        cs_up = F.interpolate(
            cs, size=(self.patch_slm_px, self.patch_slm_px), mode="bilinear", align_corners=False
        )[0]
        box_re = cs_up[0, self._box_py0 : self._box_py1, self._box_px0 : self._box_px1]
        box_im = cs_up[1, self._box_py0 : self._box_py1, self._box_px0 : self._box_px1]
        box_phase = torch.atan2(box_im, box_re)

        two_pi = float(2.0 * np.pi)
        total_rad = torch.remainder(box_phase + self._box_carrier_t, two_pi)
        box_i16 = torch.where(
            self._box_pupil_mask_t,
            torch.clamp(torch.round(total_rad * (ENCODING_SCALE / two_pi)), 0.0, float(ENCODING_SCALE)).to(
                torch.int16
            ),
            self._box_zero_i16,
        )

        buf = self._panel_bufs[self._panel_buf_idx]
        self._panel_buf_idx ^= 1
        if self._pinned_box_i16 is not None:
            self._pinned_box_i16.copy_(box_i16, non_blocking=False)
            buf[self._by0 : self._by1, self._bx0 : self._bx1] = self._pinned_box_i16.numpy().view(np.uint16)
        else:
            buf[self._by0 : self._by1, self._bx0 : self._bx1] = box_i16.cpu().numpy().view(np.uint16)

        return buf, 1000.0 * (time.perf_counter() - t0)

    def prepare_target_context(self, spec: TargetSpec, roi_h: int, roi_w: int) -> TargetContext:
        return prepare_target_context_torch(
            spec, roi_h, roi_w, eval_h=self.eval_h, eval_w=self.eval_w, device=self.device
        )

    def evaluate_roi_gpu(
        self, frame_u16: np.ndarray, ctx: TargetContext, *, need_preview: bool = True
    ) -> tuple[DynamicShapingMetrics, torch.Tensor, np.ndarray | None]:
        return evaluate_roi_torch(frame_u16, ctx, device=self.device, need_preview=need_preview)

    @torch.no_grad()
    def phase_preview_128(self, ctrl_phase: torch.Tensor) -> np.ndarray:
        wrapped = torch.remainder(ctrl_phase.detach(), float(2.0 * np.pi)) * self.mask_t
        p128 = F.interpolate(wrapped[None, None], size=(self.eval_h, self.eval_w), mode="area")[0, 0]
        return np.ascontiguousarray(p128.cpu().numpy(), dtype=np.float32)

    def update_effective_target_citl_gpu(
        self,
        eff_target_t: torch.Tensor,
        ctx: TargetContext,
        excess_t: torch.Tensor,
        *,
        gain: float = 0.58,
        smooth_sigma: float = 3.0,
    ) -> torch.Tensor:
        return citl_precompensate_torch(
            eff_target_t, ctx, excess_t, gain=gain, smooth_sigma=smooth_sigma, kernel_cache=self._gauss_cache
        )

    def update_effective_target_citl(
        self,
        eff_target: np.ndarray,
        desired_target: np.ndarray,
        measured_roi_frame: np.ndarray,
        *,
        gain: float = 0.50,
        smooth_sigma: float = 3.0,
    ) -> np.ndarray:
        """兼容 NumPy 数组调用的 CITL 乘性负反馈更新入口。"""
        return update_effective_target_citl_numpy(
            eff_target, desired_target, measured_roi_frame,
            device=self.device, gain=gain, smooth_sigma=smooth_sigma,
            kernel_cache=self._gauss_cache,
        )

    @torch.no_grad()
    def refine_bench_model_online(
        self,
        ctrl_phase: torch.Tensor,
        excess_t: torch.Tensor,
        *,
        steps: int = 8,
        lr_aberr: float = 0.06,
        lr_tilt: float = 0.04,
        base_pred: torch.Tensor | None = None,
    ) -> tuple[bool, float]:
        """无 Autograd 7 维在线物理残差辨识（5 项 Zernike + 2 项照明倾斜），严格单调相关性提交。

        ``base_pred`` 是调用方在采集窗口内预取的本相位模型预测；形状不符时忽略并自算，
        避免把别的相位/尺寸的预测当成当前基线。
        """
        self._last_refine_base_corr = float("nan")
        self._last_refine_skipped = False
        meas_128 = F.interpolate(excess_t[None, None], size=(self.eval_h, self.eval_w), mode="area")[0, 0]
        m_sum = float(meas_128.sum().item())
        if m_sum <= 1e-6:
            return False, 0.0
        meas_128 = meas_128 / m_sum
        amp_m = torch.sqrt(meas_128 + 1e-12)
        ym = meas_128 - meas_128.mean()
        y_norm = float(ym.norm().item())
        if y_norm <= 1e-12:
            return False, 0.0

        def _corr(pred_t: torch.Tensor) -> float:
            xm = pred_t - pred_t.mean()
            vals = torch.stack(((xm * ym).sum(), xm.norm())).tolist()
            return float(vals[0] / (float(vals[1]) * y_norm + 1e-12))

        p_ctrl = ctrl_phase.detach().to(self.device, dtype=torch.float32)
        reuse = base_pred is not None and tuple(base_pred.shape) == (self.eval_h, self.eval_w)
        pred_t = base_pred.to(self.device, dtype=torch.float32) if reuse else None
        base_corr = _corr(pred_t if pred_t is not None else self.forward_roi_128(p_ctrl))
        self._last_refine_base_corr = base_corr
        self._last_refine_skipped = False
        # 提交规则要求 new_corr > base_corr + 门槛，故 1 - base_corr <= 门槛 时候选再多也只能
        # 达到门槛以内、必然被拒绝；跳过与跑完 8 步严格等价，只是省掉注定作废的计算。
        if 1.0 - base_corr <= _REFINE_COMMIT_EPS:
            self._last_refine_skipped = True
            return False, 0.0

        if self._refine_graph is not None and (steps, lr_aberr, lr_tilt) == (8, 0.06, 0.04):
            graph, phase_buf, amplitude_buf, c_buf, t_buf = self._refine_graph
            phase_buf.copy_(p_ctrl)
            amplitude_buf.copy_(amp_m)
            c_buf.copy_(self._aberration_coeffs)
            t_buf.copy_(self._tilt_xy)
            graph.replay()
            c_cand, t_cand = c_buf.clone(), t_buf.clone()
        else:
            c_cand = self._aberration_coeffs.clone()
            t_cand = self._tilt_xy.clone()
            self._refine_steps(p_ctrl, amp_m, c_cand, t_cand, steps, lr_aberr, lr_tilt)

        old_c = self._aberration_coeffs.clone()
        old_t = self._tilt_xy.clone()
        self._aberration_coeffs = c_cand
        self._tilt_xy = t_cand
        self._refresh_aberration_phase()
        self._refresh_amp_eff()
        new_corr = _corr(self.forward_roi_128(p_ctrl))
        if new_corr > base_corr + _REFINE_COMMIT_EPS:
            self._bench_model_version += 1
            return True, new_corr - base_corr

        self._aberration_coeffs = old_c
        self._tilt_xy = old_t
        self._refresh_aberration_phase()
        self._refresh_amp_eff()
        return False, 0.0

    @torch.no_grad()
    def prepare_feedback_graphs(self, steps: int) -> None:
        """只记录算子结构；采集完成前不更新模型或求解下一相位。"""
        if not self.use_cuda_graph or self.device.type != "cuda":
            return
        self._get_or_capture_cuda_graph(steps, 0.8, 0.95, residual=True)
        if self._refine_graph is not None:
            return
        phase = torch.zeros_like(self.mask_t)
        amp = torch.zeros((self.eval_h, self.eval_w), device=self.device)
        coeff = torch.zeros_like(self._aberration_coeffs)
        tilt = torch.zeros_like(self._tilt_xy)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._refine_steps(phase, amp, coeff, tilt, 8, 0.06, 0.04, capture=True)
        self._refine_graph = graph, phase, amp, coeff, tilt

    def _refine_steps(
        self, p_ctrl: torch.Tensor, amp_m: torch.Tensor, c_cand: torch.Tensor,
        t_cand: torch.Tensor, steps: int, lr_aberr: float, lr_tilt: float, *, capture: bool = False,
    ) -> None:
        idx = self._fft_idx
        n_fft = self.fft_size
        mask = self.mask_t

        for _ in range(max(1, int(steps))):
            aberr = torch.tensordot(c_cand, self._zernike_basis_t, dims=([0], [0]))
            mod = torch.clamp(1.0 + t_cand[0] * self.xn_t + t_cand[1] * self.yn_t, 0.25, 1.85)
            raw_amp = self._amp_base_t * mod
            raw_norm = raw_amp.norm() + 1e-12
            amp_eff = raw_amp / raw_norm

            total_p = (p_ctrl + aberr) * mask
            field = torch.polar(amp_eff, total_p)
            spec = torch.fft.fft2(field, s=(n_fft, n_fft), norm="ortho")
            inten_flat = (spec.real.square() + spec.imag.square()).reshape(-1)
            roi_raw = (
                inten_flat[idx.i00] * idx.w00
                + inten_flat[idx.i01] * idx.w01
                + inten_flat[idx.i10] * idx.w10
                + inten_flat[idx.i11] * idx.w11
            ).view(1, 1, self.eval_h, self.eval_w)
            roi_blur = (
                F.conv2d(roi_raw, self._psf_kernel_t, padding=self._psf_pad)[0, 0]
                if self._psf_kernel_t is not None
                else roi_raw[0, 0]
            )
            s_roi = roi_blur.sum() + 1e-12
            pred = roi_blur / s_roi

            amp_p = torch.sqrt(pred + 1e-12)
            g_pred = (1e4 * self._inv_n_roi) * (amp_p - amp_m) / amp_p
            g_roi_blur = (g_pred - (g_pred * pred).sum()) / s_roi
            g_roi_raw = (
                F.conv2d(g_roi_blur[None, None], self._psf_kernel_t, padding=self._psf_pad).reshape(-1)
                if self._psf_kernel_t is not None
                else g_roi_blur.reshape(-1)
            )
            self._d_inten_buf.zero_()
            self._d_inten_buf.index_add_(0, idx.i00, g_roi_raw * idx.w00)
            self._d_inten_buf.index_add_(0, idx.i01, g_roi_raw * idx.w01)
            self._d_inten_buf.index_add_(0, idx.i10, g_roi_raw * idx.w10)
            self._d_inten_buf.index_add_(0, idx.i11, g_roi_raw * idx.w11)

            g_spec = spec * (2.0 * self._d_inten_buf.view(n_fft, n_fft))
            g_field = torch.fft.ifft2(g_spec, norm="ortho")[: self.ctrl_grid, : self.ctrl_grid]

            g_phi = (field.real * g_field.imag - field.imag * g_field.real) * mask
            grad_c = (self._zernike_basis_t * g_phi[None]).sum(dim=(1, 2))
            if capture:
                c_norm = grad_c.norm()
                next_c = torch.clamp(c_cand - lr_aberr * (grad_c / c_norm.clamp_min(1.0)), -1.2, 1.2)
                c_cand.copy_(torch.where(c_norm > 1e-8, next_c, c_cand))
            else:
                norm = float(grad_c.norm().item())
                if norm > 1e-8:
                    c_cand.copy_(torch.clamp(c_cand - lr_aberr * (grad_c / max(norm, 1.0)), -1.2, 1.2))

            g_amp_eff = (torch.cos(total_p) * g_field.real + torch.sin(total_p) * g_field.imag) * mask
            dot_a = (g_amp_eff * amp_eff).sum()
            g_raw_amp = (g_amp_eff - dot_a * amp_eff) / raw_norm
            g_mod = g_raw_amp * self._amp_base_t
            grad_t = torch.stack(((g_mod * self.xn_t).sum(), (g_mod * self.yn_t).sum()))
            if capture:
                t_norm = grad_t.norm()
                next_t = torch.clamp(t_cand - lr_tilt * (grad_t / t_norm.clamp_min(1.0)), -0.45, 0.45)
                t_cand.copy_(torch.where(t_norm > 1e-8, next_t, t_cand))
            else:
                norm = float(grad_t.norm().item())
                if norm > 1e-8:
                    t_cand.copy_(torch.clamp(t_cand - lr_tilt * (grad_t / max(norm, 1.0)), -0.45, 0.45))
