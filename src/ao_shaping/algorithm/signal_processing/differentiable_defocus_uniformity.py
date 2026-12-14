"""离焦光路下的可微均匀度优化（冻结物理预测 + 固定掩膜 CV）。

把**已拟合的冻结物理预测模型**装成可微 torch 模块，并在其上提供均匀度目标与一个
类式优化器。约束来自 `report/shape_trials/defocus_differentiable_test_plan_20261023.md`
§3–§5：前向数学与检查点拟合口径逐项一致（实测复现存档预测相对 L1 9.976e-08）、
面板相位始终 raw 未包裹弧度、损失用固定掩膜内的 CV（不用全图峰值归一化 MSE）、
相位增量按照明加权 RMS 限制、测量锚定必须用同一完整模型的 Jacobian。

torch 在函数内延迟导入；``algorithm`` 层不 import 驱动/tools。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import numpy.typing as npt
from loguru import logger

from ao_shaping.algorithm._torch_support import require_torch
from ao_shaping.algorithm.signal_processing.defocus_forward_core import (
    COMMAND_PANEL_LAYOUTS,
    PANEL_PITCH_PX,
    PHASE_SIGN_SCOPES,
    apply_command_panel_layout,
    scoped_command_phase,
    axial_plane_correction,
    camera_sample_grids,
    defocus_phase,
    diopter_scale,
    gaussian_amplitude,
    irradiance_scale,
    lowfreq_phase_contrast,
    panel_grid,
    registration_sample_grid,
    sample_intensity,
    subpixel_offsets,
)
from ao_shaping.algorithm.signal_processing.differentiable_candidates import (
    CandidateBatchMixin,
    remove_piston_and_tilt,
)
from ao_shaping.algorithm.signal_processing.iterative_base import IterativeOptimizer
from ao_shaping.algorithm.signal_processing.mode_basis_cache import sampled_mode_basis
from ao_shaping.algorithm.signal_processing.psf_kernel import (
    DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX,
    blaze_kernel_xy,
)
from ao_shaping.utils.image.ranks import NDIM_SINGLE_CHANNEL

#: Side length of the panel-ramp matrix: it maps ``(x, y)`` panel slopes to ``(dx, dy)``
#: camera shifts, so both the row count and each row's length are this same number. It is a
#: matrix arity -- deliberately not the array-rank constant, which counts axes of an image
#: plane and says nothing about a 2x2 table.
_RAMP_MATRIX_SIDE = 2

#: Legal values for ``FrozenDefocusParameters.phase_sign_scope``.
_VALID_PHASE_SIGN_SCOPES = PHASE_SIGN_SCOPES
#: Legal values for ``FrozenDefocusParameters.command_panel_layout``.
_VALID_COMMAND_PANEL_LAYOUTS = COMMAND_PANEL_LAYOUTS


def _torch():
    """返回 ``torch``；缺失时给出安装提示。"""
    return require_torch(
        "differentiable_defocus_uniformity 需要 PyTorch: uv sync --extra ml"
    )


@dataclass(frozen=True)
class FrozenDefocusParameters:
    """检查点 ``result.json["parameters"]`` 的冻结参数。

    ``ramp_matrix`` 来自上游拟合 JSON（``config.json["fit"]`` 指向的文件），是
    **面板像元 → 相机像元**的线性映射；前向用它的逆把相机采样点映射回频域网格。
    它不在 ``result.json`` 里，必须由调用方一并提供。
    """

    defocus_diopter: float
    origin_xy: tuple[float, float]
    amplitude_center_xy: tuple[float, float]
    amplitude_width_xy: tuple[float, float]
    residual_noll_radians: Mapping[int, float]
    gain: float
    background: float
    sigma_ccd_px: float
    ramp_matrix: tuple[tuple[float, float], tuple[float, float]]
    #: Optional PSF kernel width in **actual** Gaussian sigma, ``(x, y)`` CCD px.
    #: Unlike ``sigma_ccd_px`` (whose kernel sigma is half the stored value) this
    #: pair is used directly as the Gaussian denominator, so a measured flat-field
    #: FWHM can be configured without a hidden /2.  ``None`` keeps the historical
    #: isotropic kernel bit-for-bit.  See
    #: :mod:`ao_shaping.algorithm.signal_processing.psf_kernel`.
    blaze_sigma_actual_ccd_px: tuple[float, float] | None = None
    fft_size: int = 1024
    pixel_samples: int = 3
    grid_size: int = 128
    bias_counts: float = 0.
    slm_axial_offset_m: float = 0.
    axial_reference_curvature_diopter: float | None = None
    # --- optional, default-off physical-model extensions (report 20261027 §4) ---
    # All default to the identity so the historical linear baseline is preserved
    # bit-for-bit; the next hardware round fits these coefficients.
    slm_phase_a: float = 0.          # φ_eff = φ + a·sin φ + b·sin 2φ (SLM nonlinearity)
    slm_phase_b: float = 0.
    #: Sign of the **commanded panel phase** (``phase`` + focus + carrier) as it
    #: enters the propagation, ``exp(1j*sign*φ)``.  The fitted ``defocus`` and
    #: residual aberration are the model's own terms and keep their sign -- this
    #: is a polarity of the SLM command, not a global conjugation.
    #: ``+1`` is the historical frozen model (bit-for-bit preserved).  ``-1`` is
    #: the polarity measured on hardware: with ``+1`` every single-mode Zernike
    #: screen (Z5-Z11, amplitudes 0.10/0.05/0.02 rad) gives a *negative* signed
    #: direction agreement (42/42, median -0.47), and negating the input phase
    #: flips all 42 positive.  The display chain is exonerated: the reverse-solved
    #: ``panel_gray`` matches ``+panel_phase`` to 0.0035 rad RMS versus 0.179 rad
    #: for the negated hypothesis, so the defect is this propagation convention,
    #: not the driver/LUT.  Set from checkpoint key ``phase_sign`` (issue #235).
    phase_sign: float = 1.
    #: Scope of ``phase_sign``: which components of the commanded phase are
    #: negated when ``phase_sign == -1``.  ``command`` negates the whole
    #: ``phase + focus_phase + carrier_phase`` (historical behaviour).  The other
    #: values negate only the named subset; components not in the scope keep
    #: their original sign.  The model's own fitted defocus and residual terms
    #: are never negated.  (issue #235 follow-up)
    phase_sign_scope: str = "command"
    amplitude_residual_coeffs: tuple[float, ...] = ()  # flat Fourier coeffs (low-freq)
    monotonic_ccd_h: tuple[float, ...] = ()            # LUT log-derivative on [0, v_max]
    monotonic_ccd_v_max: float = 255.                  # response table upper bound
    #: Global 2D registration shift of the predicted image **content** on the
    #: detector, in **CCD pixels**, ordered ``(dy, dx)`` (down, right).  It
    #: moves the camera sampling correspondence only: the panel grid, its
    #: resolution and the camera grid shape are untouched, and the shift is
    #: applied through the differentiable sampling step.
    #: ``None`` disables registration entirely -- the default, which keeps the
    #: historical baseline bit-for-bit.  (issue #237)
    registration_shift_ccd_px: tuple[float, float] | None = None
    #: Commanded-phase gain applied to the **command only** (not the model's
    #: own defocus/residual aberration) before propagation.  ``1.0`` is the
    #: historical model, bit-for-bit.  A value < 1 means the model over-estimates
    #: how strongly the commanded pattern reshapes the far field (2026-11-30
    #: joint fit across two sessions: ≈0.22–0.25, systematic, not session drift).
    phase_gain: float = 1.0
    #: Camera-grid magnification about the sampling-grid centroid, applied before
    #: the registration shift.  ``1.0`` keeps the historical grid.  ≈1.27–1.35 is
    #: a shared fixed calibration error (focal-length scale), present in both
    #: sessions.  Only the camera<->panel correspondence changes; the panel grid,
    #: resolution and camera grid shape are untouched.
    registration_scale: float = 1.0
    #: How a command array is laid onto the SLM panel.  ``"control_grid"`` is the
    #: historical interpretation: the array already spans the full panel at
    #: ``PANEL_PITCH_PX / grid_size`` px per sample.  ``"center_padded"`` mirrors
    #: what the upload path actually does -- ``WavefrontCorrection.resize_to_panel``
    #: center-pads the array into 1200x1920 without scaling, so a 640x640 command
    #: covers only 640x640 panel pixels.  Default keeps the historical model
    #: bit-for-bit; checkpoints written after the 2026-11-30 delivery-geometry
    #: finding set this to ``"center_padded"``.
    command_panel_layout: str = "control_grid"
    #: Low-frequency command-phase contrast gain: the commanded phase gains
    #: ``(lowfreq_gain - 1) * (lowpass_sigma(phase) - mean(...))`` before the
    #: panel layout, i.e. a structural gain on the slow component only, leaving
    #: high-frequency command content untouched by construction.  ``1.0`` is
    #: the historical model, bit-for-bit; the fit is opt-in (``--learn-lowfreq``).
    lowfreq_gain: float = 1.0
    #: Gaussian low-pass sigma of that term, in **panel pixels** (the fitter's
    #: control grid).  Kept at the fit's value so the frozen model reproduces it.
    lowfreq_sigma_panel_px: float = 12.0

    def __post_init__(self) -> None:
        if self.phase_sign_scope not in _VALID_PHASE_SIGN_SCOPES:
            raise ValueError(
                f"phase_sign_scope must be one of {_VALID_PHASE_SIGN_SCOPES}, "
                f"got {self.phase_sign_scope!r}"
            )
        if self.registration_shift_ccd_px is not None:
            value = tuple(float(v) for v in self.registration_shift_ccd_px)
            if len(value) != 2 or not np.isfinite(value).all():
                raise ValueError(
                    "registration_shift_ccd_px must be two finite values (dy, dx), "
                    f"got {self.registration_shift_ccd_px!r}"
                )
            object.__setattr__(self, "registration_shift_ccd_px", value)
        for name in ("phase_gain", "registration_scale", "lowfreq_gain"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a finite positive value, got {value!r}")
            object.__setattr__(self, name, value)
        sigma = float(self.lowfreq_sigma_panel_px)
        if not np.isfinite(sigma) or sigma < 0.0:
            raise ValueError("lowfreq_sigma_panel_px must be finite and >= 0, "
                             f"got {self.lowfreq_sigma_panel_px!r}")
        object.__setattr__(self, "lowfreq_sigma_panel_px", sigma)
        if self.command_panel_layout not in _VALID_COMMAND_PANEL_LAYOUTS:
            raise ValueError(f"command_panel_layout must be one of "
                             f"{_VALID_COMMAND_PANEL_LAYOUTS}, got {self.command_panel_layout!r}")

    @staticmethod
    def _optional_blaze_sigma(value: Any) -> tuple[float, float] | None:
        """Parse an optional ``(sigma_x, sigma_y)`` PSF config from JSON."""
        if value is None:
            return None
        pair = tuple(float(v) for v in value)  # type: ignore[union-attr]
        if len(pair) != 2 or min(pair) <= 0 or not all(np.isfinite(v) for v in pair):
            raise ValueError(f"blaze_sigma_actual_ccd_px must be a positive finite (x, y) pair, got {value!r}")
        return (pair[0], pair[1])

    @classmethod
    def from_dicts(cls, parameters: Mapping[str, Any], ramp_matrix: Sequence[Sequence[float]], *,
                   fft_size: int = 1024, pixel_samples: int = 3, grid_size: int = 128) -> "FrozenDefocusParameters":
        residual = {int(k): float(v) for k, v in dict(parameters["residual_noll_radians"]).items()}
        matrix = tuple(tuple(float(v) for v in row) for row in ramp_matrix)
        if len(matrix) != _RAMP_MATRIX_SIDE or any(len(row) != _RAMP_MATRIX_SIDE for row in matrix):
            raise ValueError("ramp_matrix must be 2x2")
        return cls(
            defocus_diopter=float(parameters["defocus_diopter"]),
            origin_xy=tuple(float(v) for v in parameters["origin"]),
            amplitude_center_xy=tuple(float(v) for v in parameters["amplitude_center"]),
            amplitude_width_xy=tuple(float(v) for v in parameters["amplitude_width"]),
            residual_noll_radians=residual,
            gain=float(parameters["gain"]),
            background=float(parameters["background"]),
            sigma_ccd_px=float(parameters["sigma_ccd_px"]),
            ramp_matrix=matrix,
            blaze_sigma_actual_ccd_px=cls._optional_blaze_sigma(
                parameters.get("blaze_sigma_actual_ccd_px")),
            fft_size=int(fft_size), pixel_samples=int(pixel_samples), grid_size=int(grid_size),
            bias_counts=float(parameters.get("bias_counts", 0.)),
            slm_axial_offset_m=float(parameters.get("slm_axial_offset_m", 0.)),
            axial_reference_curvature_diopter=(float(parameters["axial_reference_curvature_diopter"])
                if parameters.get("axial_reference_curvature_diopter") is not None else None),
            slm_phase_a=float(parameters.get("slm_phase_a", 0.)),
            slm_phase_b=float(parameters.get("slm_phase_b", 0.)),
            phase_sign=float(parameters.get("phase_sign", 1.)),
            phase_sign_scope=str(parameters.get("phase_sign_scope", "command")),
            amplitude_residual_coeffs=tuple(float(c) for c in parameters.get("amplitude_residual_coeffs", ())),
            monotonic_ccd_h=tuple(float(h) for h in parameters.get("monotonic_ccd_h", ())),
            monotonic_ccd_v_max=float(parameters.get("monotonic_ccd_v_max", 255.)),
            registration_shift_ccd_px=(
                tuple(float(v) for v in parameters["registration_shift_ccd_px"])
                if parameters.get("registration_shift_ccd_px") is not None else None),
            phase_gain=float(parameters.get("phase_gain", 1.0)),
            registration_scale=float(parameters.get("registration_scale", 1.0)),
            command_panel_layout=str(parameters.get("command_panel_layout", "control_grid")),
            lowfreq_gain=float(parameters.get("lowfreq_gain", 1.0)),
            lowfreq_sigma_panel_px=float(parameters.get("lowfreq_sigma_panel_px", 12.0)),
        )

    @property
    def diopter_scale(self) -> float:
        """Zernike Noll 4 单位系数对应的屈光度标度（共享前向核心同一公式）。"""
        return diopter_scale()

    def to_dict(self) -> dict[str, Any]:
        return dict(defocus_diopter=self.defocus_diopter, origin=list(self.origin_xy),
                    amplitude_center=list(self.amplitude_center_xy),
                    amplitude_width=list(self.amplitude_width_xy),
                    residual_noll_radians={str(k): v for k, v in self.residual_noll_radians.items()},
                    gain=self.gain, background=self.background, sigma_ccd_px=self.sigma_ccd_px,
                    blaze_sigma_actual_ccd_px=(None if self.blaze_sigma_actual_ccd_px is None
                                               else list(self.blaze_sigma_actual_ccd_px)),
                    ramp_matrix=[list(r) for r in self.ramp_matrix], fft_size=self.fft_size,
                    pixel_samples=self.pixel_samples, grid_size=self.grid_size, bias_counts=self.bias_counts,
                    slm_axial_offset_m=self.slm_axial_offset_m,
                    axial_reference_curvature_diopter=self.axial_reference_curvature_diopter,
                     slm_phase_a=self.slm_phase_a, slm_phase_b=self.slm_phase_b,
                     amplitude_residual_coeffs=tuple(self.amplitude_residual_coeffs),
                     monotonic_ccd_h=tuple(self.monotonic_ccd_h),
                     monotonic_ccd_v_max=self.monotonic_ccd_v_max,
                     phase_sign=self.phase_sign,
                     phase_sign_scope=self.phase_sign_scope,
                     registration_shift_ccd_px=(None if self.registration_shift_ccd_px is None
                                                else tuple(self.registration_shift_ccd_px)),
                     phase_gain=self.phase_gain,
                     registration_scale=self.registration_scale,
                     command_panel_layout=self.command_panel_layout,
                     lowfreq_gain=self.lowfreq_gain,
                     lowfreq_sigma_panel_px=self.lowfreq_sigma_panel_px)

    def effective_parameters(self):
        """Absorb input-plane offset into the identifiable intensity parameters.

        Use before fitting fresh geometry or synthesizing a seed so an axial
        offset is never applied twice. The original checkpoint remains intact.
        """
        if self.slm_axial_offset_m == 0:
            return self
        reference = (self.defocus_diopter if self.axial_reference_curvature_diopter is None
                     else self.axial_reference_curvature_diopter)
        d, scale = axial_plane_correction(reference, self.slm_axial_offset_m)
        return replace(self, defocus_diopter=self.defocus_diopter+d-reference, gain=self.gain/scale**2,
                       ramp_matrix=tuple(tuple(v*scale for v in row) for row in self.ramp_matrix),
                       slm_axial_offset_m=0., axial_reference_curvature_diopter=d)


def flat_peak_origin(frame: npt.NDArray[np.floating] | None) -> tuple[float, float] | None:
    """全幅平场帧的峰位 ``(x, y)`` (相机像元坐标), 定不了位返回 ``None``。

    与平场报告同一口径: 取 argmax, 不让弥散背景移动质心。``None`` / 非 2D /
    含非有限值 / 没有对比度的帧都返回 ``None``, 由调用方决定是保留检查点原点
    还是报错; 本函数只做定位, 不改任何模型状态。
    """
    if frame is None:
        return None
    values = np.asarray(frame, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("reference frame must be a nonempty 2D camera frame")
    if not np.all(np.isfinite(values)) or np.ptp(values) <= 0:
        return None
    row, col = np.unravel_index(np.argmax(values), values.shape)
    return float(col), float(row)


def load_frozen_parameters(checkpoint_dir: str | Path, *, fft_size: int = 1024,
                           pixel_samples: int = 3) -> FrozenDefocusParameters:
    """从 refit 检查点目录读出冻结参数（沿 ``config.json`` 取上游 ``ramp_matrix``）。

    Raises:
        FileNotFoundError: 链上任一环缺失。
        KeyError: 参数缺字段。
    """
    ckpt = Path(checkpoint_dir)
    standalone = ckpt if ckpt.is_file() else ckpt / "frozen_parameters.json"
    if standalone.is_file():
        parameters = json.loads(standalone.read_text(encoding="utf-8"))
        return FrozenDefocusParameters.from_dicts(
            parameters, parameters["ramp_matrix"],
            fft_size=int(parameters.get("fft_size", fft_size)),
            pixel_samples=int(parameters.get("pixel_samples", pixel_samples)),
            grid_size=int(parameters.get("grid_size", 128)),
        )
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    sampling_cfg = json.loads((Path(cfg["source"]) / "config.json").read_text(encoding="utf-8"))
    upstream = json.loads(Path(sampling_cfg["fit"]).read_text(encoding="utf-8"))
    result = json.loads((ckpt / "result.json").read_text(encoding="utf-8"))
    return FrozenDefocusParameters.from_dicts(result["parameters"], upstream["ramp_matrix"],
                                              fft_size=fft_size, pixel_samples=pixel_samples)


class FrozenDefocusForward:
    """冻结物理预测：128 控制网格相位 → 相机采样网格上的强度。

    数学与 ``PhysicalForwardFit.prediction()`` + refit 后处理（高斯展宽 / 增益 /
    加性背景）逐项一致；两者共用的面板几何、高斯幅度、相机采样网格与 FFT
    辐照度标度已抽到 ``defocus_forward_core``（issue #199 R2），本类只保留
    冻结侧特有的部分（1920² 上采样 Zernike 基、blaze/增益/背景后处理）。
    类自身不持有可训练参数，唯一叶子是传入的相位。
    """

    def __init__(self, params: FrozenDefocusParameters, camera_xy: npt.NDArray[np.floating],
                 *, device: str | None = None,
                 pupil_gate: Any = None, amplitude_gate: Any = None,
                 reference_frame: npt.NDArray[np.floating] | None = None) -> None:
        torch = _torch()
        xy = np.asarray(camera_xy, dtype=np.float64)
        if xy.ndim != 3 or xy.shape[-1] != 2:
            raise ValueError(f"camera_xy must be (H, W, 2), got {xy.shape}")
        params = params.effective_parameters()
        self.params = params
        self.effective_defocus, self.axial_scale = axial_plane_correction(
            params.defocus_diopter, params.slm_axial_offset_m)
        self.exposure_ms = None
        self.camera_xy = xy
        #: Optional :class:`~ao_shaping.utils.wavefront.pupil_gate.PupilGate`: when
        #: set, the commanded phase is re-rasterised from panel px onto this grid
        #: and zeroed outside the illuminated disc -- a layer *on top of* the
        #: frozen forward, never a second propagation.
        self.pupil_gate = pupil_gate
        #: Optional :class:`~ao_shaping.utils.wavefront.pupil_gate.PupilGate`: the
        #: same hard-edged disc applied to the *illumination amplitude* (Gaussian
        #: first, then truncated), so light the bench never puts outside the pupil
        #: cannot survive as zero-order pedestal in the window.  ``None`` is the
        #: historical full-panel Gaussian, bit-for-bit.
        self.amplitude_gate = amplitude_gate
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        size = int(params.grid_size)
        self.pitch = PANEL_PITCH_PX / size
        self.panel_x, self.panel_y, self.panel_mask = panel_grid(torch, size, device=self._device)
        center = torch.tensor(params.amplitude_center_xy, dtype=torch.float32, device=self._device)
        width = torch.tensor(params.amplitude_width_xy, dtype=torch.float32, device=self._device)
        self.amplitude = gaussian_amplitude(torch, self.panel_x, self.panel_y, center, width,
                                            self.panel_mask)
        self._amplitude_gate_mask = (
            amplitude_gate.grid_mask(self.panel_x, self.panel_y).to(self.amplitude.dtype)
            if amplitude_gate is not None else None)
        self.z4 = self._mode_basis(4)
        self.phase_sign = float(params.phase_sign)
        if self.phase_sign not in (1., -1.):
            raise ValueError(f"phase_sign must be +1 or -1, got {params.phase_sign!r}")
        self.phase_sign_scope = str(params.phase_sign_scope)
        if self.phase_sign_scope not in _VALID_PHASE_SIGN_SCOPES:
            raise ValueError(f"phase_sign_scope must be one of {_VALID_PHASE_SIGN_SCOPES}, "
                             f"got {params.phase_sign_scope!r}")
        self.residual_modes = sorted(int(k) for k in params.residual_noll_radians)
        self.residual_basis = (torch.stack([self._mode_basis(j) for j in self.residual_modes])
                               if self.residual_modes else None)
        self.residual_values = (torch.tensor([float(params.residual_noll_radians[j]) for j in self.residual_modes],
                                             dtype=torch.float32, device=self._device)
                                if self.residual_modes else None)
        self.origin = torch.tensor(params.origin_xy, dtype=torch.float32, device=self._device)
        inverse = np.linalg.inv(np.asarray(params.ramp_matrix, dtype=np.float64))
        self.inverse = torch.tensor(inverse, dtype=torch.float32, device=self._device)
        self._xy_t = torch.tensor(xy, dtype=torch.float32, device=self._device)
        # Optional global 2D registration (issue #237), in CCD pixels (dy, dx).
        # ``None`` keeps the historical sampling grid exactly as it was.
        self.registration_shift = (None if params.registration_shift_ccd_px is None
                                   else tuple(float(v) for v in params.registration_shift_ccd_px))
        self.registration_scale = float(params.registration_scale)
        self.phase_gain = float(params.phase_gain)
        self.command_panel_layout = str(params.command_panel_layout)
        # Optional low-frequency command-phase contrast (default 1.0 = identity).
        self.lowfreq_gain = float(params.lowfreq_gain)
        self.lowfreq_sigma = float(params.lowfreq_sigma_panel_px)
        self._grid_offsets = subpixel_offsets(torch, params.pixel_samples, device=self._device)
        # Sampling grids depend only on constants (never on the phase), so they are built once here.
        xy_reg = registration_sample_grid(torch, self._xy_t, self.registration_shift,
                                          scale=self.registration_scale)
        self._sample_grids = camera_sample_grids(torch, xy_reg, self.origin, self.inverse / self.axial_scale,
                                                 self._grid_offsets, fft_size=params.fft_size, pitch=self.pitch)
        self._blaze_kernel = self._build_blaze_kernel(
            params.sigma_ccd_px, params.blaze_sigma_actual_ccd_px)
        # --- optional, default-off physical-model extensions (report 20261027 §4) ---
        # Built only when the checkpoint actually carries non-identity coefficients,
        # so the historical linear baseline stays bit-for-bit identical.
        self._slm_phase = self._build_slm_phase_model(params)
        self._amp_residual = self._build_amplitude_residual(params)
        self._monotonic_ccd = self._build_monotonic_ccd_model(params)
        self.align_reference_frame(reference_frame)

    def align_reference_frame(
        self, frame: npt.NDArray[np.floating] | None
    ) -> tuple[float, float] | None:
        """以本会话全幅平场峰位更新相机原点及采样网格。

        峰位与平场报告口径一致，不让弥散背景移动质心；输入必须使用
        相机全幅坐标。没有参考帧或没有可定位的信号时保持检查点原点。
        只在已通过帧门禁的零相位参考上调用，不使用整形帧追踪原点。
        """
        frame_values = None if frame is None else np.asarray(frame, dtype=np.float64)
        if frame_values is not None and (frame_values.ndim != 2 or frame_values.size == 0):
            raise ValueError("reference_frame must be a nonempty full camera frame")
        origin_xy = flat_peak_origin(frame_values)
        if origin_xy is None:
            return None
        torch = _torch()
        self.params = replace(self.params, origin_xy=origin_xy)
        self.origin = torch.tensor(origin_xy, dtype=torch.float32, device=self._device)
        xy_reg = registration_sample_grid(
            torch, self._xy_t, self.registration_shift, scale=self.registration_scale
        )
        self._sample_grids = camera_sample_grids(
            torch, xy_reg, self.origin, self.inverse / self.axial_scale,
            self._grid_offsets, fft_size=self.params.fft_size, pitch=self.pitch,
        )
        return origin_xy

    def _mode_basis(self, noll: int):
        """单个 Noll 模式在该控制网格上的基（物理中心 952.5 面板像元）。

        生成与采样走 :func:`sampled_mode_basis` 的进程内缓存：基只取决于
        ``(noll, grid_size)``，每次 refit / 晋级重建都重算 1920² Zernike 是
        纯浪费（8 个模式 0.58 s，2026-11-30 实测）。
        """
        torch = _torch()
        sampled = sampled_mode_basis(int(noll), int(self.params.grid_size))
        return torch.tensor(sampled, dtype=torch.float32, device=self._device)

    def _build_blaze_kernel(self, sigma_px: float,
                            sigma_actual_xy: tuple[float, float] | None = None):
        """Build the camera-grid PSF low-pass kernel on this model's device.

        ``sigma_actual_xy`` is an opt-in ``(x, y)`` pair in **actual** Gaussian
        sigma (CCD px).  It is converted to kernel taps by dividing by
        ``sample_step_ccd()`` (the camera-grid pitch in CCD px), so the
        configured value is the physical PSF width, not the tap width.  When
        the pair is absent the historical ``sigma_ccd_px`` path (whose actual
        sigma is ``sigma_ccd_px / 2``) is kept bit-for-bit, including float32
        torch arithmetic.
        """
        torch = _torch()
        if sigma_actual_xy is not None:
            step_x, step_y = self.sample_step_ccd()
            sigma_taps = (float(sigma_actual_xy[0]) / step_x,
                          float(sigma_actual_xy[1]) / step_y)
            # The deploy sigma (≈6.8 px) is ~1.8x the historical 12-tap truncation
            # half-width, so the actual-sigma path uses a wider kernel to keep the
            # measured sigma within ~0.3% of the configured value.
            kernel_np = blaze_kernel_xy(
                sigma_taps, half_width=DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX)
            return torch.as_tensor(kernel_np[None, None], dtype=torch.float32,
                                   device=self._device)
        if sigma_px <= 0:
            return None
        grid = torch.arange(-12, 13, dtype=torch.float32, device=self._device)
        kernel = torch.exp(-0.5 * (grid / (sigma_px / 2.0)) ** 2)
        kernel = kernel / kernel.sum()
        return (kernel[:, None] * kernel[None, :])[None, None]

    def _build_slm_phase_model(self, params: "FrozenDefocusParameters"):
        """Bounded periodic SLM phase nonlinearity (identity when a=b=0)."""
        if params.slm_phase_a == 0. and params.slm_phase_b == 0.:
            return None
        from ao_shaping.algorithm.signal_processing.slm_phase_nonlinearity import (
            slm_phase_nonlinearity,
        )
        return lambda phi: slm_phase_nonlinearity(phi, params.slm_phase_a, params.slm_phase_b)

    def _build_amplitude_residual(self, params: "FrozenDefocusParameters"):
        """Low-frequency illumination amplitude residual (identity when empty)."""
        if not params.amplitude_residual_coeffs:
            return None
        from ao_shaping.algorithm.signal_processing.amplitude_residual import (
            AmplitudeResidual,
        )
        model = AmplitudeResidual(grid_size=int(params.grid_size),
                                  n_modes=int(round((len(params.amplitude_residual_coeffs) ** 0.5 - 1) / 2)))
        model.set_coeffs(params.amplitude_residual_coeffs)
        panel_x = self.panel_x.detach().cpu().numpy().astype(np.float64)
        panel_y = self.panel_y.detach().cpu().numpy().astype(np.float64)
        torch = _torch()
        residual = torch.as_tensor(model.evaluate(panel_x, panel_y),
                                  dtype=torch.float32, device=self._device)
        return residual  # (grid, grid) additive log residual, applied via exp

    def _build_monotonic_ccd_model(self, params: "FrozenDefocusParameters"):
        """Monotonic CCD observation-chain response (identity when h empty)."""
        if not params.monotonic_ccd_h:
            return None
        from ao_shaping.algorithm.signal_processing.monotonic_response import (
            MonotonicResponse,
            MonotonicResponseConfig,
        )
        n = len(params.monotonic_ccd_h)
        cfg = MonotonicResponseConfig(n_bins=n, v_max=float(params.monotonic_ccd_v_max))
        return MonotonicResponse(cfg, np.asarray(params.monotonic_ccd_h, dtype=np.float64))

    @property
    def device(self) -> Any:
        """本模型张量所在的 torch 设备。

        调用方把输入相位/目标放到其他设备上时，第一次 ``predict`` 就会抛
        "Expected all tensors to be on the same device"（2026-11-28 闭环候选
        生成实测过），所以设备必须可读，不能只留在 ``_device`` 里。
        """
        return self._device

    def total_phase_grid(self, phase: Any, *, focus_phase: Any = None, carrier_phase: Any = None):
        """``phi_panel = phi + phi_focus + phi_carrier``（raw 弧度，不包裹）。"""
        torch = _torch()

        def _coerce(value):
            if value is None:
                return None
            return value.to(self._device) if torch.is_tensor(value) else torch.as_tensor(
                value, dtype=torch.float32, device=self._device)

        total = _coerce(phase)
        for extra in (focus_phase, carrier_phase):
            coerced = _coerce(extra)
            if coerced is not None:
                total = total + coerced
        return total

    def _coerce_component(self, value: Any):
        """Tensor-coerce an optional named phase component onto this model's device."""
        if value is None:
            return None
        torch = _torch()
        return value.to(self._device) if torch.is_tensor(value) else torch.as_tensor(
            value, dtype=torch.float32, device=self._device)

    def predict(self, phase: Any, *, focus_phase: Any = None, carrier_phase: Any = None, exposure_ms: Any = None):
        """返回相机采样网格上的强度（对 ``phase`` 可微）。"""
        torch = _torch()
        from ao_shaping.utils.wavefront.fraunhofer import focal_intensity

        # Panel command polarity (issue #235 + scope follow-up).  ``focus_phase`` and
        # ``carrier_phase`` are EXTERNAL additive terms here (not contained in ``phase``).
        # The command total is formed first; polarity is then applied by
        # ``scoped_command_phase`` (tilt-plane split for the aberration scopes).
        total = self.total_phase_grid(phase, focus_phase=focus_phase, carrier_phase=carrier_phase)
        # Low-frequency command-phase contrast (default 1.0 = identity): the same
        # structural term the fitter applies, on the command before the panel
        # layout.  ``total`` may be a single (h, w) phase, so the shared
        # batched helper is called on a temporary batch dimension.
        if self.lowfreq_gain != 1.0:
            single = total.ndim == NDIM_SINGLE_CHANNEL
            batched = total[None] if single else total
            batched = lowfreq_phase_contrast(torch, batched, self.lowfreq_sigma,
                                             self.lowfreq_gain)
            total = batched[0] if single else batched
        # The driver center-pads/crops a command into the 1200x1920 panel instead
        # of scaling it; sample what the panel really displays before propagation.
        total = apply_command_panel_layout(torch, total, self.command_panel_layout,
                                           int(self.params.grid_size))
        if total.ndim == NDIM_SINGLE_CHANNEL:
            total = total[None]
        if self.pupil_gate is not None:
            # Command -> illuminated pupil.  The bench lights a hard-edged disc of
            # radius ~262 panel px inside a 1920x1200 panel, so a command attached
            # to anything outside that disc reshapes no light.  The gate drops that
            # part of the command on the model's own control grid; nothing here is
            # re-propagated, and the gate is a layer on top of the frozen forward.
            total = self.pupil_gate.total_phase_grid(torch, total, self.panel_x, self.panel_y,
                                                     int(self.params.grid_size))
        if self.phase_gain != 1.0:
            # Command-only gain (not the model's own defocus/residual): the fitted
            # value says how strongly the *commanded* pattern reshapes the far field.
            total = total * self.phase_gain
        if self.phase_sign < 0:
            total = scoped_command_phase(
                total, self.panel_x, self.panel_y, phase_sign=self.phase_sign,
                scope=self.phase_sign_scope,
                focus_component=self._coerce_component(focus_phase),
                carrier_component=self._coerce_component(carrier_phase))
        p = self.params
        # Optional SLM command -> effective phase nonlinearity (report 20261027 §4 item 2).
        if self._slm_phase is not None:
            total = self._slm_phase(total)
        phase_all = defocus_phase(torch, total, self.effective_defocus, p.diopter_scale, self.z4,
                                  residual_values=self.residual_values,
                                  residual_basis=self.residual_basis)
        # Optional Gaussian illumination amplitude residual (report 20261027 §4 item 3).
        amplitude = self.amplitude[None]
        if self._amp_residual is not None:
            amplitude = amplitude * torch.exp(self._amp_residual[None])
        if self._amplitude_gate_mask is not None:
            # Illumination truncation: the Gaussian above, then the measured
            # hard-edged pupil disc (same centre and radius as ``pupil_gate``).
            # Light outside that disc is never launched, so it cannot show up as
            # zero-order pedestal in the window; no second FFT is introduced.
            amplitude = amplitude * self._amplitude_gate_mask[None]
        phase_for_field = phase_all
        field = amplitude * torch.exp(1j * phase_for_field)
        intensity = focal_intensity(field, p.fft_size)
        intensity = intensity * irradiance_scale(self.pitch, p.fft_size) / self.axial_scale**2
        # Camera sampling grid was built once in __init__ (registration included).
        sampled = sample_intensity(torch, intensity, self._sample_grids)
        if self._blaze_kernel is not None:
            pad = (self._blaze_kernel.shape[-1] - 1) // 2
            sampled = torch.nn.functional.conv2d(sampled[:, None], self._blaze_kernel, padding=pad)[:, 0]
        result = sampled * float(p.gain) + float(p.background)
        if p.bias_counts != 0:
            exposure = exposure_ms if exposure_ms is not None else self.exposure_ms
            if exposure is None:
                raise ValueError("bias_counts checkpoint requires exposure_ms")
            exposure = torch.as_tensor(exposure, dtype=result.dtype, device=result.device)
            if not bool(torch.isfinite(exposure).all()) or bool((exposure <= 0).any()):
                raise ValueError("exposure_ms must be finite and positive")
            if exposure.ndim == 1 and exposure.shape[0] == result.shape[0]:
                exposure = exposure[:, None, None]
            elif exposure.ndim != 0:
                raise ValueError("exposure_ms must be scalar or one value per phase")
            result = result + float(p.bias_counts)/exposure
        # Optional monotonic CCD observation-chain response (report 20261027 §4 item 1).
        if self._monotonic_ccd is not None:
            result = self._monotonic_ccd.forward(result)
        return result

    def illumination_weights(self) -> npt.NDArray[np.floating]:
        """照明加权用的权重 ``A²``（归一化到和为一）。"""
        weights = (self.amplitude.detach().cpu().numpy().astype(np.float64)) ** 2
        total = weights.sum()
        return weights / total if total > 0 else weights

    def sample_grid_index(self, x_ccd: float, y_ccd: float) -> tuple[int, int]:
        """相机坐标 (x, y) → 采样网格下标 (col, row)。"""
        xy = self.camera_xy
        col = int(round((x_ccd - xy[0, 0, 0]) / (xy[0, 1, 0] - xy[0, 0, 0])))
        row = int(round((y_ccd - xy[0, 0, 1]) / (xy[1, 0, 1] - xy[0, 0, 1])))
        if not (0 <= row < xy.shape[0] and 0 <= col < xy.shape[1]):
            raise ValueError(f"camera point ({x_ccd}, {y_ccd}) outside sampled region")
        return col, row

    def sample_step_ccd(self) -> tuple[float, float]:
        xy = self.camera_xy
        return (float(xy[0, 1, 0] - xy[0, 0, 0]), float(xy[1, 0, 1] - xy[0, 0, 1]))


@dataclass
class UniformityObjective:
    """固定掩膜内的 CV 目标（+ 可选形状项与相位平滑项）。

    ``mask_box`` 是完整方框、``mask_core`` 是内缩核心区，两者都在采样网格上且
    必须在优化前冻结；排序以 ``mask_core`` 为准。
    """

    mask_box: npt.NDArray[np.bool_]
    mask_core: npt.NDArray[np.bool_]
    w_shape: float = 0.0
    w_phase: float = 0.01
    eps: float = 1e-8

    def __post_init__(self) -> None:
        self.mask_box = np.asarray(self.mask_box, dtype=bool)
        self.mask_core = np.asarray(self.mask_core, dtype=bool)
        if self.mask_box.shape != self.mask_core.shape:
            raise ValueError("mask_box and mask_core must share shape")
        if not self.mask_core.any():
            raise ValueError("mask_core is empty")
        if self.w_shape < 0 or self.w_phase < 0:
            raise ValueError("weights must be non-negative")

    def cv(self, image, mask=None):
        """掩膜内变异系数**平方** (对 ``image`` 可微)。

        定义 = :func:`~ao_shaping.utils.image.beam_metrics.masked_cv` 的平方
        (issue #199 R3 两层结构: numpy 原语是唯一口径, 本方法是保持可微的
        torch 薄封装; 一致性契约见
        ``tests/ao_shaping/algorithm/test_metric_layers_agree.py``)。均值经
        ``clamp_min(eps)`` 防护, 因此均值低于 ``eps`` 时与原语的 ``0.0``
        退化策略**有意**不同 —— 优化器需要有限的梯度。
        """
        torch = _torch()
        mask_t = torch.as_tensor(mask if mask is not None else self.mask_core, device=image.device)
        values = image[mask_t]
        mu = values.mean().clamp_min(self.eps)
        return ((values / mu - 1.0) ** 2).mean()

    def phase_smoothness(self, delta_phase):
        """``mean(1 - cos(相邻差))``，两轴平均。"""
        torch = _torch()
        dy = torch.cos(delta_phase[1:, :] - delta_phase[:-1, :])
        dx = torch.cos(delta_phase[:, 1:] - delta_phase[:, :-1])
        return 0.5 * ((1 - dy).mean() + (1 - dx).mean())

    def evaluate(self, image, delta_phase, *, shape_term=None):
        """返回 (总损失, 分量字典)。"""
        l_cv = self.cv(image)
        l_phase = self.phase_smoothness(delta_phase)
        l_shape = shape_term if shape_term is not None else 0.0
        total = l_cv + self.w_shape * l_shape + self.w_phase * l_phase
        return total, dict(l_cv=float(l_cv.detach()), l_phase=float(l_phase.detach()),
                           l_shape=float(l_shape.detach()) if hasattr(l_shape, "detach") else float(l_shape))


def recentre_window(centre_xy: tuple[float, float], *, half_span_px: float = 120.0,
                    step_px: float = 2.0) -> npt.NDArray[np.floating]:
    """以**实测零点**为中心重建模型采样窗（``camera_xy`` 的 (H, W, 2) 布局）。

    拟合数据集里的窗心对应采集当天的 U 支零点；换会话后零点会漂（2026-10-23 实测
    漂了约 72 px），沿用旧窗会让零点贴边、背景与 EE 分母不对称。评估与重拟合前
    都应以本次实测零点重建。

    Args:
        centre_xy: 本次实测零点 ``(x, y)``，相机像元。
        half_span_px: 单边跨度（121 点 × 2 px ⇒ 120）。
        step_px: 采样步长（与拟合口径一致，默认 2 px）。

    Returns:
        形状 ``(2*n+1, 2*n+1, 2)`` 的数组，``[..., 0]`` 是 x、``[..., 1]`` 是 y。
    """
    count = int(round(half_span_px / step_px))
    offsets = np.arange(-count, count + 1, dtype=np.float64) * step_px
    xs = float(centre_xy[0]) + offsets
    ys = float(centre_xy[1]) + offsets
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([xx, yy], axis=-1)


@dataclass
class CoordinateTransform:
    """面板↔相机的**实测**线性映射（带方向标记）。

    ``rows`` 的第 i 行描述「面板轴 i 的斜坡把光斑挪到相机哪个方向」，由 chirp-tilt
    标定（面板各轴一条已知周期斜坡）实测；``sign`` 为该轴符号。仓库里「面板 x 斜坡
    挪相机 y」的旧记法**不可假定** —— 主报告 §10 要求现场标定，本类以标定结果为准。
    """

    rows: tuple[tuple[float, float], tuple[float, float]] = ((8083.34, 0.17), (1.08, -8136.20))
    sign: tuple[float, float] = (1.0, -1.0)
    source: str = "default"

    @classmethod
    def from_axis_map(cls, axis_map: Mapping[str, Any], *, source: str = "chirp_tilt") -> "CoordinateTransform":
        """从 ``run_config.json`` 的 ``chirp_tilt_axis_map`` 构造。"""
        entries = [axis_map[k] for k in sorted(axis_map) if k.startswith("panel_axis")]
        if len(entries) != 2:
            raise ValueError("axis map must contain two panel axes")
        rows = []
        sign = []
        for entry in entries:
            vector = np.asarray([float(v) for v in entry["shift_vector_px"]], dtype=np.float64)
            slope = float(entry.get("slope_px_per_inv_period", 0.0))
            magnitude = float(np.hypot(*vector)) or abs(slope) or 1.0
            rows.append(tuple((vector / magnitude * (1.0 if slope >= 0 else -1.0)).tolist()))
            sign.append(1.0 if slope >= 0 else -1.0)
        return cls(rows=tuple(rows), sign=tuple(sign), source=source)

    def matrix(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.rows, dtype=np.float64)

    def to_camera(self, panel_vector: Sequence[float]) -> npt.NDArray[np.float64]:
        return self.matrix() @ np.asarray(panel_vector, dtype=np.float64)

    def to_panel(self, camera_vector: Sequence[float]) -> npt.NDArray[np.float64]:
        return np.linalg.solve(self.matrix(), np.asarray(camera_vector, dtype=np.float64))

    def compare_with_ramp_matrix(self, ramp_matrix: Sequence[Sequence[float]], *,
                                 tolerance: float = 0.35) -> dict[str, Any]:
        """核对现场标定与拟合 ``ramp_matrix`` 的方向（**不抛错**），返回结构化判定。

        量级只作参考：两套标定单位不同（实测是 px per 1/period，拟合是 px per 单位
        系数），不可直接相除，因此量级**不参与判定**。
        """
        fitted = np.asarray(ramp_matrix, dtype=np.float64)
        measured = np.abs(self.matrix())
        fitted_abs = np.abs(fitted)
        measured_axes = np.argmax(measured, axis=1).tolist()
        fitted_axes = np.argmax(fitted_abs, axis=1).tolist()
        same_axes = measured_axes == fitted_axes
        ratio = (measured.max(axis=1) / np.maximum(fitted_abs.max(axis=1), 1e-9)).tolist()
        measured_signs = np.sign(self.matrix()[np.arange(2), measured_axes]).tolist()
        fitted_signs = np.sign(fitted[np.arange(2), fitted_axes]).tolist()
        same_signs = measured_signs == fitted_signs
        verdict = ("axis map agrees with ramp_matrix" if (same_axes and same_signs)
                   else "axis map DISAGREES with ramp_matrix"
                        + (" (possible 90-degree swap)" if not same_axes else "")
                        + (" (sign mismatch)" if same_axes and not same_signs else ""))
        return dict(same_axes=same_axes, same_signs=same_signs,
                    within_scale=all(abs(r - 1.0) <= tolerance for r in ratio),
                    measured_axes=measured_axes, fitted_axes=fitted_axes,
                    measured_signs=measured_signs, fitted_signs=fitted_signs,
                    scale_ratio=ratio, scale_comparable=False, verdict=verdict, source=self.source)

    def check_against_ramp_matrix(self, ramp_matrix: Sequence[Sequence[float]], *,
                                  tolerance: float = 0.35) -> None:
        """同 :meth:`compare_with_ramp_matrix`，方向不一致时抛 ``ValueError``。"""
        verdict = self.compare_with_ramp_matrix(ramp_matrix, tolerance=tolerance)
        if not (verdict["same_axes"] and verdict["same_signs"]):
            raise ValueError(verdict["verdict"])


class DifferentiableUniformityOptimizer(CandidateBatchMixin, IterativeOptimizer):
    """在**冻结**物理预测上做可微均匀度优化（类式 API：``update()`` 一步）。

    一步顺序（方案 §5）：合成总相位 → 前向 → 损失（模型或实测锚定）→ 反传 → Adam →
    把增量投影到照明加权 RMS ≤ cap → 去 piston → 去整体倾斜 → 记录。

    锚点前向缓存 :attr:`_anchor_pred` **只**由 :meth:`accept` 失效，其前提是 ``forward``
    自身没有变过：调用方若原地改动 ``forward`` 的参数（``exposure_ms`` / ``amplitude`` /
    ``residual_values``，见 ``tools/slm/transfer/optical_probe.py``、
    ``tools/slm/transfer/validate.py``），必须重新构造本优化器，否则缓存里的锚点仍对应
    改动前的参数。当前部署路径（``validate.py`` / ``workflow.py``）都是在构造优化器
    **之前**设定 exposure，所以这个前提今天成立。
    """

    def __init__(self, forward: FrozenDefocusForward, objective: UniformityObjective,
                 seed_phase: npt.NDArray[np.floating], *, phi_focus: npt.NDArray[np.floating] | None = None,
                 phi_carrier: npt.NDArray[np.floating] | None = None, lr: float = 0.01,
                 step_rms_cap: float = 0.1, device: str | None = None,
                 spectral_mask: npt.NDArray[np.floating] | None = None,
                 spectral_weight: float = 0.0, n_candidates: int = 1) -> None:
        torch = _torch()
        seed = np.asarray(seed_phase, dtype=np.float32)
        if seed.ndim != NDIM_SINGLE_CHANNEL or seed.shape[0] != seed.shape[1]:
            raise ValueError(f"seed_phase must be a square 2D grid, got {seed.shape}")
        if seed.shape[0] != forward.params.grid_size:
            raise ValueError(f"seed_phase size {seed.shape[0]} != model grid {forward.params.grid_size}")
        if lr <= 0 or step_rms_cap <= 0:
            raise ValueError("lr and step_rms_cap must be positive")
        self.forward = forward
        self.objective = objective
        self._device = torch.device(device or forward._device.type)
        self._seed = torch.tensor(seed, dtype=torch.float32, device=self._device)
        self._delta = torch.zeros_like(self._seed, requires_grad=True)
        self._accepted = torch.zeros_like(self._seed)
        self._setup_candidates(n_candidates, step_rms_cap)
        #: 锚点前向 ``predict(seed + accepted)`` 的缓存（no_grad、已 detach）。
        #: ``_accepted`` 只由 :meth:`accept` 写入，前向又是确定性纯函数，所以没有
        #: accept 的步骤重算会得到逐位相同的结果；:meth:`accept` 把它置回 ``None``。
        self._anchor_pred: Any = None
        #: 最近一次 :meth:`update` 步末 ``predict(seed + delta)`` 的模型强度
        #: （no_grad、CPU float32），给锚定闭环的调用方复用——下一步要算的正是
        #: 同一相位的同一前向。``update()`` 开头置回 ``None``，收敛提前返回时保持。
        self._candidate_pred: npt.NDArray[np.float32] | None = None
        self._focus = None if phi_focus is None else torch.as_tensor(phi_focus, dtype=torch.float32, device=self._device)
        self._carrier = None if phi_carrier is None else torch.as_tensor(phi_carrier, dtype=torch.float32, device=self._device)
        self._opt = torch.optim.Adam(self._adam_params(), lr=lr)
        self._lr = float(lr)
        self._cap = float(step_rms_cap)
        if spectral_weight < 0:
            raise ValueError("spectral_weight must be non-negative")
        if spectral_weight > 0 and spectral_mask is None:
            raise ValueError("spectral_weight > 0 requires a spectral_mask")
        self._spectral_weight = float(spectral_weight)
        self._spectral_mask = (None if spectral_mask is None
                               else np.asarray(spectral_mask, dtype=np.float32))
        self._weights = torch.tensor(forward.illumination_weights(), dtype=torch.float32, device=self._device)
        super().__init__(max_iterations=1)
        self._step = 0
        self._history: list[dict[str, Any]] = []
        self._converged = False

    @property
    def step(self) -> int:
        return self._step

    @property
    def delta_phase(self) -> npt.NDArray[np.floating]:
        return self._delta.detach().cpu().numpy()

    @property
    def accepted_phase(self) -> npt.NDArray[np.floating]:
        return self._accepted.detach().cpu().numpy()

    @property
    def current_phase(self) -> npt.NDArray[np.floating]:
        """总相位（seed + delta + focus + carrier），raw 弧度。"""
        torch = _torch()
        with torch.no_grad():
            return self.forward.total_phase_grid(self._seed + self._delta, focus_phase=self._focus,
                                                 carrier_phase=self._carrier).detach().cpu().numpy()

    @property
    def loss_history(self) -> list[dict[str, Any]]:
        return self._history

    @property
    def last_loss(self) -> float | None:
        return self._history[-1]["loss"] if self._history else None

    @property
    def converged(self) -> bool:
        return self._converged

    def weighted_rms(self, values) -> float:
        torch = _torch()
        v = values if torch.is_tensor(values) else torch.as_tensor(values, device=self._device)
        v = v.detach()
        return float(torch.sqrt((self._weights * v ** 2).sum() / self._weights.sum().clamp_min(1e-12)))

    def _project_increment(self) -> float:
        """把 ``delta - accepted`` 缩到照明加权 RMS ≤ cap；返回**投影前**的 RMS。"""
        torch = _torch()
        with torch.no_grad():
            increment = self._delta - self._accepted
            rms = float(torch.sqrt((self._weights * increment ** 2).sum() / self._weights.sum().clamp_min(1e-12)))
            if rms > self._cap and rms > 0:
                self._delta.copy_(self._accepted + increment * (self._cap / rms))
            return rms

    def _remove_piston_and_tilt(self) -> None:
        """去 piston + 去整体倾斜（倾角按照明加权最小二乘拟合，两轴各一次）。"""
        remove_piston_and_tilt(self._delta, self._weights)

    def _anchor_prediction(self) -> Any:
        """锚点前向 ``predict(seed + accepted)``（no_grad、detach），跨步缓存。

        失效条件见 :attr:`_anchor_pred`：只有 :meth:`accept` 会改 ``_accepted``，
        因此没有 accept 的步里锚点输入与上一步完全相同，重算只是多一次全量前向。
        """
        torch = _torch()
        if self._anchor_pred is None:
            with torch.no_grad():
                anchor = self.forward.predict(self._seed + self._accepted,
                                              focus_phase=self._focus,
                                              carrier_phase=self._carrier)
                if anchor.ndim == 3:
                    anchor = anchor[0]
            self._anchor_pred = anchor.detach()
        return self._anchor_pred

    @property
    def last_candidate_prediction(self) -> npt.NDArray[np.float32] | None:
        """最近一次 :meth:`update` 步末 ``predict(seed + delta)`` 的模型强度（CPU float32）。

        锚定闭环的调用方（``tools/slm/transfer/validate.py``）下一步要传给
        ``anchored_intensity`` 的正是同一相位的同一前向，复用它可以省掉一次全量前向；
        ``None`` 表示没有可复用的值（尚未 update，或上一次 update 收敛提前返回），
        调用方应自行 ``predict`` 回退。与 :attr:`_anchor_pred` 不同，它**不**随
        :meth:`accept` 失效——它描述的是当前 ``delta``（而非已接受相位）的模型强度。
        """
        return self._candidate_pred

    def update(self, measured_intensity: npt.NDArray[np.floating] | None = None) -> npt.NDArray[np.floating]:
        """一步：合成 → 前向 → 损失 → 反传 → Adam → 投影 → 去 piston/倾斜 → 记录。"""
        torch = _torch()
        if self._converged:
            return self.current_phase
        if self._deltas is not None:
            return self._update_candidates(measured_intensity)
        # 收敛时提前返回，缓存保留上一步的候选前向——此时 current_phase 没变，复用仍成立。
        self._candidate_pred = None
        self._opt.zero_grad(set_to_none=True)
        penalty = None
        if self._spectral_weight > 0:
            from ao_shaping.algorithm.signal_processing.spectral_regulariser import spectral_penalty

            penalty = self._spectral_weight * spectral_penalty(self._delta, self._spectral_mask)
        prediction = self.forward.predict(self._seed + self._delta, focus_phase=self._focus,
                                          carrier_phase=self._carrier)
        if prediction.ndim == 3:
            prediction = prediction[0]
        if measured_intensity is None:
            loss, terms = self.objective.evaluate(prediction, self._delta)
            if penalty is not None:
                loss = loss + penalty
            loss.backward()
            mode = "model"
        else:
            measured = torch.as_tensor(np.asarray(measured_intensity, dtype=np.float32), device=self._device)
            if measured.shape != prediction.shape:
                raise ValueError(f"measured_intensity shape {tuple(measured.shape)} != {tuple(prediction.shape)}")
            # Anchored local model: I(phi) = I_anchor + F(phi_seed+delta) - F(phi_seed).
            # The residual R = I_anchor - F(phi_seed) is constant w.r.t. delta, so the
            # gradient flows only through the frozen-model prediction, but the loss is
            # evaluated on the anchored irradiance, which carries the measured shape.
            # This cancels the model's systematic offset at the anchor, unlike a raw
            # VJP on the measured image, which leaves F(phi_seed) in the loss.
            baseline_prediction = self._anchor_prediction()
            measured = measured.detach()
            anchored = (measured + prediction - baseline_prediction).clamp_min(1e-8)
            loss, terms = self.objective.evaluate(anchored, self._delta)
            if penalty is not None:
                loss = loss + penalty
            loss.backward()
            mode = "anchored"
        if penalty is not None:
            terms = {**terms, "l_spectral": float(penalty.detach())}
        grad_norm = float(self._delta.grad.norm()) if self._delta.grad is not None else 0.0
        raw_step = -self._lr * self._delta.grad.detach().clone()
        self._opt.step()
        # 先对所有增量去 piston/倾斜（对准方向），再投影（只等比缩放幅度到 cap）。
        # 顺序不能反：先投影再对准会在最后的去活塞/倾斜中二次削减增量能量，
        # 破坏已对准的增量方向（有效整形分量只剩 ~0.857×cap 且被钉死）。
        self._remove_piston_and_tilt()
        rms_before = self._project_increment()
        with torch.no_grad():
            anchor_prediction = self._anchor_prediction()
            candidate_prediction = self.forward.predict(self._seed + self._delta,
                                                        focus_phase=self._focus,
                                                        carrier_phase=self._carrier)
            if candidate_prediction.ndim == 3:
                candidate_prediction = candidate_prediction[0]
            anchor_loss, _ = self.objective.evaluate(anchor_prediction, self._accepted)
            candidate_loss, _ = self.objective.evaluate(candidate_prediction, self._delta)
            if penalty is not None:
                anchor_loss, candidate_loss = anchor_loss + penalty, candidate_loss + penalty
            final_step = self._delta.detach() - self._accepted
            denom = raw_step.norm().clamp_min(1e-20) * final_step.norm().clamp_min(1e-20)
            step_cosine = float((raw_step * final_step).sum() / denom)
            record_extra = dict(anchor_model_loss=float(anchor_loss),
                                candidate_model_loss=float(candidate_loss),
                                candidate_model_loss_change=float(candidate_loss-anchor_loss),
                                raw_to_final_step_cosine=step_cosine)
            # 步末的候选前向（当前已接受相位的模型强度）供锚定闭环下一步复用；
            # 下一步要算的正是同一相位的同一前向，见 :attr:`last_candidate_prediction`。
            # ``current_phase`` 已经把 focus/carrier 叠进网格，调用方再 ``predict`` 时
            # 不会再传它们，所以只有两者都为空时这份缓存才与调用方的输入等价。
            if self._focus is None and self._carrier is None:
                self._candidate_pred = candidate_prediction.detach().cpu().numpy()
        self._step += 1
        record = dict(step=self._step, mode=mode, loss=float(loss.detach()), gradient_norm=grad_norm,
                      increment_rms_before_projection=rms_before,
                      increment_rms=self.weighted_rms(self._delta - self._accepted),
                      phase_rms=float(self._delta.detach().norm() / np.sqrt(self._delta.numel())),
                      **terms, **record_extra)
        self._history.append(record)
        self._record(record["loss"])
        return self.current_phase

    def accept(self) -> npt.NDArray[np.floating]:
        """把当前 delta 记为已接受（增量限制的参照随之推进）。"""
        if self._deltas is not None:
            return self._accept_candidates()
        torch = _torch()
        with torch.no_grad():
            self._accepted.copy_(self._delta)
        self._anchor_pred = None  # 锚点输入变了，缓存的前向作废
        return self.accepted_phase


# --------------------------------------------------------------------------- #
# 部署侧 accept 策略：三种变体的逐步记账 + 投影契约核对
# --------------------------------------------------------------------------- #

#: 合法的 accept 策略名。三者共用同一条 :meth:`DifferentiableUniformityOptimizer.update`
#: 路径，只在"要不要把本步候选记成新锚点"上不同，因此彼此可比。
ACCEPT_POLICIES: tuple[str, ...] = ("cumulative", "per_step", "gated_oracle")

#: 判两个浮点记账是否相等用的相对容差（float32 累加下同一量走两条路径可能差末位）。
_POLICY_RTOL = 1e-5


def policy_cv(record: Mapping[str, Any]) -> float:
    """从 :meth:`DifferentiableUniformityOptimizer.update` 的记录里取 CV。

    ``l_cv``（没有则退回 ``loss``）是 CV²，开方成 CV —— 与网格探针一直的取法一致。
    """
    return float(np.sqrt(max(float(record.get("l_cv", record["loss"])), 0.0)))


@dataclass(frozen=True)
class AcceptPolicyTrace:
    """一次 accept 策略运行的逐步轨迹（下标 ``i`` = 第 ``i + 1`` 步）。

    所有指标都取自 ``update()`` 已经写进 ``loss_history`` 的记录，本结构不额外做
    任何前向，因此 ``per_step_ms`` 量的就是原生部署路径本身。

    Attributes:
        arm: 策略名（:data:`ACCEPT_POLICIES` 之一）。
        cap: 每步增量加权 RMS 上限。
        lr: Adam 学习率。
        iters: 跑过的步数。
        cv_after: ``cv_after[k]`` = 走完 k 步之后的 CV（长度 ``iters + 1``）。
        accepts_after: ``accepts_after[k]`` = 走完 k 步之后的 accept 次数。
        anchor_series: 每步记录里的锚点 CV²。
        cand_series: 每步记录里的候选 CV²。
        accepted_flags: 每步是否 accept。
        rms_before: 每步投影前的增量加权 RMS。
        rms_after: 每步投影后的增量加权 RMS。
        unlocked_rms: 收尾时 ``delta - accepted`` 的加权 RMS。
        total_rms: 收尾时 ``delta`` 距起点的加权 RMS。
        per_step_ms: 每步墙上时间（毫秒）。
    """

    arm: str
    cap: float
    lr: float
    iters: int
    cv_after: list[float]
    accepts_after: list[int]
    anchor_series: list[float]
    cand_series: list[float]
    accepted_flags: list[bool]
    rms_before: list[float]
    rms_after: list[float]
    unlocked_rms: float
    total_rms: float
    per_step_ms: list[float]

    @property
    def accepts(self) -> int:
        """总 accept 次数（= ``accepts_after[-1]``）。"""
        return int(self.accepts_after[-1])

    def reach(self, targets: Sequence[float]) -> tuple[dict[str, int | None], dict[str, int | None]]:
        """各目标 CV 的「达标步数」与「达标时的 accept 次数」。

        Args:
            targets: 目标 CV 列表；键用 ``f"{target:g}"``，与探针落盘口径一致。

        Returns:
            ``(reach_steps, reach_accepts)``；``None`` 表示 ``iters`` 步内未达。
        """
        steps: dict[str, int | None] = {}
        accepts: dict[str, int | None] = {}
        for target in targets:
            hit = next((k for k, value in enumerate(self.cv_after) if value <= target), None)
            steps[f"{target:g}"] = hit
            accepts[f"{target:g}"] = None if hit is None else self.accepts_after[hit]
        return steps, accepts


def run_accept_policy(
    forward: FrozenDefocusForward,
    objective: UniformityObjective,
    seed: npt.NDArray[np.floating],
    *,
    cap: float,
    lr: float,
    arm: str,
    iters: int,
    device: str = "cpu",
) -> AcceptPolicyTrace:
    """按某种 accept 策略跑 ``iters`` 步，返回逐步轨迹。

    每步只调一次 :meth:`DifferentiableUniformityOptimizer.update`（该策略需要时再
    :meth:`~DifferentiableUniformityOptimizer.accept`）：

    * ``cumulative`` —— 从不 accept，锚点恒为起点，投影把总增量钉在 ``cap`` 内；
    * ``per_step`` —— 每步都 accept，锚点逐步接续上一步候选；
    * ``gated_oracle`` —— 仅当本步 ``candidate_model_loss < anchor_model_loss``
      （冻结模型上的理想判据，实测不可得，作为上界参照）才 accept。

    Args:
        forward: 冻结物理预测模型。
        objective: 固定掩膜均匀度目标。
        seed: 起点相位（raw 弧度网格）。
        cap: 每步增量加权 RMS 上限。
        lr: Adam 学习率。
        arm: 策略名，:data:`ACCEPT_POLICIES` 之一。
        iters: 步数。
        device: 优化器设备（默认 ``"cpu"``）。

    Returns:
        :class:`AcceptPolicyTrace`。

    Raises:
        ValueError: ``arm`` 不是合法策略名。
    """
    if arm not in ACCEPT_POLICIES:
        raise ValueError(f"unknown arm {arm!r}, expected one of {ACCEPT_POLICIES}")
    opt = DifferentiableUniformityOptimizer(
        forward, objective, seed, lr=lr, step_rms_cap=cap, device=device
    )
    cv_after: list[float] = []  # cv_after[k] = 走完 k 步之后的 CV
    accepts_after: list[int] = [0]  # accepts_after[k] = 走完 k 步之后的 accept 次数
    anchor_series: list[float] = []
    cand_series: list[float] = []
    accepted_flags: list[bool] = []
    rms_before: list[float] = []
    rms_after: list[float] = []
    per_step_ms: list[float] = []
    accepts = 0

    for _ in range(iters):
        t0 = time.perf_counter()
        opt.update()
        rec = opt.loss_history[-1]
        # 记录里的 l_cv 在本步 Adam 移动之前的 delta 上评估 => 它是「走完上一步
        # 之后」的 CV，所以 append 出来的下标就是「已走步数」。
        cv_after.append(policy_cv(rec))
        anchor_loss = float(rec["anchor_model_loss"])
        cand_loss = float(rec["candidate_model_loss"])
        take = arm == "per_step" or (arm == "gated_oracle" and cand_loss < anchor_loss)
        if take:
            opt.accept()
            accepts += 1
        per_step_ms.append((time.perf_counter() - t0) * 1e3)
        accepts_after.append(accepts)
        accepted_flags.append(bool(take))
        rms_before.append(float(rec["increment_rms_before_projection"]))
        rms_after.append(float(rec["increment_rms"]))
        anchor_series.append(anchor_loss)
        cand_series.append(cand_loss)

    # 走完最后一步之后的 CV：update() 记录里的 candidate_model_loss 正是投影后的
    # delta 上的 CV²（同一 objective、同一掩膜，模型模式下与是否 accept 无关），
    # 补进序列末尾，别让「全部步数之后的 CV」在步数结论里缺席。
    cv_after.append(float(np.sqrt(max(cand_series[-1], 0.0))))

    return AcceptPolicyTrace(
        arm=arm,
        cap=float(cap),
        lr=float(lr),
        iters=int(iters),
        cv_after=cv_after,
        accepts_after=accepts_after,
        anchor_series=anchor_series,
        cand_series=cand_series,
        accepted_flags=accepted_flags,
        rms_before=rms_before,
        rms_after=rms_after,
        unlocked_rms=float(opt.weighted_rms(opt.delta_phase - opt.accepted_phase)),
        total_rms=float(opt.weighted_rms(opt.delta_phase)),
        per_step_ms=per_step_ms,
    )


def audit_cap_policy(
    trace: AcceptPolicyTrace,
    *,
    label: str,
    targets: Sequence[float],
    rms_tol: float = 1e-6,
) -> list[str]:
    """核对 accept 策略运行的记账口径，返回不符合项（空列表 = 契约成立）。

    依据三条结构性事实：

    1. ``anchor_model_loss`` = 当前锚点（最后一次 accept 的那个 delta）上的 CV²，
       所以它只能在 accept 的那一步换值，换的值 = 该步的 ``candidate_model_loss``；
       ``cumulative`` 策略恒为起点 CV²，``per_step`` 策略逐步接续上一步候选。
    2. 投影参照锚点 => 未锁定偏移 ``weighted_rms(delta - accepted) <= cap`` 恒成立；
       于是距起点的总偏移 <= ``cap × (accepts + 1)``（每段行程各 <= cap）。
    3. 绑定 = 投影前 RMS > cap，此时投影**等比**缩到恰好 cap；未绑定时不动。

    Args:
        trace: :func:`run_accept_policy` 的轨迹。
        label: 写进告警文本的运行标签（一般是起点名）。
        targets: 达标判据用的目标 CV 列表；``reach`` 两套记账都按它重算一遍。
        rms_tol: 硬界核对容差（float32 累加下的绝对余量）。

    Returns:
        不符合项文本；同时逐条打 WARNING。
    """
    bad: list[str] = []
    arm = trace.arm
    cap = trace.cap
    iters = trace.iters
    cv_after = trace.cv_after
    accepts_after = trace.accepts_after
    anchor_series = trace.anchor_series
    cand_series = trace.cand_series
    accepted_flags = trace.accepted_flags
    rms_before = trace.rms_before
    rms_after = trace.rms_after
    unlocked = trace.unlocked_rms
    total_rms = trace.total_rms
    accepts = trace.accepts
    reach_steps, reach_accepts = trace.reach(targets)

    def fail(text: str) -> None:
        bad.append(text)
        logger.warning(f"契约不符 {label}：{text}")

    def close(a: float, b: float) -> bool:
        return abs(a - b) <= _POLICY_RTOL * max(1.0, abs(a), abs(b))

    if accepts_after != sorted(accepts_after) or accepts > iters:
        fail(f"accept 前缀和非法：{accepts}/{iters}")
    if arm == "cumulative" and accepts != 0:
        fail(f"cumulative 变体 accept 应为 0，实为 {accepts}")
    if arm == "per_step" and accepts != iters:
        fail(f"per_step 变体 accept 应为 {iters}，实为 {accepts}")
    if arm == "gated_oracle":
        expect = sum(
            1 for i in range(len(anchor_series)) if cand_series[i] < anchor_series[i]
        )
        if accepts != expect:
            fail(f"gated_oracle 变体 accept 应为 {expect}（候选<锚点），实为 {accepts}")

    for i in range(1, len(anchor_series)):
        if arm == "cumulative":
            if not close(anchor_series[i], anchor_series[0]):
                fail(f"cumulative 变体锚点在第 {i + 1} 步漂移："
                     f"{anchor_series[0]:.6g}→{anchor_series[i]:.6g}")
                break
        else:
            want = cand_series[i - 1] if accepted_flags[i - 1] else anchor_series[i - 1]
            if not close(anchor_series[i], want):
                fail(f"第 {i + 1} 步锚点应接续上一步候选 {want:.6g}，"
                     f"实为 {anchor_series[i]:.6g}（锚点/候选记账错位）")
                break

    if unlocked > cap + rms_tol:
        fail(f"未锁定相位 RMS {unlocked:.6g} 越过 cap={cap:g}（投影没钉住球面）")
    if total_rms > cap * (accepts + 1) + rms_tol:
        fail(f"距起点 RMS {total_rms:.6g} 越过 cap×(accepts+1)="
             f"{cap * (accepts + 1):.6g}")

    for i, (rb, ra) in enumerate(zip(rms_before, rms_after, strict=True)):
        if rb > cap:
            if not close(ra, cap):
                fail(f"第 {i + 1} 步绑定（投影前 {rb:.6g}>cap）但投影后不是 cap："
                     f"{ra:.6g}")
                break
        elif not close(ra, rb):
            fail(f"第 {i + 1} 步未绑定（投影前 {rb:.6g}≤cap）却被改动：→{ra:.6g}")
            break

    if len(cv_after) != iters + 1 or len(accepts_after) != iters + 1:
        fail(f"序列长度非法：cv {len(cv_after)} / accepts {len(accepts_after)}，应为 {iters + 1}")
    for target in targets:
        key = f"{target:g}"
        stored = reach_steps[key]
        # 就地重算一遍达标步数（两套记账必须一致）
        recomputed = next((k for k, v in enumerate(cv_after) if v <= target), None)
        if stored != recomputed:
            fail(f"达标步数 {key} 记为 {stored}，重算为 {recomputed}")
            continue
        if recomputed is None:
            if min(cv_after) <= target:
                fail(f"CV 已到 {target:g} 却记为未达")
            continue
        if not cv_after[recomputed] <= target:
            fail(f"达标步数 {recomputed} 处 CV={cv_after[recomputed]:.4g} 未达 {target:g}")
        if reach_accepts[key] != accepts_after[recomputed]:
            fail(f"达标确认数 {reach_accepts[key]} 与 accept 前缀和 "
                 f"{accepts_after[recomputed]} 不一致（步数 {recomputed}）")
    return bad
